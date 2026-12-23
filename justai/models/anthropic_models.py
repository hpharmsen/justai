"""Implementation of the Anthropic models.

Feature table:
    - Async chat:       YES (1)
    - Return JSON:      YES (2)
    - Structured types: YES (Claude 4.x only)
    - Token count:      YES
    - Image support:    YES
    - Tool use:         YES

Models:
Claude 3 Opus:   claude-3-opus-20240229
Claude 3 Sonnet: claude-3-5-sonnet-20240620
Claude 3 Haiku:  claude-3-haiku-20240307
Claude 4 Sonnet: claude-sonnet-4-5-*
Claude 4 Opus:   claude-opus-4-*
Claude 4 Haiku:  claude-haiku-4-*
Claude 5 Opus:   claude-opus-5-*

Supported parameters:
max_tokens: int (default 800)
temperature: float (default 0.8)

(1) In contrast to Model.chat, Model.chat_async cannot return json and does not return input and output token counts
(2) Claude 4.x uses structured outputs beta for guaranteed JSON. Claude 3.x uses legacy parsing with deprecation warning.

"""

import json
import logging
import re
import warnings
from collections.abc import AsyncGenerator
from typing import Any

from anthropic import (
    Anthropic,
    APIConnectionError,
    APIStatusError,
    AsyncAnthropic,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

logger = logging.getLogger(__name__)

# Models that support structured outputs (GA since Jan 2026)
STRUCTURED_OUTPUT_MODELS = re.compile(r'claude-(sonnet-4|opus-4|opus-5|haiku-4)')

# Models that do not support assistant message prefill
NO_PREFILL_MODELS = re.compile(r'claude-(opus-4-[6-9]|sonnet-4-[6-9])')

# Per-model parameter restrictions: (regex, frozenset of param keys to strip on match).
# Extend this list rather than adding more NO_X_MODELS constants.
RESTRICTED_PARAMS: list[tuple[re.Pattern, frozenset[str]]] = [
    (
        re.compile(r'claude-(opus-4-[78]|opus-5|fable-5|mythos-5|sonnet-5)'),
        frozenset({'temperature', 'top_p', 'top_k'}),
    ),
]

# Sampling params the API accepts but anthropic>=1.13 no longer takes as Messages.create kwargs.
SAMPLING_PARAMS = ('temperature', 'top_p', 'top_k')

# Effort support tiers (per Anthropic docs, verified September 2026).
# Each entry: (pattern, effort_map). First match wins.
EFFORT_TIERS: list[tuple[re.Pattern, dict[str, str]]] = [
    (
        re.compile(r'claude-(fable-5|mythos-5|opus-5|opus-4-[78]|sonnet-5)'),
        {'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'xhigh', 'max': 'max'},
    ),
    (
        re.compile(r'claude-(opus-4-6|sonnet-4-6)'),
        {'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'max', 'max': 'max'},
    ),
    (
        re.compile(r'claude-opus-4-5'),
        {'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'high', 'max': 'high'},
    ),
]


from justai.models.basemodel import (
    JSON_TYPE_MAP,
    TRANSPORT_ERRORS,
    AuthorizationException,
    BadRequestException,
    BaseModel,
    ConnectionException,
    GeneralException,
    ImageInput,
    ModelOverloadException,
    RatelimitException,
    RefusalException,
    SchemaEnforcementException,
    StreamChunk,
    ToolCallRequest,
    TruncatedResponseException,
    client_retry_kwargs,
    client_timeout,
    get_api_key,
    identify_image_format_from_base64,
    parse_tool_arguments,
    stream_timeout,
)
from justai.tools.images import to_base64_image


def _map_anthropic_error(e: Exception) -> Exception:
    """Translate an Anthropic SDK exception to the matching justai exception, logging at WARNING.

    WARNING, not ERROR: this runs on every failed attempt, and the caller may well
    retry successfully. Only whoever gives up knows the failure is final, so the
    ERROR (and with it the alert) belongs to the application, not to this library.

    Order matters: RateLimitError, BadRequestError and InternalServerError are all
    subclasses of APIStatusError, so the specific cases must be tested first.
    """
    if isinstance(e, APIConnectionError):
        exc, label = ConnectionException(e), 'APIConnectionError'
    elif isinstance(e, TRANSPORT_ERRORS):
        # Mid-stream read failures (ReadError, ReadTimeout, RemoteProtocolError)
        # surface as raw httpx errors: the SDK only wraps the request it issues
        # itself, not the bytes we pull off an already-established stream.
        exc, label = ConnectionException(e), f'httpx {type(e).__name__}'
    elif isinstance(e, (AuthenticationError, PermissionDeniedError)):
        exc, label = AuthorizationException(e), 'Auth'
    elif isinstance(e, InternalServerError):
        exc, label = ModelOverloadException(e), '500'
    elif isinstance(e, RateLimitError):
        exc, label = RatelimitException(e), 'RateLimit'
    elif isinstance(e, BadRequestError):
        exc, label = BadRequestException(e), 'BadRequest'
    elif isinstance(e, APIStatusError):
        status = getattr(e, 'status_code', None)
        if status in (503, 529):  # Catches OverloadedError and any other unmapped status errors
            exc, label = ModelOverloadException(e), f'Overloaded {status}'
        else:
            exc, label = GeneralException(e), f'APIStatusError {status or "?"}'
    else:
        exc, label = GeneralException(e), 'Unexpected'
    logger.warning(f'LLM call failed ({label}): {e!r}')
    return exc


def _truncated(model_name: str, output_tokens: int) -> TruncatedResponseException:
    """The error for an answer that was cut off on max_tokens."""
    return TruncatedResponseException(
        f'{model_name} stopped on max_tokens after {output_tokens} output tokens, the answer is incomplete '
        '(thinking tokens count toward max_tokens)'
    )


def _breakpoint(ttl: str | None) -> dict:
    """cache_control-blok. 5m is de default van de API en wordt niet meegestuurd."""
    return {'type': 'ephemeral', 'ttl': ttl} if ttl and ttl != '5m' else {'type': 'ephemeral'}


def _marked(blocks: list, ttl: str | None) -> list:
    """Kopie van blocks met een breakpoint op het laatste blok, tenzij dat er al een heeft."""
    if not blocks or not isinstance(blocks[-1], dict):
        return blocks
    if 'cache_control' in blocks[-1]:
        return blocks  # cached_system_message() zet er zelf al een
    return [*blocks[:-1], {**blocks[-1], 'cache_control': _breakpoint(ttl)}]


def apply_cache_control(system, messages: list[dict], ttl: str | None = None, enabled: bool = True):
    """Zet cache-breakpoints op system en op de laatste beurt. Muteert de input niet.

    Twee van de vier toegestane breakpoints:

    1. Laatste systeemblok. De rendervolgorde is tools, system, messages, dus dit
       ene punt cachet de tool-definities en de systeemprompt samen.
    2. Laatste content-blok van de laatste message, maar pas vanaf de tweede
       message. Een cache write kost 1,25x; bij een enkele message is er nog niets
       om te hergebruiken en zou het breakpoint puur verlies zijn.

    Copy-on-write is hier geen nettigheid maar een eis: de Agent hergebruikt zijn
    messages-lijst tussen iteraties, en een gemuteerde dict verandert de bytes van
    de prefix bij de volgende request. De cache mist dan stil, zonder foutmelding
    en zonder dat je het aan de response ziet.
    """
    if not enabled:
        return system, messages

    if isinstance(system, str):
        system = _marked([{'type': 'text', 'text': system}], ttl) if system.strip() else system
    elif isinstance(system, list):
        system = _marked(system, ttl)

    # Vanaf de tweede message: daarvoor valt er niets te hergebruiken.
    if len(messages) > 1:
        last = messages[-1]
        content = last.get('content')
        if isinstance(content, str) and content:
            content = [{'type': 'text', 'text': content}]
        if isinstance(content, list) and content:
            messages = [*messages[:-1], {**last, 'content': _marked(content, ttl)}]

    return system, messages


class AnthropicModel(BaseModel):
    def __init__(self, model_name: str, params: dict = None):
        params = params or {}
        system_message = f'You are {model_name}, a large language model trained by Anthropic.'
        super().__init__(model_name, params, system_message)
        self.cached_prompt = None

        # Authentication
        api_key = get_api_key(params, 'ANTHROPIC_API_KEY', 'Anthropic', 'https://console.anthropic.com/settings/keys')

        # Client — always create both sync and async clients
        timeout = client_timeout(params)
        retries = client_retry_kwargs(params)
        self.async_client = AsyncAnthropic(api_key=api_key, timeout=timeout, **retries)
        if params.get('async'):
            self.client = self.async_client
        else:
            self.client = Anthropic(api_key=api_key, timeout=timeout, **retries)

        # Required model parameters
        if 'max_tokens' not in params:
            params['max_tokens'] = 800

        # Strip params that the model rejects with HTTP 400. Warn once per stripped key.
        for pattern, restricted in RESTRICTED_PARAMS:
            if pattern.search(model_name):
                for key in restricted:
                    if key in params:
                        stripped_val = params.pop(key)
                        warnings.warn(
                            f'{model_name} does not accept {key!r}; dropping {key}={stripped_val!r}',
                            UserWarning,
                            stacklevel=3,
                        )

        self.supports_cached_prompts = True
        self.messages = []

    def _cached(self, system, messages: list[dict]):
        """apply_cache_control met de twee model-params als instelling.

        cache_ttl: '5m' (default) of '1h'. Een 1-uurs write kost 2x in plaats van
        1,25x en verdient zich pas terug vanaf de derde request, dus opt-in.
        prompt_cache: op False gedraagt justai zich als voor de breakpoints bestonden.
        """
        return apply_cache_control(
            system,
            messages,
            ttl=self.model_params.get('cache_ttl'),
            enabled=self.model_params.get('prompt_cache', True),
        )

    def resolve_effort(self) -> tuple[str | None, str | None]:
        level = self.model_params.get('effort')
        if level is None:
            return (None, None)
        name = self.model_name
        for pattern, effort_map in EFFORT_TIERS:
            if pattern.search(name):
                native = effort_map[level]
                warn = None if native == level else f'effort={level!r} not supported by {name}; using {native!r}'
                return (native, warn)
        return (None, f'effort is not supported by {name}, ignoring')

    def _prepare_api_params(self, api_params: dict) -> dict:
        """Merge effort into output_config, auto-raise max_tokens and move sampling params into extra_body."""
        api_params = dict(api_params)
        native, warn = self.resolve_effort()
        if warn:
            self._emit_effort_warning(warn)
        if native is not None:
            oc = dict(api_params.get('output_config') or {})
            oc.setdefault('effort', native)
            api_params = {**api_params, 'output_config': oc}
        # Auto-raise max_tokens on effort>=high when user didn't set it (reasoning tokens count against output budget).
        effort_level = self.model_params.get('effort')
        if effort_level in {'high', 'xhigh', 'max'} and 'max_tokens' not in self._user_supplied:
            floor = 4096
            if api_params.get('max_tokens', 0) < floor:
                msg = (
                    f'raising max_tokens to {floor} because effort={effort_level!r} '
                    '(reasoning tokens count against output budget); set max_tokens explicitly to disable'
                )
                if msg not in self._effort_warned:
                    self._effort_warned.add(msg)
                    warnings.warn(msg, UserWarning, stacklevel=3)
                api_params = {**api_params, 'max_tokens': floor}
        # anthropic>=1.13 dropped the sampling params from Messages.create; the API still takes them.
        sampling = {k: api_params.pop(k) for k in SAMPLING_PARAMS if k in api_params}
        if sampling:
            api_params['extra_body'] = {**(api_params.get('extra_body') or {}), **sampling}
        return api_params

    def prompt(
        self,
        prompt: str,
        images: ImageInput = None,
        tools: list = None,
        return_json: bool = False,
        response_format=None,
    ) -> tuple[Any, int | None, int | None]:
        # Reset messages
        self.messages = []
        return self.chat(prompt, images, tools, return_json, response_format)

    def chat(
        self,
        prompt: str,
        images: ImageInput = None,
        tools: list = None,
        return_json: bool = False,
        response_format=None,
    ) -> tuple[Any, int | None, int | None]:
        # Only use structured outputs when response_format is explicitly provided,
        # because Anthropic requires additionalProperties: false which needs a complete schema.
        # For plain return_json=True, use the regular completion path.
        use_structured_outputs = response_format and self._supports_structured_outputs()

        if use_structured_outputs:
            try:
                message = self._completion_with_structured_output(prompt, images, tools, response_format)
            except (TypeError, AttributeError) as e:
                raise RuntimeError(
                    'Structured outputs require a recent Anthropic SDK. Upgrade with: pip install --upgrade anthropic'
                ) from e
            except BadRequestError as e:
                # Fall back to legacy path if model doesn't support structured outputs
                if 'does not support output format' in str(e):
                    logger.warning(
                        f'Model {self.model_name} does not support structured outputs. Falling back to legacy JSON parsing.'
                    )
                    use_structured_outputs = False
                    message = self.completion(prompt, images, tools, return_json, response_format)
                else:
                    raise
        else:
            message = self.completion(prompt, images, tools, return_json, response_format)

        # Before the checks below, all of which can raise on a response that was already billed.
        # A reasoning model that spends its whole budget on thinking costs the same as one that
        # answers, so the caller must be able to see those tokens.
        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        self.record_usage(
            input_tokens,
            output_tokens,
            cache_creation_tokens=getattr(message.usage, 'cache_creation_input_tokens', 0),
            cache_read_tokens=getattr(message.usage, 'cache_read_input_tokens', 0),
        )

        # Refusal is HTTP 200 with an empty content list; catch it before content[0] IndexErrors.
        stop_reason = getattr(message, 'stop_reason', None)
        if stop_reason == 'refusal':
            raise RefusalException(getattr(message, 'refusal_category', 'unknown'))
        # The answer may be incomplete. Parsing it gives a bare JSONDecodeError and a validation
        # repair would feed the broken answer back; the same request again is what helps.
        if stop_reason == 'schema_enforcement_failed':
            raise SchemaEnforcementException(
                f'{self.model_name} could not keep its answer inside the schema; send the request again'
            )

        # Text content — skip thinking/tool blocks that precede the text on reasoning models.
        # Join instead of taking the first: citations and mid-stream fallbacks split one
        # answer over several text blocks, and picking [0] truncates it without a trace.
        texts = [b.text for b in message.content if getattr(b, 'type', None) == 'text']
        # Half a sentence is still usable text, half a JSON document or no text at all is not.
        if stop_reason == 'max_tokens' and (not texts or return_json or response_format):
            raise _truncated(self.model_name, output_tokens)
        if not texts:
            block_types = [getattr(b, 'type', '?') for b in message.content]
            raise BadRequestException(f'No text block in response (blocks: {block_types})')
        response_str = ''.join(texts)
        # A Pydantic format comes back as raw text: Model validates it, so a failing
        # field_validator surfaces there with the answer and usage intact.
        is_pydantic = hasattr(response_format, 'model_json_schema')
        if use_structured_outputs:
            # completion() keeps the history itself; this path has to do it here.
            self.messages.append({'role': 'assistant', 'content': [{'type': 'text', 'text': response_str}]})
        if return_json or response_format:
            if use_structured_outputs:
                # Structured outputs guarantees valid JSON
                response = response_str if is_pydantic else json.loads(response_str)
            else:
                # Legacy JSON parsing for older models or fallback
                try:
                    response = self._parse_json_legacy(response_str)
                except BadRequestException:
                    if not is_pydantic:
                        raise
                    response = response_str
        else:
            response = response_str

        # De cachetellers zijn hierboven al gezet, samen met de tokentelling. Ze zaten
        # ooit achter een `if self.cached_prompt`, maar sinds de breakpoints automatisch
        # gezet worden valt er ook zonder cached_prompt iets te melden.
        return response, input_tokens, output_tokens

    def _supports_structured_outputs(self) -> bool:
        """Check if the model supports structured outputs (Claude 4.x models)."""
        return bool(STRUCTURED_OUTPUT_MODELS.search(self.model_name))

    def _parse_json_legacy(self, response_str: str) -> dict | list:
        """
        Legacy JSON parsing for older models that don't support structured outputs.
        TODO: Remove when Claude 3.x models are deprecated.
        """
        response_str = response_str.split('</json>')[0]
        if response_str.startswith('```json'):
            response_str = response_str[7:-3]
        try:
            return json.loads(response_str, strict=False)
        except json.decoder.JSONDecodeError:
            # WARNING: extract_json below recovers from this in most cases. The
            # BadRequestException is the real failure, and the caller owns that.
            logger.warning(f'Error decoding JSON: {response_str[:200]}')
            try:
                return extract_json(response_str)
            except json.decoder.JSONDecodeError as e:
                raise BadRequestException(f'Expected JSON but got: {response_str[:200]}') from e

    def _completion_with_structured_output(
        self, prompt: str, images: ImageInput = None, tools: list = None, response_format=None
    ):
        """Use GA structured outputs API for guaranteed JSON responses."""
        system_message = self.cached_system_message() if self.cached_prompt else self.system_message

        # Add user message to conversation history
        if prompt or images:
            user_message = create_anthropic_message('user', prompt, images)
            self.messages.append(user_message)

        # Build output schema
        if response_format and hasattr(response_format, 'model_json_schema'):
            # The schema messages.parse() would send; validation happens in Model. A private SDK
            # module, imported here so an SDK that moves it breaks structured output only.
            from anthropic.lib._parse._transform import transform_schema

            schema = transform_schema(response_format.model_json_schema())
        elif response_format and isinstance(response_format, dict):
            schema = response_format
        else:
            schema = {'type': 'object'}

        # For explicit schemas, Anthropic requires additionalProperties: false.
        # For the default schema (no response_format), allow any properties.
        if response_format and schema.get('type') == 'object' and 'additionalProperties' not in schema:
            schema['additionalProperties'] = False

        output_config = {'format': {'type': 'json_schema', 'schema': schema}}

        antr_tools = transform_tools(tools or []) if tools is not None else None

        try:
            cached_system, cached_messages = self._cached(system_message, self.messages)
            api_params = {
                'model': self.model_name,
                'messages': cached_messages,
                'system': cached_system,
                'output_config': output_config,
                **self.api_params,
            }

            # Structured output requires enough tokens to complete the JSON.
            MIN_STRUCTURED_TOKENS = 16384
            if api_params.get('max_tokens', 0) < MIN_STRUCTURED_TOKENS:
                api_params['max_tokens'] = MIN_STRUCTURED_TOKENS

            if antr_tools:
                api_params['tools'] = antr_tools

            api_params = self._prepare_api_params(api_params)
            return self.client.messages.create(**api_params)

        except (TypeError, AttributeError):
            # Re-raise directly for fallback handling in chat()
            # This happens when SDK doesn't support output_config
            raise
        except BadRequestError as e:
            # Re-raise "does not support output format" errors for fallback handling in chat()
            if 'does not support output format' in str(e):
                raise
            raise _map_anthropic_error(e)
        except Exception as e:
            raise _map_anthropic_error(e)

    async def prompt_async(self, prompt: str, images: ImageInput = None) -> AsyncGenerator[tuple[str, str], None]:
        async for content, reasoning in self.chat_async(prompt, images):
            if content or reasoning:
                yield content, reasoning

    async def chat_async(self, prompt: str, images: ImageInput = None) -> AsyncGenerator[tuple[str, str], None]:
        stream = self.completion(prompt, images, stream=True)
        for event in stream:
            if hasattr(event, 'delta') and hasattr(event.delta, 'text'):
                yield event.delta.text, None  # 2nd parameter is reasoning_content. Not available yet for Anthropic

    def completion(
        self,
        prompt: str,
        images: ImageInput = None,
        tools: list = None,
        return_json: bool = False,
        response_format=None,
        stream=False,
    ):
        system_message = self.cached_system_message() if self.cached_prompt else self.system_message

        # Add user message to conversation history if it's a new message
        if prompt or images:
            user_message = create_anthropic_message('user', prompt, images)
            self.messages.append(user_message)

        antr_tools = transform_tools(tools or []) if tools is not None else None

        for _ in range(3):  # Max 3 function calls to prevent infinite loop
            try:
                if stream:
                    if tools:
                        raise NotImplementedError(
                            'Anthropic model does not support streaming and tools at the same time'
                        )
                    cached_system, cached_messages = self._cached(system_message, self.messages)
                    stream_params = self._prepare_api_params(
                        {
                            'model': self.model_name,
                            'system': cached_system,
                            'messages': cached_messages,
                            **self.api_params,
                        }
                    )
                    return self.client.messages.create(
                        stream=True, timeout=stream_timeout(self.model_params), **stream_params
                    )

                # Prepare messages for the API call
                api_messages = []
                tool_use_context = {}

                for msg in self.messages:
                    if msg['role'] == 'user':
                        # For user messages, include them as-is
                        api_messages.append(msg)
                    elif msg['role'] == 'assistant':
                        # For assistant messages, include tool_use blocks and text content
                        content = []
                        for item in msg.get('content', []):
                            if isinstance(item, dict):
                                if item.get('type') == 'tool_use':
                                    # Store tool use context for later reference
                                    tool_use_context[item['id']] = item
                                    content.append(item)
                                elif item.get('type') == 'text':
                                    content.append(item)
                            elif isinstance(item, str):
                                content.append({'type': 'text', 'text': item})

                        if content:
                            api_messages.append({'role': 'assistant', 'content': content})

                    # Tool results are handled as part of the next user message
                    # So we don't need to add them to api_messages

                # Prepare the API call parameters
                api_params = {'model': self.model_name, 'messages': api_messages, **self.api_params}

                # JSON responses need enough tokens to avoid truncation
                if return_json and api_params.get('max_tokens', 0) < 16384:
                    api_params['max_tokens'] = 16384

                # Strip trailing assistant message for models that don't support prefill
                if (
                    api_messages
                    and api_messages[-1]['role'] == 'assistant'
                    and NO_PREFILL_MODELS.search(self.model_name)
                ):
                    api_params['messages'] = api_messages[:-1]

                api_params['system'], api_params['messages'] = self._cached(system_message, api_params['messages'])

                # Only add tools if we have any
                if antr_tools:
                    api_params['tools'] = antr_tools

                api_params = self._prepare_api_params(api_params)

                # Make the API call
                result = self.client.messages.create(**api_params)
            except NotImplementedError:
                raise  # Raised deliberately above for streaming+tools; not an API failure
            except Exception as e:
                raise _map_anthropic_error(e)

            # Refusal is deterministic; short-circuit retry loop.
            if getattr(result, 'stop_reason', None) == 'refusal':
                raise RefusalException(getattr(result, 'refusal_category', 'unknown'))

            # Check for tool use in the response
            tool_use_blocks = [block for block in result.content if hasattr(block, 'type') and block.type == 'tool_use']

            if tool_use_blocks:
                # Create a new assistant message with the tool use blocks
                assistant_content = []
                tool_results = []

                for block in result.content:
                    if hasattr(block, 'type') and block.type == 'tool_use':
                        # Add tool use to the assistant's message
                        assistant_content.append(
                            {'type': 'tool_use', 'id': block.id, 'name': block.name, 'input': block.input}
                        )

                        # Execute the function
                        function = self.encapsulating_model.functions.get(block.name)
                        if not function:
                            raise ValueError(f"Function {block.name} not found in model's functions")

                        function_result = function(**block.input)

                        # Prepare tool result for the next user message
                        tool_results.append(
                            {
                                'type': 'tool_result',
                                'tool_use_id': block.id,
                                'content': json.dumps(function_result)
                                if not isinstance(function_result, (str, int, float, bool))
                                else str(function_result),
                            }
                        )
                    elif hasattr(block, 'text'):
                        assistant_content.append({'type': 'text', 'text': block.text})

                # Add the assistant's message with tool use to history
                self.messages.append({'role': 'assistant', 'content': assistant_content})

                # Add tool results as a new user message if there are any
                if tool_results:
                    self.messages.append({'role': 'user', 'content': tool_results})

                # Continue the conversation with the tool results
                continue

            # If we get here, we have a final response with no tool use
            # Add the assistant's response to conversation history
            assistant_content = []
            for block in result.content:
                if hasattr(block, 'text'):
                    assistant_content.append({'type': 'text', 'text': block.text})
                elif hasattr(block, 'tool_use'):
                    assistant_content.append(
                        {
                            'type': 'tool_use',
                            'id': block.tool_use.id,
                            'name': block.tool_use.name,
                            'input': block.tool_use.input,
                        }
                    )

            if assistant_content:
                self.messages.append({'role': 'assistant', 'content': assistant_content})

            return result

    async def stream(self, messages: list[dict], tools: list[dict] | None = None) -> AsyncGenerator[StreamChunk, None]:
        """Stateless streaming call. Caller manages conversation history."""
        # Extract system message from messages list
        system_message = ''
        api_messages = []
        for msg in messages:
            if msg['role'] == 'system':
                system_message = msg['content']
            else:
                api_messages.append(msg)

        # De agent-loop stuurt elke iteratie de volledige, groeiende geschiedenis opnieuw.
        # Zonder breakpoints betaalt elke iteratie de hele prefix opnieuw tegen vol tarief.
        cached_system, cached_messages = self._cached(system_message, api_messages)
        api_params = {
            'model': self.model_name,
            'messages': cached_messages,
            'system': cached_system,
            **self.api_params,
        }
        if tools:
            api_params['tools'] = tools

        api_params = self._prepare_api_params(api_params)

        try:
            response = await self.async_client.messages.create(
                stream=True, timeout=stream_timeout(self.model_params), **api_params
            )
        except Exception as e:
            raise _map_anthropic_error(e)

        input_tokens = 0
        output_tokens = 0
        cache_creation_tokens = 0
        cache_read_tokens = 0
        # Track tool_use blocks as they stream in
        current_tool = None  # {id, name, json_str}
        tool_calls = []
        stop_reason = None

        # The stream can also fail while it is being read, not just while it is
        # being opened. Those failures need the same mapping, otherwise raw httpx
        # exceptions escape past every `except ConnectionException` the caller has.
        try:
            async with response as stream:
                async for event in stream:
                    if event.type == 'message_start':
                        if hasattr(event.message, 'usage') and event.message.usage:
                            usage = event.message.usage
                            input_tokens = usage.input_tokens or 0
                            cache_creation_tokens = getattr(usage, 'cache_creation_input_tokens', 0) or 0
                            cache_read_tokens = getattr(usage, 'cache_read_input_tokens', 0) or 0
                    elif event.type == 'content_block_start':
                        if hasattr(event.content_block, 'type') and event.content_block.type == 'tool_use':
                            current_tool = {
                                'id': event.content_block.id,
                                'name': event.content_block.name,
                                'json_str': '',
                            }
                    elif event.type == 'content_block_delta':
                        if hasattr(event.delta, 'type'):
                            if event.delta.type == 'text_delta':
                                yield StreamChunk(type='text', content=event.delta.text)
                            elif event.delta.type == 'input_json_delta' and current_tool is not None:
                                current_tool['json_str'] += event.delta.partial_json
                    elif event.type == 'content_block_stop':
                        if current_tool is not None:
                            arguments, raw = parse_tool_arguments(current_tool['json_str'])
                            tool_calls.append(
                                ToolCallRequest(
                                    id=current_tool['id'],
                                    name=current_tool['name'],
                                    arguments=arguments,
                                    raw_arguments=raw,
                                )
                            )
                            current_tool = None
                    elif event.type == 'message_delta':
                        stop_reason = getattr(getattr(event, 'delta', None), 'stop_reason', None) or stop_reason
                        if hasattr(event.usage, 'output_tokens'):
                            output_tokens = event.usage.output_tokens or 0
        except Exception as e:
            raise _map_anthropic_error(e)

        # Ook op de instantie, zodat Model.cache_read_input_tokens de laatste iteratie
        # van een agent-loop laat zien. De done-chunk draagt ze mee voor wie over
        # iteraties heen wil optellen.
        self.record_usage(
            input_tokens,
            output_tokens,
            cache_creation_tokens=cache_creation_tokens,
            cache_read_tokens=cache_read_tokens,
        )

        # A turn cut off on max_tokens can end inside a tool call, so its tool calls are not
        # handed out. The done-chunk still goes first, so the caller can count the tokens.
        truncated = stop_reason == 'max_tokens'
        if tool_calls and not truncated:
            yield StreamChunk(type='tool_calls', tool_calls=tool_calls)
        yield StreamChunk(
            type='done',
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_creation_tokens,
            cache_read_input_tokens=cache_read_tokens,
        )
        if truncated:
            raise _truncated(self.model_name, output_tokens)

    def format_tool_result(self, tool_call_id: str, tool_name: str, result: str) -> dict:
        """Format a tool result message for Anthropic."""
        return {
            'role': 'user',
            'content': [{'type': 'tool_result', 'tool_use_id': tool_call_id, 'content': result}],
        }

    def format_assistant_message(self, text: str, tool_calls: list[ToolCallRequest] | None = None) -> list[dict]:
        """Format an assistant message for Anthropic."""
        content = []
        if text:
            content.append({'type': 'text', 'text': text})
        for tc in tool_calls or []:
            content.append({'type': 'tool_use', 'id': tc.id, 'name': tc.name, 'input': tc.arguments})
        return [{'role': 'assistant', 'content': content or text}]

    def cached_system_message(self) -> list[dict]:
        """System prompt plus cached_prompt, met een breakpoint op de cached_prompt.

        Zelfde ttl als de andere breakpoints: de API weigert een 1h-breakpoint dat na een
        5m-breakpoint komt, en system staat voor de messages.
        """
        return [
            {
                'type': 'text',
                'text': self.system_message,
            },
            {
                'type': 'text',
                'text': self.cached_prompt,
                'cache_control': _breakpoint(self.model_params.get('cache_ttl')),
            },
        ]

    def token_count(self, text: str) -> int:
        message = create_anthropic_message('user', text)
        response = self.client.messages.count_tokens(model=self.model_name, messages=[message])
        return response.input_tokens


def transform_tools(tools: list[dict]) -> list[dict]:
    """
    Transforms tools into the format expected by Anthropic's API.
    """
    if not tools:
        return None

    transformed_tools = []

    for tool in tools:
        if 'function' in tool:
            # This is a function tool
            tool_def = {
                'name': tool['function'].__name__,
                'description': tool.get('description', ''),
                'input_schema': {'type': 'object', 'properties': {}, 'required': []},
            }

            # Add parameters to input_schema
            for param_name, param_type in tool.get('parameters', {}).items():
                tool_def['input_schema']['properties'][param_name] = {
                    'type': JSON_TYPE_MAP.get(param_type, 'string'),
                    'description': param_name,
                }

            # Add required parameters
            if 'required_parameters' in tool:
                tool_def['input_schema']['required'] = tool['required_parameters']

            transformed_tools.append(tool_def)

    return transformed_tools if transformed_tools else None


def create_anthropic_message(role: str, prompt: str, images: ImageInput = None):

    content = []

    if images:
        for img in images:
            base64img = to_base64_image(img)
            mime_type = identify_image_format_from_base64(base64img)
            content += [
                {
                    'type': 'image',
                    'source': {
                        'type': 'base64',
                        'media_type': mime_type,
                        'data': base64img,
                    },
                }
            ]

    if prompt:
        content += [{'type': 'text', 'text': prompt}]

    return {'role': role, 'content': content}


def extract_json(text: str) -> dict | list:
    """Extracts the first valid JSON object or array from a string."""
    # Find the first { or [ to determine JSON type
    dict_start = text.find('{')
    list_start = text.find('[')
    if dict_start == -1 and list_start == -1:
        raise json.JSONDecodeError('No JSON found in text', text, 0)

    # Pick whichever comes first
    if list_start != -1 and (dict_start == -1 or list_start < dict_start):
        start, open_ch, close_ch = list_start, '[', ']'
    else:
        start, open_ch, close_ch = dict_start, '{', '}'

    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise json.JSONDecodeError('No valid JSON found', text, start)
