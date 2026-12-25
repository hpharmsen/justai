"""Tests that an Anthropic answer which did not finish normally is reported as such.

Two stop reasons matter. 'schema_enforcement_failed' means the structured output may be
incomplete and the request should be sent again. 'max_tokens' means the answer was cut off
on the output limit, which thinking tokens count against. Neither may end up as a bare
JSONDecodeError, as a validation repair round, or as a silently short Agent turn.

Usage:
    uv run pytest tests/test_anthropic_stop_reason.py
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Self
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from justai import Agent, Model, SchemaEnforcementException, TruncatedResponseException
from justai.tools import cache

STRUCTURED_MODEL = 'claude-opus-5-6'  # takes the structured output path
LEGACY_MODEL = 'claude-fable-5-1'  # takes the plain completion path
SCHEMA = {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']}


class Person(BaseModel):
    name: str
    age: int


@pytest.fixture(autouse=True)
def isolate_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv('CACHE_DIR', str(tmp_path))
    cache.CacheDB._instance = None
    yield
    cache.CacheDB._instance = None


def _response(text: str | None, stop_reason: str) -> MagicMock:
    """An Anthropic message with one text block, or only a thinking block when text is None."""
    block = MagicMock()
    block.type = 'thinking' if text is None else 'text'
    block.text = text
    resp = MagicMock()
    resp.content = [block]
    resp.stop_reason = stop_reason
    resp.usage = MagicMock(input_tokens=11, output_tokens=22, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    return resp


def _model(model_name: str, text: str | None, stop_reason: str) -> tuple[Model, MagicMock]:
    m = Model(model_name, ANTHROPIC_API_KEY='k')
    client = MagicMock()
    client.messages.create.return_value = _response(text, stop_reason)
    m.model.client = client
    return m, client


# ---------------------------------------------------------------------------
# schema_enforcement_failed
# ---------------------------------------------------------------------------


def test_schema_failure_with_dict_format_raises_its_own_exception() -> None:
    m, _ = _model(STRUCTURED_MODEL, '{"name": "Ad', 'schema_enforcement_failed')

    with pytest.raises(SchemaEnforcementException):
        m.prompt('wie?', response_format=SCHEMA, cached=False)

    assert m.last_token_count() == (11, 22, 33)  # billed, so still reported


def test_schema_failure_with_pydantic_format_skips_the_repair_round() -> None:
    m, client = _model(STRUCTURED_MODEL, '{"name": "Ad', 'schema_enforcement_failed')

    with pytest.raises(SchemaEnforcementException):
        m.prompt('wie?', response_format=Person, validation_retries=2, cached=False)

    assert client.messages.create.call_count == 1  # no repair call with the broken answer


def test_schema_failure_leaves_no_half_answer_in_the_history() -> None:
    m, _ = _model(STRUCTURED_MODEL, '{"name": "Ad', 'schema_enforcement_failed')

    with pytest.raises(SchemaEnforcementException):
        m.chat('wie?', response_format=SCHEMA)

    assert [msg['role'] for msg in m.model.messages] == ['user']


# ---------------------------------------------------------------------------
# max_tokens in chat() and prompt()
# ---------------------------------------------------------------------------


def test_truncated_structured_output_raises_truncated() -> None:
    m, _ = _model(STRUCTURED_MODEL, '{"name": "Ad', 'max_tokens')

    with pytest.raises(TruncatedResponseException, match='max_tokens'):
        m.prompt('wie?', response_format=SCHEMA, cached=False)


def test_truncated_json_on_the_plain_path_raises_truncated() -> None:
    m, _ = _model(LEGACY_MODEL, '{"oordeel": ', 'max_tokens')

    with pytest.raises(TruncatedResponseException, match='max_tokens'):
        m.prompt('oordeel?', return_json=True, cached=False)


def test_truncated_plain_text_is_returned_as_is() -> None:
    """Half a sentence is still usable text; the other providers return it too."""
    m, _ = _model(LEGACY_MODEL, 'een halve zi', 'max_tokens')

    assert m.prompt('vertel', cached=False) == 'een halve zi'


def test_complete_structured_output_is_unaffected() -> None:
    m, _ = _model(STRUCTURED_MODEL, '{"name": "Ada"}', 'end_turn')

    assert m.prompt('wie?', response_format=SCHEMA, cached=False) == {'name': 'Ada'}


# ---------------------------------------------------------------------------
# max_tokens in stream(), the call the Agent uses
# ---------------------------------------------------------------------------


class _FakeStream:
    """Stands in for the SDK's async stream: a context manager that yields events."""

    def __init__(self, events: list) -> None:
        self.events = events

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def __aiter__(self) -> AsyncIterator[SimpleNamespace]:
        for event in self.events:
            yield event


def _tool_call_events(partial_json: str, stop_reason: str) -> list:
    ns = SimpleNamespace
    return [
        ns(type='message_start', message=ns(usage=ns(input_tokens=10))),
        ns(type='content_block_start', content_block=ns(type='tool_use', id='t1', name='write_file')),
        ns(type='content_block_delta', delta=ns(type='input_json_delta', partial_json=partial_json)),
        ns(type='content_block_stop'),
        ns(type='message_delta', delta=ns(stop_reason=stop_reason), usage=ns(output_tokens=800)),
    ]


def _drain(events: list) -> tuple[list, Exception | None]:
    """Run stream() over the events; return the chunks it yielded and the exception that ended it."""
    m = Model(LEGACY_MODEL, ANTHROPIC_API_KEY='k')
    m.model.async_client = MagicMock()
    m.model.async_client.messages.create = AsyncMock(return_value=_FakeStream(events))
    chunks = []

    async def run() -> Exception | None:
        try:
            async for chunk in m.model.stream([{'role': 'user', 'content': 'schrijf het bestand'}]):
                chunks.append(chunk)
        except Exception as e:  # noqa: BLE001  handed back so the test can also look at the chunks before it
            return e
        return None

    return chunks, asyncio.run(run())


def test_stream_cut_off_inside_a_tool_call_raises_truncated() -> None:
    chunks, error = _drain(_tool_call_events('{"path": "a.txt", "content": "half', 'max_tokens'))

    assert isinstance(error, TruncatedResponseException)
    assert 'max_tokens' in str(error)
    # The broken tool call is not handed to the caller, the token count is.
    assert [c.type for c in chunks] == ['done']
    assert chunks[0].output_tokens == 800


def test_stream_that_finishes_normally_is_unaffected() -> None:
    chunks, error = _drain(_tool_call_events('{"path": "a.txt"}', 'tool_use'))

    assert error is None
    assert [c.type for c in chunks] == ['tool_calls', 'done']
    assert chunks[0].tool_calls[0].arguments == {'path': 'a.txt'}


def test_agent_turn_that_only_thought_ends_the_run_with_an_error(tmp_path: Path) -> None:
    """All of max_tokens spent on thinking used to look like a finished run with an empty answer."""
    ns = SimpleNamespace
    events = [
        ns(type='message_start', message=ns(usage=ns(input_tokens=10))),
        ns(type='message_delta', delta=ns(stop_reason='max_tokens'), usage=ns(output_tokens=800)),
    ]
    agent = Agent(LEGACY_MODEL, ANTHROPIC_API_KEY='k', verbose=False)
    agent.model.model.async_client = MagicMock()
    agent.model.model.async_client.messages.create = AsyncMock(return_value=_FakeStream(events))
    tasks = tmp_path / 'tasks.md'
    tasks.write_text('- do it')

    async def collect() -> list:
        return [e async for e in agent.run(str(tasks))]

    run_events = asyncio.run(collect())

    assert [e.type for e in run_events[-2:]] == ['error', 'done']
    assert 'max_tokens' in run_events[-1].result.error
