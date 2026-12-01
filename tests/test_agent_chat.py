"""
Tests for the tool-calling loop.

Drives src.agent.chat.run_tool_rounds with a fake Anthropic client so the loop
itself — tool execution, history shape, and the round cap — is tested without a
model or a network.
"""

import json
from dataclasses import dataclass, field

import pytest

from src.agent import chat


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    name: str
    input: dict
    id: str = "toolu_1"
    type: str = "tool_use"


@dataclass
class FakeResponse:
    content: list
    stop_reason: str = "end_turn"


@dataclass
class FakeAnthropic:
    """Replays a scripted list of responses and records what it was sent."""

    responses: list
    received: list = field(default_factory=list)

    def __post_init__(self):
        self.messages = self

    def create(self, **kwargs):
        self.received.append(kwargs)
        if not self.responses:
            return FakeResponse([TextBlock("done")])
        return self.responses.pop(0)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


def test_a_plain_answer_ends_the_turn():
    client = FakeAnthropic([FakeResponse([TextBlock("Here is the comparison.")])])
    history = [{"role": "user", "content": "compare the two"}]

    chat.run_tool_rounds(client, "model-x", history)

    assert len(client.received) == 1
    assert history[-1]["role"] == "assistant"


def test_a_tool_request_is_executed_and_fed_back():
    client = FakeAnthropic(
        [
            FakeResponse(
                [ToolUseBlock("get_signal_state", {"asset": "BTC"})], stop_reason="tool_use"
            ),
            FakeResponse([TextBlock("BTC is in stress.")]),
        ]
    )
    history = [{"role": "user", "content": "what is the regime?"}]

    chat.run_tool_rounds(client, "model-x", history)

    # assistant tool request, user tool_result, assistant answer
    assert len(history) == 4
    tool_result_turn = history[2]
    assert tool_result_turn["role"] == "user"
    result = tool_result_turn["content"][0]
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "toolu_1"
    assert "Regime" in result["content"]
    assert len(client.received) == 2


def test_several_tools_in_one_round_all_run():
    client = FakeAnthropic(
        [
            FakeResponse(
                [
                    ToolUseBlock("get_signal_state", {"asset": "BTC"}, id="a"),
                    ToolUseBlock("list_project_files", {}, id="b"),
                ],
                stop_reason="tool_use",
            ),
            FakeResponse([TextBlock("read both")]),
        ]
    )
    history = [{"role": "user", "content": "look at two things"}]

    chat.run_tool_rounds(client, "model-x", history)

    results = history[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert all(r["content"] for r in results)


def test_unknown_tool_does_not_break_the_loop():
    client = FakeAnthropic(
        [
            FakeResponse([ToolUseBlock("nonexistent", {})], stop_reason="tool_use"),
            FakeResponse([TextBlock("that tool does not exist")]),
        ]
    )
    history = [{"role": "user", "content": "do something odd"}]

    chat.run_tool_rounds(client, "model-x", history)

    assert "Unknown tool" in history[2]["content"][0]["content"]


def test_the_round_cap_stops_a_tool_loop():
    endless = [
        FakeResponse([ToolUseBlock("list_project_files", {})], stop_reason="tool_use")
        for _ in range(chat.MAX_TOOL_ROUNDS + 5)
    ]
    client = FakeAnthropic(endless)
    history = [{"role": "user", "content": "loop forever"}]

    chat.run_tool_rounds(client, "model-x", history)

    assert len(client.received) == chat.MAX_TOOL_ROUNDS


def test_tools_sent_to_the_model_are_the_declared_ones():
    client = FakeAnthropic([FakeResponse([TextBlock("hi")])])
    chat.run_tool_rounds(client, "model-x", [{"role": "user", "content": "hi"}])

    sent = client.received[0]
    assert sent["tools"] == chat.TOOLS
    assert "deterministic decision layer" in sent["system"]
    assert sent["model"] == "model-x"


# ---------------------------------------------------------------------------
# Session persistence
# ---------------------------------------------------------------------------


def test_session_round_trips(tmp_path):
    path = tmp_path / "session.json"
    history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]

    chat.save_session(history, path)
    assert chat.load_session(path) == history


def test_sdk_blocks_are_made_serialisable(tmp_path):
    path = tmp_path / "session.json"
    history = [{"role": "assistant", "content": [TextBlock("from the sdk")]}]

    chat.save_session(history, path)
    reloaded = json.loads(path.read_text(encoding="utf-8"))

    assert reloaded[0]["content"][0]["text"] == "from the sdk"
    assert reloaded[0]["content"][0]["type"] == "text"


def test_a_missing_or_corrupt_session_is_treated_as_empty(tmp_path):
    assert chat.load_session(tmp_path / "nothing.json") == []

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{{{", encoding="utf-8")
    assert chat.load_session(corrupt) == []

    wrong_shape = tmp_path / "object.json"
    wrong_shape.write_text('{"role": "user"}', encoding="utf-8")
    assert chat.load_session(wrong_shape) == []


def test_session_file_defaults_into_gitignored_state(monkeypatch):
    monkeypatch.delenv("AGENT_SESSION_FILE", raising=False)
    path = chat._session_file()
    assert path.parent.name == "state"
    assert path.parent.parent.name == "data"


def test_session_file_honours_the_override(monkeypatch, tmp_path):
    target = tmp_path / "elsewhere.json"
    monkeypatch.setenv("AGENT_SESSION_FILE", str(target))
    assert chat._session_file() == target


# ---------------------------------------------------------------------------
# CLI guards
# ---------------------------------------------------------------------------


def test_main_exits_cleanly_without_an_api_key(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    pytest.importorskip("anthropic", reason="anthropic is an optional extra")

    assert chat.main([]) == 1
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().out
