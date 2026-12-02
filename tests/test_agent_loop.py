"""
Tests for the shared tool-calling loop.

The loop is the one piece every agent entry point depends on, so the history
shape it builds, the round cap, and the tool-call record it keeps are tested
here once rather than per entry point.
"""

from dataclasses import dataclass, field

from src.agent.loop import LoopResult, ToolCall, format_tool_call, run_tool_loop, to_jsonable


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
class FakeClient:
    responses: list
    received: list = field(default_factory=list)

    def __post_init__(self):
        self.messages = self

    def create(self, **kwargs):
        self.received.append(kwargs)
        if not self.responses:
            return FakeResponse([TextBlock("fallback")])
        return self.responses.pop(0)


def echo_dispatch(name, arguments):
    return f"ran {name} with {sorted(arguments)}"


TOOLS = [{"name": "t", "description": "d", "input_schema": {"type": "object", "properties": {}}}]


# ---------------------------------------------------------------------------
# Termination
# ---------------------------------------------------------------------------


def test_a_plain_answer_completes_in_one_round():
    client = FakeClient([FakeResponse([TextBlock("the answer")])])
    result = run_tool_loop(client, "m", [], tools=TOOLS, system="s", dispatch=echo_dispatch)

    assert result.text == "the answer"
    assert result.rounds_used == 1
    assert result.completed is True
    assert result.hit_round_cap is False
    assert result.tool_calls == []


def test_the_round_cap_is_reported_not_hidden():
    endless = [FakeResponse([ToolUseBlock("t", {})], stop_reason="tool_use") for _ in range(10)]
    client = FakeClient(endless)
    result = run_tool_loop(
        client, "m", [], tools=TOOLS, system="s", dispatch=echo_dispatch, max_rounds=3
    )

    assert result.rounds_used == 3
    assert result.hit_round_cap is True
    assert result.completed is False
    assert len(client.received) == 3


def test_text_from_every_round_is_collected_in_order():
    client = FakeClient(
        [
            FakeResponse([TextBlock("first"), ToolUseBlock("t", {})], stop_reason="tool_use"),
            FakeResponse([TextBlock("second")]),
        ]
    )
    result = run_tool_loop(client, "m", [], tools=TOOLS, system="s", dispatch=echo_dispatch)

    assert result.text == "first\n\nsecond"


# ---------------------------------------------------------------------------
# History shape the API requires
# ---------------------------------------------------------------------------


def test_history_alternates_assistant_then_tool_results():
    client = FakeClient(
        [
            FakeResponse([ToolUseBlock("t", {"a": 1}, id="x")], stop_reason="tool_use"),
            FakeResponse([TextBlock("done")]),
        ]
    )
    history = [{"role": "user", "content": "go"}]

    run_tool_loop(client, "m", history, tools=TOOLS, system="s", dispatch=echo_dispatch)

    assert [turn["role"] for turn in history] == ["user", "assistant", "user", "assistant"]
    results = history[2]["content"]
    assert len(results) == 1
    assert results[0]["type"] == "tool_result"
    assert results[0]["tool_use_id"] == "x"


def test_one_tool_result_per_tool_use_block():
    client = FakeClient(
        [
            FakeResponse(
                [
                    ToolUseBlock("t", {}, id="a"),
                    ToolUseBlock("t", {}, id="b"),
                    TextBlock("thinking out loud"),
                ],
                stop_reason="tool_use",
            ),
            FakeResponse([TextBlock("done")]),
        ]
    )
    history = []

    run_tool_loop(client, "m", history, tools=TOOLS, system="s", dispatch=echo_dispatch)

    assert [r["tool_use_id"] for r in history[1]["content"]] == ["a", "b"]


def test_history_is_mutated_in_place_so_an_interrupted_run_keeps_it():
    client = FakeClient([FakeResponse([ToolUseBlock("t", {})], stop_reason="tool_use")])
    history = [{"role": "user", "content": "go"}]

    run_tool_loop(
        client, "m", history, tools=TOOLS, system="s", dispatch=echo_dispatch, max_rounds=1
    )

    assert len(history) == 3  # the user turn, the request, and the result


# ---------------------------------------------------------------------------
# The tool-call record
# ---------------------------------------------------------------------------


def test_tool_calls_record_name_and_arguments():
    client = FakeClient(
        [
            FakeResponse(
                [
                    ToolUseBlock("read_project_file", {"path": "a.py"}, id="1"),
                    ToolUseBlock("read_project_file", {"path": "b.py"}, id="2"),
                    ToolUseBlock("run_tests", {}, id="3"),
                ],
                stop_reason="tool_use",
            ),
            FakeResponse([TextBlock("done")]),
        ]
    )
    result = run_tool_loop(client, "m", [], tools=TOOLS, system="s", dispatch=echo_dispatch)

    assert result.tool_names == ["read_project_file", "read_project_file", "run_tests"]
    assert result.arguments_for("read_project_file") == [{"path": "a.py"}, {"path": "b.py"}]
    assert result.arguments_for("run_tests") == [{}]
    assert result.arguments_for("never_called") == []


def test_recorded_arguments_are_a_copy():
    """A later mutation of the block must not rewrite the audit record."""
    block = ToolUseBlock("t", {"path": "original.py"})
    client = FakeClient(
        [FakeResponse([block], stop_reason="tool_use"), FakeResponse([TextBlock("x")])]
    )
    result = run_tool_loop(client, "m", [], tools=TOOLS, system="s", dispatch=echo_dispatch)

    block.input["path"] = "tampered.py"
    assert result.arguments_for("t") == [{"path": "original.py"}]


# ---------------------------------------------------------------------------
# Hooks and dispatch
# ---------------------------------------------------------------------------


def test_display_hooks_receive_text_and_tool_calls():
    seen_text, seen_tools = [], []
    client = FakeClient(
        [
            FakeResponse([TextBlock("hello"), ToolUseBlock("t", {"k": 1})], stop_reason="tool_use"),
            FakeResponse([TextBlock("bye")]),
        ]
    )

    run_tool_loop(
        client,
        "m",
        [],
        tools=TOOLS,
        system="s",
        dispatch=echo_dispatch,
        on_text=seen_text.append,
        on_tool=lambda name, args: seen_tools.append((name, args)),
    )

    assert seen_text == ["hello", "bye"]
    assert seen_tools == [("t", {"k": 1})]


def test_the_loop_prints_nothing_by_default(capsys):
    client = FakeClient([FakeResponse([TextBlock("quiet")])])
    run_tool_loop(client, "m", [], tools=TOOLS, system="s", dispatch=echo_dispatch)
    assert capsys.readouterr().out == ""


def test_only_the_given_dispatch_runs_tools():
    calls = []
    client = FakeClient(
        [
            FakeResponse([ToolUseBlock("anything", {})], stop_reason="tool_use"),
            FakeResponse([TextBlock("done")]),
        ]
    )

    def recording_dispatch(name, arguments):
        calls.append(name)
        return "ok"

    run_tool_loop(client, "m", [], tools=TOOLS, system="s", dispatch=recording_dispatch)
    assert calls == ["anything"]


def test_the_tools_and_system_reach_the_client_unchanged():
    client = FakeClient([FakeResponse([TextBlock("x")])])
    run_tool_loop(
        client, "model-z", [], tools=TOOLS, system="the system prompt", dispatch=echo_dispatch
    )

    sent = client.received[0]
    assert sent["tools"] == TOOLS
    assert sent["system"] == "the system prompt"
    assert sent["model"] == "model-z"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_to_jsonable_unwraps_sdk_objects():
    assert to_jsonable([TextBlock("a")]) == [{"text": "a", "type": "text"}]
    assert to_jsonable({"k": TextBlock("b")}) == {"k": {"text": "b", "type": "text"}}
    assert to_jsonable("plain") == "plain"
    assert to_jsonable(7) == 7


def test_format_tool_call_is_stable_across_key_order():
    assert format_tool_call("t", {"b": 2, "a": 1}) == format_tool_call("t", {"a": 1, "b": 2})
    assert "a" in format_tool_call("t", {"a": 1})


def test_tool_call_str_is_the_formatted_call():
    assert str(ToolCall("t", {"a": 1})) == format_tool_call("t", {"a": 1})


def test_loop_result_completed_tracks_the_cap():
    assert LoopResult("t", 1, False).completed is True
    assert LoopResult("t", 3, True).completed is False


# ---------------------------------------------------------------------------
# Regression: an empty tool_result turn would poison a saved session
# ---------------------------------------------------------------------------


def test_tool_use_with_no_tool_block_does_not_append_an_empty_turn():
    """
    stop_reason='tool_use' with no tool_use block must not produce
    {"role": "user", "content": []} — the API rejects an empty content list, and
    chat.py saves the history to disk, so the session would stay broken.
    """
    client = FakeClient(
        [FakeResponse([TextBlock("I meant to call a tool")], stop_reason="tool_use")]
    )
    history = [{"role": "user", "content": "go"}]

    result = run_tool_loop(client, "m", history, tools=TOOLS, system="s", dispatch=echo_dispatch)

    assert all(turn["content"] != [] for turn in history)
    assert [turn["role"] for turn in history] == ["user", "assistant"]
    assert result.stop_anomaly is not None
    assert result.completed is False
    assert result.hit_round_cap is False
    assert len(client.received) == 1  # it stopped instead of calling again with bad history


def test_the_history_left_behind_is_resumable():
    """After the anomaly the history must still alternate, so a next turn works."""
    client = FakeClient(
        [
            FakeResponse([TextBlock("oops")], stop_reason="tool_use"),
            FakeResponse([TextBlock("recovered")]),
        ]
    )
    history = [{"role": "user", "content": "first"}]
    run_tool_loop(client, "m", history, tools=TOOLS, system="s", dispatch=echo_dispatch)

    history.append({"role": "user", "content": "second"})
    result = run_tool_loop(client, "m", history, tools=TOOLS, system="s", dispatch=echo_dispatch)

    assert result.text == "recovered"
    roles = [turn["role"] for turn in history]
    assert roles == ["user", "assistant", "user", "assistant"]


def test_a_normal_completion_has_no_anomaly():
    client = FakeClient([FakeResponse([TextBlock("fine")])])
    result = run_tool_loop(client, "m", [], tools=TOOLS, system="s", dispatch=echo_dispatch)
    assert result.stop_anomaly is None
    assert result.completed is True


# ---------------------------------------------------------------------------
# Regression: a non-positive round budget silently made no call at all
# ---------------------------------------------------------------------------


def test_a_non_positive_round_budget_is_rejected():
    import pytest

    client = FakeClient([FakeResponse([TextBlock("x")])])
    for bad in (0, -1):
        with pytest.raises(ValueError, match="at least 1"):
            run_tool_loop(
                client, "m", [], tools=TOOLS, system="s", dispatch=echo_dispatch, max_rounds=bad
            )
    assert client.received == []
