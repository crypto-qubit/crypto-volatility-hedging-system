"""
The tool-calling loop, shared by every agent entry point.

Three entry points drive the same loop with different tools and different
termination conditions:

    chat.py     — interactive, one loop per user turn
    audit.py    — one goal, run to completion, produces an artifact
    guardian.py — one goal, may end in a written proposal

Keeping the loop here means the round cap, the history shape the API requires,
and the tool-result plumbing are implemented and tested once. The differences
between entry points are the tool list, the system prompt, and what the caller
does with the transcript.

History shape
-------------
The Anthropic messages API requires an exact alternation: an assistant turn
holding the model's content blocks, then a user turn holding one tool_result per
tool_use block in that assistant turn. Breaking that alternation is a 400, so
the loop appends both sides itself and callers never build it by hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

DEFAULT_MAX_TOOL_ROUNDS = 10


class MessagesClient(Protocol):
    """The slice of the Anthropic client the loop uses."""

    messages: Any


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation the model asked for."""

    name: str
    arguments: dict

    def __str__(self) -> str:
        return format_tool_call(self.name, self.arguments)


@dataclass
class LoopResult:
    """What one completed loop produced."""

    text: str  # every text block the model emitted, in order, joined
    rounds_used: int
    hit_round_cap: bool
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_anomaly: str | None = None  # set when the loop ended for an unexpected reason

    @property
    def completed(self) -> bool:
        """True when the model finished on its own rather than being cut off."""
        return not self.hit_round_cap and self.stop_anomaly is None

    @property
    def tool_names(self) -> list[str]:
        return [call.name for call in self.tool_calls]

    def arguments_for(self, name: str) -> list[dict]:
        """Every argument set the model passed to one tool, in call order."""
        return [call.arguments for call in self.tool_calls if call.name == name]


def run_tool_loop(
    client: MessagesClient,
    model: str,
    history: list[dict],
    *,
    tools: Sequence[dict],
    system: str,
    dispatch: Callable[[str, dict], str],
    max_tokens: int = 2048,
    max_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    on_text: Callable[[str], None] | None = None,
    on_tool: Callable[[str, dict], None] | None = None,
) -> LoopResult:
    """
    Drive one turn to completion, executing tools as the model asks for them.

    `history` is mutated in place, so a caller interrupted mid-loop still holds
    everything exchanged so far — which is what makes the chat session
    resumable and the audit transcript worth keeping after a failure.

    `dispatch` is the only way a tool runs, so each entry point decides exactly
    which tools exist for it. `on_text` and `on_tool` are display hooks; the
    loop itself prints nothing.
    """
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be at least 1, got {max_rounds}.")

    texts: list[str] = []
    tool_calls: list[ToolCall] = []

    for round_index in range(max_rounds):
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            tools=list(tools),
            messages=history,
        )

        for block in response.content:
            if getattr(block, "type", None) == "text" and block.text.strip():
                texts.append(block.text.strip())
                if on_text is not None:
                    on_text(block.text.strip())

        history.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return LoopResult(
                text="\n\n".join(texts),
                rounds_used=round_index + 1,
                hit_round_cap=False,
                tool_calls=tool_calls,
            )

        results = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            arguments = block.input or {}
            tool_calls.append(ToolCall(name=block.name, arguments=dict(arguments)))
            if on_tool is not None:
                on_tool(block.name, arguments)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": dispatch(block.name, arguments),
                }
            )

        if not results:
            # stop_reason said tool_use but no tool_use block arrived. Appending
            # an empty content list here would make every later call in this
            # conversation a 400 — and in the chat entry point that history is
            # saved to disk, so the session would stay broken until it is reset.
            # End the turn instead, leaving the history valid to resume from.
            return LoopResult(
                text="\n\n".join(texts),
                rounds_used=round_index + 1,
                hit_round_cap=False,
                tool_calls=tool_calls,
                stop_anomaly="stop_reason was tool_use but the response had no tool_use block",
            )

        history.append({"role": "user", "content": results})

    return LoopResult(
        text="\n\n".join(texts),
        rounds_used=max_rounds,
        hit_round_cap=True,
        tool_calls=tool_calls,
    )


def to_jsonable(value: Any) -> Any:
    """
    Convert SDK response blocks into something json.dumps accepts.

    Model responses come back as SDK objects, not dicts, so a transcript cannot
    be serialised without this. Used by the chat session file and the audit
    transcript.
    """
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump())
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return to_jsonable(vars(value))
    return value


def format_tool_call(name: str, arguments: dict) -> str:
    """One-line rendering of a tool call, for logs and transcripts."""
    return f"{name}({json.dumps(arguments, default=str, sort_keys=True)})"
