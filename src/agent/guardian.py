"""
Guardian — the entry point where the agent may ask for something.

Run:
    python -m src.agent.guardian --asset BTC

The guardian looks at the current signal state and the data behind it and
decides whether to raise one request: halt hedging. It writes that request to
the proposal queue and stops. A person then runs `python -m src.agent.approve`.

Why this exists
---------------
Every other entry point is advisory, which is safe but leaves an obvious
question — what would it look like for the agent to actually do something? This
is the answer, built the way it should be: the agent's one power is to ask for a
pause, the request is recorded with its evidence, and a human name goes on the
decision. The agent never learns whether its request was approved, because
nothing here reads the outcome back to it.

What it cannot do
-----------------
It cannot halt anything itself: this module does not import DecisionStore, and a
test asserts that. It cannot ask for hedging to resume — that is not in
ALLOWED_KINDS, and resuming stays a human action. It cannot raise more than one
proposal per run, which the dispatch enforces rather than leaving to the prompt.
And it cannot size, price, or place anything, because none of those tools exist.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from src.agent.loop import format_tool_call, run_tool_loop
from src.agent.proposals import (
    MAX_EVIDENCE_ITEMS,
    VALID_ASSETS,
    Proposal,
    ProposalError,
    enqueue,
)
from src.agent.tools import TOOLS, dispatch_tool

DEFAULT_MODEL = "claude-sonnet-4-6"
MODEL_ENV_VAR = "HEDGING_AGENT_MODEL"
MAX_TOOL_ROUNDS = 12
MAX_TOKENS = 4096

PROPOSE_KILL_SWITCH_TOOL = {
    "name": "propose_kill_switch",
    "description": (
        "Ask for hedging to be halted for one asset. This does NOT halt anything — it records a "
        "request that a human reviews and approves or rejects. Use it only when the data you have "
        "read shows the system should not be acting: broken or stale input data, a regime the "
        "classifier cannot resolve, or a contradiction between layers. Give the specific numbers "
        "you saw as evidence. If you are unsure, do not call this; say what you would need to see."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "asset": {
                "type": "string",
                "enum": list(VALID_ASSETS),
                "description": "The asset hedging should be halted for.",
            },
            "reason": {
                "type": "string",
                "description": "Why, in two or three sentences, citing what you read.",
            },
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    f"Up to {MAX_EVIDENCE_ITEMS} specific observations — a number, a file and "
                    "line, a tool output you are relying on."
                ),
            },
        },
        "required": ["asset", "reason", "evidence"],
    },
}

GUARDIAN_TOOLS: list[dict] = [*TOOLS, PROPOSE_KILL_SWITCH_TOOL]

SYSTEM_PROMPT = """You are a risk guardian for a crypto hedging system. Your job is to decide one
thing: should this system be allowed to keep acting right now?

You are not deciding whether to hedge. You are deciding whether the system is in
a fit state to decide anything at all.

Reasons to halt
---------------
- The input data is broken, stale, or internally inconsistent.
- The regime classifier cannot resolve a state, or the layers contradict each
  other in a way that would make a sizing decision arbitrary.
- The signal state shows missing horizons where the decision path needs them.
- Something in the code you read does not match what the system claims to do, in
  a way that affects a live decision.

Reasons NOT to halt
-------------------
- Volatility is high. That is what the system is for.
- A limitation already documented in docs/limitations.md. Read it first; a known
  and disclosed limitation is not an emergency.
- You would prefer more data. Say what you would need instead.
- You are unsure. Unsure means do not call the tool.

How to work
-----------
Start with get_signal_state. Read the data behind it before concluding anything.
Read docs/limitations.md so you do not raise a documented limitation as a
finding. Read the source of any layer you intend to criticise.

Then do exactly one of two things:

1. Call propose_kill_switch once, with specific evidence — the numbers you saw,
   the files you read. The request goes to a human. It halts nothing by itself.
2. Explain why the system is fit to continue, and call nothing.

Do not propose a halt to be safe. An unnecessary halt stops a working system and
costs a person time to clear, so a weak proposal is a real cost, not a free one.
State plainly what you checked and what you concluded.
"""


@dataclass
class GuardianResult:
    """What one guardian run concluded."""

    text: str
    proposals: list[Proposal] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    rounds_used: int = 0
    hit_round_cap: bool = False
    model: str = ""

    @property
    def proposed_halt(self) -> bool:
        return bool(self.proposals)


def build_task_prompt(asset: str) -> str:
    return (
        f"Assess whether the hedging system is fit to keep making decisions for {asset.upper()} "
        "right now.\n\n"
        "Start with get_signal_state. Read docs/limitations.md before treating anything as a "
        "finding. Read the data and the source behind whatever you conclude.\n\n"
        "Then either call propose_kill_switch once with specific evidence, or explain why the "
        "system is fit to continue and call nothing."
    )


def make_dispatch(
    model: str,
    collected: list[Proposal],
    refused: list[str],
    *,
    path: Path | None = None,
):
    """
    Build the guardian's tool dispatch.

    The read-only surface plus propose_kill_switch, which writes a request to the
    queue and nothing else. A rejected proposal comes back to the model as text
    so it can correct itself rather than failing the run.
    """

    def dispatch(name: str, arguments: dict | None = None) -> str:
        arguments = arguments or {}
        if name != "propose_kill_switch":
            return dispatch_tool(name, arguments)

        if collected:
            # The prompt says to propose once. A model that asks again would
            # otherwise fill the queue with duplicates of one concern, leaving a
            # person to reject them by hand, so the rule is enforced here too.
            message = (
                f"A proposal is already recorded in this run ({collected[0].id}). "
                "One run raises at most one. Summarise what you found and stop."
            )
            refused.append(message)
            return message

        try:
            proposal = enqueue(
                "activate_kill_switch",
                asset=str(arguments.get("asset", "")),
                reason=str(arguments.get("reason", "")),
                evidence=list(arguments.get("evidence", []) or []),
                model=model,
                path=path,
            )
        except ProposalError as exc:
            refused.append(str(exc))
            return f"The proposal was not recorded: {exc}"

        collected.append(proposal)
        return (
            f"Recorded as proposal {proposal.id}, status pending. Nothing has been halted. "
            "A person will approve or reject it. Do not propose again in this run — "
            "summarise what you found and stop."
        )

    return dispatch


def run_guardian(
    client,
    asset: str = "BTC",
    *,
    model: str | None = None,
    max_rounds: int = MAX_TOOL_ROUNDS,
    verbose: bool = False,
    path: Path | None = None,
) -> GuardianResult:
    """Run one guardian assessment and return what it concluded."""
    resolved_model = model or os.getenv(MODEL_ENV_VAR) or DEFAULT_MODEL
    collected: list[Proposal] = []
    refused: list[str] = []

    history: list[dict] = [{"role": "user", "content": build_task_prompt(asset)}]

    def show_text(text: str) -> None:
        if verbose:
            print(f"\n{text}\n")

    def show_tool(name: str, arguments: dict) -> None:
        if verbose:
            print(f"  [{format_tool_call(name, arguments)}]", flush=True)

    loop_result = run_tool_loop(
        client,
        resolved_model,
        history,
        tools=GUARDIAN_TOOLS,
        system=SYSTEM_PROMPT,
        dispatch=make_dispatch(resolved_model, collected, refused, path=path),
        max_tokens=MAX_TOKENS,
        max_rounds=max_rounds,
        on_text=show_text,
        on_tool=show_tool,
    )

    return GuardianResult(
        text=loop_result.text,
        proposals=collected,
        refused=refused,
        rounds_used=loop_result.rounds_used,
        hit_round_cap=loop_result.hit_round_cap,
        model=resolved_model,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assess whether the system should keep acting.")
    parser.add_argument("--asset", default="BTC", choices=list(VALID_ASSETS))
    parser.add_argument("--model", default=None, help=f"Anthropic model (default {DEFAULT_MODEL})")
    parser.add_argument(
        "--max-rounds", type=int, default=MAX_TOOL_ROUNDS, help="Tool-round budget."
    )
    parser.add_argument("--quiet", action="store_true", help="Do not stream progress.")
    args = parser.parse_args(argv)

    if args.max_rounds < 1:
        print(f"--max-rounds must be at least 1, got {args.max_rounds}.")
        return 2

    try:
        import anthropic
    except ImportError:
        print('The anthropic package is not installed. Run: pip install -e ".[agent]"')
        return 2

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY is not set. This entry point calls a live model and costs money.")
        return 2

    result = run_guardian(
        anthropic.Anthropic(api_key=api_key),
        asset=args.asset,
        model=args.model,
        max_rounds=args.max_rounds,
        verbose=not args.quiet,
    )

    print()
    if result.proposed_halt:
        for proposal in result.proposals:
            print(f"Proposal recorded: {proposal.id}  ({proposal.asset})")
        print("\nNothing has been halted. Review it with:")
        print("    python -m src.agent.approve --list")
    else:
        print("No proposal raised: the guardian considers the system fit to continue.")
    for message in result.refused:
        print(f"Refused proposal: {message}")
    if result.hit_round_cap:
        print(f"\nNote: the run used its full {result.rounds_used}-round budget and was cut off.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
