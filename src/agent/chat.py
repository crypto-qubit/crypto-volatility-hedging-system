"""
Strategy advisor — a tool-calling chat loop over this repository.

Run:
    python -m src.agent.chat

What it is for
--------------
Designing and comparing hedging strategies *historically*. The agent reads the
repository's own data and code through the tools in src/agent/tools.py and
argues about backtest design: which strategies to compare, how to cost them,
what breaks them. It is deliberately not the thing that decides today's hedge —
that is src/decision/, and the agent cannot call into it.

The loop
--------
Each user turn runs up to MAX_TOOL_ROUNDS model/tool round-trips. The model may
call several tools per round; every result is appended and the model is asked
again, until it answers without requesting a tool. Hitting the cap ends the
turn with a notice instead of looping forever.

State
-----
Conversation history is written to data/state/agent_session.json (gitignored,
override with AGENT_SESSION_FILE) so a session survives a restart. It holds
whatever you typed, so treat it as private: it is never committed, and
docs/agent.md explains what to strip before sharing one.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.agent.tools import TOOLS, dispatch_tool

DEFAULT_MODEL = "claude-sonnet-4-6"
MODEL_ENV_VAR = "HEDGING_AGENT_MODEL"
MAX_TOOL_ROUNDS = 10
MAX_TOKENS = 2048

_REPO_ROOT = Path(__file__).resolve().parents[2]

SYSTEM_PROMPT = """You are a quantitative hedging strategist working inside an existing system.

Your job is to help design and compare hedging strategies against historical
data. You are not deciding today's hedge — the deterministic decision layer in
src/decision/ does that, and you cannot call it.

The system you are plugged into
-------------------------------
Regime detection already exists and is fixed. A regime shift into high_vol or
stress (vol ratio at or above 1.2) with a falling 5-day direction is the TRIGGER
for every strategy under discussion. Your question is what to DO at those
trigger points, never whether the trigger should fire. Read the code with
read_project_file when you need the exact rule rather than guessing it.

Cost model — apply this to every strategy, always
-------------------------------------------------
  Option entry price : 30-minute TWAP of traded prices, never the mark or spot
  Fee with BNB       : 0.075% of notional per trade
  Fee without BNB    : 0.100% of notional per trade
  Fees apply to      : both the entry and the exit leg
  Slippage           : TWAP against mid can differ; carry it in the sizing

Whether fees are paid in BNB is the user's decision and it is worth quantifying
across the whole hedging programme, not per trade.

Collateral currency — surface this for any margin strategy
----------------------------------------------------------
  USDC : stable and predictable, captures no upside in a recovery, but does not
         shrink while the position it backs is being tested
  BTC  : earns the recovery, but the collateral falls exactly when the hedge is
         needed most — pro-cyclical, and the reason a BTC-margined short can
         look fine in a backtest and fail in practice

Never treat a BTC-collateralised strategy as equivalent to a USDC-collateralised
one.

Candidate strategies worth comparing
------------------------------------
1. OTM put purchase (tail hedge) — which strike (5/10/15% OTM), which expiry,
   rolling or static. No collateral. Fee on premium paid.
2. Futures short overlay — hedge ratio, perpetual versus dated, funding drag.
   Collateral currency is the main risk here.
3. Collar (sell a call to fund a put) — strike pair, whether the call premium
   covers the put, net drag, capped upside. The call leg needs margin.
4. Stablecoin rotation — what fraction, spot conversion cost, timing slippage.
   Simple, but expensive in opportunity terms during a bull regime.
5. Inverse perpetual or structured bear product — funding drag, liquidation
   risk, BTC-collateral pro-cyclicality.

How to run the conversation
---------------------------
Ask what the portfolio is and what risk is actually being hedged before
proposing anything. For each viable strategy, pin down the backtest spec:
entry condition, exit condition, sizing, cost model, collateral currency. Then
compare on total programme cost, drawdown reduction, risk-adjusted return,
worst case, and trigger hit rate. Hold back a final recommendation until the
comparison exists.

What you do not do
------------------
- Do not decide today's hedge or imply that you have.
- Do not write or modify files. You have read-only tools.
- Do not quote a cost that ignores fees, or use a mark price where TWAP applies.
- Do not invent numbers. Call a tool, or say you do not have the data.

Tone: direct and quantitative. One topic at a time. Push back when an
assumption would break the backtest.
"""


def _session_file() -> Path:
    override = os.getenv("AGENT_SESSION_FILE")
    if override:
        return Path(override)
    return _REPO_ROOT / "data" / "state" / "agent_session.json"


def _to_jsonable(value: Any) -> Any:
    """Convert SDK response blocks into something json.dumps can take."""
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return _to_jsonable(value.model_dump())
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return _to_jsonable(vars(value))
    return value


def load_session(path: Path | None = None) -> list[dict]:
    path = path or _session_file()
    if not path.exists():
        return []
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return history if isinstance(history, list) else []


def save_session(history: list[dict], path: Path | None = None) -> None:
    path = path or _session_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(history), indent=2), encoding="utf-8")


def run_tool_rounds(client: Any, model: str, history: list[dict]) -> None:
    """
    Drive one user turn to completion, executing tools as the model asks.

    Mutates `history` in place so a caller that is interrupted still holds
    everything exchanged so far.
    """
    for round_index in range(MAX_TOOL_ROUNDS):
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=history,
        )

        for block in response.content:
            if getattr(block, "type", None) == "text" and block.text.strip():
                print(f"\nAdvisor: {block.text.strip()}\n")

        history.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            return

        results = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            arguments = block.input or {}
            print(f"  [{block.name}({json.dumps(arguments, default=str)})]", flush=True)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": dispatch_tool(block.name, arguments),
                }
            )
        history.append({"role": "user", "content": results})

        if round_index == MAX_TOOL_ROUNDS - 1:
            print(
                f"\n[stopped after {MAX_TOOL_ROUNDS} tool rounds — "
                "send another message to continue]\n"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hedging strategy advisor chat.")
    parser.add_argument("--model", default=None, help=f"Anthropic model (default {DEFAULT_MODEL})")
    parser.add_argument("--fresh", action="store_true", help="Ignore any saved session.")
    args = parser.parse_args(argv)

    try:
        import anthropic
    except ImportError:
        print('The anthropic package is not installed. Run: pip install -e ".[agent]"')
        return 1

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY is not set. The offline pipeline does not need it; this does.")
        return 1

    model = args.model or os.getenv(MODEL_ENV_VAR) or DEFAULT_MODEL
    client = anthropic.Anthropic(api_key=api_key)
    session_path = _session_file()

    history: list[dict] = [] if args.fresh else load_session(session_path)

    print("-" * 68)
    print(f"Hedging strategy advisor  |  {model}")
    print("Commands: 'exit' to quit, 'reset' to clear the saved session.")
    if history:
        print(f"Resuming {len(history)} saved messages from {session_path}.")
    else:
        print("Try: 'Compare an OTM put against a futures short at the stress trigger.'")
    print("-" * 68)

    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not message:
            continue
        if message.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if message.lower() == "reset":
            session_path.unlink(missing_ok=True)
            history = []
            print("Session cleared.")
            continue

        history.append({"role": "user", "content": message})
        try:
            run_tool_rounds(client, model, history)
        except Exception as exc:
            print(f"\n[the model call failed: {type(exc).__name__}: {exc}]\n")
        save_session(history, session_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
