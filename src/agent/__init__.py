"""
LLM agent layer.

Four entry points, in increasing order of what they are allowed to do:

    src.agent.chat          — advise. Read-only tools, interactive.
    src.agent.signal_review — a second opinion beside the deterministic signal.
    src.agent.audit         — verify. Reads every layer, runs the suite (fixed
                              argv), closes with a verdict and an exit code.
    src.agent.guardian      — ask. May write one thing: a proposal that hedging
                              be halted, which a human applies via
                              src.agent.approve.

The boundary with src/decision/ is the point of the design and is documented in
docs/agent.md. The model reads, argues, explains, and may ask for a pause; the
deterministic engine decides and sizes, and a person approves anything that
changes state. src/agent/proposals.py is the only module here that imports
DecisionStore, and a test asserts it stays that way.
"""

from src.agent.loop import LoopResult, ToolCall, run_tool_loop
from src.agent.proposals import Approval, Proposal, ProposalError, apply_approved, enqueue
from src.agent.signal_review import (
    ModelOpinion,
    SignalReview,
    deterministic_signal,
    review_from_closes,
    review_signal,
)
from src.agent.tools import TOOLS, dispatch_tool, network_enabled

__all__ = [
    "TOOLS",
    "Approval",
    "LoopResult",
    "ModelOpinion",
    "Proposal",
    "ProposalError",
    "SignalReview",
    "ToolCall",
    "apply_approved",
    "deterministic_signal",
    "dispatch_tool",
    "enqueue",
    "network_enabled",
    "review_from_closes",
    "review_signal",
    "run_tool_loop",
]
