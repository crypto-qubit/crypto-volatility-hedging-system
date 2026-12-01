"""
LLM agent layer.

Two entry points, both read-only with respect to the decision layer:

    src.agent.chat          — tool-calling strategy advisor (python -m src.agent.chat)
    src.agent.signal_review — a model second opinion beside the deterministic signal

The boundary between this package and src/decision/ is the point of the design
and is documented in docs/agent.md: the model reads, argues, and explains; the
deterministic engine decides and sizes.
"""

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
    "ModelOpinion",
    "SignalReview",
    "deterministic_signal",
    "dispatch_tool",
    "network_enabled",
    "review_from_closes",
    "review_signal",
]
