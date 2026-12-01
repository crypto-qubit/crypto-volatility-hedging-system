"""
LLM agent layer.

Everything in this package is read-only with respect to the decision layer: the
model reads data and source, explains, and argues; the deterministic engine in
src/decision/ decides and sizes. That boundary is the point of the design and is
documented in docs/agent.md.
"""

from src.agent.tools import TOOLS, dispatch_tool, network_enabled

__all__ = ["TOOLS", "dispatch_tool", "network_enabled"]
