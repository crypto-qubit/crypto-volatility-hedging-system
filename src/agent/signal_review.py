"""
LLM signal review — a second opinion that cannot move the trigger.

What this module does
---------------------
1. Computes the deterministic signal from data, exactly as the decision layer
   does (SignalAggregator -> build_directional_hedge_signal).
2. Asks an LLM to read the same market context and state its own regime,
   direction, and confidence, under a strict JSON schema.
3. Returns both, plus whether they agree.

What it does NOT do
-------------------
The model's answer never becomes the signal. `SignalReview.signal` is always
the deterministic one, built from real returns by
src/decision/directional_signal.py, and that is what callers hand to
src/decision/policy_engine.py for sizing. The model's answer rides alongside as
`model_regime` / `model_direction` / `model_rationale`, and a disagreement is
reported rather than resolved. This is the same stance the rest of the
repository takes about disagreeing volatility estimators (README section 7):
surface the disagreement, do not average it away.

The practical consequence is that a hallucinated "stress" cannot open a hedge
and a hallucinated "normal" cannot suppress one. The worst a wrong model answer
can do is raise a disagreement flag for a human to look at.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from src.decision.directional_signal import (
    VALID_DIRECTIONS,
    VALID_REGIMES,
    DirectionalHedgeSignal,
    build_directional_hedge_signal,
    pct_return_from_log_returns,
)
from src.decision.signal_aggregator import SignalAggregator, SignalState

DEFAULT_MODEL = "gpt-5.2"
MODEL_ENV_VAR = "HEDGING_AGENT_MODEL"

SYSTEM_PROMPT = """You are a crypto volatility analyst.

Read the market context you are given and state your own view of the current
regime. You do not place trades, size positions, or invent portfolio values —
a deterministic engine does the sizing, and your answer is recorded next to its
output as a second opinion.

Return only JSON with these keys:
- volatility_regime: one of low_vol, normal, high_vol, stress
- direction_state: one of RISING, FALLING, NEUTRAL
- confidence: a number from 0.0 to 1.0
- rationale: two or three sentences, citing the numbers you were given

Reserve stress for genuinely extreme conditions. Use FALLING when downside
momentum dominates, NEUTRAL when the move is small enough to be uninformative.
When the evidence is mixed, lower the confidence rather than picking a side.
"""

RESPONSE_FORMAT: dict[str, Any] = {
    "format": {
        "type": "json_schema",
        "name": "signal_review",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "volatility_regime": {"type": "string", "enum": sorted(VALID_REGIMES)},
                "direction_state": {"type": "string", "enum": sorted(VALID_DIRECTIONS)},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "rationale": {"type": "string"},
            },
            "required": [
                "volatility_regime",
                "direction_state",
                "confidence",
                "rationale",
            ],
        },
    }
}


class ResponsesClient(Protocol):
    """The slice of the OpenAI responses client this module uses."""

    def create(self, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class ModelOpinion:
    """What the model said, before any comparison."""

    volatility_regime: str
    direction_state: str
    confidence: float
    rationale: str
    model: str


@dataclass(frozen=True)
class SignalReview:
    """
    The deterministic signal, the model's opinion, and whether they line up.

    `signal` is authoritative. `opinion` is advisory and may be None when no
    model was consulted.
    """

    asset: str
    signal: DirectionalHedgeSignal
    state: SignalState
    pct_5d_return: float | None
    opinion: ModelOpinion | None
    regime_agrees: bool | None
    direction_agrees: bool | None

    @property
    def agrees(self) -> bool | None:
        """True when the model matched the deterministic regime and direction."""
        if self.regime_agrees is None or self.direction_agrees is None:
            return None
        return self.regime_agrees and self.direction_agrees

    def disagreement_note(self) -> str:
        """One line for a report or an audit log."""
        if self.opinion is None:
            return "No model opinion was requested; the deterministic signal stands alone."
        if self.agrees:
            return f"Model agrees: {self.signal.volatility_regime} / {self.signal.direction_state}."
        return (
            "Model disagrees and the deterministic signal stands. "
            f"Deterministic: {self.signal.volatility_regime} / {self.signal.direction_state}. "
            f"Model: {self.opinion.volatility_regime} / {self.opinion.direction_state}."
        )


# ---------------------------------------------------------------------------
# Deterministic side
# ---------------------------------------------------------------------------


def deterministic_signal(
    asset: str,
    returns_1h: list[float],
    returns_1d: list[float],
    returns_1w: list[float],
) -> tuple[DirectionalHedgeSignal, SignalState, float | None]:
    """
    Build the signal the decision layer would use, with no model involved.

    Returns the directional signal, the full SignalState behind it, and the
    5-day percent return the direction came from.
    """
    state = SignalAggregator().compute(
        asset=asset.upper(),
        returns_1h=returns_1h,
        returns_1d=returns_1d,
        returns_1w=returns_1w,
    )
    pct_5d = pct_return_from_log_returns(returns_1d, periods=5)
    signal = build_directional_hedge_signal(
        volatility_regime=state.regime,
        pct_5d_return=pct_5d if pct_5d is not None else 0.0,
        regime_confidence=state.confidence,
    )
    return signal, state, pct_5d


# ---------------------------------------------------------------------------
# Model side
# ---------------------------------------------------------------------------


def _market_context(state: SignalState, pct_5d: float | None) -> str:
    lines = [
        f"Asset: {state.asset}",
        f"Regime classifier label: {state.regime}",
        f"Regime confidence: {state.confidence:.2f}",
        f"Stress trigger active: {state.dual_trigger}",
    ]
    if pct_5d is not None:
        lines.append(f"5-day simple return: {pct_5d:+.2f}%")
    for layer in (state.layer_a, state.layer_b, state.layer_c):
        z = f"{layer.ewma_zscore:+.2f}" if layer.ewma_zscore is not None else "n/a"
        vol = (
            f"{layer.naive_vol_annualized * 100:.1f}%"
            if layer.naive_vol_annualized is not None
            else "n/a"
        )
        lines.append(
            f"{layer.horizon}: EWMA z={z}, naive annualised vol={vol}, bars={layer.n_bars}"
        )
    if state.missing_layers:
        lines.append(f"Missing horizons: {', '.join(state.missing_layers)}")
    return "\n".join(lines)


def _extract_output_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text
    if isinstance(response, dict):
        text = response.get("output_text")
        if isinstance(text, str) and text.strip():
            return text
    raise ValueError("The model response contained no output_text.")


def parse_opinion(text: str, model: str) -> ModelOpinion:
    """
    Validate the model's JSON before it is allowed anywhere near a report.

    A strict schema on the request is not a guarantee, so every field is
    re-checked here and a bad answer raises instead of degrading quietly.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"The model returned invalid JSON: {exc}") from exc

    regime = payload.get("volatility_regime")
    direction = payload.get("direction_state")
    confidence = payload.get("confidence")
    rationale = payload.get("rationale", "")

    if regime not in VALID_REGIMES:
        raise ValueError(
            f"Invalid volatility_regime {regime!r}; expected one of {sorted(VALID_REGIMES)}."
        )
    if direction not in VALID_DIRECTIONS:
        raise ValueError(
            f"Invalid direction_state {direction!r}; expected one of {sorted(VALID_DIRECTIONS)}."
        )
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a number.")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ValueError(f"confidence {confidence} is outside the 0.0-1.0 range.")
    if not isinstance(rationale, str):
        raise ValueError("rationale must be a string.")

    return ModelOpinion(
        volatility_regime=regime,
        direction_state=direction,
        confidence=float(confidence),
        rationale=rationale.strip(),
        model=model,
    )


def _resolve_client(client: ResponsesClient | None) -> tuple[ResponsesClient, str]:
    model = os.getenv(MODEL_ENV_VAR) or DEFAULT_MODEL
    if client is not None:
        return client, model

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it, or pass a client — "
            "the offline pipeline needs neither."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            'The openai package is not installed. Install it with: pip install -e ".[agent]"'
        ) from exc
    return OpenAI(api_key=api_key).responses, model


def ask_for_opinion(
    state: SignalState,
    pct_5d: float | None,
    *,
    client: ResponsesClient | None = None,
    model: str | None = None,
) -> ModelOpinion:
    """Ask the model to read the market context and return a validated opinion."""
    resolved_client, resolved_model = _resolve_client(client)
    resolved_model = model or resolved_model

    response = resolved_client.create(
        model=resolved_model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _market_context(state, pct_5d)},
        ],
        text=RESPONSE_FORMAT,
    )
    return parse_opinion(_extract_output_text(response), resolved_model)


# ---------------------------------------------------------------------------
# The two sides together
# ---------------------------------------------------------------------------


def review_signal(
    asset: str,
    returns_1h: list[float],
    returns_1d: list[float],
    returns_1w: list[float],
    *,
    client: ResponsesClient | None = None,
    model: str | None = None,
    consult_model: bool = True,
) -> SignalReview:
    """
    Compute the deterministic signal, then record the model's view of it.

    Set consult_model=False to skip the model entirely; the deterministic
    signal is identical either way, which is the point.
    """
    signal, state, pct_5d = deterministic_signal(asset, returns_1h, returns_1d, returns_1w)

    opinion: ModelOpinion | None = None
    if consult_model:
        opinion = ask_for_opinion(state, pct_5d, client=client, model=model)

    return SignalReview(
        asset=state.asset,
        signal=signal,
        state=state,
        pct_5d_return=pct_5d,
        opinion=opinion,
        regime_agrees=(
            None if opinion is None else opinion.volatility_regime == signal.volatility_regime
        ),
        direction_agrees=(
            None if opinion is None else opinion.direction_state == signal.direction_state
        ),
    )


def review_from_closes(
    asset: str,
    closes: "np.ndarray | list[float]",
    *,
    client: ResponsesClient | None = None,
    model: str | None = None,
    consult_model: bool = True,
) -> SignalReview:
    """
    Convenience wrapper for an hourly close series.

    Derives the 1H/1D/1W log-return sequences the same way src/demo.py does
    (24 hourly bars per day, 168 per week) and then calls review_signal().
    """
    series = np.asarray(closes, dtype=float)
    if series.size < 2:
        raise ValueError("Need at least two closes to derive returns.")

    log_closes = np.log(series)
    returns_1h = np.diff(log_closes).tolist()[-200:]
    returns_1d = np.diff(log_closes[::24]).tolist()[-120:]
    returns_1w = np.diff(log_closes[::168]).tolist()[-60:]

    return review_signal(
        asset,
        returns_1h,
        returns_1d,
        returns_1w,
        client=client,
        model=model,
        consult_model=consult_model,
    )
