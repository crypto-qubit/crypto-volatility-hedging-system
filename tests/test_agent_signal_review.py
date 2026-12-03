"""
Tests for the LLM signal review.

The important ones are the boundary tests: whatever the model says, the signal
handed to the policy engine is the deterministic one. A model that hallucinates
"stress" must not be able to open a hedge, and a model that hallucinates
"normal" must not be able to suppress one.
"""

import numpy as np
import pytest

from src.agent import signal_review as sr


class FakeResponse:
    def __init__(self, text: str):
        self.output_text = text


class FakeClient:
    """Stands in for OpenAI(...).responses — records the call, returns canned JSON."""

    def __init__(self, payload: str):
        self.payload = payload
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.payload)


def opinion_json(regime="normal", direction="NEUTRAL", confidence=0.6, rationale="Because."):
    import json

    return json.dumps(
        {
            "volatility_regime": regime,
            "direction_state": direction,
            "confidence": confidence,
            "rationale": rationale,
        }
    )


@pytest.fixture
def crash_closes():
    """Hourly closes that fall hard at the end — a FALLING, elevated-vol series."""
    rng = np.random.default_rng(7)
    calm = np.cumsum(rng.normal(0, 0.004, size=7000))
    crash = np.cumsum(rng.normal(-0.004, 0.03, size=600))
    log_prices = np.concatenate([calm, calm[-1] + crash]) + np.log(30_000)
    return np.exp(log_prices)


# ---------------------------------------------------------------------------
# Parsing and validation
# ---------------------------------------------------------------------------


def test_parse_opinion_accepts_a_valid_payload():
    opinion = sr.parse_opinion(opinion_json("stress", "FALLING", 0.81, " tight "), "m")
    assert opinion.volatility_regime == "stress"
    assert opinion.direction_state == "FALLING"
    assert opinion.confidence == 0.81
    assert opinion.rationale == "tight"
    assert opinion.model == "m"


def test_parse_opinion_rejects_malformed_json():
    with pytest.raises(ValueError, match="invalid JSON"):
        sr.parse_opinion("{not json", "m")


@pytest.mark.parametrize(
    "payload",
    [
        opinion_json(regime="chaotic"),
        opinion_json(direction="SIDEWAYS"),
        opinion_json(confidence=1.4),
        opinion_json(confidence=-0.1),
        opinion_json(confidence="high"),
        '{"volatility_regime": "normal", "direction_state": "NEUTRAL", "confidence": true,'
        ' "rationale": "x"}',
    ],
)
def test_parse_opinion_rejects_out_of_contract_fields(payload):
    with pytest.raises(ValueError):
        sr.parse_opinion(payload, "m")


def test_extract_output_text_requires_content():
    with pytest.raises(ValueError, match="no output_text"):
        sr._extract_output_text(FakeResponse("   "))


# ---------------------------------------------------------------------------
# The boundary
# ---------------------------------------------------------------------------


def test_model_cannot_change_the_signal(crash_closes):
    """An adversarial opinion leaves the deterministic signal untouched."""
    baseline = sr.review_from_closes("BTC", crash_closes, consult_model=False)

    for regime, direction, confidence in [
        ("low_vol", "RISING", 0.99),
        ("stress", "FALLING", 0.01),
        ("normal", "NEUTRAL", 0.5),
    ]:
        review = sr.review_from_closes(
            "BTC",
            crash_closes,
            client=FakeClient(opinion_json(regime, direction, confidence)),
        )
        assert review.signal == baseline.signal
        assert review.signal.volatility_regime == baseline.signal.volatility_regime
        assert review.signal.direction_state == baseline.signal.direction_state
        assert review.signal.confidence == baseline.signal.confidence


def test_agreement_flags_track_the_comparison(crash_closes):
    baseline = sr.review_from_closes("BTC", crash_closes, consult_model=False)
    truth = baseline.signal

    agreeing = sr.review_from_closes(
        "BTC",
        crash_closes,
        client=FakeClient(opinion_json(truth.volatility_regime, truth.direction_state, 0.7)),
    )
    assert agreeing.regime_agrees is True
    assert agreeing.direction_agrees is True
    assert agreeing.agrees is True
    assert "Model agrees" in agreeing.disagreement_note()

    wrong_regime = "low_vol" if truth.volatility_regime != "low_vol" else "stress"
    disagreeing = sr.review_from_closes(
        "BTC",
        crash_closes,
        client=FakeClient(opinion_json(wrong_regime, truth.direction_state, 0.7)),
    )
    assert disagreeing.regime_agrees is False
    assert disagreeing.agrees is False
    note = disagreeing.disagreement_note()
    assert "deterministic signal stands" in note
    assert wrong_regime in note


def test_no_model_means_no_opinion_and_no_flags(crash_closes):
    review = sr.review_from_closes("BTC", crash_closes, consult_model=False)
    assert review.opinion is None
    assert review.agrees is None
    assert review.regime_agrees is None
    assert "stands alone" in review.disagreement_note()


def test_model_is_not_called_when_consult_model_is_false(crash_closes):
    client = FakeClient(opinion_json())
    sr.review_from_closes("BTC", crash_closes, client=client, consult_model=False)
    assert client.calls == []


# ---------------------------------------------------------------------------
# Prompt and request shape
# ---------------------------------------------------------------------------


def test_request_carries_the_strict_schema_and_real_numbers(crash_closes):
    client = FakeClient(opinion_json())
    sr.review_from_closes("BTC", crash_closes, client=client)

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["text"]["format"]["strict"] is True
    assert call["text"]["format"]["type"] == "json_schema"

    system, user = call["input"]
    assert system["role"] == "system"
    assert "do not place trades" in system["content"].lower()
    assert "Asset: BTC" in user["content"]
    assert "Regime classifier label:" in user["content"]
    assert "5-day simple return:" in user["content"]


def test_schema_enums_match_the_decision_layer():
    properties = sr.RESPONSE_FORMAT["format"]["schema"]["properties"]
    assert set(properties["volatility_regime"]["enum"]) == sr.VALID_REGIMES
    assert set(properties["direction_state"]["enum"]) == sr.VALID_DIRECTIONS


def test_deterministic_signal_is_reproducible(crash_closes):
    first = sr.review_from_closes("BTC", crash_closes, consult_model=False)
    second = sr.review_from_closes("BTC", crash_closes, consult_model=False)
    assert first.signal == second.signal
    assert first.pct_5d_return == second.pct_5d_return


def test_review_from_closes_requires_data():
    with pytest.raises(ValueError, match="at least two closes"):
        sr.review_from_closes("BTC", [100.0], consult_model=False)


def test_missing_api_key_is_a_clear_error(monkeypatch, crash_closes):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        sr.review_from_closes("BTC", crash_closes)
