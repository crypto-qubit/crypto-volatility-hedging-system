# The LLM agent layer

`src/agent/` adds a language-model layer on top of the deterministic system. It
exists because two jobs in this problem are a bad fit for hard-coded rules —
explaining *why* a regime looks the way it does, and arguing about which hedging
strategy is worth backtesting at all — and a good fit for a model that can read
the data and the code and be argued with.

It does not exist to decide anything.

## Where the boundary is

This is the whole design, so it is worth stating flatly:

| | Deterministic (`src/decision/`) | Model (`src/agent/`) |
|---|---|---|
| Classifies the regime | yes | no |
| Fires the hedge trigger | yes | no |
| Sizes the position in dollars | yes | no |
| Can refuse to act (REVIEW, kill switch) | yes | no |
| Reads data and source | yes | yes, read-only |
| Explains, compares, argues | no | yes |
| Can be wrong without consequence | no | yes |

The model has no tool that writes state, places an order, or calls into the
decision engine. Its entire surface is the eight read-only tools in
`src/agent/tools.py`. The worst a hallucination can do is produce a wrong
sentence or a disagreement flag that a human then reads.

That property is tested, not asserted: `tests/test_agent_signal_review.py`
feeds the reviewer adversarial opinions — `low_vol / RISING / 0.99` against a
crashing series, `stress / FALLING / 0.01` against a calm one — and asserts the
signal handed to the policy engine is byte-identical to the one computed with no
model at all.

## Two entry points

### `src.agent.signal_review` — a second opinion

```python
from src.agent.signal_review import review_from_closes

review = review_from_closes("BTC", hourly_closes)

review.signal  # deterministic, from src/decision/directional_signal.py
review.opinion.volatility_regime  # what the model said
review.agrees  # did they match?
print(review.disagreement_note())
```

The deterministic signal is computed first and is never touched afterwards. The
model is then shown the same market context — regime label, confidence, 5-day
return, the per-horizon EWMA and naive numbers — and asked for its own read
under a strict JSON schema whose enums are imported from the decision layer, so
the two can never drift apart.

When they disagree, nothing is resolved and nothing is averaged. The
disagreement is reported. This is the same stance the repository takes about
disagreeing volatility estimators in README section 7: a disagreement is
information, and hiding it behind a blend throws that information away.

Pass `consult_model=False` to skip the model. The signal is identical — which is
the point of the design, and is itself a test.

### `src.agent.chat` — a strategy advisor

```bash
pip install -e ".[agent]"
export ANTHROPIC_API_KEY=...
python -m src.agent.chat
```

A tool-calling loop for designing and comparing hedging strategies *historically*.
Each turn runs up to `MAX_TOOL_ROUNDS` (10) model/tool round-trips; the model may
request several tools per round, each result is fed back, and the loop ends when
the model answers without asking for a tool. Hitting the cap ends the turn with a
notice rather than looping.

Its system prompt fixes the things that are not up for discussion: the regime
trigger already exists and is not the model's to redesign, option entry is priced
on a 30-minute TWAP of traded prices rather than the mark, fees are 0.075% with
BNB or 0.100% without on both legs, and a BTC-collateralised position is never
treated as equivalent to a USDC-collateralised one. That last point is the
substantive one — BTC collateral shrinks exactly when the hedge it backs is being
tested, which is how a backtest can look fine and the live position still fail.

## The tools

Offline, always available, no credentials:

| Tool | What it reads |
|---|---|
| `get_signal_state` | the live `SignalAggregator` output — the same object the policy engine receives |
| `get_price_history` | daily closes, log returns, 30-day annualised vol, max drawdown |
| `get_regime_triggers` | every regime transition in the sample period, with vol ratio and direction |
| `list_project_files` | the files the agent may read |
| `read_project_file` | one source file, so the model quotes the real rule instead of guessing it |

Network, opt-in with `AGENT_ALLOW_NETWORK=1`:

| Tool | What it fetches |
|---|---|
| `get_funding_rates` | 8-hour perpetual funding history — the carry cost of a short |
| `get_option_chain` | live strikes, bid/ask, implied vol |
| `get_option_twap` | 30-minute TWAP for one option symbol |

`get_signal_state` is the one that matters most. Without it the model would be
reasoning about a different number than the engine, and the comparison in
`signal_review` would be meaningless.

## Security posture

Deliberate choices, each of which was a decision rather than a default:

- **Network off by default.** The rest of the repository runs offline with no
  credentials, and the agent layer does not quietly change that. The three live
  tools return an explanatory string when disabled, so the model can say what it
  could not see instead of inventing it.
- **TLS verification on.** Certificate and hostname checks are enabled on every
  outbound call. An earlier version of this code disabled them to get through a
  local certificate problem; that was a real hole and it is fixed here rather
  than carried over.
- **The file reader is sandboxed.** Paths are resolved and then checked to be
  inside the repository root, so `../` and absolute paths are refused rather than
  followed. `.env*`, `.secrets.baseline`, anything with "secret" or "credential"
  in the name, `.git/`, and `data/state/` are denied. Files over 400 lines are
  truncated. Every one of those rules has a test.
- **Tool failures are conversation, not exceptions.** `dispatch_tool` returns the
  error as a string. A bad argument or an unknown tool name becomes a turn the
  model can recover from.
- **Sessions are private.** Conversation history goes to
  `data/state/agent_session.json`, which is gitignored. It contains whatever you
  typed. Strip it before sharing a transcript.

## What this layer does not establish

Read alongside [`limitations.md`](limitations.md), which applies in full.

- No model output here has been evaluated for accuracy. There is no benchmark, no
  agreement rate against the deterministic classifier over time, and no
  measurement of whether the model's rationales are correct. The reviewer reports
  agreement; it does not score it.
- The strategy conversations are design aids. Nothing the advisor proposes has
  been backtested in this repository, and the repository contains no backtest
  engine.
- Cost figures in the system prompt are the fee schedule the design assumes, not
  fills that were measured.
- Both entry points cost money per call and are non-deterministic. Neither is in
  the test path; the suite runs offline against fakes.
