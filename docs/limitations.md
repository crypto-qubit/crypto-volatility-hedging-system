# Limitations

Read this before drawing any conclusion from this repository stronger than
"the code does what the tests say it does."

## The threshold system is a documented dummy baseline, not a validated production threshold

`src/thresholds/threshold_engine.py` calibrates its percentile thresholds by
calling `.fit()` on the **entire** provided sample and then evaluating every
bar in that same sample against thresholds derived from data that, for the
early bars, hadn't happened yet. This is full-sample lookahead bias, and it is
intentional and explicit — the module docstring is titled `DUMMY BASELINE
THRESHOLD SYSTEM` and states plainly: *"Thresholds are calibrated on the FULL
historical sample provided to fit(). This introduces full-sample lookahead
bias relative to every bar in the dataset. This is intentional: the system
exists only for infrastructure testing, event alignment, and model
comparison."*

**What a production-safe replacement would require:**
- Rolling or expanding-window percentile calibration (minimum ~90 days of
  trailing history before a threshold is used), so that the threshold applied
  to bar `t` only ever depends on data available at or before `t`.
- Re-validation of every historical detection-latency and false-positive
  number in `docs/validation.md` under the new calibration — the numbers cited
  there were produced under the full-sample dummy baseline and will not
  transfer unchanged to a walk-forward version.
- A decision on how to handle the cold-start period before 90 days of history
  exists (fall back to a wider window, a fixed floor, or defer flagging
  entirely).

This is the same category of defect that caused the predecessor system to be
deprecated — see `docs/model-rebuild.md` — the difference here is that it is
labeled, tested against, and never presented as validated.

## The volatility estimators themselves are not the thing under caution

To be clear about scope: `test_no_lookahead_bias` in
`tests/test_volatility_estimators.py` proves the three volatility estimators
(`naive`, `yang_zhang`, `ewma`) are causal. The lookahead risk described above
is confined to the **threshold layer** that consumes their output, not the
estimators.

## Nothing here is a backtested trading strategy

`docs/validation.md` Section 2 summarizes real historical detection behavior
of the volatility estimators. It is a measurement of *when the models would
have flagged elevated volatility*, not a backtest of the HEDGE/WAIT/REVIEW
decision engine, and it says nothing about P&L. No P&L backtest of the
decision engine exists in this repository or its source project.

## No proven alpha, no production SLA, no external usage

This repository does not claim:
- Proven P&L improvement or alpha from following its HEDGE/WAIT/REVIEW output.
- A production SLA — the `src/api/` FastAPI service has no load testing,
  uptime history, or incident record.
- Use by any external investor, client, or third party. Every decision, price,
  and portfolio value produced by `python -m src.demo` is synthetic.
- Any specific test-coverage percentage. The exact number of passing tests is
  stated in the README because it was actually run — see
  `docs/validation.md` — but line/branch coverage is not measured or claimed.

## Deployment infrastructure existing is not deployment infrastructure proven

`sql/` contains BigQuery DDL and `docs/architecture.md` describes how this
system would connect to a live options feed and a real GCP project. Their
presence in this repository is not a claim that this system has been deployed,
operated against real capital, or exercised under live market conditions.

## The synthetic demo data is a scenario generator, not a market simulator

`scripts/generate_sample_data.py` produces geometrically valid OHLCV bars with
injected volatility shocks so the pipeline has something interesting to react
to. It is not calibrated to reproduce the statistical properties of real
BTC/ETH returns (fat tails, volatility clustering beyond what's explicitly
injected, realistic autocorrelation structure) beyond what's needed to
exercise every code path. Do not use it to estimate real-world model
performance — use `docs/validation.md` Section 2 for that, with the caveats
stated there.

## The agent layer is unevaluated

`src/agent/` is a language-model layer, and nothing about the model's output has been measured.

What is established: the model cannot change a decision by itself. The signal handed to the policy
engine is computed before the model is consulted and is never overwritten; the only state change
any agent can reach requires a human to run `python -m src.agent.approve` with their name; and the
import graph is tested, so no module the model drives can reach `DecisionStore` at all. Those are
properties of the code, and each one has a test.

Note what that does *not* say. It does not say the agent is right, or that a human approving its
proposal is a meaningful check — an approver who rubber-stamps a halt request has added a name to
the audit log and nothing else. The gate constrains what the agent can do unilaterally. It does
not make the agent's judgement good, and the judgement is the part that was never measured.

What is *not* established:

- **No accuracy measurement.** There is no benchmark, no labelled set, and no agreement rate
  between the model and the deterministic classifier tracked over time. `SignalReview` reports
  whether the two agreed on a single call; it does not score the model, and nothing here says how
  often it is right.
- **No evaluation of the rationales.** The model's explanations are not checked for factual
  correctness against the data it was shown. A fluent, wrong rationale would pass through.
- **The strategy conversations are design aids, nothing more.** Nothing the advisor proposes has
  been backtested — this repository contains no backtest engine, and the trade-off framing in its
  system prompt (TWAP entry, BNB fee tiers, USDC versus BTC collateral) is the cost model the
  design assumes, not fills that were measured.
- **Non-deterministic and unpriced.** Every entry point costs money per call and can answer
  differently on identical input. None is in the test path; the suite runs offline against fakes,
  so a green suite says nothing about live model behaviour.
- **The audit agent's verdict is one model's reading.** `python -m src.agent.audit` produces a
  PASS/CONDITIONAL/FAIL per layer and an exit code, and it has never been checked against a human
  audit of the same code. The report records which files it actually opened precisely because the
  verdict alone should not be trusted. An APPROVED from it is not assurance.
- **The approver check is a tripwire, not a boundary.** `proposals.py` refuses approvers named
  "agent", "model", "claude" and so on, which stops a careless script from self-approving. Anyone
  who can run the approve CLI can type a human-looking name. The real control is that approving is
  a separate deliberate command no agent tool can reach.
- **The import invariant is static analysis, not a sandbox.** The tests assert that no
  agent-driven module imports `DecisionStore` and that none contains a dynamic-import or
  code-execution name (`importlib`, `__import__`, `exec`, `eval`). Together those make the
  boundary hard to cross by accident or by a careless later edit. Neither is a sandbox: the
  modules run in-process with full filesystem access, so code written deliberately to defeat
  the boundary — reaching it through an already-imported module's attributes, say — would not
  be caught. The guarantee is against drift, not against an adversary with commit access.

## Option pricing uses a synthetic chain, not a live feed

`src/pricing/synthetic_quotes.py` generates a Black-Scholes-priced put chain
from the same volatility reading the decision engine already computed. It
demonstrates how `find_target_put()` and the spread-recommendation logic work,
but it is not a live order book — real bid/ask spreads, skew, and liquidity
constraints are absent by construction.
