# The LLM agent layer

`src/agent/` adds a language-model layer on top of the deterministic system. It
exists because some jobs in this problem are a bad fit for hard-coded rules —
explaining *why* a regime looks the way it does, arguing about which hedging
strategy is worth backtesting, reading a codebase and saying what is wrong with
it — and a good fit for a model that can read the data and the code and be
argued with.

It exists under one constraint: **nothing the model concludes becomes an action
on its own.**

## Where the boundary is

| | Deterministic (`src/decision/`) | Model (`src/agent/`) |
|---|---|---|
| Classifies the regime | yes | no |
| Fires the hedge trigger | yes | no |
| Sizes the position in dollars | yes | no |
| Can refuse to act (REVIEW, kill switch) | yes | may *ask* a human to |
| Reads data and source | yes | yes, read-only |
| Explains, compares, argues | no | yes |
| Can be wrong without consequence | no | yes |

The last row is the design goal. Everything below is how it is enforced.

## Four entry points

| Module | What it may do |
|---|---|
| `chat.py` | advise — interactive, read-only tools |
| `signal_review.py` | give a second opinion beside the deterministic signal |
| `audit.py` | verify — read every layer, run the suite, close with a verdict |
| `guardian.py` | ask — write one proposal: that hedging be halted |

### `signal_review` — a second opinion

```python
from src.agent.signal_review import review_from_closes

review = review_from_closes("BTC", hourly_closes)

review.signal  # deterministic, from src/decision/directional_signal.py
review.opinion.volatility_regime  # what the model said
review.agrees  # did they match?
print(review.disagreement_note())
```

The deterministic signal is computed first and never touched afterwards. The
model is shown the same market context and asked for its own read under a strict
JSON schema whose enums are imported from the decision layer, so the two cannot
drift apart.

When they disagree, nothing is resolved and nothing is averaged. The
disagreement is reported — the same stance this system takes toward disagreeing
volatility estimators in README section 7: a disagreement is information, and
blending it throws that information away.

`tests/test_agent_signal_review.py` feeds it adversarial opinions —
`low_vol / RISING / 0.99` against a crashing series, `stress / FALLING / 0.01`
against the same one — and asserts the signal handed to the policy engine is
identical to the one computed with `consult_model=False`.

### `chat` — a strategy advisor

```bash
pip install -e ".[agent]"
export ANTHROPIC_API_KEY=...
python -m src.agent.chat
```

A tool-calling loop for comparing hedging strategies historically. Its system
prompt fixes what is not the model's to redesign: the regime trigger already
exists, option entry is priced on a 30-minute TWAP of traded prices rather than
the mark, fees are 0.075% with BNB or 0.100% without on both legs, and a
BTC-collateralised position is never treated as equivalent to a
USDC-collateralised one — BTC collateral shrinks exactly when the hedge it backs
is being tested, which is how a backtest can look fine and the live position
still fail.

### `audit` — verify, and produce an artifact

```bash
python -m src.agent.audit              # writes reports/audit_<timestamp>.md
python -m src.agent.audit --max-rounds 40 --quiet
```

The entry point with a goal rather than a conversation. It walks the layer map,
reads the source and tests behind each layer, runs the suite, and closes with
PASS / CONDITIONAL / FAIL per layer, named gaps, and one verdict — APPROVED,
CONDITIONAL_APPROVAL, or NOT_APPROVED. The verdict sets the exit code (0, 0, 1;
2 if no verdict could be parsed), so it works as a CI gate.

A real run is committed at
[`docs/examples/audit_20261203T083452Z.md`](examples/audit_20261203T083452Z.md), unmodified, so
this entry point can be judged on output rather than on description.

Three details that matter more than the report:

**The layer map is derived from disk.** A file list in a prompt goes stale the
first time someone adds a module, and an auditor working from a stale list
silently stops covering the new code. The `agent` package is in the map, so the
auditor audits itself.

**Coverage is recorded by the harness, not reported by the model.** The loop
keeps every tool call with its arguments, so the report ends with which files
were actually opened against which exist. A layer rated PASS whose files were
never read is visible in the agent's own output. "The model said PASS" is worth
nothing if it never looked.

**The verdict is parsed from the last `## Verdict` section, not the first.** A
model that muses "looks APPROVED so far" mid-audit and concludes NOT_APPROVED
would otherwise be recorded as a pass — and that value sets the exit code.

### `guardian` — ask for a halt

```bash
python -m src.agent.guardian --asset BTC     # may record a proposal
python -m src.agent.approve --list           # a person reviews it
python -m src.agent.approve --approve <id> --by "Your Name"
```

The guardian decides one thing: is this system in a fit state to decide
anything? Broken or stale input, a regime it cannot resolve, missing horizons
where the decision path needs them, code that does not match what the system
claims. High volatility is not a reason — that is what the system is for — and
neither is a limitation already documented, which is why the prompt sends it to
read `limitations.md` first.

If it concludes the system should stop, it calls `propose_kill_switch` with its
evidence. That **records a request and halts nothing.** The tool result says so
explicitly, so the model cannot come away believing it acted.

## The approval gate

A person applies a proposal, and the applying is the only write:

```
guardian  →  proposals.json (pending)  →  approve.py --by "Name"  →  DecisionStore
  model              record                    human command           state
```

`apply_approved` in `proposals.py` refuses unless the approval matches the
proposal, says yes, names a person, and the proposal is **still pending in the
queue** — re-read from disk, not taken from the caller's object, because a frozen
`Proposal` captured before a decision still claims to be pending and would
otherwise let one request land twice in an append-only audit log.

What it then writes is `set_kill_switch(True, set_by="human:<name>")` and an
entry in the approval log. The attribution is the person's, never the model's.
The agent asked; a human decided.

Three asymmetries are deliberate:

- **Halt, never resume.** `ALLOWED_KINDS` contains exactly one entry. A wrong
  halt costs a pause a person can clear; a wrong resume puts a book back in the
  market while the thing that worried the agent is still true. Resuming stays a
  human action.
- **One proposal per run.** Enforced in the dispatch, not just the prompt,
  because a model that keeps asking would otherwise leave someone nineteen
  duplicates to reject by hand.
- **The agent never learns the outcome.** Nothing reads the decision back to it.

And the structural guarantee: `proposals.py` is the only module in the package
that imports `DecisionStore`, and `approve.py` is the only caller of the function
that writes. `tests/test_agent_approval_gate.py` parses the imports of every
agent module with `ast` and fails if that stops being true — so a future tool
cannot quietly gain a path to state.

Reading import statements is only worth as much as the absence of ways around
them: `importlib.import_module("src.decision.store")` would satisfy that test
and still reach the writer. So a second test asserts that no agent-driven
module contains `importlib`, `import_module`, `__import__`, `exec` or `eval`
at all. A module that cannot import at runtime cannot reach the store at
runtime either. This hole was found by `src.agent.audit` reviewing this
package, not by its author.

## The tools

Offline, always available, no credentials:

| Tool | What it reads |
|---|---|
| `get_signal_state` | the live `SignalAggregator` output — the same object the policy engine receives |
| `get_price_history` | daily closes, log returns, 30-day annualised vol, max drawdown |
| `get_regime_triggers` | every regime transition in the sample period, with vol ratio and direction |
| `list_project_files` | the files the agent may read |
| `read_project_file` | one source file, so the model quotes the real rule instead of guessing it |

Network, opt-in with `AGENT_ALLOW_NETWORK=1`: `get_funding_rates`,
`get_option_chain`, `get_option_twap`.

Side-effecting, and only in the entry point that needs it:

| Tool | Entry point | What it does |
|---|---|---|
| `run_tests` | `audit` | runs `python -m pytest -q` — argv fixed as a module constant, `shell=False`, **no argument from the model reaches it**, 600s timeout, truncated output |
| `propose_kill_switch` | `guardian` | writes one validated proposal record. Changes no decision state |

A test passes `run_tests` the arguments
`{"argv": ["rm", "-rf", "/"], "shell": True}` and asserts the subprocess call is
unchanged. The model may learn whether the suite passes; it may not choose what
runs.

## Security posture

- **Network off by default.** The rest of the repository runs offline with no
  credentials and the agent layer does not quietly change that. Disabled, the
  live tools return an explanation the model can relay instead of inventing a
  number.
- **TLS verification on.** Certificate and hostname checks are enabled on every
  outbound call. An earlier version of this code disabled them to get through a
  local certificate problem; that was a real hole and it is fixed here rather
  than carried over.
- **The file reader is sandboxed.** Paths are resolved and then checked to be
  inside the repository root, so `../` and absolute paths are refused rather
  than followed. `.env*`, `.secrets.baseline`, anything with "secret" or
  "credential" in the name, `.git/`, and `data/state/` are denied. Files over
  400 lines are truncated. Every rule has a test.
- **Proposals are validated, not trusted.** Asset against a known set, a
  non-empty bounded reason, capped evidence, and a hard queue cap so a looping
  agent cannot fill the disk.
- **Tool failures are conversation, not exceptions.** `dispatch_tool` returns
  the error as a string, so a bad argument is a turn the model can recover from.
- **Sessions and proposals are private.** Both go to `data/state/`, which is
  gitignored. The session file contains whatever you typed; strip it before
  sharing a transcript.

## What this layer does not establish

Read alongside [`limitations.md`](limitations.md), which applies in full.

- **No model output here has been evaluated for accuracy.** There is no
  benchmark, no agreement rate measured over time, and no check of whether the
  rationales are correct. The reviewer reports agreement; it does not score it.
  This is the largest gap in the layer, and it is a gap in the *judgement*, not
  in the controls.
- **The audit verdict is one model's reading** of the code, never checked against
  a human audit of the same code. An APPROVED from it is not assurance — which
  is why the report records what it actually opened.
- **The gate constrains the agent, not the approver.** A person who approves
  without reading has added a name to the audit log and nothing else.
- **Strategy conversations are design aids.** Nothing the advisor proposes has
  been backtested; this repository has no backtest engine. The cost figures in
  its prompt are the fee schedule the design assumes, not fills that were
  measured.
- **Every entry point is non-deterministic and costs money per call.** None is
  in the test path — the suite drives all of them against fakes, so a green
  suite says nothing about live model behaviour.
