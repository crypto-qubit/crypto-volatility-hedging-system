# Example output

Real output from a live model run, committed so the agent layer can be judged on
what it produces rather than on its description. `reports/` is gitignored, so
without this directory there would be nothing here but tests against fakes.

## `audit_20261203T083452Z.md`

One run of `python -m src.agent.audit` against this repository, unmodified. It is
the file the tool wrote, byte for byte — a fresh run can be diffed against it.

```
Model     claude-sonnet-4-6
Date      2026-12-03 08:34 UTC
Verdict   CONDITIONAL_APPROVAL   (exit code 0)
Rounds    19 of 30
Coverage  37 of 57 files read (65%), recorded by the harness
```

### Read the coverage section first

It is at the bottom, and it is the part that constrains everything above it. The
loop records every tool call it executed, so the file list is what the agent
actually opened — not what the model says it opened. In this run that record
contradicts the report in ways worth seeing:

- The agent rated the `agent` layer CONDITIONAL **without ever opening
  `src/agent/audit.py` or `src/agent/chat.py`** — it audited itself without
  reading itself.
- It assessed test quality while leaving 16 of the 24 test files unopened,
  including `tests/test_api.py` — the only test file for the API layer it also
  rated CONDITIONAL.
- Sharpest of the three, and the one worth reading the report for: **line 66
  states that `tests/test_ingestion.py` covers "missing columns and no-symbol
  error paths", and line 152 lists that same file under "Never opened".** The
  model asserted the contents of a file it did not read.

That last one is the whole argument for this mechanism in a single pair of
lines. The claim is specific, it is plausible, and it happens to be true — the
file does test those paths. An agent scoring its own coverage would have been
internally consistent and still wrong, and nothing in the prose would have
marked the sentence as unsupported. It is contradicted only because the loop
counted.

Both are visible only because the harness counts. A report that scored itself
would have claimed full coverage, and nothing in the text would have given it
away. This is the difference between an agent that produces a verdict and an
agent whose verdict can be checked.

### The findings were real

Four were verified by hand against the source afterwards. Two were defects in
the agent layer itself and are fixed, with regression tests that fail against the
previous code:

| Finding | Status |
|---|---|
| `src/agent/proposals.py::_write_all` writes the queue non-atomically | Fixed — temp file + `os.replace()` |
| The import-graph test reads `import` statements, so `importlib` would bypass it | Fixed — dynamic-import names now asserted absent |
| `src/api/main.py::exit_check` builds a one-element `ValuationHistory`, so `peak() == current_value` and spike-exit Rule 6 can never fire | Open — see `docs/limitations.md` |
| `src/decision/report.py::_what_changed` is annotated `-> list[str]` and returns `str` | Open, cosmetic |

The first two mean the audit agent found genuine bugs in the layer it belongs to.
That is the strongest claim this directory supports, and it is why the report is
committed with its findings intact rather than summarised.

### What one run does not establish

A single run against one repository on one model. No measurement of how often the
verdict is right, how stable it is across runs, or whether a human auditor would
agree — `docs/limitations.md` states the agent layer is unevaluated, and this
example does not change that. It shows the machinery works and produces checkable
output. It does not show the judgement is good.
