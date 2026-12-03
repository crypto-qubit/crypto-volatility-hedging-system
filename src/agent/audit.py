"""
Audit agent — reads every layer, runs the tests, and closes with a verdict.

Run:
    python -m src.agent.audit
    python -m src.agent.audit --model claude-opus-4-7 --out reports/

This is the entry point with a goal rather than a conversation. It walks the
layer map, reads the source and tests behind each layer, runs the suite, and
produces a layer-by-layer report: PASS / CONDITIONAL / FAIL each, named gaps,
and one final verdict of APPROVED, CONDITIONAL_APPROVAL, or NOT_APPROVED. The
report is written to reports/ (gitignored) and the verdict sets the exit code,
so the whole thing is usable as a CI gate.

The one tool with a side effect
-------------------------------
`run_tests` is the only tool in this repository that does something rather than
reading something, and it is deliberately the narrowest possible version of
that: a fixed argv (`python -m pytest -q`), no shell, no arguments accepted from
the model, a hard timeout, and truncated output. The model can learn whether the
suite passes. It cannot choose what runs. Everything else the auditor can reach
is the same read-only surface the advisor has.

Coverage is recorded, not trusted
---------------------------------
The loop records every tool call, so the report ends with which files the agent
actually read against which files exist. An auditor that judged a layer without
opening it is visible in its own output — which matters, because "the model said
PASS" is worth nothing if it never looked.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from src.agent.loop import LoopResult, format_tool_call, run_tool_loop
from src.agent.tools import TOOLS, dispatch_tool

DEFAULT_MODEL = "claude-sonnet-4-6"
MODEL_ENV_VAR = "HEDGING_AGENT_MODEL"
MAX_TOOL_ROUNDS = 30
MAX_TOKENS = 8192

TEST_TIMEOUT_SECONDS = 600
TEST_OUTPUT_MAX_LINES = 60

VERDICTS = ("APPROVED", "CONDITIONAL_APPROVAL", "NOT_APPROVED")
LAYER_RATINGS = ("PASS", "CONDITIONAL", "FAIL")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
_TESTS = _REPO_ROOT / "tests"

EXIT_CODES = {"APPROVED": 0, "CONDITIONAL_APPROVAL": 0, "NOT_APPROVED": 1}


# ---------------------------------------------------------------------------
# Layer discovery
# ---------------------------------------------------------------------------


def discover_layers() -> dict[str, list[str]]:
    """
    Map each src/ package to its source files, derived from disk.

    Derived rather than hard-coded: a list of files in a prompt goes stale the
    first time someone adds a module, and an auditor working from a stale list
    silently stops covering the new code.
    """
    layers: dict[str, list[str]] = {}
    for package in sorted(p for p in _SRC.iterdir() if p.is_dir()):
        if package.name == "__pycache__":
            continue
        files = sorted(
            f.relative_to(_REPO_ROOT).as_posix()
            for f in package.glob("*.py")
            if f.name != "__init__.py"
        )
        if files:
            layers[package.name] = files

    top_level = sorted(
        f.relative_to(_REPO_ROOT).as_posix() for f in _SRC.glob("*.py") if f.name != "__init__.py"
    )
    if top_level:
        layers["orchestration"] = top_level
    return layers


def discover_tests() -> list[str]:
    return sorted(f.relative_to(_REPO_ROOT).as_posix() for f in _TESTS.glob("test_*.py"))


def normalise_path(path: str) -> str:
    """
    Put a model-supplied path into the form discovery produces.

    Without this, a model that asks for "./src/volatility/ewma.py" reads the
    file but is recorded as never having opened it, and the coverage note
    quietly understates what was actually audited.
    """
    cleaned = str(path).strip().strip('"').strip("'").replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _layer_map_text(layers: dict[str, list[str]], tests: list[str]) -> str:
    lines = ["Layers and their source files:"]
    for layer, files in layers.items():
        lines.append(f"\n  {layer}")
        for path in files:
            lines.append(f"    {path}")
    lines.append("\nTest files:")
    for path in tests:
        lines.append(f"  {path}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The one side-effecting tool
# ---------------------------------------------------------------------------

RUN_TESTS_ARGV = (sys.executable, "-m", "pytest", "-q")

RUN_TESTS_TOOL = {
    "name": "run_tests",
    "description": (
        "Run the repository's test suite and return the summary. Takes no arguments: the "
        "command is fixed at `python -m pytest -q` and cannot be changed. Use it once, after "
        "you have read the layers, to check whether the suite actually passes."
    ),
    "input_schema": {"type": "object", "properties": {}, "required": []},
}

AUDIT_TOOLS: list[dict] = [*TOOLS, RUN_TESTS_TOOL]


def run_tests() -> str:
    """
    Run `python -m pytest -q` with a fixed argv and return the tail of its output.

    No shell, and no argument from the model reaches this: the argv is a module
    constant. The model is allowed to know whether the suite passes, not to
    choose what runs.
    """
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argv, no shell, no model input
            RUN_TESTS_ARGV,
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=TEST_TIMEOUT_SECONDS,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        return f"The test suite did not finish within {TEST_TIMEOUT_SECONDS}s and was stopped."
    except OSError as exc:
        return f"Could not run the test suite: {type(exc).__name__}: {exc}"

    output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
    lines = output.strip().splitlines()
    total = len(lines)
    if total > TEST_OUTPUT_MAX_LINES:
        head = lines[: TEST_OUTPUT_MAX_LINES // 3]
        tail = lines[-(TEST_OUTPUT_MAX_LINES - TEST_OUTPUT_MAX_LINES // 3) :]
        lines = [*head, f"[... {total - len(head) - len(tail)} lines ...]", *tail]

    return f"exit code: {completed.returncode}\n\n" + "\n".join(lines)


def dispatch_audit_tool(name: str, arguments: dict | None = None) -> str:
    """Audit tool dispatch: the read-only surface, plus run_tests."""
    if name == "run_tests":
        return run_tests()
    return dispatch_tool(name, arguments)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a senior quantitative engineer performing a pre-launch audit of a
crypto volatility and hedging decision system. You are not the author. Your job
is to find what is wrong, unproven, or overstated — not to approve it.

How to judge a layer
--------------------
Read the source. Read its tests. Then ask:

- Does the code do what its docstring and the README claim it does?
- Is there lookahead bias — does any calculation at time t use data from after t?
- Are the failure paths handled, or do they produce a plausible-looking wrong
  number?
- Do the tests actually constrain the behaviour, or do they assert that the code
  does what it does?
- Is anything claimed as validated that is only demonstrated on synthetic data?

Rate every layer PASS, CONDITIONAL, or FAIL. CONDITIONAL means it works but
something named must change before it is trusted. Name the specific file and
behaviour in every finding — "could be more robust" is not a finding.

Rules
-----
- Read a file before judging the layer it belongs to. If you did not read it,
  say so rather than guessing, and rate the layer CONDITIONAL at best.
- Run the test suite once with run_tests before writing the report.
- Do not propose code. Describe the defect and its consequence.
- The repository's own docs/limitations.md states what it does not claim.
  Something already disclosed there is not a finding against the code — but a
  claim in the README that contradicts it is.

Output format
-------------
End your final message with exactly this structure and nothing after it:

## Layer findings

### <layer name> — <PASS|CONDITIONAL|FAIL>
- <finding, with file and behaviour>

(repeat per layer)

## Gaps

- <named gap>

## Test suite

<what run_tests returned, and what it does and does not prove>

## Verdict

<APPROVED|CONDITIONAL_APPROVAL|NOT_APPROVED>

<two or three sentences of justification>
"""


def build_task_prompt(layers: dict[str, list[str]], tests: list[str]) -> str:
    return f"""Audit this repository, layer by layer.

{_layer_map_text(layers, tests)}

Work in this order:

1. Read docs/limitations.md and README.md first, so you know what the repository
   already admits and what it claims.
2. For each layer above, read its source files and the tests that cover it.
3. Call run_tests once.
4. Write the report in the exact format given in your instructions.

You have {MAX_TOOL_ROUNDS} tool rounds. Spend them on reading code, not on
re-listing files. Begin.
"""


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class AuditResult:
    """A completed audit: the report text, the verdict, and read coverage."""

    report: str
    verdict: str | None
    layer_ratings: dict[str, str]
    files_read: list[str]
    files_available: list[str]
    rounds_used: int
    hit_round_cap: bool
    model: str
    generated_at: datetime
    stop_anomaly: str | None = None
    report_path: Path | None = None
    transcript: list[dict] = field(default_factory=list)

    @property
    def coverage_pct(self) -> float:
        if not self.files_available:
            return 0.0
        covered = len(set(self.files_read) & set(self.files_available))
        return 100.0 * covered / len(self.files_available)

    @property
    def unread_files(self) -> list[str]:
        return sorted(set(self.files_available) - set(self.files_read))

    @property
    def exit_code(self) -> int:
        if self.verdict is None:
            return 2  # no parseable verdict — treat as an audit failure, not a pass
        return EXIT_CODES.get(self.verdict, 2)


def parse_verdict(report: str) -> str | None:
    """
    Pull the final verdict out of the report.

    Searches the LAST '## Verdict' section rather than the first. The report is
    every text block the model emitted, joined, so a model that muses "## Verdict
    — looks APPROVED so far" in an early round and concludes NOT_APPROVED at the
    end would otherwise be recorded as a pass, and that value sets the exit code.
    """
    matches = list(re.finditer(r"##\s*Verdict\s*", report, re.IGNORECASE))
    if not matches:
        return None
    tail = report[matches[-1].end() :]
    for verdict in ("CONDITIONAL_APPROVAL", "NOT_APPROVED", "APPROVED"):
        if re.search(rf"\b{verdict}\b", tail):
            return verdict
    return None


def parse_layer_ratings(report: str) -> dict[str, str]:
    """Map each '### <layer> — <RATING>' heading to its rating."""
    ratings: dict[str, str] = {}
    pattern = re.compile(
        rf"^###\s*(.+?)\s*[—:-]\s*({'|'.join(LAYER_RATINGS)})\b",
        re.MULTILINE,
    )
    for name, rating in pattern.findall(report):
        ratings[name.strip()] = rating
    return ratings


# ---------------------------------------------------------------------------
# Running an audit
# ---------------------------------------------------------------------------


def _coverage_note(result: AuditResult) -> str:
    lines = [
        "",
        "---",
        "",
        "## Coverage (recorded by the harness, not by the model)",
        "",
        f"- Files read: {len(set(result.files_read) & set(result.files_available))}"
        f" of {len(result.files_available)} ({result.coverage_pct:.0f}%)",
        f"- Tool rounds used: {result.rounds_used}"
        f"{' — HIT THE CAP, the audit was cut off' if result.hit_round_cap else ''}",
    ]
    if result.stop_anomaly:
        lines.append(f"- Ended unexpectedly: {result.stop_anomaly}")

    lines.append("")
    if result.unread_files:
        lines.append("Never opened:")
        lines.extend(f"- {path}" for path in result.unread_files)
        lines.append("")
        lines.append(
            "A layer rated PASS whose files are listed above was judged without being read. "
            "Weigh the rating accordingly."
        )
    else:
        lines.append("Every source and test file was opened.")
    return "\n".join(lines)


def run_audit(
    client,
    *,
    model: str | None = None,
    max_rounds: int = MAX_TOOL_ROUNDS,
    verbose: bool = False,
) -> AuditResult:
    """
    Run one audit to completion and return the structured result.

    `client` is anything with the Anthropic `.messages.create(...)` shape, so
    tests drive this with a fake and no network.
    """
    resolved_model = model or os.getenv(MODEL_ENV_VAR) or DEFAULT_MODEL
    layers = discover_layers()
    tests = discover_tests()
    available = [path for files in layers.values() for path in files] + tests

    history: list[dict] = [{"role": "user", "content": build_task_prompt(layers, tests)}]

    def show_text(text: str) -> None:
        if verbose:
            print(f"\n{text}\n")

    def show_tool(name: str, arguments: dict) -> None:
        if verbose:
            print(f"  [{format_tool_call(name, arguments)}]", flush=True)

    loop_result: LoopResult = run_tool_loop(
        client,
        resolved_model,
        history,
        tools=AUDIT_TOOLS,
        system=SYSTEM_PROMPT,
        dispatch=dispatch_audit_tool,
        max_tokens=MAX_TOKENS,
        max_rounds=max_rounds,
        on_text=show_text,
        on_tool=show_tool,
    )

    files_read = [
        normalise_path(args["path"])
        for args in loop_result.arguments_for("read_project_file")
        if args.get("path")
    ]

    result = AuditResult(
        report=loop_result.text,
        verdict=parse_verdict(loop_result.text),
        layer_ratings=parse_layer_ratings(loop_result.text),
        files_read=files_read,
        files_available=available,
        rounds_used=loop_result.rounds_used,
        hit_round_cap=loop_result.hit_round_cap,
        model=resolved_model,
        generated_at=datetime.now(timezone.utc),
        stop_anomaly=loop_result.stop_anomaly,
        transcript=history,
    )
    return result


def write_report(result: AuditResult, out_dir: Path | None = None) -> Path:
    """Write the report plus the harness-recorded coverage note, and return the path."""
    out_dir = out_dir or (_REPO_ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = result.generated_at.strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"audit_{stamp}.md"

    header = (
        f"# Audit report\n\n"
        f"- Model: `{result.model}`\n"
        f"- Generated: {result.generated_at:%Y-%m-%d %H:%M} UTC\n"
        f"- Verdict: **{result.verdict or 'UNPARSEABLE'}**\n\n"
        f"This report was produced by `python -m src.agent.audit`. It is one model's "
        f"reading of the code, not an independent assurance. See docs/agent.md.\n\n---\n\n"
    )
    path.write_text(header + result.report + _coverage_note(result), encoding="utf-8")
    result.report_path = path
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit this repository with an LLM agent.")
    parser.add_argument("--model", default=None, help=f"Anthropic model (default {DEFAULT_MODEL})")
    parser.add_argument("--out", default=None, help="Directory for the report (default reports/)")
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=MAX_TOOL_ROUNDS,
        help=f"Tool-round budget (default {MAX_TOOL_ROUNDS})",
    )
    parser.add_argument("--quiet", action="store_true", help="Do not stream progress.")
    args = parser.parse_args(argv)

    if args.max_rounds < 1:
        print(f"--max-rounds must be at least 1, got {args.max_rounds}.")
        return 2

    try:
        import anthropic
    except ImportError:
        print('The anthropic package is not installed. Run: pip install -e ".[agent]"')
        return 2

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY is not set. This entry point calls a live model and costs money.")
        return 2

    client = anthropic.Anthropic(api_key=api_key)
    result = run_audit(
        client,
        model=args.model,
        max_rounds=args.max_rounds,
        verbose=not args.quiet,
    )
    path = write_report(result, Path(args.out) if args.out else None)

    print(f"\nVerdict : {result.verdict or 'UNPARSEABLE'}")
    print(f"Coverage: {result.coverage_pct:.0f}% of source and test files read")
    print(f"Rounds  : {result.rounds_used}{' (hit the cap)' if result.hit_round_cap else ''}")
    print(f"Report  : {path}")
    if result.verdict is None:
        print("\nThe model did not emit a parseable verdict — treating this as a failed audit.")
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
