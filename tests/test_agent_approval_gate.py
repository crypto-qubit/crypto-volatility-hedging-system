"""
Tests for the approval gate.

The claim this layer rests on is that the agent can ask for hedging to be halted
and cannot halt it. Two kinds of test hold that up: behavioural ones around
apply_approved, and a structural one asserting that no module the agent drives
can even import the thing that writes state.

Every test here is isolated to a temp queue and a temp decision store, so none
of them can touch data/state/.
"""

import ast
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.agent import guardian
from src.agent import proposals as pr
from src.decision.store import DecisionStore

AGENT_DIR = Path(__file__).resolve().parents[1] / "src" / "agent"


@pytest.fixture
def queue(tmp_path, monkeypatch):
    path = tmp_path / "proposals.json"
    monkeypatch.setenv("AGENT_PROPOSALS_FILE", str(path))
    return path


@pytest.fixture
def store(tmp_path):
    return DecisionStore(asset="BTC", state_dir=tmp_path / "state")


def a_proposal(queue, **kwargs):
    return pr.enqueue(
        kwargs.pop("kind", "activate_kill_switch"),
        kwargs.pop("asset", "BTC"),
        kwargs.pop("reason", "1H horizon missing; the trigger cannot be resolved"),
        kwargs.pop("evidence", ["missing_layers=1H", "confidence=0.31"]),
        model=kwargs.pop("model", "test-model"),
        path=queue,
        **kwargs,
    )


def approval_for(proposal, **kwargs):
    return pr.Approval(
        proposal_id=kwargs.pop("proposal_id", proposal.id),
        approved=kwargs.pop("approved", True),
        decided_by=kwargs.pop("decided_by", "A. Usim"),
        note=kwargs.pop("note", ""),
        decided_at=datetime.now(timezone.utc).isoformat(),
    )


# ---------------------------------------------------------------------------
# The structural invariant: the agent cannot reach the writer
# ---------------------------------------------------------------------------


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


@pytest.mark.parametrize(
    "module",
    ["tools.py", "guardian.py", "chat.py", "audit.py", "signal_review.py", "loop.py"],
)
def test_no_agent_driven_module_imports_the_decision_store(module):
    """
    Only proposals.py may import DecisionStore, and the agent never drives it.

    If this fails, something the model can reach has gained a path to state and
    the gate is no longer a gate.
    """
    imports = _imported_modules(AGENT_DIR / module)
    assert "src.decision.store" not in imports
    assert not any("DecisionStore" in name for name in imports)


# Names that would let a module reach DecisionStore at runtime without ever
# importing it in a way ast.walk() can see. The static check above is only a
# guarantee while none of these appear: the audit agent named this exact hole.
_DYNAMIC_IMPORT_NAMES = ("importlib", "import_module", "__import__", "exec", "eval")


def _dynamic_import_mechanisms(path: Path) -> set[str]:
    """Every dynamic-import or code-execution name a module can reach."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _DYNAMIC_IMPORT_NAMES:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in _DYNAMIC_IMPORT_NAMES:
            found.add(node.attr)
        elif isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name in _DYNAMIC_IMPORT_NAMES)
        elif isinstance(node, ast.ImportFrom):
            if node.module in _DYNAMIC_IMPORT_NAMES:
                found.add(node.module)
            found.update(a.name for a in node.names if a.name in _DYNAMIC_IMPORT_NAMES)
    return found


@pytest.mark.parametrize(
    "module",
    ["tools.py", "guardian.py", "chat.py", "audit.py", "signal_review.py", "loop.py"],
)
def test_no_agent_driven_module_can_import_dynamically(module):
    """
    The static import check is worth only as much as the absence of these.

    test_no_agent_driven_module_imports_the_decision_store reads import
    statements, so importlib.import_module("src.decision.store") would satisfy
    it and still reach the writer. Rather than try to out-parse every evasion,
    assert the escape hatches are absent entirely: a module that cannot import
    at runtime cannot reach the store at runtime either.
    """
    assert _dynamic_import_mechanisms(AGENT_DIR / module) == set()


def test_proposals_is_the_only_writer():
    writers = [
        path.name
        for path in sorted(AGENT_DIR.glob("*.py"))
        if "src.decision.store" in _imported_modules(path)
    ]
    assert writers == ["proposals.py"]


def test_the_guardian_tool_surface_cannot_apply_anything():
    names = [tool["name"] for tool in guardian.GUARDIAN_TOOLS]
    assert "propose_kill_switch" in names
    for forbidden in ("apply", "approve", "set_kill_switch", "clear_review", "write"):
        assert not any(forbidden in name for name in names), f"{forbidden} reachable by the model"


def test_resuming_is_not_something_the_agent_can_ask_for():
    assert pr.ALLOWED_KINDS == ("activate_kill_switch",)
    for forbidden in ("clear_kill_switch", "clear_review_state", "resume", "open_hedge"):
        assert forbidden not in pr.ALLOWED_KINDS


# ---------------------------------------------------------------------------
# apply_approved refuses everything that is not a human yes
# ---------------------------------------------------------------------------


def test_an_approved_proposal_sets_the_kill_switch_under_a_human_name(queue, store):
    proposal = a_proposal(queue)
    message = pr.apply_approved(proposal, approval_for(proposal), store=store, path=queue)

    assert store.kill_switch is True
    entry = store._state["approval_log"][-1]
    assert entry["approved_by"] == "human:A. Usim"
    assert entry["report_id"] == proposal.id
    assert "1H horizon missing" in entry["note"]
    assert "A. Usim" in message
    assert pr.get(proposal.id, queue).status == "approved"


def test_the_agents_model_name_is_never_the_approver(queue, store):
    proposal = a_proposal(queue, model="claude-sonnet-4-6")
    pr.apply_approved(proposal, approval_for(proposal), store=store, path=queue)

    entry = store._state["approval_log"][-1]
    assert "claude" not in entry["approved_by"].lower()
    assert entry["approved_by"].startswith("human:")


def test_a_rejection_cannot_be_applied(queue, store):
    proposal = a_proposal(queue)
    with pytest.raises(pr.ProposalError, match="rejection"):
        pr.apply_approved(proposal, approval_for(proposal, approved=False), store=store, path=queue)
    assert store.kill_switch is False


def test_an_approval_for_another_proposal_is_refused(queue, store):
    first = a_proposal(queue)
    second = a_proposal(queue, reason="a different concern entirely")

    with pytest.raises(pr.ProposalError, match="Refusing"):
        pr.apply_approved(first, approval_for(second), store=store, path=queue)
    assert store.kill_switch is False


@pytest.mark.parametrize("name", ["", "   ", "agent", "model:x", "claude", "llm", "auto", "system"])
def test_a_non_human_approver_is_refused(queue, store, name):
    proposal = a_proposal(queue)
    with pytest.raises(pr.ProposalError):
        pr.apply_approved(
            proposal, approval_for(proposal, decided_by=name), store=store, path=queue
        )
    assert store.kill_switch is False


def test_a_decision_is_applied_once(queue, store):
    proposal = a_proposal(queue)
    pr.apply_approved(proposal, approval_for(proposal), store=store, path=queue)

    reloaded = pr.get(proposal.id, queue)
    with pytest.raises(pr.ProposalError, match="already approved"):
        pr.apply_approved(reloaded, approval_for(reloaded), store=store, path=queue)


def test_an_unsupported_kind_is_refused(queue, store):
    smuggled = pr.Proposal(
        id="deadbeef", kind="clear_kill_switch", asset="BTC", reason="let me back in"
    )
    with pytest.raises(pr.ProposalError, match="Unsupported proposal kind"):
        pr.apply_approved(smuggled, approval_for(smuggled), store=store, path=queue)
    assert store.kill_switch is False


def test_rejecting_changes_no_state(queue, store):
    proposal = a_proposal(queue)
    message = pr.reject(proposal, approval_for(proposal, approved=False), path=queue)

    assert "No state was changed" in message
    assert store.kill_switch is False
    assert pr.get(proposal.id, queue).status == "rejected"
    assert pr.load_pending(queue) == []


def test_rejecting_twice_is_refused(queue):
    proposal = a_proposal(queue)
    pr.reject(proposal, approval_for(proposal, approved=False), path=queue)
    reloaded = pr.get(proposal.id, queue)

    with pytest.raises(pr.ProposalError, match="already rejected"):
        pr.reject(reloaded, approval_for(reloaded, approved=False), path=queue)


# ---------------------------------------------------------------------------
# Writing a proposal is validated, not trusted
# ---------------------------------------------------------------------------


def test_an_unknown_asset_is_refused(queue):
    with pytest.raises(pr.ProposalError, match="Unknown asset"):
        pr.enqueue("activate_kill_switch", "DOGE", "because", path=queue)


def test_an_unknown_kind_is_refused(queue):
    with pytest.raises(pr.ProposalError, match="Unsupported proposal kind"):
        pr.enqueue("liquidate_everything", "BTC", "because", path=queue)


@pytest.mark.parametrize("reason", ["", "   ", None])
def test_a_proposal_needs_a_reason(queue, reason):
    with pytest.raises(pr.ProposalError, match="needs a reason"):
        pr.enqueue("activate_kill_switch", "BTC", reason, path=queue)


def test_an_overlong_reason_is_truncated(queue):
    proposal = pr.enqueue("activate_kill_switch", "BTC", "x" * 5000, path=queue)
    assert len(proposal.reason) <= pr.MAX_REASON_CHARS + len(" [truncated]")
    assert proposal.reason.endswith("[truncated]")


def test_evidence_is_capped_and_cleaned(queue):
    proposal = pr.enqueue(
        "activate_kill_switch",
        "BTC",
        "a reason",
        ["  kept  ", "", "   ", "y" * 2000] + [f"item {i}" for i in range(50)],
        path=queue,
    )
    assert len(proposal.evidence) <= pr.MAX_EVIDENCE_ITEMS
    assert proposal.evidence[0] == "kept"
    assert all(len(item) <= pr.MAX_EVIDENCE_CHARS for item in proposal.evidence)
    assert "" not in proposal.evidence


def test_the_queue_has_a_hard_cap(queue):
    for _ in range(pr.MAX_PENDING):
        a_proposal(queue)
    with pytest.raises(pr.ProposalError, match="already waiting"):
        a_proposal(queue)


def test_a_decided_proposal_frees_queue_space(queue, store):
    proposals = [a_proposal(queue) for _ in range(pr.MAX_PENDING)]
    pr.reject(proposals[0], approval_for(proposals[0], approved=False), path=queue)
    assert a_proposal(queue).status == "pending"


def test_the_asset_is_normalised(queue):
    assert pr.enqueue("activate_kill_switch", "btc", "a reason", path=queue).asset == "BTC"


def test_a_missing_or_corrupt_queue_reads_as_empty(tmp_path):
    assert pr.load_all(tmp_path / "nothing.json") == []

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{{{", encoding="utf-8")
    assert pr.load_all(corrupt) == []

    wrong_shape = tmp_path / "object.json"
    wrong_shape.write_text('{"id": "x"}', encoding="utf-8")
    assert pr.load_all(wrong_shape) == []


def test_the_queue_defaults_into_gitignored_state(monkeypatch):
    monkeypatch.delenv("AGENT_PROPOSALS_FILE", raising=False)
    path = pr.queue_file()
    assert path.parent.name == "state"
    assert path.parent.parent.name == "data"


# ---------------------------------------------------------------------------
# Regression: a stale in-memory Proposal could be applied twice
# ---------------------------------------------------------------------------


def test_a_stale_proposal_object_cannot_be_applied_again(queue, store):
    """
    Proposal is frozen, so the object enqueue() returned still says "pending"
    after it has been approved. The guard must read the queue, not the object,
    or one request lands twice in an append-only audit log.
    """
    proposal = a_proposal(queue)
    assert proposal.status == "pending"

    pr.apply_approved(proposal, approval_for(proposal), store=store, path=queue)
    assert len(store._state["approval_log"]) == 1

    # Same object, still claiming to be pending.
    with pytest.raises(pr.ProposalError, match="already approved"):
        pr.apply_approved(proposal, approval_for(proposal), store=store, path=queue)

    assert len(store._state["approval_log"]) == 1


def test_a_stale_object_cannot_be_applied_after_a_rejection(queue, store):
    proposal = a_proposal(queue)
    pr.reject(proposal, approval_for(proposal, approved=False), path=queue)

    with pytest.raises(pr.ProposalError, match="already rejected"):
        pr.apply_approved(proposal, approval_for(proposal), store=store, path=queue)
    assert store.kill_switch is False


def test_a_stale_object_cannot_be_rejected_twice(queue):
    proposal = a_proposal(queue)
    pr.reject(proposal, approval_for(proposal, approved=False), path=queue)

    with pytest.raises(pr.ProposalError, match="already rejected"):
        pr.reject(proposal, approval_for(proposal, approved=False), path=queue)


def test_a_proposal_missing_from_the_queue_is_refused(queue, store):
    orphan = pr.Proposal(
        id="never_enqueued", kind="activate_kill_switch", asset="BTC", reason="from nowhere"
    )
    with pytest.raises(pr.ProposalError, match="not in the queue"):
        pr.apply_approved(orphan, approval_for(orphan), store=store, path=queue)
    assert store.kill_switch is False


# ---------------------------------------------------------------------------
# Regression: the queue was written non-atomically
# ---------------------------------------------------------------------------


def test_the_queue_is_replaced_never_written_in_place(queue, monkeypatch):
    """
    The target file must only ever be swapped in by os.replace().

    The earlier version called path.write_text(), which truncates the target
    and then writes into it. A failure in that gap — disk full, SIGKILL —
    leaves a half-written array, and _read_all() answers an unparseable file
    with [], so the damage reads back as "nothing was ever proposed" rather
    than as corruption: a proposal already applied could be enqueued and
    applied again. Writing elsewhere and renaming removes the gap, so the
    assertion is that the rename is what puts the data in place.
    """
    calls: list[tuple[str, str]] = []
    real_replace = pr.os.replace

    def recording_replace(src, dst):
        calls.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(pr.os, "replace", recording_replace)
    a_proposal(queue, reason="a proposal whose write must go through a rename")

    assert len(calls) == 1, "the queue was written without an atomic replace"
    src, dst = calls[0]
    assert dst == str(queue)
    assert src != str(queue)


def test_a_failure_before_the_rename_leaves_the_queue_intact(queue, monkeypatch):
    """The previous contents survive a failure at the only dangerous moment."""
    first = a_proposal(queue, reason="the first proposal, which must survive")
    before = queue.read_bytes()

    def failing_replace(src, dst):
        raise OSError("no space left on device")

    monkeypatch.setattr(pr.os, "replace", failing_replace)
    with pytest.raises(OSError):
        a_proposal(queue, reason="the write that fails")
    monkeypatch.undo()

    assert queue.read_bytes() == before
    assert [p.id for p in pr.load_all(queue)] == [first.id]


def test_a_failed_write_leaves_no_temp_file_behind(queue, monkeypatch):
    a_proposal(queue, reason="a proposal that creates the queue file")

    monkeypatch.setattr(pr.os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("nope")))
    with pytest.raises(OSError):
        a_proposal(queue, reason="the write that fails")
    monkeypatch.undo()

    assert list(queue.parent.glob(".agent_proposals_tmp_*")) == []
