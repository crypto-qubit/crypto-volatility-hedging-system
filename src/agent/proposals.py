"""
Proposal queue and the approval gate.

The agent may ask for one thing: that hedging be halted. It writes that request
here as a Proposal. It cannot act on it. Applying a proposal requires an
Approval carrying a human's name, and `apply_approved` — the only function in
the whole agent package that touches DecisionStore — refuses anything else.

Why halting, and only halting
-----------------------------
The asymmetry is deliberate. A wrong halt costs an unnecessary pause that a
human can clear. A wrong resume puts a book back in the market while the thing
that worried the agent is still true. So the agent can propose to stop and
cannot propose to start: resuming stays a human action through the existing
/decision/review/clear endpoint. See docs/agent.md.

The queue
---------
Proposals live in data/state/agent_proposals.json (gitignored, override with
AGENT_PROPOSALS_FILE). Writing a proposal is a side effect, so the fields are
validated on the way in rather than trusted: the asset must be one the system
knows, the reason must be non-empty and bounded, and the queue has a hard cap
so a looping agent cannot fill the disk.

What applying actually does
---------------------------
`apply_approved` calls DecisionStore.set_kill_switch(True, set_by="human:<name>")
and DecisionStore.log_approval(...), which is append-only and an audit
requirement. The attribution recorded is the human's, never the agent's: the
agent asked, a person decided.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from src.decision.store import DecisionStore

_REPO_ROOT = Path(__file__).resolve().parents[2]

ProposalKind = Literal["activate_kill_switch"]

#: The complete set of things an agent is allowed to ask for. Adding to this is
#: a deliberate act, not a configuration change.
ALLOWED_KINDS: tuple[str, ...] = ("activate_kill_switch",)

VALID_ASSETS: tuple[str, ...] = ("BTC", "ETH")

MAX_PENDING = 20
MAX_REASON_CHARS = 2000
MAX_EVIDENCE_ITEMS = 10
MAX_EVIDENCE_CHARS = 500

#: Attribution prefixes an approver may not use. This is a tripwire against an
#: automated self-approval, not a security boundary: anyone who can run the
#: approve CLI can type a name. The real control is that approving is a separate,
#: deliberate human command that no agent tool can reach.
RESERVED_APPROVER_PREFIXES = ("agent", "model", "llm", "claude", "gpt", "auto", "system")


class ProposalError(ValueError):
    """A proposal or approval that must not be acted on."""


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Proposal:
    """A request the agent wrote. Carries no authority on its own."""

    id: str
    kind: str
    asset: str
    reason: str
    evidence: list[str] = field(default_factory=list)
    created_at: str = ""
    model: str = ""
    status: str = "pending"  # pending | approved | rejected

    def summary(self) -> str:
        return f"{self.id}  {self.kind}  {self.asset}  {self.status}  {self.reason[:70]}"


@dataclass(frozen=True)
class Approval:
    """A human's decision on one proposal."""

    proposal_id: str
    approved: bool
    decided_by: str
    note: str = ""
    decided_at: str = ""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_new(kind: str, asset: str, reason: str, evidence: list[str]) -> tuple[str, list[str]]:
    if kind not in ALLOWED_KINDS:
        raise ProposalError(f"Unsupported proposal kind {kind!r}. Allowed: {ALLOWED_KINDS}.")
    if asset.upper() not in VALID_ASSETS:
        raise ProposalError(f"Unknown asset {asset!r}. Allowed: {VALID_ASSETS}.")

    cleaned_reason = (reason or "").strip()
    if not cleaned_reason:
        raise ProposalError("A proposal needs a reason.")
    if len(cleaned_reason) > MAX_REASON_CHARS:
        cleaned_reason = cleaned_reason[:MAX_REASON_CHARS] + " [truncated]"

    cleaned_evidence = [
        str(item).strip()[:MAX_EVIDENCE_CHARS]
        for item in (evidence or [])[:MAX_EVIDENCE_ITEMS]
        if str(item).strip()
    ]
    return cleaned_reason, cleaned_evidence


def _validate_approver(name: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned:
        raise ProposalError("An approval needs the name of the person making it.")
    if cleaned.lower().split(":")[0] in RESERVED_APPROVER_PREFIXES:
        raise ProposalError(
            f"{cleaned!r} is not a person. The approval gate exists so that a human name is "
            "on the decision."
        )
    return cleaned


# ---------------------------------------------------------------------------
# The queue
# ---------------------------------------------------------------------------


def queue_file() -> Path:
    override = os.getenv("AGENT_PROPOSALS_FILE")
    if override:
        return Path(override)
    return _REPO_ROOT / "data" / "state" / "agent_proposals.json"


def _read_all(path: Path | None = None) -> list[dict]:
    path = path or queue_file()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return raw if isinstance(raw, list) else []


def _write_all(records: list[dict], path: Path | None = None) -> None:
    """
    Replace the queue file atomically.

    The same temp-file-then-os.replace() pattern DecisionStore uses, and for
    the same reason: this file is the record of what was proposed and what was
    already decided. A partial write would leave a half-written JSON array that
    _read_all() cannot parse, and _read_all() answers an unparseable file with
    an empty list — so a crash mid-write would not look like corruption, it
    would look like an empty queue, and a proposal already applied could be
    enqueued and applied a second time.
    """
    path = path or queue_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".agent_proposals_tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _to_proposal(record: dict) -> Proposal:
    return Proposal(
        id=str(record.get("id", "")),
        kind=str(record.get("kind", "")),
        asset=str(record.get("asset", "")),
        reason=str(record.get("reason", "")),
        evidence=list(record.get("evidence", []) or []),
        created_at=str(record.get("created_at", "")),
        model=str(record.get("model", "")),
        status=str(record.get("status", "pending")),
    )


def enqueue(
    kind: str,
    asset: str,
    reason: str,
    evidence: list[str] | None = None,
    *,
    model: str = "",
    path: Path | None = None,
    now: datetime | None = None,
) -> Proposal:
    """Validate a request and record it as pending. Returns the stored proposal."""
    cleaned_reason, cleaned_evidence = _validate_new(kind, asset, reason, evidence or [])

    records = _read_all(path)
    if sum(1 for record in records if record.get("status") == "pending") >= MAX_PENDING:
        raise ProposalError(
            f"{MAX_PENDING} proposals are already waiting for a decision. "
            "Clear the queue before adding more."
        )

    proposal = Proposal(
        id=uuid.uuid4().hex[:12],
        kind=kind,
        asset=asset.upper(),
        reason=cleaned_reason,
        evidence=cleaned_evidence,
        created_at=(now or datetime.now(timezone.utc)).isoformat(),
        model=model,
        status="pending",
    )
    records.append(asdict(proposal))
    _write_all(records, path)
    return proposal


def load_all(path: Path | None = None) -> list[Proposal]:
    return [_to_proposal(record) for record in _read_all(path)]


def load_pending(path: Path | None = None) -> list[Proposal]:
    return [proposal for proposal in load_all(path) if proposal.status == "pending"]


def get(proposal_id: str, path: Path | None = None) -> Proposal | None:
    for proposal in load_all(path):
        if proposal.id == proposal_id:
            return proposal
    return None


def _set_status(
    proposal_id: str,
    status: str,
    decided_by: str,
    note: str,
    decided_at: str,
    path: Path | None = None,
) -> None:
    records = _read_all(path)
    for record in records:
        if record.get("id") == proposal_id:
            record["status"] = status
            record["decided_by"] = decided_by
            record["decided_note"] = note
            record["decided_at"] = decided_at
    _write_all(records, path)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def _require_still_pending(proposal: Proposal, path: Path | None) -> None:
    """
    Check the stored status, not the caller's copy.

    Proposal is frozen, so an object captured before a decision still says
    "pending" afterwards. Trusting it would let the same proposal be applied
    twice — appending a second entry to an append-only, audit-required log for
    one request — whether from a retry, a script holding the object, or two
    approvers who both loaded before either wrote.
    """
    stored = get(proposal.id, path)
    if stored is None:
        raise ProposalError(f"Proposal {proposal.id} is not in the queue. Refusing.")
    if stored.status != "pending":
        raise ProposalError(
            f"Proposal {proposal.id} is already {stored.status}. "
            "A decision is applied once and only once."
        )


def apply_approved(
    proposal: Proposal,
    approval: Approval,
    *,
    store: DecisionStore | None = None,
    path: Path | None = None,
    now: datetime | None = None,
) -> str:
    """
    Carry out an approved proposal. The only function here that writes state.

    Refuses unless the approval matches the proposal, says yes, names a person,
    and the proposal is still pending in the queue. Returns a line describing
    what was done.
    """
    if approval.proposal_id != proposal.id:
        raise ProposalError(
            f"Approval is for {approval.proposal_id!r}, not {proposal.id!r}. Refusing."
        )
    if not approval.approved:
        raise ProposalError("This approval is a rejection; there is nothing to apply.")
    if proposal.kind not in ALLOWED_KINDS:
        raise ProposalError(f"Unsupported proposal kind {proposal.kind!r}.")
    _require_still_pending(proposal, path)

    approver = _validate_approver(approval.decided_by)
    moment = now or datetime.now(timezone.utc)

    store = store or DecisionStore(asset=proposal.asset)
    store.set_kill_switch(True, set_by=f"human:{approver}", now=moment)
    store.log_approval(
        report_id=proposal.id,
        approved=True,
        approved_by=f"human:{approver}",
        note=f"agent proposal: {proposal.reason}"
        + (f" | approver note: {approval.note}" if approval.note else ""),
        now=moment,
    )
    store.save()

    _set_status(
        proposal.id,
        "approved",
        decided_by=approver,
        note=approval.note,
        decided_at=moment.isoformat(),
        path=path,
    )
    return (
        f"Kill switch activated for {proposal.asset} by {approver} "
        f"on agent proposal {proposal.id}. Hedging is suppressed until it is cleared."
    )


def reject(
    proposal: Proposal,
    approval: Approval,
    *,
    path: Path | None = None,
    now: datetime | None = None,
) -> str:
    """Record a rejection. Touches no decision state."""
    if approval.proposal_id != proposal.id:
        raise ProposalError(
            f"Rejection is for {approval.proposal_id!r}, not {proposal.id!r}. Refusing."
        )
    approver = _validate_approver(approval.decided_by)
    _require_still_pending(proposal, path)
    moment = now or datetime.now(timezone.utc)
    _set_status(
        proposal.id,
        "rejected",
        decided_by=approver,
        note=approval.note,
        decided_at=moment.isoformat(),
        path=path,
    )
    return f"Proposal {proposal.id} rejected by {approver}. No state was changed."
