"""
The human side of the gate.

    python -m src.agent.approve --list
    python -m src.agent.approve --show 4f2a9c1b8e03
    python -m src.agent.approve --approve 4f2a9c1b8e03 --by "A. Usim" --note "confirmed stale feed"
    python -m src.agent.approve --reject 4f2a9c1b8e03 --by "A. Usim"

This is the only way a proposal becomes an action. It is a person's command, run
deliberately, with their name as a required argument — there is no default
approver and no --yes-to-all. Approving prints exactly what changed and how to
undo it.

Nothing in this module is reachable from an agent: no tool wraps it, and the
guardian's dispatch has no path to it.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from src.agent.proposals import (
    Approval,
    Proposal,
    ProposalError,
    apply_approved,
    get,
    load_all,
    load_pending,
    queue_file,
    reject,
)


def _print_list() -> int:
    pending = load_pending()
    if not pending:
        total = len(load_all())
        print(f"Nothing is waiting for a decision. ({total} proposal(s) on record.)")
        print(f"Queue: {queue_file()}")
        return 0

    print(f"{len(pending)} proposal(s) waiting:\n")
    for proposal in pending:
        print(f"  {proposal.id}  {proposal.asset}  {proposal.kind}")
        print(f"      raised {proposal.created_at} by {proposal.model or 'unknown model'}")
        print(f"      {proposal.reason[:100]}")
        print()
    print("Inspect one with --show <id>, then --approve <id> --by <your name>.")
    return 0


def _print_one(proposal: Proposal) -> int:
    print(f"Proposal {proposal.id}")
    print(f"  kind     : {proposal.kind}")
    print(f"  asset    : {proposal.asset}")
    print(f"  status   : {proposal.status}")
    print(f"  raised   : {proposal.created_at}")
    print(f"  model    : {proposal.model or 'unknown'}")
    print(f"\n  reason   : {proposal.reason}")
    if proposal.evidence:
        print("\n  evidence :")
        for item in proposal.evidence:
            print(f"    - {item}")
    if proposal.status == "pending":
        print(
            "\nApproving this activates the kill switch for "
            f"{proposal.asset}, which suppresses every hedge decision for that asset "
            "until a person clears it via POST /decision/review/clear or the store API."
        )
    else:
        print(f"\nThis proposal was already {proposal.status}; there is nothing left to decide.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review and decide on agent proposals.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="List proposals awaiting a decision.")
    action.add_argument("--show", metavar="ID", help="Show one proposal in full.")
    action.add_argument("--approve", metavar="ID", help="Approve and carry out one proposal.")
    action.add_argument("--reject", metavar="ID", help="Reject one proposal, changing no state.")
    parser.add_argument("--by", default=None, help="Your name. Required to approve or reject.")
    parser.add_argument("--note", default="", help="Optional note recorded with the decision.")
    args = parser.parse_args(argv)

    if args.list:
        return _print_list()

    proposal_id = args.show or args.approve or args.reject
    proposal = get(proposal_id)
    if proposal is None:
        print(f"No proposal with id {proposal_id!r}. Try --list.")
        return 1

    if args.show:
        return _print_one(proposal)

    if not args.by:
        print("--by is required: the decision is recorded under your name.")
        return 2

    approval = Approval(
        proposal_id=proposal.id,
        approved=bool(args.approve),
        decided_by=args.by,
        note=args.note,
        decided_at=datetime.now(timezone.utc).isoformat(),
    )

    try:
        if args.approve:
            print(apply_approved(proposal, approval))
            print(
                "\nTo undo: clear the kill switch via POST /decision/kill-switch {active: false}."
            )
        else:
            print(reject(proposal, approval))
    except ProposalError as exc:
        print(f"Refused: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
