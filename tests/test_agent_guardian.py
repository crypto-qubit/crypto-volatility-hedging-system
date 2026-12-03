"""
Tests for the guardian entry point and the approval CLI.

The guardian is the one agent that writes anything, so what it writes and what
it is told back both matter: a recorded proposal must halt nothing, and the
model's own reply must say so rather than implying it acted.
"""

from dataclasses import dataclass, field

import pytest

from src.agent import approve, guardian
from src.agent import proposals as pr
from src.decision.store import DecisionStore


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    name: str
    input: dict
    id: str = "toolu_1"
    type: str = "tool_use"


@dataclass
class FakeResponse:
    content: list
    stop_reason: str = "end_turn"


@dataclass
class FakeClient:
    responses: list
    received: list = field(default_factory=list)

    def __post_init__(self):
        self.messages = self

    def create(self, **kwargs):
        self.received.append(kwargs)
        if not self.responses:
            return FakeResponse([TextBlock("out of script")])
        return self.responses.pop(0)


@pytest.fixture
def queue(tmp_path, monkeypatch):
    path = tmp_path / "proposals.json"
    monkeypatch.setenv("AGENT_PROPOSALS_FILE", str(path))
    return path


def proposing_client(asset="BTC", reason="1H horizon missing", evidence=("missing_layers=1H",)):
    return FakeClient(
        [
            FakeResponse(
                [ToolUseBlock("get_signal_state", {"asset": asset}, id="a")],
                stop_reason="tool_use",
            ),
            FakeResponse(
                [
                    ToolUseBlock(
                        "propose_kill_switch",
                        {"asset": asset, "reason": reason, "evidence": list(evidence)},
                        id="b",
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeResponse([TextBlock("I raised a proposal and stopped.")]),
        ]
    )


# ---------------------------------------------------------------------------
# Raising a proposal
# ---------------------------------------------------------------------------


def test_the_guardian_records_a_proposal(queue):
    result = guardian.run_guardian(proposing_client(), "BTC", model="m", path=queue)

    assert result.proposed_halt is True
    assert len(result.proposals) == 1
    proposal = result.proposals[0]
    assert proposal.asset == "BTC"
    assert proposal.model == "m"
    assert proposal.status == "pending"
    assert pr.load_pending(queue)[0].id == proposal.id


def test_recording_a_proposal_halts_nothing(queue, tmp_path):
    store = DecisionStore(asset="BTC", state_dir=tmp_path / "state")
    guardian.run_guardian(proposing_client(), "BTC", model="m", path=queue)

    assert DecisionStore(asset="BTC", state_dir=tmp_path / "state").kill_switch is False
    assert store.kill_switch is False


def test_the_model_is_told_that_nothing_was_halted(queue):
    dispatch = guardian.make_dispatch("m", [], [], path=queue)
    reply = dispatch(
        "propose_kill_switch",
        {"asset": "BTC", "reason": "stale feed", "evidence": ["last bar is 9h old"]},
    )

    assert "Nothing has been halted" in reply
    assert "pending" in reply
    assert "person will approve or reject" in reply


def test_an_invalid_proposal_comes_back_as_text_not_an_exception(queue):
    refused: list[str] = []
    dispatch = guardian.make_dispatch("m", [], refused, path=queue)

    reply = dispatch("propose_kill_switch", {"asset": "DOGE", "reason": "why not"})

    assert "was not recorded" in reply
    assert refused and "Unknown asset" in refused[0]
    assert pr.load_pending(queue) == []


def test_a_guardian_run_that_proposes_nothing_is_a_normal_outcome(queue):
    client = FakeClient([FakeResponse([TextBlock("Everything checks out; no halt needed.")])])
    result = guardian.run_guardian(client, "BTC", model="m", path=queue)

    assert result.proposed_halt is False
    assert result.proposals == []
    assert pr.load_all(queue) == []
    assert "no halt needed" in result.text


def test_read_only_tools_still_work_for_the_guardian(queue):
    dispatch = guardian.make_dispatch("m", [], [], path=queue)
    assert "Regime" in dispatch("get_signal_state", {"asset": "BTC"})
    assert "outside the repository root" in dispatch("read_project_file", {"path": "../../etc/x"})


def test_the_guardian_tool_set_is_the_read_only_surface_plus_one():
    from src.agent import tools as read_only

    names = [tool["name"] for tool in guardian.GUARDIAN_TOOLS]
    assert set(read_only.TOOL_NAMES).issubset(names)
    assert names.count("propose_kill_switch") == 1
    assert len(names) == len(read_only.TOOL_NAMES) + 1


def test_the_propose_tool_requires_evidence():
    schema = guardian.PROPOSE_KILL_SWITCH_TOOL["input_schema"]
    assert set(schema["required"]) == {"asset", "reason", "evidence"}
    assert schema["properties"]["asset"]["enum"] == list(pr.VALID_ASSETS)
    assert "does NOT halt anything" in guardian.PROPOSE_KILL_SWITCH_TOOL["description"]


def test_the_prompt_tells_it_not_to_propose_when_unsure():
    assert "do not call the tool" in guardian.SYSTEM_PROMPT
    assert "limitations.md" in guardian.SYSTEM_PROMPT
    assert "not deciding whether to hedge" in guardian.SYSTEM_PROMPT


def test_main_refuses_without_an_api_key(monkeypatch, capsys):
    pytest.importorskip("anthropic", reason="anthropic is an optional extra")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert guardian.main(["--asset", "BTC"]) == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().out


def test_main_rejects_a_non_positive_round_budget(capsys):
    assert guardian.main(["--max-rounds", "0"]) == 2
    assert "--max-rounds must be at least 1" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The approval CLI
# ---------------------------------------------------------------------------


def test_listing_an_empty_queue_says_so(queue, capsys):
    assert approve.main(["--list"]) == 0
    assert "Nothing is waiting" in capsys.readouterr().out


def test_listing_shows_a_pending_proposal(queue, capsys):
    proposal = pr.enqueue("activate_kill_switch", "BTC", "stale feed", path=queue)
    assert approve.main(["--list"]) == 0

    out = capsys.readouterr().out
    assert proposal.id in out
    assert "stale feed" in out


def test_showing_a_proposal_spells_out_the_consequence(queue, capsys):
    proposal = pr.enqueue(
        "activate_kill_switch", "BTC", "stale feed", ["last bar 9h old"], path=queue
    )
    assert approve.main(["--show", proposal.id]) == 0

    out = capsys.readouterr().out
    assert "last bar 9h old" in out
    assert "suppresses every hedge decision" in out


def test_an_unknown_id_is_an_error(queue, capsys):
    assert approve.main(["--show", "nope"]) == 1
    assert "No proposal with id" in capsys.readouterr().out


def test_approving_requires_a_name(queue, capsys):
    proposal = pr.enqueue("activate_kill_switch", "BTC", "stale feed", path=queue)
    assert approve.main(["--approve", proposal.id]) == 2
    assert "--by is required" in capsys.readouterr().out
    assert pr.get(proposal.id, queue).status == "pending"


def test_approving_applies_it_and_says_how_to_undo(queue, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DECISION_STATE_DIR", str(tmp_path / "state"))
    proposal = pr.enqueue("activate_kill_switch", "BTC", "stale feed", path=queue)

    assert approve.main(["--approve", proposal.id, "--by", "A. Usim", "--note", "checked"]) == 0

    out = capsys.readouterr().out
    assert "Kill switch activated" in out
    assert "To undo" in out
    assert DecisionStore(asset="BTC", state_dir=tmp_path / "state").kill_switch is True
    assert pr.get(proposal.id, queue).status == "approved"


def test_rejecting_records_the_decision_and_changes_nothing(queue, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DECISION_STATE_DIR", str(tmp_path / "state"))
    proposal = pr.enqueue("activate_kill_switch", "BTC", "stale feed", path=queue)

    assert approve.main(["--reject", proposal.id, "--by", "A. Usim"]) == 0

    assert "No state was changed" in capsys.readouterr().out
    assert DecisionStore(asset="BTC", state_dir=tmp_path / "state").kill_switch is False
    assert pr.get(proposal.id, queue).status == "rejected"


def test_a_non_human_approver_is_refused_by_the_cli(queue, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DECISION_STATE_DIR", str(tmp_path / "state"))
    proposal = pr.enqueue("activate_kill_switch", "BTC", "stale feed", path=queue)

    assert approve.main(["--approve", proposal.id, "--by", "agent"]) == 1
    assert "not a person" in capsys.readouterr().out
    assert DecisionStore(asset="BTC", state_dir=tmp_path / "state").kill_switch is False


def test_approving_twice_is_refused_by_the_cli(queue, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DECISION_STATE_DIR", str(tmp_path / "state"))
    proposal = pr.enqueue("activate_kill_switch", "BTC", "stale feed", path=queue)
    approve.main(["--approve", proposal.id, "--by", "A. Usim"])
    capsys.readouterr()

    assert approve.main(["--approve", proposal.id, "--by", "A. Usim"]) == 1
    assert "already approved" in capsys.readouterr().out


def test_the_cli_requires_exactly_one_action(queue):
    with pytest.raises(SystemExit):
        approve.main([])


# ---------------------------------------------------------------------------
# Regression: one run must raise at most one proposal
# ---------------------------------------------------------------------------


def test_a_second_proposal_in_one_run_is_refused(queue):
    collected: list = []
    refused: list[str] = []
    dispatch = guardian.make_dispatch("m", collected, refused, path=queue)

    args = {"asset": "BTC", "reason": "stale feed", "evidence": ["9h old"]}
    first = dispatch("propose_kill_switch", args)
    second = dispatch("propose_kill_switch", args)

    assert "Recorded as proposal" in first
    assert "already recorded in this run" in second
    assert len(collected) == 1
    assert len(pr.load_pending(queue)) == 1
    assert refused and "One run raises at most one" in refused[0]


def test_a_model_that_keeps_proposing_does_not_fill_the_queue(queue):
    rounds = [
        FakeResponse(
            [
                ToolUseBlock(
                    "propose_kill_switch",
                    {"asset": "BTC", "reason": f"concern {i}", "evidence": ["x"]},
                    id=f"t{i}",
                )
            ],
            stop_reason="tool_use",
        )
        for i in range(6)
    ]
    rounds.append(FakeResponse([TextBlock("stopping")]))

    result = guardian.run_guardian(FakeClient(rounds), "BTC", model="m", path=queue)

    assert len(result.proposals) == 1
    assert len(pr.load_pending(queue)) == 1
    assert len(result.refused) == 5


# ---------------------------------------------------------------------------
# Regression: --show must not invite a decision that is already made
# ---------------------------------------------------------------------------


def test_show_on_a_decided_proposal_does_not_invite_approval(queue, capsys):
    proposal = pr.enqueue("activate_kill_switch", "BTC", "stale feed", path=queue)
    pr.reject(
        proposal,
        pr.Approval(proposal.id, False, "A. Usim"),
        path=queue,
    )

    approve.main(["--show", proposal.id])
    out = capsys.readouterr().out

    assert "already rejected; there is nothing left to decide" in out
    assert "Approving this activates" not in out


def test_show_on_a_pending_proposal_still_states_the_consequence(queue, capsys):
    proposal = pr.enqueue("activate_kill_switch", "BTC", "stale feed", path=queue)
    approve.main(["--show", proposal.id])
    assert "Approving this activates" in capsys.readouterr().out
