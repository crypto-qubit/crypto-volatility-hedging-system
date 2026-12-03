"""
Tests for the agent tool surface.

These cover the parts that must hold regardless of which model is driving:
the schemas are dispatchable, the repository reader cannot be talked out of
its sandbox, and the network tools stay off until explicitly enabled.
"""

import json

import pytest

from src.agent import tools

# ---------------------------------------------------------------------------
# Schemas and dispatch
# ---------------------------------------------------------------------------


def test_every_declared_tool_is_dispatchable():
    for tool in tools.TOOLS:
        assert tool["name"] in tools._DISPATCH, f"{tool['name']} has a schema but no handler"
    assert set(tools._DISPATCH) == set(tools.TOOL_NAMES)


def test_tool_schemas_are_well_formed():
    for tool in tools.TOOLS:
        assert tool["description"].strip()
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        for required in schema["required"]:
            assert required in schema["properties"], f"{tool['name']}: {required} not declared"
        json.dumps(tool)  # must survive serialisation to the API


def test_tool_names_are_unique():
    assert len(tools.TOOL_NAMES) == len(set(tools.TOOL_NAMES))


def test_unknown_tool_returns_a_message_rather_than_raising():
    result = tools.dispatch_tool("get_me_a_coffee", {})
    assert "Unknown tool" in result


def test_bad_arguments_are_reported_as_text():
    result = tools.dispatch_tool("get_price_history", {"asset": "BTC", "days": "many"})
    assert result.startswith("Tool 'get_price_history' failed")


# ---------------------------------------------------------------------------
# Repository reader sandbox
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "../../../etc/passwd",
        "/etc/passwd",
        "src/../../outside.txt",
    ],
)
def test_read_project_file_refuses_paths_outside_the_repo(path):
    assert "outside the repository root" in tools.read_project_file(path)


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.example",
        ".secrets.baseline",
        "data/state/decision_state.json",
        ".git/config",
    ],
)
def test_read_project_file_refuses_secrets_and_runtime_state(path):
    assert "not readable by the agent" in tools.read_project_file(path)


def test_read_project_file_reads_a_source_file():
    content = tools.read_project_file("src/decision/directional_signal.py")
    assert "def classify_direction" in content


def test_read_project_file_truncates_long_files():
    long_file = "src/decision/policy_engine.py"
    raw = (tools._REPO_ROOT / long_file).read_text(encoding="utf-8").splitlines()
    result = tools.read_project_file(long_file)
    if len(raw) > tools.MAX_FILE_LINES:
        assert "[truncated" in result
    assert len(result.splitlines()) <= tools.MAX_FILE_LINES + 3


def test_read_project_file_rejects_empty_path():
    assert "no path given" in tools.read_project_file("")


def test_list_project_files_excludes_forbidden_paths():
    listing = tools.list_project_files().splitlines()
    assert "src/agent/tools.py" in listing
    assert not any(path.startswith(".git/") for path in listing)
    assert not any(path.startswith("data/state/") for path in listing)
    assert not any(path.endswith(".env") for path in listing)


# ---------------------------------------------------------------------------
# Network gate
# ---------------------------------------------------------------------------


def test_network_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv(tools.NETWORK_ENV_VAR, raising=False)
    assert tools.network_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "YES"])
def test_network_flag_accepts_truthy_spellings(monkeypatch, value):
    monkeypatch.setenv(tools.NETWORK_ENV_VAR, value)
    assert tools.network_enabled() is True


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_funding_rates", {"symbol": "BTCUSDT"}),
        ("get_option_chain", {"asset": "BTC"}),
        ("get_option_twap", {"symbol": "BTC-250530-95000-P"}),
    ],
)
def test_network_tools_explain_themselves_when_disabled(monkeypatch, name, arguments):
    monkeypatch.delenv(tools.NETWORK_ENV_VAR, raising=False)
    result = tools.dispatch_tool(name, arguments)
    assert tools.NETWORK_ENV_VAR in result
    assert "disabled" in result


def test_network_tools_never_called_by_offline_tools(monkeypatch):
    """The offline tools must not touch _binance_get even indirectly."""

    def explode(url):  # pragma: no cover - must never run
        raise AssertionError(f"offline tool attempted a network call: {url}")

    monkeypatch.setattr(tools, "_binance_get", explode)
    assert tools.dispatch_tool("get_signal_state", {"asset": "BTC"})
    assert tools.dispatch_tool("get_price_history", {"asset": "BTC", "days": 5})
    assert tools.dispatch_tool("list_project_files")


# ---------------------------------------------------------------------------
# Offline tools against the shipped sample data
# ---------------------------------------------------------------------------


def test_get_signal_state_reports_the_pipeline_regime():
    result = tools.dispatch_tool("get_signal_state", {"asset": "BTC"})
    assert "signal state" in result
    assert "Regime" in result
    assert "Dual trigger" in result


def test_get_price_history_includes_volatility_and_drawdown():
    result = tools.dispatch_tool("get_price_history", {"asset": "BTC", "days": 10})
    assert "30d ann vol" in result
    assert "Max drawdown" in result


def test_get_regime_triggers_lists_transitions():
    result = tools.dispatch_tool("get_regime_triggers", {"asset": "BTC", "days": 400})
    assert "regime transitions" in result or "No BTC regime changes" in result


def test_missing_data_is_explained_not_raised(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path))
    result = tools.dispatch_tool("get_price_history", {"asset": "BTC"})
    assert "No hourly data" in result
    assert "generate_sample_data" in result
