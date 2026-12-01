"""
Agent tools — the read-only surface the LLM is allowed to call.

Every tool returns a plain string, because that is what both the Anthropic and
the OpenAI tool-calling APIs feed back into the conversation. Tools read; they
never write state, place orders, or compute a hedge size. Sizing stays in
src/decision/policy_engine.py (see docs/agent.md, "Where the boundary is").

Two classes of tool
-------------------
Offline (always available)
    get_price_history, get_regime_triggers, get_signal_state,
    list_project_files, read_project_file
    These read the repo's own sample CSVs and run the repo's own estimators, so
    the agent is fully exercisable with no network and no exchange account.

Network (opt-in)
    get_funding_rates, get_option_chain, get_option_twap
    These call public Binance endpoints. They are DISABLED unless
    AGENT_ALLOW_NETWORK=1, so the default posture matches the rest of the
    repository: offline, deterministic, no credentials. When disabled they
    return an explanatory string rather than raising, so the model can carry on
    and say what it could not see.
"""

from __future__ import annotations

import json
import math
import os
import ssl
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.decision.directional_signal import classify_direction
from src.decision.signal_aggregator import SignalAggregator
from src.ingestion.loader import load_hourly_csv
from src.regime.risk_checks import detect_market_regime

_REPO_ROOT = Path(__file__).resolve().parents[2]

HOURS_PER_YEAR = 8760
NETWORK_ENV_VAR = "AGENT_ALLOW_NETWORK"
NETWORK_TIMEOUT_SECONDS = 10
REGIME_LOOKBACK_BARS = 6000  # hourly bars fed to detect_market_regime
REGIME_STRIDE_BARS = 24  # evaluate the regime once per day of hourly data
MAX_FILE_LINES = 400


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


def _data_dir() -> Path:
    """Sample-data directory, overridable with AGENT_DATA_DIR for tests."""
    override = os.getenv("AGENT_DATA_DIR")
    return Path(override) if override else _REPO_ROOT / "data" / "sample"


def _load_hourly(asset: str) -> pd.DataFrame | None:
    path = _data_dir() / f"{asset.lower()}_hourly.csv"
    if not path.exists():
        return None
    return load_hourly_csv(path, symbol=asset.upper())


def _missing_data_message(asset: str) -> str:
    return (
        f"No hourly data for {asset.upper()} at {_data_dir()}. "
        "Run `python -m scripts.generate_sample_data` first."
    )


# ---------------------------------------------------------------------------
# Network access (opt-in)
# ---------------------------------------------------------------------------


def network_enabled() -> bool:
    return os.getenv(NETWORK_ENV_VAR, "").strip().lower() in {"1", "true", "yes"}


def _network_disabled_message(tool: str) -> str:
    return (
        f"{tool} needs live exchange data, which is disabled. "
        f"Set {NETWORK_ENV_VAR}=1 to allow outbound calls to public Binance endpoints. "
        "The offline tools (get_price_history, get_regime_triggers, get_signal_state) "
        "still work and need no network."
    )


def _binance_get(url: str) -> object:
    """
    GET a public Binance endpoint.

    Uses a default verified TLS context: certificate and hostname checks stay
    ON. Returns {"error": ...} instead of raising so a failed fetch degrades the
    conversation rather than killing the process.
    """
    try:
        with urllib.request.urlopen(
            url, timeout=NETWORK_TIMEOUT_SECONDS, context=ssl.create_default_context()
        ) as response:
            return json.loads(response.read().decode())
    except Exception as exc:  # network, TLS, JSON — all handled the same way
        return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Offline tools
# ---------------------------------------------------------------------------


def get_price_history(asset: str = "BTC", days: int = 365) -> str:
    """Daily closes, log returns, and 30-day annualised vol from sample data."""
    df = _load_hourly(asset)
    if df is None:
        return _missing_data_message(asset)

    daily = df.set_index("timestamp")["close"].resample("1D").last().dropna()
    log_ret = np.log(daily / daily.shift(1)).dropna()
    ann_vol = log_ret.rolling(30).std() * math.sqrt(365) * 100

    table = (
        pd.DataFrame({"close": daily, "log_ret": log_ret, "ann_vol_30d": ann_vol})
        .dropna()
        .tail(days)
    )
    if table.empty:
        return f"Not enough {asset.upper()} history to compute a 30-day volatility."

    drawdown = ((table["close"] / table["close"].cummax()) - 1).min() * 100
    lines = [
        f"{asset.upper()} daily price history — {len(table)} days of sample data",
        f"Range        : {table.index[0].date()} -> {table.index[-1].date()}",
        f"Latest close : {table['close'].iloc[-1]:,.2f}",
        f"30d ann vol  : {table['ann_vol_30d'].iloc[-1]:.1f}%",
        f"Max drawdown : {drawdown:.1f}%",
        "",
        "Date         Close        LogRet   AnnVol30d",
    ]
    for ts, row in table.tail(30).iterrows():
        lines.append(
            f"{ts.date()}  {row['close']:>10,.2f}  {row['log_ret']:>+.4f}  "
            f"{row['ann_vol_30d']:>7.1f}%"
        )
    return "\n".join(lines)


def get_regime_triggers(asset: str = "BTC", days: int = 365) -> str:
    """
    Regime transition history from the repo's own classifier.

    Walks the hourly series one day at a time, calls
    src.regime.risk_checks.detect_market_regime on each trailing window, and
    reports only the bars where the regime label changed.
    """
    df = _load_hourly(asset)
    if df is None:
        return _missing_data_message(asset)

    closes = df["close"].astype(float).to_numpy()
    timestamps = df["timestamp"].to_numpy()
    if len(closes) <= REGIME_LOOKBACK_BARS:
        return (
            f"Need more than {REGIME_LOOKBACK_BARS} hourly bars to classify regimes; "
            f"{asset.upper()} sample has {len(closes)}."
        )

    cutoff = pd.Timestamp(timestamps[-1]) - timedelta(days=int(days))
    rows: list[dict] = []
    previous_regime: str | None = None

    for i in range(REGIME_LOOKBACK_BARS, len(closes), REGIME_STRIDE_BARS):
        ts = pd.Timestamp(timestamps[i])
        if ts < cutoff:
            continue
        window = closes[max(0, i - REGIME_LOOKBACK_BARS) : i + 1]
        log_returns = np.diff(np.log(window)).tolist()
        if len(log_returns) < 30:
            continue

        result = detect_market_regime(log_returns)
        if result["regime"] == previous_regime:
            continue

        reference = max(0, i - 5 * REGIME_STRIDE_BARS)
        pct_5d = float((closes[i] / closes[reference] - 1.0) * 100.0) if closes[reference] else 0.0
        rows.append(
            {
                "date": ts.strftime("%Y-%m-%d"),
                "from": previous_regime,
                "to": result["regime"],
                "vol_ratio": result["vol_ratio"],
                "ann_vol": result["recent_vol"] * math.sqrt(HOURS_PER_YEAR) * 100,
                "direction": classify_direction(pct_5d),
                "confidence": result["confidence"],
            }
        )
        previous_regime = result["regime"]

    if not rows:
        return f"No {asset.upper()} regime changes in the last {days} days of sample data."

    lines = [
        f"{asset.upper()} regime transitions — last {days} days, {len(rows)} changes",
        "",
        f"{'Date':<12} {'Transition':<24} {'VolRatio':>9} {'AnnVol':>8} "
        f"{'Direction':>10} {'Conf':>6}",
    ]
    for row in rows:
        transition = f"{row['from']} -> {row['to']}" if row["from"] else f"start: {row['to']}"
        lines.append(
            f"{row['date']:<12} {transition:<24} {row['vol_ratio']:>9.3f} "
            f"{row['ann_vol']:>7.1f}% {row['direction']:>10} {row['confidence']:>6.2f}"
        )

    elevated = [r for r in rows if r["to"] in {"stress", "high_vol"}]
    lines.append(f"\nstress / high_vol entries ({len(elevated)}):")
    for row in elevated:
        lines.append(
            f"  {row['date']}  {row['to']}  vol_ratio={row['vol_ratio']:.3f}  "
            f"{row['direction']}  conf={row['confidence']:.2f}"
        )
    return "\n".join(lines)


def get_signal_state(asset: str = "BTC") -> str:
    """
    Current multi-horizon signal state, exactly as the decision layer sees it.

    This is the tool that keeps the agent and the deterministic pipeline talking
    about the same numbers: it runs the same SignalAggregator that
    src/decision/runner.py feeds into the policy engine.
    """
    df = _load_hourly(asset)
    if df is None:
        return _missing_data_message(asset)

    close = df.set_index("timestamp")["close"]
    returns_1h = np.log(close).diff().dropna().tail(200).tolist()
    returns_1d = np.log(close.resample("1D").last().dropna()).diff().dropna().tail(120).tolist()
    returns_1w = np.log(close.resample("1W").last().dropna()).diff().dropna().tail(60).tolist()

    state = SignalAggregator().compute(
        asset=asset.upper(),
        returns_1h=returns_1h,
        returns_1d=returns_1d,
        returns_1w=returns_1w,
    )

    lines = [
        f"{state.asset} signal state at {state.timestamp:%Y-%m-%d %H:%M} UTC",
        f"Regime        : {state.regime}",
        f"Dual trigger  : {state.dual_trigger}  (True only when the regime is 'stress')",
        f"Confidence    : {state.confidence:.2f}",
        f"Missing layers: {', '.join(state.missing_layers) if state.missing_layers else 'none'}",
        "",
        f"{'Horizon':<8} {'EWMA z':>9} {'NaiveVol':>10} {'z hit':>7} {'naive hit':>10} {'bars':>6}",
    ]
    for layer in (state.layer_a, state.layer_b, state.layer_c):
        z = f"{layer.ewma_zscore:+.2f}" if layer.ewma_zscore is not None else "n/a"
        vol = (
            f"{layer.naive_vol_annualized * 100:.1f}%"
            if layer.naive_vol_annualized is not None
            else "n/a"
        )
        lines.append(
            f"{layer.horizon:<8} {z:>9} {vol:>10} {str(layer.ewma_threshold_hit):>7} "
            f"{str(layer.naive_threshold_hit):>10} {layer.n_bars:>6}"
        )
    lines.append(
        "\nLayer A/B/C are observability only — the trigger is the regime label, "
        "see src/decision/signal_aggregator.py."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Network tools (opt-in)
# ---------------------------------------------------------------------------


def get_funding_rates(symbol: str = "BTCUSDT", days: int = 30) -> str:
    """Historical 8-hour perpetual funding rates — the carry cost of a short."""
    if not network_enabled():
        return _network_disabled_message("get_funding_rates")

    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    data = _binance_get(
        "https://fapi.binance.com/fapi/v1/fundingRate"
        f"?symbol={symbol.upper()}&startTime={start_ms}&limit=1000"
    )
    if isinstance(data, dict) and "error" in data:
        return f"Could not fetch funding rates: {data['error']}"
    if not data:
        return f"No funding-rate history returned for {symbol.upper()}."

    rates = [float(row["fundingRate"]) * 100 for row in data]
    average = sum(rates) / len(rates)
    lines = [
        f"{symbol.upper()} perpetual funding — last {days} days, {len(rates)} payments (8h)",
        f"Average : {average:+.4f}% per 8h  ({average * 3 * 365:+.1f}% annualised)",
        f"Max     : {max(rates):+.4f}%",
        f"Min     : {min(rates):+.4f}%",
        f"Positive (longs pay shorts): {sum(1 for r in rates if r > 0)} / {len(rates)}",
        "",
        "Last 10 payments:",
    ]
    for row, rate in list(zip(data, rates))[-10:]:
        stamp = datetime.fromtimestamp(row["fundingTime"] / 1000, tz=timezone.utc)
        lines.append(f"  {stamp:%Y-%m-%d %H:%M}  {rate:+.5f}%")
    return "\n".join(lines)


def get_option_chain(asset: str = "BTC") -> str:
    """Live put/call chain with bid, ask, and implied vol."""
    if not network_enabled():
        return _network_disabled_message("get_option_chain")

    data = _binance_get(f"https://eapi.binance.com/eapi/v1/ticker?underlying={asset.upper()}USDT")
    if isinstance(data, dict) and "error" in data:
        return f"Could not fetch the option chain: {data['error']}"
    if not data:
        return f"No option data returned for {asset.upper()}."

    puts = [row for row in data if str(row.get("symbol", "")).endswith("-P")]
    calls = [row for row in data if str(row.get("symbol", "")).endswith("-C")]
    puts.sort(key=lambda row: float(row.get("strikePrice", 0)), reverse=True)

    lines = [
        f"{asset.upper()} option chain — {len(puts)} puts, {len(calls)} calls",
        "Puts, strike descending (nearest the money first):",
        f"{'Symbol':<28} {'Strike':>10} {'Last':>10} {'Bid':>10} {'Ask':>10} {'IV':>8}",
    ]
    for row in puts[:20]:
        lines.append(
            f"{str(row.get('symbol', '')):<28} "
            f"{float(row.get('strikePrice', 0)):>10,.0f} "
            f"{float(row.get('lastPrice', 0)):>10,.4f} "
            f"{float(row.get('bidPrice', 0)):>10,.4f} "
            f"{float(row.get('askPrice', 0)):>10,.4f} "
            f"{float(row.get('impliedVolatility', 0)) * 100:>7.1f}%"
        )
    return "\n".join(lines)


def get_option_twap(symbol: str, hours: int = 1) -> str:
    """
    30-minute TWAP for one option symbol.

    Entry cost is modelled on traded prices, not the mark price — see
    docs/limitations.md on what this repository does and does not establish
    about execution.
    """
    if not network_enabled():
        return _network_disabled_message("get_option_twap")

    bars = max(1, hours * 2)
    data = _binance_get(
        f"https://eapi.binance.com/eapi/v1/klines?symbol={symbol}&interval=30m&limit={bars}"
    )
    if isinstance(data, dict) and "error" in data:
        return f"Could not fetch option klines: {data['error']}"
    if not data:
        return f"No kline data for {symbol}."

    closes = [float(bar[4]) for bar in data if float(bar[4]) > 0]
    if not closes:
        return f"No non-zero closes for {symbol}."

    lines = [
        f"{symbol} — {len(closes)}-bar TWAP over the last {hours}h of 30m bars",
        f"TWAP   : {sum(closes) / len(closes):.6f}",
        f"Latest : {closes[-1]:.6f}",
        f"High   : {max(closes):.6f}",
        f"Low    : {min(closes):.6f}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Repository reading
# ---------------------------------------------------------------------------

_FORBIDDEN_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"}
_FORBIDDEN_PREFIXES = ("data/state/",)


def _is_forbidden(relative: Path) -> bool:
    """Deny directories, dotfiles, secrets, and runtime state."""
    if any(part in _FORBIDDEN_DIRS for part in relative.parts):
        return True
    name = relative.name
    if name.startswith(".env") or name == ".secrets.baseline":
        return True
    if "credential" in name.lower() or "secret" in name.lower():
        return True
    posix = relative.as_posix()
    return posix.startswith(_FORBIDDEN_PREFIXES)


def read_project_file(path: str) -> str:
    """
    Read one repository file by relative path.

    The path is resolved and then checked to be inside the repository root, so
    '../' and absolute paths are rejected rather than followed.
    """
    if not path:
        return "Error: no path given."

    candidate = (_REPO_ROOT / path).resolve()
    try:
        relative = candidate.relative_to(_REPO_ROOT)
    except ValueError:
        return f"Error: '{path}' is outside the repository root."
    if _is_forbidden(relative):
        return f"Error: '{path}' is not readable by the agent."
    if not candidate.is_file():
        return f"Error: '{path}' is not a file."

    try:
        lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"Error reading '{path}': {exc}"

    if len(lines) > MAX_FILE_LINES:
        head = "\n".join(lines[:MAX_FILE_LINES])
        return f"{head}\n\n[truncated — first {MAX_FILE_LINES} of {len(lines)} lines]"
    return "\n".join(lines)


def list_project_files() -> str:
    """List every file the agent is allowed to read."""
    paths = []
    for found in sorted(_REPO_ROOT.rglob("*")):
        if not found.is_file():
            continue
        relative = found.relative_to(_REPO_ROOT)
        if not _is_forbidden(relative):
            paths.append(relative.as_posix())
    return "\n".join(paths) if paths else "No readable files found."


# ---------------------------------------------------------------------------
# Tool schemas and dispatch
# ---------------------------------------------------------------------------

_ASSET_PROPERTY = {
    "type": "string",
    "enum": ["BTC", "ETH"],
    "description": "Underlying asset.",
}

TOOLS: list[dict] = [
    {
        "name": "get_signal_state",
        "description": (
            "Current multi-horizon signal state from the deterministic pipeline: regime label, "
            "dual trigger, confidence, and the per-horizon EWMA/naive observability numbers. "
            "Start here — this is what the decision engine itself sees."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"asset": _ASSET_PROPERTY},
            "required": ["asset"],
        },
    },
    {
        "name": "get_price_history",
        "description": (
            "Daily closes, log returns, 30-day annualised volatility, and max drawdown for BTC "
            "or ETH from the repository's sample data. Use it to reason about price behaviour."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "asset": _ASSET_PROPERTY,
                "days": {
                    "type": "integer",
                    "default": 365,
                    "description": "Calendar days to look back.",
                },
            },
            "required": ["asset"],
        },
    },
    {
        "name": "get_regime_triggers",
        "description": (
            "Every regime transition in the sample period, with vol ratio, annualised vol, "
            "5-day direction, and confidence. Use it to find when stress or high_vol fired "
            "historically and what the market was doing at the time."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "asset": _ASSET_PROPERTY,
                "days": {"type": "integer", "default": 365, "description": "Days to scan."},
            },
            "required": ["asset"],
        },
    },
    {
        "name": "get_funding_rates",
        "description": (
            "Historical 8-hour funding rates for a perpetual future — the carry cost of holding "
            "a short. Needs live exchange data; returns an explanation when that is disabled."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "default": "BTCUSDT",
                    "description": "Perpetual symbol, e.g. BTCUSDT or ETHUSDT.",
                },
                "days": {"type": "integer", "default": 30, "description": "Days of history."},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_option_chain",
        "description": (
            "Live option chain (strikes, bid, ask, implied vol) for BTC or ETH. Needs live "
            "exchange data; returns an explanation when that is disabled."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"asset": _ASSET_PROPERTY},
            "required": ["asset"],
        },
    },
    {
        "name": "get_option_twap",
        "description": (
            "30-minute TWAP of traded prices for one option symbol, e.g. BTC-250530-95000-P. "
            "Needs live exchange data; returns an explanation when that is disabled."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Option symbol."},
                "hours": {"type": "integer", "default": 1, "description": "Hours to average."},
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "list_project_files",
        "description": "List the repository files the agent may read. Use it before reading one.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_project_file",
        "description": (
            "Read a repository file by relative path, e.g. 'src/decision/policy_engine.py'. "
            "Files over 400 lines are truncated. Secrets, runtime state, and anything outside "
            "the repository root are refused."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the repo root."}
            },
            "required": ["path"],
        },
    },
]

_DISPATCH = {
    "get_signal_state": lambda args: get_signal_state(asset=args.get("asset", "BTC")),
    "get_price_history": lambda args: get_price_history(
        asset=args.get("asset", "BTC"), days=int(args.get("days", 365))
    ),
    "get_regime_triggers": lambda args: get_regime_triggers(
        asset=args.get("asset", "BTC"), days=int(args.get("days", 365))
    ),
    "get_funding_rates": lambda args: get_funding_rates(
        symbol=args.get("symbol", "BTCUSDT"), days=int(args.get("days", 30))
    ),
    "get_option_chain": lambda args: get_option_chain(asset=args.get("asset", "BTC")),
    "get_option_twap": lambda args: get_option_twap(
        symbol=args.get("symbol", ""), hours=int(args.get("hours", 1))
    ),
    "list_project_files": lambda args: list_project_files(),
    "read_project_file": lambda args: read_project_file(args.get("path", "")),
}

TOOL_NAMES = tuple(tool["name"] for tool in TOOLS)


def dispatch_tool(name: str, arguments: dict | None = None) -> str:
    """
    Run one tool by name and return its string output.

    Unknown names and bad arguments come back as strings too: a tool failure is
    a conversation turn the model can recover from, not an exception that ends
    the session.
    """
    handler = _DISPATCH.get(name)
    if handler is None:
        return f"Unknown tool: {name}. Available: {', '.join(TOOL_NAMES)}."
    try:
        return handler(arguments or {})
    except Exception as exc:
        return f"Tool '{name}' failed: {type(exc).__name__}: {exc}"
