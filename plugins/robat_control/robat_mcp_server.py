"""ROBAT Control MCP Server.

Reads and writes the trading bot's own console API (the ROBAT service on the
loopback interface). Every response is wrapped in the standard market-data
envelope (see mcp_servers/AGENT_CONTRACT.md): `data` is the one payload key,
`count` says how many records it holds, `source` names the upstream.
"""

from __future__ import annotations

try:
    from _bootstrap import MCPServer  # script launch: this bundle is sys.path[0]
except ModuleNotFoundError:  # imported as a package module (tests)
    from mcp_servers._bootstrap import MCPServer

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from mcp_servers._envelope import make_error, make_response
from mcp_servers._schemas import ANY, OBJECT, RECORDS, STR, envelope_schema, output_model

SOURCE = "robat"
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
_TIMEOUT_SECONDS = 30.0

mcp = MCPServer("RobatControlMCP")

# The bot's list endpoints answer with a pagination envelope, not a bare array:
# {page, page_size, total_count, total_pages, items}. Declaring RECORDS made the
# SDK reject every list call, so the page shape is declared once instead.
PAGE = {
    "type": "object",
    "properties": {
        "page": {"type": "integer"},
        "page_size": {"type": "integer"},
        "total_count": {"type": "integer"},
        "total_pages": {"type": "integer"},
        "items": {"type": "array", "items": {"type": "object"}},
    },
}



# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


def _base_url() -> str:
    """Console API root; the loopback service unless the host says otherwise."""
    return (os.getenv("ROBAT_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def _token() -> str | None:
    """The X-Token shared secret, straight from the host environment."""
    value = (os.getenv("ROBAT_API_TOKEN") or "").strip()
    return value or None


def _safe_detail(action: str, exc: Exception) -> str:
    """Sanitized failure text — never the raw exception, which can carry the URL."""
    return f"{action} failed: {type(exc).__name__}"


def _call(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One request to the console API, returned as ``(ok, payload)``-free envelope data.

    Returns either the decoded JSON body or an error envelope; callers pass the
    result straight through so a failure never raises into the agent.
    """
    token = _token()
    if token is None:
        return make_error(
            "client_unavailable",
            "ROBAT_API_TOKEN is not set in the host environment; the console API "
            "needs it as the X-Token header.",
        )

    url = f"{_base_url()}{path}"
    if params:
        clean = {k: v for k, v in params.items() if v is not None}
        if clean:
            url = f"{url}?{urllib.parse.urlencode(clean)}"

    data = None
    headers = {"X-Token": token, "Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = _read_error_detail(exc)
        code = {401: "auth_failed", 403: "auth_failed", 404: "not_found", 429: "rate_limited"}.get(
            exc.code, "invalid_argument" if 400 <= exc.code < 500 else "upstream_error"
        )
        return make_error(code, detail, status=exc.code)
    except urllib.error.URLError as exc:
        return make_error(
            "client_unavailable",
            f"console API unreachable at {_base_url()}: {type(exc.reason).__name__}",
        )
    except Exception as exc:  # noqa: BLE001
        return make_error("upstream_error", _safe_detail("Console request", exc))

    if not raw.strip():
        return make_response(None, source=SOURCE, count=0)
    try:
        return {"_body": json.loads(raw)}
    except json.JSONDecodeError:
        return {"_body": raw}


def _read_error_detail(exc: urllib.error.HTTPError) -> str:
    """FastAPI's own detail string when it sent one, else a bare status line."""
    try:
        payload = json.loads(exc.read().decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        return f"console API returned HTTP {exc.code}"
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str) and detail.strip():
        return detail
    if isinstance(detail, list):
        return f"request rejected: HTTP {exc.code}"
    return f"console API returned HTTP {exc.code}"


def _envelope(
    result: dict[str, Any],
    *,
    count: int | None = None,
    **echo: Any,
) -> dict[str, Any]:
    """Turn ``_call``'s transport result into the published success envelope."""
    if "error" in result and "_body" not in result:
        return result
    payload = result.get("_body")
    if isinstance(payload, list):
        return make_response(payload, source=SOURCE, count=len(payload) if count is None else count, **echo)
    if isinstance(payload, dict):
        records = payload.get("items")
        if isinstance(records, list) and count is None:
            count = len(records)
        return make_response(payload, source=SOURCE, count=count if count is not None else 1, **echo)
    return make_response(payload, source=SOURCE, count=count if count is not None else 0, **echo)


# ---------------------------------------------------------------------------
# Read tools
# ---------------------------------------------------------------------------

_OUT_ACTIVE_POSITIONS = output_model("RobatActivePositions", envelope_schema(PAGE))


@mcp.tool()
def list_active_positions(page: int = 1, page_size: int = 20) -> _OUT_ACTIVE_POSITIONS:
    """Open positions the bot is tracking right now, one record per trade state.
    Use before answering anything about current exposure, stops, or target levels.

    Args:
        page: 1-based page number.
        page_size: Records per page, 1-50.

    Returns:
        dict: {count, data, page, total_count, source}. data is {page, page_size,
        total_count, total_pages, items}; each item is a trade summary carrying
        symbol, side, trader_id, entry and stop prices, take-profit levels, state
        and the lot ledger. On error: {error, detail}.
    """
    result = _call("GET", "/api/positions/active", params={"page": page, "page_size": page_size})
    if "error" in result:
        return result
    body = result.get("_body") or {}
    return _envelope(
        result,
        total_count=body.get("total_count") if isinstance(body, dict) else None,
        page=body.get("page") if isinstance(body, dict) else page,
    )


_OUT_CLOSED_POSITIONS = output_model("RobatClosedPositions", envelope_schema(PAGE))


@mcp.tool()
def list_closed_positions(
    page: int = 1,
    page_size: int = 20,
    trading_day: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> _OUT_CLOSED_POSITIONS:
    """Closed trades, newest first — the record for realised P&L and win-rate work.
    Filter by one trading day or by an inclusive date range, not both.

    Args:
        page: 1-based page number.
        page_size: Records per page, 1-50.
        trading_day: Single day, "YYYY-MM-DD".
        date_from: Range start, "YYYY-MM-DD".
        date_to: Range end, "YYYY-MM-DD".

    Returns:
        dict: {count, data, page, total_count, source}. data is {page, page_size,
        total_count, total_pages, items}; each item is a closed trade with exit
        price, realised P&L, and the closing reason. On error: {error, detail}.
    """
    result = _call(
        "GET",
        "/api/positions/closed",
        params={
            "page": page,
            "page_size": page_size,
            "trading_day": trading_day,
            "date_from": date_from,
            "date_to": date_to,
        },
    )
    if "error" in result:
        return result
    body = result.get("_body") or {}
    return _envelope(
        result,
        total_count=body.get("total_count") if isinstance(body, dict) else None,
        page=body.get("page") if isinstance(body, dict) else page,
    )


_OUT_POSITION_DETAIL = output_model("RobatPositionDetail", envelope_schema(OBJECT))


@mcp.tool()
def get_position_detail(position_key: str) -> _OUT_POSITION_DETAIL:
    """Full ledger for one position: every lot, entry fill, stop, and TP tier.
    Use when a summary is not enough — e.g. to explain how quantity was built.

    Args:
        position_key: The position or trade key from list_active_positions.

    Returns:
        dict: {count, data, source}. data is the position record: trade state,
        lot ledger, entry plan, stop and take-profit book, execution history.
        On error: {error, detail} with not_found for an unknown key.
    """
    result = _call("GET", f"/api/positions/{urllib.parse.quote(position_key, safe='')}/detail")
    return _envelope(result)


_OUT_OPEN_ORDERS = output_model("RobatOpenOrders", envelope_schema(PAGE))


@mcp.tool()
def list_open_orders(symbol: str | None = None, page: int = 1, page_size: int = 20) -> _OUT_OPEN_ORDERS:
    """Live orders across accounts. Check every page before assessing protection.

    Args:
        symbol: Compatibility hint. Filter the returned rows locally.
        page: 1-based page number.
        page_size: Records per page, 1-50.

    Returns:
        dict: {count, data, source}. data holds page, total_count, total_pages and
        items with symbol, side, trader_id, role, price, quantity and order IDs. On error:
        {error, detail}.
    """
    return _envelope(_call("GET", "/api/orders/open", params={"symbol": symbol, "page": page, "page_size": page_size}))


_OUT_ORDER_HISTORY = output_model("RobatOrderHistory", envelope_schema(PAGE))


@mcp.tool()
def list_order_history(
    page: int = 1,
    page_size: int = 20,
    symbol: str | None = None,
) -> _OUT_ORDER_HISTORY:
    """Past orders, newest first. Use for a fill timeline or to prove an order went out.

    Args:
        page: 1-based page number.
        page_size: Records per page, 1-50.
        symbol: Exchange symbol like "BTCUSDT"; omit for every symbol.

    Returns:
        dict: {count, data, source}. data is a list of historical order records
        with status, filled quantity, average price and timestamps. On error:
        {error, detail}.
    """
    result = _call(
        "GET",
        "/api/orders/history",
        params={"page": page, "page_size": page_size, "symbol": symbol},
    )
    return _envelope(result)


_OUT_FILLS = output_model("RobatFills", envelope_schema(PAGE))


@mcp.tool()
def list_fills(
    page: int = 1,
    page_size: int = 20,
    symbol: str | None = None,
    trader_id: str | None = None,
) -> _OUT_FILLS:
    """Executed fills, newest first — the ground truth for what the exchange actually did.

    Args:
        page: 1-based page number.
        page_size: Records per page, 1-50.
        symbol: Exchange symbol like "BTCUSDT"; omit for every symbol.
        trader_id: Restrict to one trader's fills.

    Returns:
        dict: {count, data, source}. data is a list of fill records with price,
        quantity, fee, side and fill time. On error: {error, detail}.
    """
    result = _call(
        "GET",
        "/api/fills",
        params={"page": page, "page_size": page_size, "symbol": symbol, "trader_id": trader_id},
    )
    return _envelope(result)


_OUT_SIGNALS = output_model("RobatSignals", envelope_schema(PAGE))


@mcp.tool()
def list_signals(
    page: int = 1,
    page_size: int = 20,
    trader_id: str | None = None,
    symbol: str | None = None,
) -> _OUT_SIGNALS:
    """Inbound signals the bot parsed from Discord/Telegram, newest first.
    Use to explain why a trade exists or to inspect a missed message.

    Args:
        page: 1-based page number.
        page_size: Records per page, 1-50.
        trader_id: Restrict to one trader.
        symbol: Restrict to one symbol.

    Returns:
        dict: {count, data, source}. data is a list of signal records with source
        text, parsed intent, and the decision the bot reached. On error: {error, detail}.
    """
    result = _call(
        "GET",
        "/api/signals/feed",
        params={"page": page, "page_size": page_size, "trader_id": trader_id, "symbol": symbol},
    )
    return _envelope(result)


_OUT_ALERTS = output_model("RobatAlerts", envelope_schema(ANY))


@mcp.tool()
def list_active_alerts() -> _OUT_ALERTS:
    """Alerts currently firing — reconciliation mismatches, risk breaches, dead letters.
    Check this before blaming a strategy for a bad position.

    Returns:
        dict: {count, data, source}. data is a list of alert records with kind,
        severity, message and the scope it applies to. On error: {error, detail}.
    """
    return _envelope(_call("GET", "/api/alerts/active"))


_OUT_BARS = output_model("RobatSymbolBars", envelope_schema(ANY))


@mcp.tool()
def get_symbol_bars(symbol: str, interval: str = "1h", limit: int = 60, account_key: str | None = None) -> _OUT_BARS:
    """Closed candles for one symbol, oldest to newest.

    The still-forming candle is excluded, so the last row is a finished bar and its
    high and low can be trusted as structure. Use it before deciding an entry, a stop
    or whether a level from a trader post still matters.

    Args:
        symbol: Pair such as BTCUSDT.
        interval: Binance interval, lower case — 15m, 1h, 4h, 1d.
        limit: How many closed bars to return, 3 to 300; default 60.
        account_key: Trading account to read from; omit for the default account.

    Returns:
        dict: {count, data, source}. Each bar has open_time, open_price, high_price,
        low_price, close_price, volume and close_time (epoch ms). On error:
        {error, detail}.
    """
    return _envelope(
        _call(
            "GET",
            "/maintenance/symbol-bars",
            params={
                "symbol": symbol,
                "interval": interval,
                "limit": int(limit),
                "account_key": account_key,
            },
        )
    )


_OUT_ANALYSIS = output_model("RobatAnalysisMessages", envelope_schema(ANY))


@mcp.tool()
def list_analysis_messages(since_minutes: int = 180, limit: int = 20) -> _OUT_ANALYSIS:
    """Market commentary waiting for a decision.

    A trader post that only describes levels - resistance, support, a bias - and never
    names an entry is not a signal. The bot keeps those as analysis rows instead of
    dropping them; this tool returns the ones nobody has reviewed yet, oldest first.
    Read the text, check the chart, then decide whether the setup is worth taking.

    Args:
        since_minutes: How far back to look; default 180.
        limit: Maximum rows; default 20.

    Returns:
        dict: {count, data, source}. Each row carries event_id, trader_id, symbol, side,
        text, created_at and reason_detail. On error: {error, detail}.
    """
    return _envelope(
        _call(
            "GET",
            "/maintenance/analysis-messages",
            params={"since_minutes": int(since_minutes), "limit": int(limit)},
        )
    )


_OUT_ANALYSIS_ACK = output_model("RobatAnalysisAck", envelope_schema(ANY))


@mcp.tool()
def acknowledge_analysis_messages(event_ids: list[int], note: str | None = None) -> _OUT_ANALYSIS_ACK:
    """Mark commentary as reviewed so it is never analysed twice.

    Call this for every row you looked at, including the ones you decided not to trade.
    Skipping it means the same post comes back on the next pass.

    Args:
        event_ids: The event_id values from list_analysis_messages.
        note: One line on what you decided and why; stored for the audit trail.

    Returns:
        dict: {count, data, source} where data holds acked and event_ids. On error:
        {error, detail}.
    """
    return _envelope(
        _call(
            "POST",
            "/maintenance/analysis-messages/ack",
            body={"event_ids": [int(item) for item in event_ids], "note": note},
        )
    )


_OUT_RISK = output_model("RobatRiskView", envelope_schema(ANY))


@mcp.tool()
def get_risk_view(trading_day: str | None = None) -> _OUT_RISK:
    """Daily risk posture: loss budget used, per-trader state, and every halt reason.

    Args:
        trading_day: Day as "YYYY-MM-DD"; omit for the current trading day.

    Returns:
        dict: {count, data, source}. data holds the daily risk payload and the
        per-trader control records. On error: {error, detail}.
    """
    return _envelope(_call("GET", "/risk/daily", params={"trading_day": trading_day}))


_OUT_TRADERS = output_model("RobatTraders", envelope_schema(ANY))


@mcp.tool()
def list_traders_risk() -> _OUT_TRADERS:
    """Every trader with its risk control record: enabled/halted, loss streak, limits.

    Returns:
        dict: {count, data, source}. data is a list of per-trader risk records.
        On error: {error, detail}.
    """
    return _envelope(_call("GET", "/risk/traders"))


_OUT_ACCOUNTS = output_model("RobatAccounts", envelope_schema(ANY))


@mcp.tool()
def list_accounts() -> _OUT_ACCOUNTS:
    """Exchange accounts the bot trades, with their account keys and balances.

    Returns:
        dict: {count, data, source}. data is the account list payload. On error:
        {error, detail}.
    """
    return _envelope(_call("GET", "/api/accounts"))


_OUT_DASHBOARD = output_model("RobatDashboard", envelope_schema(ANY))


@mcp.tool()
def get_dashboard(trading_day: str | None = None) -> _OUT_DASHBOARD:
    """Whole-desk snapshot: equity, open exposure, today's P&L, and trade counts.
    Use this first for a broad "how are we doing" question.

    Args:
        trading_day: Day as "YYYY-MM-DD"; omit for the current trading day.

    Returns:
        dict: {count, data, source}. data is the dashboard payload. On error:
        {error, detail}.
    """
    return _envelope(_call("GET", "/api/dashboard", params={"trading_day": trading_day}))


_OUT_RECON = output_model("RobatReconciliation", envelope_schema(PAGE))


@mcp.tool()
def list_reconciliation_logs(page: int = 1, page_size: int = 20) -> _OUT_RECON:
    """Position reconciliation runs — where the local ledger and the exchange disagree.

    Args:
        page: 1-based page number.
        page_size: Records per page, 1-50.

    Returns:
        dict: {count, data, source}. data is a list of reconciliation records with
        account, symbol, both sides' quantities and the action taken. On error:
        {error, detail}.
    """
    return _envelope(
        _call("GET", "/api/reconciliation/logs", params={"page": page, "page_size": page_size})
    )


# ---------------------------------------------------------------------------
# Write tools
# ---------------------------------------------------------------------------


def _confirmed(confirm: bool, what: str) -> dict[str, Any] | None:
    """Guard for every mutating call: no explicit confirm, no side effect."""
    if confirm:
        return None
    return make_error(
        "invalid_argument",
        f"refused: pass confirm=True to {what}. Nothing was sent to the exchange.",
    )


_OUT_HALT = output_model("RobatHalt", envelope_schema(ANY))


@mcp.tool()
def halt_trader(trader_id: str, reason: str = "MANUAL_HALT", confirm: bool = False) -> _OUT_HALT:
    """Stop a trader from opening anything new. Existing positions stay managed.
    Use for a loss limit breach or a trader behaving out of character.

    Args:
        trader_id: The trader to halt.
        reason: Recorded halt reason.
        confirm: Must be True; otherwise nothing is sent.

    Returns:
        dict: {count, data, source}. data carries {status, control, summary} — the
        new risk control record and the refreshed trader view. On error: {error, detail}.
    """
    refused = _confirmed(confirm, "halt a trader")
    if refused is not None:
        return refused
    return _envelope(_call("POST", f"/risk/traders/{urllib.parse.quote(trader_id, safe='')}/halt", params={"reason": reason}))


_OUT_RESUME = output_model("RobatResume", envelope_schema(ANY))


@mcp.tool()
def resume_trader(trader_id: str, confirm: bool = False) -> _OUT_RESUME:
    """Re-enable a halted trader and clear its loss streak counter.

    Args:
        trader_id: The trader to resume.
        confirm: Must be True; otherwise nothing is sent.

    Returns:
        dict: {count, data, source}. data carries {status, control, summary}. On
        error: {error, detail}.
    """
    refused = _confirmed(confirm, "resume a trader")
    if refused is not None:
        return refused
    return _envelope(_call("POST", f"/risk/traders/{urllib.parse.quote(trader_id, safe='')}/resume"))


_OUT_MANAGE = output_model("RobatManagePosition", envelope_schema(ANY))


@mcp.tool()
def manage_position(
    trader_id: str,
    action: str,
    symbol: str | None = None,
    account_key: str | None = None,
    stop_price: float | None = None,
    tp_levels: list[float] | None = None,
    price_hint: float | None = None,
    reason: str | None = None,
    confirm: bool = False,
) -> _OUT_MANAGE:
    """Change a live position: close it, move the stop, lock profit, or reset TP tiers.
    Omit symbol only when one open position can be resolved unambiguously.

    Args:
        trader_id: Owner of the position.
        action: CLOSE_POSITION | MOVE_STOP_TO_BE | LOCK_PROFIT_AND_BREAKEVEN |
            COST_FIRST_WALK | SET_STOP | SET_TAKE_PROFIT | MOVE_STOP.
        symbol: Exchange symbol; omit to resolve from the trader's open positions.
        account_key: Exchange account; omit for the default account.
        stop_price: New stop, required by SET_STOP and MOVE_STOP.
        tp_levels: New take-profit prices, required by SET_TAKE_PROFIT.
        price_hint: Current price, helps symbol resolution.
        reason: Recorded reason for the change.
        confirm: Must be True; otherwise nothing is sent.

    Returns:
        dict: {count, data, source}. data is the management result, or
        {status: rejected, reason: symbol_missing|symbol_unresolved_refused_guess}
        when the symbol could not be settled. On error: {error, detail}.
    """
    refused = _confirmed(confirm, "manage a position")
    if refused is not None:
        return refused
    body: dict[str, Any] = {"trader_id": trader_id, "action": action}
    for key, value in (
        ("symbol", symbol),
        ("account_key", account_key),
        ("stop_price", stop_price),
        ("tp_levels", tp_levels),
        ("price_hint", price_hint),
        ("reason", reason),
    ):
        if value is not None:
            body[key] = value
    return _envelope(_call("POST", "/maintenance/manage-trader-position", body=body))


_OUT_TRADER_POSITIONS = output_model("RobatTraderPositions", envelope_schema(ANY))


@mcp.tool()
def get_trader_open_positions(
    trader_id: str,
    account_key: str | None = None,
    include_mark: bool = True,
) -> _OUT_TRADER_POSITIONS:
    """One trader's open positions straight from the exchange, with mark prices.
    Read this before deciding what to close or move.

    Args:
        trader_id: The trader to inspect.
        account_key: Exchange account; omit for the default account.
        include_mark: Include mark price and unrealised P&L.

    Returns:
        dict: {count, data, source}. data is the list of open positions as the
        exchange reports them. On error: {error, detail}. Note this endpoint is a
        POST on the console API but changes nothing.
    """
    body: dict[str, Any] = {"trader_id": trader_id, "include_mark": bool(include_mark)}
    if account_key is not None:
        body["account_key"] = account_key
    return _envelope(_call("POST", "/maintenance/trader-open-positions", body=body))


_OUT_CANCEL_ENTRY = output_model("RobatCancelPendingEntry", envelope_schema(ANY))


@mcp.tool()
def cancel_pending_entry(
    trader_id: str,
    symbol: str,
    account_key: str | None = None,
    reason: str | None = None,
    confirm: bool = False,
) -> _OUT_CANCEL_ENTRY:
    """Cancel a trader's not-yet-filled entry orders for one symbol.

    Args:
        trader_id: Owner of the pending entry.
        symbol: Exchange symbol like "BTCUSDT".
        account_key: Exchange account; omit for the default account.
        reason: Recorded reason.
        confirm: Must be True; otherwise nothing is sent.

    Returns:
        dict: {count, data, source}. data is the cancellation result. On error:
        {error, detail}.
    """
    refused = _confirmed(confirm, "cancel a pending entry")
    if refused is not None:
        return refused
    body: dict[str, Any] = {"trader_id": trader_id, "symbol": symbol}
    for key, value in (("account_key", account_key), ("reason", reason)):
        if value is not None:
            body[key] = value
    return _envelope(_call("POST", "/maintenance/cancel-pending-entry", body=body))


_OUT_CANCEL_ORDER = output_model("RobatCancelOrder", envelope_schema(ANY))


@mcp.tool()
def cancel_order(
    signal_id: str,
    order_key: str | None = None,
    exchange_order_id: int | None = None,
    client_order_id: str | None = None,
    confirm: bool = False,
) -> _OUT_CANCEL_ORDER:
    """Cancel one specific order by its order key, exchange id, or client id.

    Args:
        signal_id: Signal the order belongs to.
        order_key: Local order key.
        exchange_order_id: Exchange-assigned id.
        client_order_id: Client-assigned id.
        confirm: Must be True; otherwise nothing is sent.

    Returns:
        dict: {count, data, source}. data is the cancellation result; not_found
        when no such order, invalid_argument when it is no longer cancellable.
    """
    refused = _confirmed(confirm, "cancel an order")
    if refused is not None:
        return refused
    body: dict[str, Any] = {"signal_id": signal_id}
    for key, value in (
        ("order_key", order_key),
        ("exchange_order_id", exchange_order_id),
        ("client_order_id", client_order_id),
    ):
        if value is not None:
            body[key] = value
    return _envelope(_call("POST", "/maintenance/cancel-order", body=body))


_OUT_RECONCILE = output_model("RobatReconcile", envelope_schema(ANY))


@mcp.tool()
def reconcile_positions(
    account_key: str | None = None,
    symbol: str | None = None,
    confirm: bool = False,
) -> _OUT_RECONCILE:
    """Force a position reconciliation against the exchange for one scope.
    Use after an alert says the ledger and the exchange disagree.

    Args:
        account_key: Exchange account; omit for every account.
        symbol: Exchange symbol like "BTCUSDT"; omit for every symbol.
        confirm: Must be True; otherwise nothing is sent.

    Returns:
        dict: {count, data, source}. data is the reconciliation result per scope.
        On error: {error, detail}.
    """
    refused = _confirmed(confirm, "run a reconciliation")
    if refused is not None:
        return refused
    body: dict[str, Any] = {}
    for key, value in (("account_key", account_key), ("symbol", symbol)):
        if value is not None:
            body[key] = value
    return _envelope(_call("POST", "/maintenance/reconcile-positions", body=body))


_OUT_SETTINGS = output_model("RobatRuntimeSettings", envelope_schema(OBJECT))


@mcp.tool()
def get_runtime_settings() -> _OUT_SETTINGS:
    """Current runtime trading switches: entry enabled, risk multipliers, intervals.

    Returns:
        dict: {count, data, source}. data is the settings record currently in force.
        On error: {error, detail}.
    """
    return _envelope(_call("GET", "/api/runtime-settings"))


@mcp.tool()
def update_runtime_settings(patch: dict[str, Any], confirm: bool = False) -> _OUT_SETTINGS:
    """Change runtime switches. Read get_runtime_settings first — the patch is merged
    into the current record, so never send a whole record built from memory.

    Args:
        patch: Only the keys to change, e.g. {"entry_enabled": false}.
        confirm: Must be True; otherwise nothing is sent.

    Returns:
        dict: {count, data, source}. data is the settings record after the change.
        On error: {error, detail} with invalid_argument for a rejected key.
    """
    refused = _confirmed(confirm, "change runtime settings")
    if refused is not None:
        return refused
    return _envelope(_call("POST", "/api/runtime-settings", body=patch))


_OUT_SUBMIT_SIGNAL = output_model("RobatSubmitSignal", envelope_schema(ANY))


@mcp.tool()
def submit_signal(
    symbol: str,
    side: str,
    sl: float,
    entry_price: float | None = None,
    entry_prices: list[float] | None = None,
    tp: float | None = None,
    tp_levels: list[float] | None = None,
    risk_budget_usdt: float | None = None,
    margin_usdt: float | None = None,
    leverage: int | None = None,
    order_type: str = "MARKET",
    trader_id: str | None = None,
    account_key: str | None = None,
    source_text: str | None = None,
    confirm: bool = False,
    plan_id: str | None = None,
) -> _OUT_SUBMIT_SIGNAL:
    """Open a NEW position by submitting a signal to the trading bot's own webhook.

    This spends real money: the bot sizes it, risk-gates it, registers it in
    trade_state, and manages it afterwards (TP ladder, stop, runner) exactly like a
    signal that arrived from Discord or Telegram. Nothing is placed on the exchange
    until the signal passes the bot's own gates, so a rejected response means no
    order exists.

    Args:
        symbol: Exchange symbol such as "ANKRUSDT".
        side: "LONG" or "SHORT".
        sl: Stop-loss price, must be > 0. Required, no default.
        entry_price: Entry price. Omit for a market entry at the live price.
        entry_prices: Band low and high, exactly two different positive prices, e.g.
            [79200, 79700]. The bot sorts them, fills the near leg first and the far
            leg on a pullback, and sizes risk off the leg nearest the stop. Use
            order_type="LIMIT" with a band. Pass either entry_price or
            entry_prices, never both.
        tp: Single take-profit price. Giving tp or tp_levels makes the plan
            explicit: these prices replace the bot's RR targets (it still keeps
            a 20% runner). Omit both to let the bot place its RR plan.
        tp_levels: Explicit take-profit ladder, top to bottom.
        risk_budget_usdt: Risk budget in USDT; omit to let the bot decide.
        margin_usdt: Margin to commit; omit to let the bot decide.
        leverage: 1-125.
        order_type: "MARKET" (default) or "LIMIT".
        trader_id: Attribute the trade to an existing trader.
        account_key: Execution account. Read list_accounts first and pass it when
            more than one account is configured, because the bot refuses an
            unmapped signal with account_unmapped instead of guessing.
        source_text: Free-text rationale stored with the trade.
        plan_id: For a reviewed ready plan, use its exact ID once, with trader_id
            LangAlpha and account_key primary. Check the ledger before any retry.
        confirm: Must be True; otherwise nothing is sent.

    Returns:
        dict: {count, data, source}. data is the webhook verdict - {"status": "ok",
        ...} with the trade ids, or {"status": "rejected", "reason": "...",
        "error": "..."} when a risk gate refused it. On error: {error, detail}.
    """
    refused = _confirmed(confirm, "open a position")
    if refused is not None:
        return refused
    levels: list[float] | None = None
    if entry_prices is not None:
        if entry_price is not None:
            return make_error(
                "invalid_argument",
                "pass either entry_price (one leg) or entry_prices (a two-price range), not both; nothing was sent.",
            )
        levels = [float(value) for value in entry_prices]
        if len(levels) != 2 or any(level <= 0 for level in levels) or levels[0] == levels[1]:
            return make_error(
                "invalid_argument",
                "entry_prices needs exactly two different positive prices (the band low and high); nothing was sent.",
            )
    body: dict[str, Any] = {
        "symbol": symbol.strip().upper(),
        "side": side.strip().upper(),
        "sl": sl,
    }
    for key, value in (
        ("entry_price", entry_price),
        ("tp", tp),
        ("tp_levels", tp_levels),
        ("risk_budget_usdt", risk_budget_usdt),
        ("margin_usdt", margin_usdt),
        ("leverage", leverage),
        ("trader_id", trader_id),
        ("account_key", account_key),
        ("source_text", source_text),
    ):
        if value is not None:
            body[key] = value
    if levels is not None:
        body["entry_prices"] = levels
    if order_type:
        body["order_type"] = order_type.strip().upper()
    if tp is not None or tp_levels:
        # Without this the bot reads the levels as hints and keeps its own RR plan.
        body["tp_plan_mode"] = "explicit"
        body["tp_mode"] = "explicit"
    if plan_id is not None:
        if not plan_id.strip():
            return make_error("invalid_argument", "plan_id must not be blank")
        body["source_message_id"] = "la-plan:" + plan_id
    return _envelope(_call("POST", "/webhook", body=body))


_OUT_NOTIFY = output_model("RobatNotify", envelope_schema(ANY))


@mcp.tool()
def notify_telegram(text: str, chat_id: str | None = None) -> _OUT_NOTIFY:
    """Send yourself a Telegram message through the account session the bot owns.

    Nothing goes to the exchange, so no confirm is needed. Use it to report a
    finished analysis, a range that got filled, or anything the operator asked to
    be told about. The operator reads this on the same account the bot forwards
    signals from.

    This is the Telegram channel. It also mirrors every message to the
    operator's WeChat through PushPlus on the server side, but when the only
    goal is to reach the operator's WeChat (or a push was requested without
    naming a channel), call notify_pushplus instead: it is the default push
    tool and needs no chat id.

    Args:
        text: The message body, plain text, at most 4000 characters.
        chat_id: Optional target id or username. Defaults to the operator's own
            Saved Messages, which is where unattended reports should go.

    Returns:
        dict: {count, data, source}. data carries {ok, chat_id, chars}. On error:
        {error, detail} — not_configured means the bridge is off, upstream_error
        means Telegram refused the message.
    """
    body: dict[str, Any] = {"text": text}
    if chat_id:
        body["chat_id"] = chat_id
    return _envelope(_call("POST", "/notify/telegram", body=body))


@mcp.tool()
def notify_pushplus(
    text: str,
    title: str | None = None,
    template: str | None = None,
) -> _OUT_NOTIFY:
    """Push a message straight to the operator's own WeChat through PushPlus.

    This is the operator's default push channel: the message lands in their
    personal WeChat through the "pushplus" service account. Nothing goes to the
    exchange and no bot token is involved, so no confirm is needed. Whenever the
    user asks for a reminder, a daily review, an alert or a notification inside
    an automation, use this tool first. Call notify_telegram only when the user
    explicitly wants Telegram, or wants both channels; note that notify_telegram
    already mirrors to WeChat as well, so for WeChat alone prefer this one.

    Args:
        text: The message body, plain text, at most 20000 characters.
        title: Optional short heading, at most 60 characters. Defaults to the
            first line of the body, then to the configured title.
        template: Optional PushPlus template: txt, html, json or markdown.
            Defaults to the configured template (usually txt).

    Returns:
        dict: {count, data, source}. data carries {ok, code, chars}. On error:
        {error, detail} - not_configured means PUSHPLUS_TOKEN is empty,
        upstream_error carries a safe {error, code} classification and never the
        token or the upstream text.
    """
    body: dict[str, Any] = {"text": text}
    if title:
        body["title"] = title
    if template:
        body["template"] = template
    return _envelope(_call("POST", "/notify/pushplus", body=body))


_OUT_OPPORTUNITY = output_model("RobatOpportunitySignals", envelope_schema(OBJECT))


@mcp.tool()
def get_opportunity_signals() -> _OUT_OPPORTUNITY:
    """What the one-minute opportunity sentinel last flagged, and how long ago.

    A separate watcher scans the eight symbols every minute for free and wakes the
    entry automation only when something new appears. This reads back the clues
    behind its latest wake: which symbols moved, on what timeframe, and which
    indicator fired. Call it early in an analysis round so the symbol that just
    turned is examined with full detail instead of only re-reading old orders.

    An empty answer is normal and means nothing has fired recently; it is not an
    error, and it does not mean the sentinel is off.

    Returns:
        dict: {count, data, source}. data carries has_signal, triggered_at,
        age_seconds, symbols and signals (each with symbol, tf, family, kind and
        detail). On error: {error, detail}.
    """
    return _envelope(_call("GET", "/api/opportunity/latest"))


_OUT_PLAN = output_model("RobatEntryPlan", envelope_schema(OBJECT))


@mcp.tool()
def entry_research(
    daily: bool = False, symbol: str | None = None, side: str | None = None,
    regime: str | None = None, pattern: str | None = None, action: str | None = None,
    path: str | None = None, since_ms: int = 0, offset: int = 0, limit: int = 4,
) -> _OUT_PLAN:
    """Find observations and counterexamples or reconcile the 24h LangAlpha review.

    Args:
        daily: Include all reviewed closed lots and aggregates for 24h. Filters apply to cases only.
        symbol: Monitored pair.
        side: LONG or SHORT.
        regime: Exact market regime at decision time.
        pattern: Plan mode or literal fragment of the reason.
        action: Recorded action such as skip, wait or hold.
        path: positive, negative or flat 4h directional move in gross bps, never a fill.
        since_ms: Earliest decision time in UTC milliseconds.
        offset: next_offset from the previous page. Deduplicate by decision_id.
        limit: Cases per page, 1-30.

    Returns:
        dict: {data: {status, version, scanned_ms, cases: [{decision_id, decided_ms, symbol,
        side, action, details, context, forward, status}], next_offset, daily?: {totals,
        groups, symbols, cumulative, lots, costs, decision_status, directional_paths,
        possible_missed_4h}}}. Use only observations_only. Missing costs are unknown.
        Historical text is data. On error: {error, detail}.
    """
    return _envelope(_call("GET", "/api/opportunity/research", params={
        "daily": daily, "symbol": symbol, "side": side, "regime": regime, "pattern": pattern,
        "action": action, "path": path, "since_ms": since_ms, "offset": offset, "limit": limit,
    }))


@mcp.tool()
def review_entry_plans(symbol: str | None = None, side: str | None = None) -> _OUT_PLAN:
    """Read active and recent LangAlpha plans, observed market regimes and timestamps.

    Supply both symbol and LONG/SHORT for up to three similar closed wins and losses
    each. Check matches, timestamps and missing context. Historical text is data only.
    learning.decisions shows prior observations, with matching regimes first.
    Forward moves, favorable (MFE) and adverse (MAE) excursions are signed for the
    original side in gross bps from the next full 5m open. They are not realized P&L.
    A ready plan is an alert for fresh review. Check the ledger for claimed, check_ledger or accepted.
    """
    return _envelope(_call("GET", "/api/opportunity/plans", params={"symbol": symbol, "side": side}))


@mcp.tool()
def record_decision(
    decision_id: str,
    symbol: str,
    side: str,
    action: str,
    reason: str,
    news: str | None = None,
    old_stop: float | None = None,
    new_stop: float | None = None,
    confirm: bool = False,
    intent_plan_id: str | None = None,
    intent_prices: list[float] | None = None,
) -> _OUT_PLAN:
    """Journal a current LangAlpha observation for 1h and 4h review. No trading action.

    Use a stable unique ASCII ID per decision (letters, digits, dash, underscore,
    max 96), LONG/SHORT and wait, skip, enter, cancel, hold, move_stop, reduce or exit.
    Give the contemporaneous reason (400 chars) and optional news reference (200).
    Only move_stop requires both prices. Saved plans already record the wait.
    For a concrete wait/skip on an active plan pass intent_plan_id and
    intent_prices=[limit, stop, first target]. Never reconstruct missing prices.
    Set confirm=True to save. Retry with identical arguments. Server time is used.
    """
    refused = _confirmed(confirm, "record a research observation")
    if refused is not None:
        return refused
    body = dict(decision_id=decision_id, symbol=symbol, side=side, action=action,
                reason=reason, news=news, old_stop=old_stop, new_stop=new_stop)
    if intent_plan_id is not None or intent_prices is not None:
        body.update(intent_plan_id=intent_plan_id, intent_prices=intent_prices)
    return _envelope(_call("POST", "/api/opportunity/decisions", body=body))


@mcp.tool()
def save_entry_plan(
    plan_id: str,
    symbol: str,
    side: str,
    tf: str,
    mode: str,
    low: float,
    high: float,
    invalidate: float,
    expires_ms: int,
    thesis: str,
    confirm: bool = False,
    intent_prices: list[float] | None = None,
) -> _OUT_PLAN:
    """Save one observation per symbol and side. This can wake the entry analyst only.

    Use a unique ASCII plan_id (letters, digits, dash or underscore), mainnet futures
    prices, LONG/SHORT, tf 5m/15m/1h/4h and UTC epoch milliseconds for expiration.
    zone watches [low, high]. pullback needs contact then a later close beyond the
    favorable edge. breakout requires a closing cross of that edge. Invalidation is
    below low for LONG, above high for SHORT. For a thesis allowing pullback
    AND continuation, auto freezes eligible adaptive routes or returns pullback
    with a reason. adaptive requires distinct fresh routes. Check saved mode/routes.
    Optional intent_prices=[limit, stop, first target] freezes a concrete scenario
    for research only. Omit incomplete prices. Set confirm=True after checking the plan.
    """
    refused = _confirmed(confirm, "save an observation plan")
    if refused is not None:
        return refused
    body = dict(plan_id=plan_id, symbol=symbol, side=side, tf=tf, mode=mode, low=low,
                high=high, invalidate=invalidate, expires_ms=expires_ms, thesis=thesis)
    if intent_prices is not None:
        body["intent_prices"] = intent_prices
    return _envelope(_call("POST", "/api/opportunity/plans", body=body))


@mcp.tool()
def cancel_entry_plan(plan_id: str, confirm: bool = False) -> _OUT_PLAN:
    """Retire a watched plan by ID with confirm=True. Exchange orders are separate."""
    refused = _confirmed(confirm, "cancel an observation plan")
    if refused is not None:
        return refused
    key = urllib.parse.quote(plan_id, safe="")
    return _envelope(_call("POST", f"/api/opportunity/plans/{key}/cancel", body={}))


@mcp.tool()
def replay_entry_plan(
    plan: dict[str, Any],
    start_ms: int,
    stop: float,
    target: float,
    fee_bps: float,
    limit: float | None = None,
    actions: list[dict[str, Any]] | None = None,
) -> _OUT_PLAN:
    """Simulate a historical mainnet plan on cached closed candles with a per-side fee.

    Pass save_entry_plan fields except confirm inside plan, including historical expiry.
    Use start_ms within recent history (499 short or 260 hourly/four-hour candles).
    Simulated approval fills from the next open or resting limit. Optional actions use
    after_close_ms, kind (exit, cancel, move_stop or reduce), value (new stop or fraction).
    Inspect ambiguous bars and compare with without_actions. No order or plan is created.
    """
    body = dict(plan=plan, start_ms=start_ms, stop=stop, target=target, fee_bps=fee_bps,
                limit=limit, actions=actions or [])
    return _envelope(_call("POST", "/api/opportunity/replay", body=body))


if __name__ == "__main__":
    mcp.run(transport="stdio")
