"""Bounded entry projections. All original read paths remain available."""

import hashlib
import json
from pathlib import Path

from . import SYMBOLS, _read, _table, collect

GUIDES = (
    "recovery",
    "pending",
    "analysis",
    "plans",
    "learning",
    "execution",
    "patterns",
    "position",
    "journal",
)


GUIDE_FILE = Path("auto_entry/entry_focus_v1.json")
GUIDE_SHA256 = "fc1097b611af49716765e1a8fe570cb1dc515b7b0c3bd25cb0ae93afb945faca"


def guide(*names):
    """Read the verified guide pack only from the current private workspace."""
    if not set(names).issubset(GUIDES):
        raise ValueError("unknown guide")
    payload = GUIDE_FILE.read_bytes()
    if hashlib.sha256(payload).hexdigest() != GUIDE_SHA256:
        raise ValueError("guide version mismatch")
    guides = json.loads(payload)
    for name in dict.fromkeys(names):
        print(name, guides[name])


def _emit(name, value):
    print(
        name,
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
    )


def _project(table, fields):
    if not table:
        return table
    names = table["columns"]
    keep = [i for i, key in enumerate(names) if key in fields.split()]
    return {
        "columns": [names[i] for i in keep],
        "rows": [[row[i] for i in keep] for row in table["rows"]],
    }


def compact(snapshot):
    result = dict(snapshot)
    market = dict(result["market"])
    if "universe" in market:
        market["universe"] = _project(
            market["universe"],
            "symbol price price_time_ms close_1h close_1h_time_ms oi4h_pct taker4h funding_pct "
            "rsi_1h_4h adx_1h_4h vwap24_z pos24_pct chg24_pct 4h_trend va_pos er_24 "
            "ct_1h ct_4h smc_1h smc_4h hme_1h hme_4h sentinel_regime sentinel_observed_ms "
            "sentinel_bar_15m_ms sentinel_signals_15m sentinel_obi sentinel_ofi sentinel_book_ms "
            "sentinel_taker_buy_share_4h sentinel_opt_ms sentinel_rr25 sentinel_pcr sentinel_expiry_ms",
        )
    result["market"] = market
    if result.get("orders"):
        result["orders"] = _project(
            result["orders"],
            "symbol side trader_id account_key lot_id order_key role status price stop_price "
            "quantity executed_qty avg_price order_type created_at updated_at first_fill_at last_fill_at",
        )
    if result.get("plans"):
        plans = dict(result["plans"])
        for key in ("active", "recent"):
            plans[key] = _table(
                [
                    {k: v for k, v in row.items() if k not in ("context", "thesis")}
                    for row in plans[key]
                ]
            )
        result["plans"] = plans
    if result.get("history"):
        history = result["history"]
        result["history"] = {
            **history,
            "items": _project(
                history["items"],
                "trader_id account_key symbol side order_key role status executed_qty avg_price first_fill_at last_fill_at fill_completeness fill_time_source",
            ),
        }
    return result


def overview(*, emit=True):
    snapshot = compact(collect("entry"))
    if emit:
        _emit("LA-READ/2", snapshot)
    return snapshot


def first():
    """Dispatch urgent reads before waiting for the full market panel."""
    try:
        exits = _read("get_opportunity_signals").get("priority_exits")
        if exits:
            _emit("PROFIT_EXIT", exits)
            guide("position")
            _emit(
                "positions",
                _read(
                    "get_trader_open_positions",
                    trader_id="LangAlpha",
                    account_key="primary",
                ),
            )
            _emit("risk", _read("get_risk_view"))
            return
        plans = _read("review_entry_plans")
        pending = plans["learning"]["pending_review"]
        if pending.get("status") != "ledger_snapshot":
            raise ValueError("unavailable ledger")
        if pending["orders"]:
            _emit("PENDING_FIRST", {"as_of_ms": plans["as_of_ms"], **pending})
            guide("pending")
            return
    except Exception as exc:  # noqa: BLE001 - print no raw exceptions
        print("priority reads incomplete, recheck", type(exc).__name__)
        guide("recovery")
    return overview()


def _cases(items, fields):
    return _table([{k: item.get(k) for k in fields.split()} for item in items])


def detail(data, symbol):
    learning = data["learning"]
    decisions = learning.get("decisions") or {}
    market = data["market"].get(symbol)
    if market is not None:
        market = dict(market)
        evidence = dict(market.get("evidence") or {})
        if evidence:
            # Retain the book and derivatives summaries, not raw depth ladders.
            for name in ("book", "options"):
                if isinstance(evidence.get(name), dict):
                    evidence[name] = {
                        k: v
                        for k, v in evidence[name].items()
                        if not isinstance(v, list) or len(v) <= 5
                    }
            market["evidence"] = evidence
    return {
        "as_of_ms": data["as_of_ms"],
        "market": market,
        "active": [
            {k: v for k, v in row.items() if k not in ("context", "thesis")}
            for row in data["active"]
        ],
        "cases": {
            group: _cases(
                data["cases"][group],
                "lot_id symbol side closed_ms mode tf matches similar_features entry initial_stop peak_r realized_r exit rationale",
            )
            for group in ("wins", "losses")
        },
        "learning": {
            key: learning.get(key)
            for key in (
                "status",
                "version",
                "pinned",
                "scanned_ms",
                "simulated",
                "filters_30d",
                "timing",
                "pending_review",
            )
        },
        "verified_simulations": (learning.get("quality") or {}).get(
            "verified_simulations"
        ),
        "decisions": {
            "status": decisions.get("status"),
            "cases": _cases(
                decisions.get("cases", []),
                "decision_id symbol side action decided_ms status forward",
            ),
        },
    }


def _screen(data):
    """Bound the printed comparison. The return value retains the full detail."""
    market = data["market"] or {}
    evidence = market.get("evidence") or {}
    frames = []
    for tf, frame in (evidence.get("frames") or {}).items():
        vegas = frame.get("vegas") or {}
        if not isinstance(vegas, dict):
            vegas = {}
        frames.append(
            {
                "tf": tf,
                **{
                    k: frame.get(k)
                    for k in (
                        "close_ms",
                        "close",
                        "ema20",
                        "atr14",
                        "slope",
                        "signals",
                        "levels",
                    )
                },
                "vegas": {
                    k: vegas[k]
                    for k in ("status", "trend", "stack", "filter_position", "signals")
                    if k in vegas
                },
            }
        )
    return {
        "as_of_ms": data["as_of_ms"],
        "observed_ms": market.get("observed_ms"),
        "regime": market.get("regime"),
        "frames": _table(frames),
        "setup": evidence.get("setup"),
        "continuation": evidence.get("continuation"),
        "active": _cases(data["active"], "plan_id state"),
        "cases": {
            key: _project(value, "lot_id mode tf matches entry peak_r realized_r exit")
            for key, value in data["cases"].items()
        },
        "learning": {
            k: data["learning"][k]
            for k in ("status", "version", "pinned", "scanned_ms")
        },
        "verified_simulations": data["verified_simulations"],
        "decisions": _project(
            data["decisions"]["cases"], "decision_id action decided_ms status"
        ),
    }


def candidates(*pairs, emit=True):
    """Print a comparison and return full results keyed by 'SYMBOL SIDE'."""
    if len(pairs) == 1 and (not pairs[0] or isinstance(pairs[0][0], (list, tuple))):
        pairs = pairs[0]
    results = {}
    for symbol, side in pairs:
        if symbol not in SYMBOLS or side not in ("LONG", "SHORT"):
            raise ValueError("unknown candidate")
        key = symbol + " " + side
        if key in results:
            continue
        try:
            data = _read("review_entry_plans", symbol=symbol, side=side)
            results[key] = detail(data, symbol)
            if emit:
                _emit(key, _screen(results[key]))
        except Exception as exc:  # noqa: BLE001 - preserve remaining candidates
            results[key] = {"recheck": type(exc).__name__}
            if emit:
                _emit(key, results[key])
    return results
