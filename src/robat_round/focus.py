"""Bounded entry projections. All original read paths remain available."""

import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import (
    SHANGHAI,
    SYMBOLS,
    _all_pages,
    _entry_memory,
    _memory,
    _now,
    _plans,
    _read,
    _table,
    collect,
)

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


def guide(*names, emit=True):
    """Read the verified guide pack only from the current private workspace."""
    if not set(names).issubset(GUIDES):
        raise ValueError("unknown guide")
    payload = GUIDE_FILE.read_bytes()
    if hashlib.sha256(payload).hexdigest() != GUIDE_SHA256:
        raise ValueError("guide version mismatch")
    guides = json.loads(payload)
    text = "\n".join(f"{name} {guides[name]}" for name in dict.fromkeys(names))
    if emit and text:
        print(text)
    return text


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


def _order_table(table):
    """Keep the same order identity, execution and timing columns on each read."""
    return _project(
        table,
        "symbol side trader_id account_key lot_id order_key role status price stop_price "
        "quantity executed_qty avg_price order_type created_at updated_at first_fill_at last_fill_at "
        "reduce_only close_position position_side time_in_force fill_completeness",
    )


def _plan_tables(data):
    plans = dict(data)
    for key in ("active", "recent"):
        plans[key] = _table(
            [
                {k: v for k, v in row.items() if k not in ("context", "thesis")}
                for row in plans[key]
            ]
        )
    return plans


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
        result["orders"] = _order_table(result["orders"])
    if result.get("plans"):
        result["plans"] = _plan_tables(result["plans"])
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


def state_line(state):
    """Format the journal handoff at write time, without modifying any files."""
    required = {
        "plans",
        "positions",
        "orders",
        "risk",
        "invalidate",
        "decision",
        "wait",
        "pending",
    }
    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("incomplete handoff")
    record = {**state, "at": datetime.now(SHANGHAI).isoformat(timespec="seconds")}
    return "LA_STATE " + json.dumps(
        record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def bars(symbol, interval, limit=20):
    """Return the actual closed rows, not the paged envelope or a live quote."""
    if symbol not in SYMBOLS or not 3 <= limit <= 300:
        raise ValueError("invalid bars request")
    interval = interval.lower()
    data = _read(
        "get_symbol_bars",
        symbol=symbol,
        interval=interval,
        limit=limit,
        account_key="primary",
    )
    rows = data.get("bars")
    if (
        data.get("symbol") != symbol
        or data.get("interval") != interval
        or not isinstance(rows, list)
        or not rows
        or data.get("count") != len(rows)
    ):
        raise ValueError("missing or mismatched bars")
    last = 0
    now = _now()
    for row in rows:
        end = row.get("close_time")
        if type(end) is not int or not last < end < now:
            raise ValueError("invalid bar sequence")
        last = end
    return rows


def refresh(*sources, emit=False):
    """One fresh pass over requested sources. A failed read stays explicit."""
    reads = {
        "positions": lambda: _read(
            "get_trader_open_positions", trader_id="LangAlpha", account_key="primary"
        ),
        "orders": lambda: _all_pages("list_open_orders"),
        "active": lambda: _all_pages("list_active_positions"),
        "risk": lambda: _read("get_risk_view"),
        "accounts": lambda: _read("list_accounts"),
        "signals": lambda: _read("get_opportunity_signals"),
        "plans": lambda: _plans(_read("review_entry_plans")),
    }
    if not sources or not set(sources).issubset(reads):
        raise ValueError("specify read sources: " + ", ".join(reads))
    result = {"started_ms": _now(), "sampled_ms": {}, "errors": {}}
    for name in dict.fromkeys(sources):
        try:
            result[name] = reads[name]()
            result["sampled_ms"][name] = _now()
        except Exception as exc:  # noqa: BLE001 - keep failure distinct from an empty list
            result[name] = None
            result["errors"][name] = type(exc).__name__
    result["finished_ms"] = _now()
    if emit:
        display = dict(result)
        display["return_types"] = (
            "orders/active: full lists of dicts incl IDs; positions.positions: list"
        )
        if display.get("plans"):
            display["plans"] = _plan_tables(display["plans"])
        if display.get("orders"):
            display["orders"] = _order_table(_table(display["orders"]))
        if display.get("active"):
            display["active"] = _table(
                [
                    {k: v for k, v in row.items() if k != "raw_order_json"}
                    for row in display["active"]
                ]
            )
        _emit("LA-LIVE/1", display)
    return result


def journal(*, emit=True):
    """Read the last verified handoff without replaying earlier rounds."""
    memory = _memory(Path("auto_entry"), datetime.now(SHANGHAI).date())
    result = _entry_memory(memory)
    if emit:
        _emit("LA-HANDOFF/1", result)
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
            positions = _read(
                "get_trader_open_positions",
                trader_id="LangAlpha",
                account_key="primary",
            )
            _emit("positions", positions)
            risk = _read("get_risk_view")
            _emit("risk", risk)
            return {"priority_exits": exits, "positions": positions, "risk": risk}
        plans = _read("review_entry_plans")
        pending = plans["learning"]["pending_review"]
        if pending.get("status") != "ledger_snapshot":
            raise ValueError("unavailable ledger")
        if pending["orders"]:
            result = {"as_of_ms": plans["as_of_ms"], **pending}
            _emit("PENDING_FIRST", result)
            guide("pending")
            print(
                "Use from robat_round.focus import batch, journal; "
                "batch(*pairs, sources=('orders','positions','risk')) includes "
                "round_snapshot --detail, candidates and fresh reads. "
                "journal() returns historical checks. Prioritize urgent protection."
            )
            return result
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
        bars = frame.get("bars") or []
        last = bars[-1] if bars else {}
        flow = frame.get("flow") or {}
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
                **{
                    "vegas_" + k: vegas.get(k)
                    for k in ("status", "trend", "stack", "filter_position", "signals")
                },
                **{
                    k: last.get(k)
                    for k in (
                        "kind",
                        "body",
                        "close_location",
                        "upper",
                        "lower",
                        "inside",
                        "outside",
                    )
                },
                **{
                    k: flow.get(k)
                    for k in ("delta", "delta_z", "cvd20", "divergence", "absorption")
                },
            }
        )
    return {
        "as_of_ms": data["as_of_ms"],
        "observed_ms": market.get("observed_ms"),
        "regime": market.get("regime"),
        "signals_15m": market.get("signals_15m"),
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


def _comparison(screens):
    """Share headers within a batch. Keep evidence tied to the exact pair."""
    frames = []
    summaries = []
    for pair, screen in screens.items():
        table = screen["frames"]
        if table:
            for row in table["rows"]:
                frames.append(
                    {"pair": pair, **dict(zip(table["columns"], row, strict=True))}
                )
        summaries.append(
            {
                "pair": pair,
                "frame_count": len(table["rows"]) if table else 0,
                **{k: v for k, v in screen.items() if k != "frames"},
            }
        )
    return {"candidates": _table(summaries), "frames": _table(frames)}


def candidates(*pairs, emit=True, grouped=False):
    """Print a comparison and return full results keyed by 'SYMBOL SIDE'."""
    if len(pairs) == 1 and (not pairs[0] or isinstance(pairs[0][0], (list, tuple))):
        pairs = pairs[0]
    results = {}
    screens = {}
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
                screen = _screen(results[key])
                if grouped:
                    json.dumps(screen, allow_nan=False)
                    screens[key] = screen
                else:
                    _emit(key, screen)
        except Exception as exc:  # noqa: BLE001 - preserve remaining candidates
            results[key] = {"recheck": type(exc).__name__}
            if emit:
                _emit(key, results[key])
    if screens:
        _emit("LA-COMPARE/1", _comparison(screens))
    return results


def extras(*pairs):
    """Fetch only supplementary candidate evidence, without rerunning the panel."""
    results = candidates(*pairs, emit=False)
    _emit_extras(results)
    return results


def _emit_extras(results, *, errors_printed=False):
    for pair, result in results.items():
        if "recheck" in result:
            if not errors_printed:
                _emit(pair, result)
            continue
        market = result.get("market") or {}
        evidence = market.get("evidence") or {}
        frames = evidence.get("frames") or {}
        _emit(
            "LA-EXTRA/1",
            {
                "pair": pair,
                "as_of_ms": result["as_of_ms"],
                "observed_ms": market.get("observed_ms"),
                "book": evidence.get("book"),
                "options": evidence.get("options"),
                "profile": evidence.get("profile"),
                "bars": {
                    tf: {
                        "close_ms": frame.get("close_ms"),
                        "last3": _table((frame.get("bars") or [])[-3:]),
                    }
                    for tf, frame in frames.items()
                    if tf in ("5m", "15m")
                },
            },
        )


# Match complete known rows only. Any new wording, missing data or error
# stays verbatim. The original panel is also available in batch()['detail'].
_TREND = re.compile(
    r"\s*(\d+[mh]): UT=(\S+) \u6b62\u635f\u7ebf=([^ (]+)\(\u8ddd\u6536\u76d8 (\S+%)\) \u5f53\u6839=([^ (]+)"
    r"\(\u4e0a\u6b21 (\S+) (\d+) \u6839\u524d\) \| HMA=(\S+) (\S+) \u5df2 (\d+) \u6839/\u9884\u8ba1 (\S+) \u6839\((\S+%)\) "
    r"\u7ffb\u8f6c=(\S+) \| ST=(\S+) \u7ebf=([^ (]+)\(\u8ddd\u6536\u76d8 (\S+%)\) \u5f53\u6839=([^ (]+)\(\u4e0a\u6b21\u7ffb\u8f6c (\d+) \u6839\u524d\)"
)
_ENERGY = re.compile(
    r"\s*(\d+[mh]): \u80fd\u91cf\u8721\u70db=([^ (]+)\(\u8fde\u7eed (\d+) \u6839\) \| DIF=(\S+) DEA=(\S+) HAC=(\S+) MA3=(\S+) "
    r"\| Z=(\S+) \u5e26\u4f4d=(\S+) \| \u6446\u52a8=(\S+) \u5f53\u6839\u9501\u5b9a=(\S+) \| \u9876 ([^ (]+)\((\d+) \u6839\u524d\) / \u5e95 ([^ (]+)\((\d+) \u6839\u524d\)"
)
_PANEL_ROWS = {
    "CT": (
        _TREND,
        "tf UT UTstop UTdistClose UTnow UTlast UTago HMA dir bars expected progress flip ST STline STdistClose STnow flipAgo",
    ),
    "HA": (
        _ENERGY,
        "tf candle run DIF DEA HAC MA3 Z band swing lockNow top topAgo bottom bottomAgo",
    ),
}


def _panel_view(text):
    if "SECTION_ERROR" in text:
        return text
    output = []
    headings = set()
    shared = {}
    for line in text.split("\n"):
        if (
            line.startswith(("[5. ", "[6. ", "[7. ", "[8. ", "  \u8bf4\u660e: "))
            and len(line) > 45
        ):
            if line in shared:
                output.append(shared[line])
                continue
            reference = f"panel-{len(shared) + 1}"
            shared[line] = f"= {reference} (identical)"
            line = f"{reference} {line}"
        for key, (pattern, columns) in _PANEL_ROWS.items():
            match = pattern.fullmatch(line)
            if match:
                if key not in headings:
                    output.append(f"{key} {columns} (ago in bars)")
                    headings.add(key)
                output.append(key + " " + " ".join(match.groups()))
                break
        else:
            output.append(line)
    result = "\n".join(output)
    return result if len(result) < len(text) else text


def _deep(symbols):
    """Run the existing detail-only panel once, preserving every section."""
    process = subprocess.run(
        [sys.executable, "-B", "quant_panel/round_snapshot.py", "--detail", *symbols],
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    if not process.stdout.strip():
        raise ValueError("empty detail")
    return process.stdout


def batch(*pairs, sources=(), deep=True, emit=True, supplement=False):
    """Compare selected sides alongside one detail panel and a fresh account read."""
    pairs = list(dict.fromkeys((symbol, side) for symbol, side in pairs))
    if not pairs or any(
        s not in SYMBOLS or d not in ("LONG", "SHORT") for s, d in pairs
    ):
        raise ValueError("expected (symbol, side) pairs")
    symbols = list(dict.fromkeys(s for s, _ in pairs))
    result = {"started_ms": _now(), "errors": {}}
    with ThreadPoolExecutor(max_workers=1) as pool:
        panel = pool.submit(_deep, symbols) if deep else None
        result["candidates"] = candidates(*pairs, emit=emit, grouped=True)
        for key, row in result["candidates"].items():
            if "recheck" in row:
                result["errors"][key] = row["recheck"]
        if panel:
            try:
                result["detail"] = panel.result()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                result["errors"]["detail"] = type(exc).__name__
                if emit:
                    _emit("DETAIL_RECHECK", {"symbols": symbols, **result["errors"]})
            else:
                if "SECTION_ERROR" in result["detail"]:
                    result["errors"]["detail"] = "SECTION_ERROR"
                if emit:
                    print(_panel_view(result["detail"]))
    # Sample after the potentially slow panel, not before it.
    if sources:
        result["live"] = refresh(*sources, emit=emit)
        result["errors"].update(result["live"]["errors"])
    if supplement and emit:
        try:
            _emit_extras(result["candidates"], errors_printed=True)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            result["errors"]["supplement"] = type(exc).__name__
            _emit(
                "DETAIL_RECHECK", {"symbols": symbols, "supplement": type(exc).__name__}
            )
    result["finished_ms"] = _now()
    if emit and any("recheck" not in row for row in result["candidates"].values()):
        hint = (
            "LA-EXTRA/1 uses the same snapshot. Refresh only gaps or changed data."
            if supplement
            else "For gaps call extras(*pairs) once for book/profile/options and last 3 shapes."
        )
        print(
            "LA-COMPARE/1 frames include bars[-1] shape and flow. "
            "FULL result: detail=str (already printed), candidates['SYMBOL SIDE']="
            "{market:{evidence:{frames,book,profile,options}},cases:{wins,losses},decisions,active,learning}. "
            f"Cases and decisions.cases are columns/rows or []. {hint}"
        )
    return result
