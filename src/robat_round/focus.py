"""Bounded entry projections. All original read paths remain available."""

import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal, InvalidOperation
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


_STATE_KEYS = (
    "plans",
    "positions",
    "orders",
    "risk",
    "invalidate",
    "decision",
    "wait",
    "pending",
)


def state_line(state):
    """Format the journal handoff at write time, without modifying any files."""
    if not isinstance(state, dict) or not set(_STATE_KEYS).issubset(state):
        raise ValueError("incomplete handoff: require " + ", ".join(_STATE_KEYS))
    record = {**state, "at": datetime.now(SHANGHAI).isoformat(timespec="seconds")}
    return "LA_STATE " + json.dumps(
        record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def append_round(started_ms, lines, state, *, managed=False):
    """Append once per overview, then verify the exact bytes under the same lock."""
    import fcntl

    if type(started_ms) is not int or not 0 < started_ms <= _now():
        raise ValueError("use overview started_ms")
    if type(managed) is not bool or not isinstance(lines, (list, tuple)):
        raise ValueError("expected lines and a management flag")
    if not 0 < len(lines) < (40 if managed else 15):
        raise ValueError("journal limit includes LA_STATE")
    for line in lines:
        if (
            not isinstance(line, str)
            or not line.strip()
            or line.splitlines() != [line]
            or line.lstrip().startswith("LA_STATE")
        ):
            raise ValueError("expected one analysis line per item")
    if not isinstance(state, dict):
        raise TypeError("expected handoff dict")
    record = state_line({**state, "started_ms": started_ms})
    if len(record.splitlines()) != 1:
        raise ValueError("invalid state line")
    saved = json.loads(record[9:])
    day = datetime.fromisoformat(saved["at"]).date()
    path = Path("auto_entry") / f"{day}.md"
    if path.parent.is_symlink():
        raise ValueError("unexpected journal directory")
    # Midnight retries must not create a second handoff under a new date.
    if datetime.fromtimestamp(started_ms / 1000, SHANGHAI).date() != day:
        previous_day = datetime.fromtimestamp(started_ms / 1000, SHANGHAI).date()
        old = path.with_name(f"{previous_day}.md")
        if old.is_symlink() or (
            old.is_file()
            and f'"started_ms":{started_ms}' in old.read_text(encoding="utf-8")
        ):
            raise ValueError("inspect previous journal before retry")
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a+b") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        raw = file.read()
        prior = raw.decode().splitlines()
        for index in range(len(prior) - 1, -1, -1):
            if not prior[index].startswith("LA_STATE "):
                continue
            if f'"started_ms":{started_ms}' not in prior[index]:
                continue
            previous = json.loads(prior[index][9:])
            if previous.get("started_ms") == started_ms:
                expected = json.dumps({**saved, "at": previous["at"]}, sort_keys=True)
                if json.dumps(previous, sort_keys=True) != expected or prior[
                    index - len(lines) : index
                ] != list(lines):
                    raise ValueError("journal conflict, inspect original")
                return {
                    "status": "already_saved",
                    "line": index + 1,
                    "at": previous["at"],
                }
        prefix = b"\n" if raw and not raw.endswith(b"\n") else b""
        block = prefix + ("\n".join([*lines, record]) + "\n").encode()
        file.write(block)
        file.flush()
        os.fsync(file.fileno())
        file.seek(len(raw))
        if file.read() != block:
            raise OSError("journal changed, inspect before retry")
    return {
        "status": "verified",
        "line": len(prior) + len(lines) + 1,
        "at": saved["at"],
    }


def bars(symbol, interval, limit=20):
    """Return the actual closed rows, not the paged envelope or a live quote."""
    if symbol not in SYMBOLS or type(limit) is not int or not 1 <= limit <= 300:
        raise ValueError("expected a tracked symbol and 1-300 closed bars")
    interval = interval.lower()
    data = _read(
        "get_symbol_bars",
        symbol=symbol,
        interval=interval,
        limit=max(3, limit),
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
    return [_Bar(row) for row in (rows[-limit:] if limit < 3 else rows)]


class _Bar(dict):
    """Support OHLC shorthand without duplicating price columns in JSON."""

    def __missing__(self, key):
        if key in ("open", "high", "low", "close"):
            return self[key + "_price"]
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def candles(*requests, emit=True):
    """Read each requested closed series once, keeping the longest requested tail."""
    limits = {}
    for symbol, interval, count in requests:
        if (
            symbol not in SYMBOLS
            or not isinstance(interval, str)
            or not interval
            or type(count) is not int
            or not 1 <= count <= 300
        ):
            raise ValueError(
                "expected (symbol, interval, count) with 1-300 closed bars"
            )
        key = (symbol, interval.lower())
        limits[key] = max(count, limits.get(key, 0))
    if not limits:
        raise ValueError("specify at least one series")
    series = {}
    errors = {}
    for (symbol, interval), count in limits.items():
        key = f"{symbol} {interval}"
        try:
            rows = bars(symbol, interval, count)
            series[key] = _table(rows)
            if len(rows) < count:
                errors[key] = f"short history: {len(rows)}/{count}"
        except Exception as exc:  # noqa: BLE001 - keep other reads and flag each gap
            errors[key] = type(exc).__name__
    result = {"series": series, "errors": errors}
    if emit:
        _emit("LA-BARS/1", result)
    return result


def refresh(*sources, emit=False):
    """One fresh pass over requested sources. A failed read stays explicit."""
    reads = {
        "positions": lambda: _read(
            "get_trader_open_positions", trader_id="LangAlpha", account_key="primary"
        ),
        "orders": lambda: _all_pages("list_open_orders"),
        "active": lambda: _all_pages("list_active_positions"),
        "risk": lambda: _read("get_risk_view"),
        "alerts": lambda: _read("list_active_alerts"),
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
            "orders/active: all pages, list of dicts incl IDs. Filter locally; list_open_orders has no trader_id. positions.positions: list"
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
        display = dict(snapshot)
        if snapshot.get("started_ms"):
            display["journal_usage"] = (
                "After checks and separate records: from robat_round.focus import append_round; "
                f"print(append_round({snapshot['started_ms']}, lines, state, managed=False)). "
                "lines: 1-14 single-line strings (1-39 with managed=True for action/management). "
                "state dict keys: " + ", ".join(_STATE_KEYS) + ". "
                "LA_STATE/time added automatically. verified/already_saved confirms readback."
            )
        _emit("LA-READ/2", display)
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
                "batch(*pairs, sources=('orders','positions','risk','alerts')) includes "
                "round_snapshot --detail, candidates, entry checks and fresh reads. "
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
        "fee_per_side": learning["mechanics"].get("fee_per_side")
        if isinstance(learning.get("mechanics"), dict)
        else None,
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


def _candidate_pairs(args):
    """Validate all explicit directions before starting any read or detail panel."""
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        args = args[0]
    if len(args) == 2 and args[0] in SYMBOLS:
        args = (args,)
    pairs = []
    for item in args:
        if isinstance(item, str):
            item = item.split()
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 2
            or item[0] not in SYMBOLS
            or item[1] not in ("LONG", "SHORT")
        ):
            raise ValueError("expected ('BTCUSDT', 'LONG') or 'BTCUSDT SHORT' per pair")
        pairs.append(tuple(item))
    return list(dict.fromkeys(pairs))


class _Candidates(dict):
    """Allow the batch lookup spelling without adding a recursive JSON key."""

    def __missing__(self, key):
        if key == "candidates":
            return self
        raise KeyError(key)

    def get(self, key, default=None):
        return self if key == "candidates" else super().get(key, default)


def candidates(*pairs, emit=True, grouped=False):
    """Print a comparison and return full results keyed by 'SYMBOL SIDE'."""
    results = _Candidates()
    screens = {}
    for symbol, side in _candidate_pairs(pairs):
        key = symbol + " " + side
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


def _entry_match(order, pending):
    """Match a single open entry across two observations. No inference of a fill."""
    created = datetime.fromisoformat(order["created_at"])
    if created.tzinfo is None:
        raise ValueError("missing order time zone")
    return (
        order["symbol"] == pending["symbol"]
        and order["side"] == pending["side"]
        and int(created.timestamp() * 1000) == pending["created_ms"]
        and Decimal(str(order["price"])) == Decimal(str(pending["limit"]))
    )


def _pending_checks(candidates, orders):
    """Join candidate ledger rows to the fresh open-order page, including differences."""
    from .mechanics import check_order

    checks = []
    for pair, candidate in candidates.items():
        live = [
            order
            for order in orders
            if order["account_key"] == "primary"
            and str(order["trader_id"]).lower() == "langalpha"
            and order["role"].lower() == "entry"
            and order["symbol"] + " " + order["side"] == pair
        ]
        snapshot = candidate.get("learning", {}).get("pending_review") or {}
        if snapshot.get("status") != "ledger_snapshot":
            checks.append({"pair": pair, "check": "missing_snapshot"})
            continue
        pending = snapshot["orders"]
        if not isinstance(pending, list):
            raise TypeError("missing ledger rows")
        for row in pending:
            item = {
                "pair": pair,
                "entry_row": row["entry_row"],
                "as_of_ms": candidate["as_of_ms"],
                "check": "recheck_identity",
            }
            checks.append(item)
            matches = [order for order in live if _entry_match(order, row)]
            if (
                len(matches) != 1
                or sum(_entry_match(matches[0], r) for r in pending) != 1
            ):
                continue
            order = matches[0]
            item["order_key"] = order["order_key"]
            item.update(
                limit=row["limit"],
                initial_stop=row.get("initial_stop"),
                first_target=row.get("first_target"),
            )
            qty = Decimal(str(order["executed_qty"]))
            if (
                not qty.is_finite()
                or qty < 0
                or qty != Decimal(str(row["executed_qty"]))
                or order["status"] != row["status"]
            ):
                item["check"] = "recheck_status_or_fill"
                continue
            if qty or order["status"] != "NEW":
                item["check"] = "recheck_fill_and_protection"
                continue
            if (
                order.get("order_type") != "LIMIT"
                or not order["order_key"]
                or not row["entry_row"]
            ):
                continue
            item["check"] = "same_fields"
            try:
                metrics = check_order(
                    row["side"],
                    "LIMIT",
                    entry=row["limit"],
                    stop=row["initial_stop"],
                    target=row["first_target"],
                    budget=1,
                    fee=candidate["fee_per_side"],
                )
                item["stop_pct"] = round(float(metrics["risk_fraction"]) * 100, 6)
                item["net_r_to_first_est"] = round(float(metrics["net_r_estimate"]), 4)
            except (ValueError, KeyError, ArithmeticError):
                item["check"] = "recheck_terms"
        for order in live:
            if not any(_entry_match(order, row) for row in pending):
                checks.append(
                    {
                        "pair": pair,
                        "check": "live_only",
                        "order_key": order["order_key"],
                    }
                )
    return checks


def batch(*pairs, sources=(), deep=True, emit=True, supplement=False):
    """Compare selected sides alongside one detail panel and a fresh account read."""
    pairs = _candidate_pairs(pairs)
    if not pairs:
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
        if result["live"].get("orders") is not None:
            try:
                checks = _pending_checks(result["candidates"], result["live"]["orders"])
                result["entry_checks"] = checks
                if emit and checks:
                    _emit("LA-ENTRY/1", _table(checks))
            except (
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                InvalidOperation,
                OverflowError,
            ) as exc:
                result["errors"]["entry_checks"] = type(exc).__name__
                if emit:
                    _emit("DETAIL_RECHECK", {"entry_checks": type(exc).__name__})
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
            f"Cases and decisions.cases are columns/rows or []. {hint} "
            "Use r['live'] for requested sources; orders is a list, positions['positions'] a list. "
            "Recheck changes, stale data and live execution separately."
        )
    return result
