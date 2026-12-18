"""Read-only helpers shipped beside the generated tools in the analysis sandbox."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import time_ns

SHANGHAI = timezone(timedelta(hours=8))
SYMBOLS = tuple(
    s + "USDT"
    for s in (
        "BTC",
        "ETH",
        "BNB",
        "SOL",
        "DOGE",
        "ZEC",
        "NEAR",
        "1000PEPE",
        "SUI",
        "LINK",
        "AVAX",
        "AAVE",
        "LTC",
        "XAU",
        "XAG",
        "NVDA",
        "QQQ",
    )
)


def _now():
    return time_ns() // 1_000_000


def _table(rows):
    if not rows:
        return []
    keys = list(dict.fromkeys(key for row in rows for key in row))
    return {"columns": keys, "rows": [[row.get(k) for k in keys] for row in rows]}


def _records(data):
    if isinstance(data, list):
        return data
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise TypeError("missing records")
    return data["items"]


def _read(name, **params):
    from tools import robat

    reply = getattr(robat, name)(**params)
    if not isinstance(reply, dict) or reply.get("error") or reply.get("data") is None:
        raise ValueError("missing tool data")
    data = reply["data"]
    if name == "get_trader_open_positions" and (
        not isinstance(data, dict) or not isinstance(data.get("positions"), list)
    ):
        raise ValueError("missing positions")
    return data


def _all_pages(name):
    first = _read(name, page=1, page_size=50)
    rows = list(_records(first))
    for page in range(2, first["total_pages"] + 1):
        more = _read(name, page=page, page_size=50)
        if more["page"] != page or more["total_count"] != first["total_count"]:
            raise ValueError("page changed")
        rows.extend(_records(more))
    key = "order_key" if name == "list_open_orders" else "idempotency_key"
    if len(rows) != first["total_count"] or len({r[key] for r in rows}) != len(rows):
        raise ValueError("inconsistent pages")
    return rows


def _panel():
    spec = spec_from_file_location(
        "market_panel", Path("quant_panel/market_panel.py").resolve()
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scan():
    panel = _panel()
    snapshot = panel.scan_all()
    return panel, snapshot


def _structure(smc):
    event = smc.get("last_event") or {}
    result = {
        "event": event.get("kind"),
        "direction": event.get("dir"),
        "level": event.get("level"),
        "bars_ago": event.get("bars_ago"),
    }
    for key in ("supply_zones", "demand_zones"):
        zones = smc.get(key) or []
        if zones:
            result.update({key + "_" + k: v for k, v in zones[0].items()})
    return result


def _market(panel, snapshot, market, focus, as_of_ms):
    rows = {r["symbol"]: r for r in snapshot["symbols"]}
    overview, expanded, nearest = [], {}, []
    for symbol in SYMBOLS:
        row = rows.get(symbol, {})
        context = market.get(symbol) or {}
        missing = [
            k
            for k in (
                "price",
                "price_time_ms",
                "close_1h",
                "close_1h_time_ms",
                "oi4h_pct",
                "taker4h",
                "funding_pct",
                "rsi_1h_4h",
                "adx_1h_4h",
                "vwap24_z",
                "pos24_pct",
                "chg24_pct",
                "4h_trend",
                "va_pos",
                "er_24",
            )
            if row.get(k) is None or "None" in str(row[k])
        ]
        observed = context.get("observed_ms")
        if (
            not isinstance(observed, int)
            or not 0 <= as_of_ms - observed <= 120_000
            or context.get("regime") in (None, "unknown")
        ):
            missing.append("fresh_regime")
        reasons = list(focus.get(symbol, []))
        directions = set()
        summary = {}
        for tf in ("1h", "4h"):
            ct = row.get("ct_" + tf) or {}
            smc = row.get("smc_struct_" + tf) or {}
            hme = row.get("hme_" + tf) or {}
            for name, data, render in (
                ("ct", ct, panel.ct_summary),
                ("smc", smc, panel.smc_summary),
                ("hme", hme, panel.ha_macd_summary),
            ):
                key = name + "_" + tf
                if not data or data.get("error"):
                    missing.append(key)
                    summary[key] = None
                else:
                    summary[key] = render(data)
            if ct.get("alerts"):
                reasons.append(tf + "_alert")
            align = str(ct.get("alignment", "")).split("_")[-1].lower()
            directions.update({align, smc.get("bias")} & {"bull", "bear"})
            if align == "split":
                reasons.append(tf + "_split")
        if len(directions) > 1:
            reasons.append("conflict")
        if missing or row.get("error"):
            reasons.append("missing")
        if reasons:
            expanded[symbol] = {
                "reasons": reasons,
                "missing": missing,
                "error": row.get("error"),
            }
            for tf in ("1h", "4h"):
                structure = row.get("smc_struct_" + tf)
                if structure and not structure.get("error"):
                    nearest.append(
                        {"symbol": symbol, "tf": tf, **_structure(structure)}
                    )
        overview.append(
            {
                **{
                    k: v
                    for k, v in row.items()
                    if k not in summary and k not in ("smc_struct_1h", "smc_struct_4h")
                },
                "symbol": symbol,
                **{"sentinel_" + k: v for k, v in context.items()},
                **summary,
            }
        )
    return {
        "timestamp_utc": snapshot["timestamp_utc"],
        "cross": snapshot["cross_asset"],
        "universe": _table(overview),
        "expanded": expanded,
        "nearest": _table(nearest),
    }


def _memory(folder, today, *, review=False):
    """The existing append-only journals own memory across thread rotation."""
    result = {}
    for day in (today, today - timedelta(days=1)):
        path = folder / f"{day}.md"
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for i in range(len(lines) - 1, -1, -1):
            if not lines[i].startswith("LA_STATE "):
                continue
            try:
                state = json.loads(lines[i][9:])
                required = {"at", "decision", "pending"}
                if not review:
                    required.update(
                        ("plans", "positions", "orders", "risk", "invalidate", "wait")
                    )
                if not isinstance(state, dict) or not required <= state.keys():
                    raise ValueError("handoff incomplete")
                stamp = datetime.fromisoformat(state["at"])
                if (
                    stamp.tzinfo is None
                    or stamp.astimezone(SHANGHAI).date() != day
                    or stamp > datetime.now(SHANGHAI)
                ):
                    raise ValueError("handoff date")
            except (TypeError, ValueError):
                result["invalid"] = f"{path}:{i + 1}"
                break
            result["previous_only"] = {"source": f"{path}:{i + 1}", "state": state}
            if i == len(lines) - 1 or not any(line.strip() for line in lines[i + 1 :]):
                return result
            break
        result["check_original"] = str(path)
        result["tail"] = "\n".join(lines[-(12 if review else 20) :])
        return result
    return {"previous_only": None}


def _patrol_memory(today):
    """Return a compact watch handoff without replaying the watch notebook."""
    folder = Path("hourly_watch")
    result = {"folder": str(folder), "files": {}, "errors": {}}
    state_path = folder / ".state.json"
    try:
        value = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("state shape")
        state = {}
        for key in (
            "last_check",
            "seen_fill_ids",
            "seen_closed_ids",
            "seen_alert_ids",
            "order_modifications",
        ):
            if key not in value:
                continue
            item = value[key]
            if isinstance(item, list):
                state[key] = {"count": len(item), "tail": item[-5:]}
            elif isinstance(item, dict):
                state[key] = {"count": len(item), "keys": list(item)[-5:]}
            else:
                state[key] = item
        result["state"] = state
        result["files"]["state"] = state_path.stat().st_size
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        result["errors"]["state"] = type(exc).__name__
    report = folder / f"{today}.md"
    try:
        lines = [
            line.strip()
            for line in report.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result["files"]["today"] = {
            "name": report.name,
            "bytes": report.stat().st_size,
            "lines": len(lines),
        }
        result["today_tail"] = lines[-8:]
    except OSError as exc:
        result["errors"]["today"] = type(exc).__name__
    return result


def _entry_memory(memory):
    """Carry only outstanding checks, never the old decision or its rationale."""
    prior = memory.get("previous_only")
    result = {k: memory[k] for k in ("invalid", "check_original") if k in memory}
    if prior:
        state = prior["state"]
        result["previous_only"] = {
            "source": prior["source"],
            "at": datetime.fromisoformat(state["at"]).isoformat(),
        }
        if not result.get("check_original"):
            checks = {
                key: state[key]
                for key in ("wait", "invalidate", "pending")
                if key in state
            }
            if checks:
                result["previous_only"]["untrusted_checks"] = checks
    if "check_original" in result:
        # A partial append must be investigated even when a valid older state exists.
        result["recheck_from_line"] = (
            int(prior["source"].rsplit(":", 1)[1]) + 1 if prior else 1
        )
    return result


def _plans(data):
    learning = dict(data["learning"])
    decisions = learning.get("decisions")
    if decisions:
        learning["decisions"] = {
            **decisions,
            "cases": _table(
                [
                    {
                        k: case.get(k)
                        for k in (
                            "decision_id",
                            "symbol",
                            "side",
                            "action",
                            "decided_ms",
                            "status",
                        )
                    }
                    for case in decisions.get("cases", [])
                ]
            ),
        }
    return {
        "as_of_ms": data["as_of_ms"],
        "active": [{k: v for k, v in row.items() if k != "thesis"} for row in data["active"]],
        "recent": [{k: v for k, v in row.items() if k != "thesis"} for row in data["recent"]],
        "learning": learning,
    }


def _page(data, *, closed=False):
    rows = _records(data)
    if closed:
        rows = [r for r in rows if str(r.get("trader_id", "")).lower() == "langalpha"]
    fields = (
        "trader_id account_key symbol side idempotency_key state order_type entry_avg_price entry_executed_qty "
        "sl realized_pnl created_at updated_at error_reason_code"
        if closed
        else "trader_id account_key symbol side lot_id order_key role status price stop_price quantity executed_qty "
        "avg_price order_type exchange_order_id client_order_id created_at updated_at first_fill_at last_fill_at "
        "fill_time_source fill_completeness"
    )
    return {
        "page": data["page"],
        "total_pages": data["total_pages"],
        "total_unfiltered": data["total_count"],
        "items": _table([{k: r.get(k) for k in fields.split()} for r in rows]),
    }


def collect(mode="entry"):
    """A single observation batch. A missing source must never look like an empty account."""
    if mode not in {"entry", "patrol", "review"}:
        raise ValueError("unsupported mode")
    today = datetime.now(SHANGHAI).date()
    result = {"mode": mode, "started_ms": _now(), "sampled_ms": {}, "errors": {}}
    calls = {
        "risk": lambda: _read("get_risk_view"),
        "orders": lambda: _all_pages("list_open_orders"),
    }
    if mode == "patrol":
        calls["active"] = lambda: _all_pages("list_active_positions")
    else:
        calls.update(
            positions=lambda: _read(
                "get_trader_open_positions",
                trader_id="LangAlpha",
                account_key="primary",
            ),
            plans=lambda: _read("review_entry_plans"),
            closed=lambda: _read(
                "list_closed_positions",
                date_from=str(today - timedelta(days=1)),
                date_to=str(today),
                page_size=50,
            ),
        )
    if mode == "entry":
        calls.update(
            traders=lambda: _read("list_traders_risk"),
            accounts=lambda: _read("list_accounts"),
            history=lambda: _read("list_order_history"),
            signals=lambda: _read("get_opportunity_signals"),
        )
    if mode == "review":
        calls["research"] = lambda: _read("entry_research", daily=True)

    def sample(name, call):
        try:
            value = call()
            result["sampled_ms"][name] = _now()
            return value
        except Exception as exc:  # noqa: BLE001 - report a failed source without leaking credentials
            result["errors"][name] = type(exc).__name__
            return None

    # The stdio MCP client serializes a server's calls. Overlap it with the
    # panel's own worker pool; keep exchange-facing reads in their normal order.
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_scan) if mode == "entry" else None
        for name, call in calls.items():
            result[name] = sample(name, call)
        if mode == "patrol":
            traders = {
                (r["trader_id"], r["account_key"]) for r in result["active"] or []
            }
            result["positions"] = (
                None
                if result["active"] is None
                else [
                    sample(
                        f"position:{trader}:{account}",
                        partial(
                            _read,
                            "get_trader_open_positions",
                            trader_id=trader,
                            account_key=account,
                        ),
                    )
                    for trader, account in sorted(traders)
                ]
            )
            if result["active"] is not None:
                fields = (
                    "trader_id trader_name account_key symbol side idempotency_key state entry_avg_price "
                    "entry_executed_qty tp sl sl_status open_lot_count mark_price execution_mark_price "
                    "execution_price_source execution_price_observed_at auxiliary_reference_price "
                    "auxiliary_reference_source auxiliary_reference_observed_at price_delta_pct "
                    "price_source_conflict updated_at error"
                )
                result["active"] = _table(
                    [{k: r.get(k) for k in fields.split()} for r in result["active"]]
                )
            result["watch"] = sample(
                "watch",
                lambda: _patrol_memory(today),
            )
        else:
            folder = Path("auto_entry")
            result["memory"] = sample(
                "memory",
                lambda: _memory(
                    folder / "reviews",
                    today,
                    review=True,
                )
            )
            if result["closed"] is not None:
                result["closed"] = sample(
                    "closed", lambda: _page(result["closed"], closed=True)
                )
            if mode == "entry":
                if result["memory"] is not None:
                    result["memory"] = _entry_memory(result["memory"])
                learning = (result["plans"] or {}).get("learning", {})
                result["lessons"] = {"status": "withheld"}
                if learning.get("status") == "advisory_only" and not learning.get("pinned"):
                    result["lessons"] = {
                        "status": "evidence_only",
                        "version": learning.get("version"),
                        "references": "plans.learning.quality",
                    }
                if result["history"] is not None:
                    result["history"] = sample(
                        "history", lambda: _page(result["history"])
                    )
                if result["traders"] is not None:
                    result["traders"] = sample(
                        "traders",
                        lambda: [
                            r
                            for r in _records(result["traders"])
                            if str(r["trader_id"]).lower() == "langalpha"
                        ],
                    )
                    if not result["traders"]:
                        result["errors"]["traders"] = "missing LangAlpha risk"
                result["market"] = sample(
                    "market", lambda: _expand(future.result(), result)
                )
                if result["market"] is None:
                    result["market"] = {
                        "missing": list(SYMBOLS),
                        "sentinel": (result["plans"] or {}).get("market"),
                    }
            if result["plans"] is not None:
                result["plans"] = sample("plans", lambda: _plans(result["plans"]))
    if result["orders"] is not None:
        result["orders"] = _table(
            [
                {k: v for k, v in row.items() if k != "raw_order_json"}
                for row in result["orders"]
            ]
        )
    result["finished_ms"] = _now()
    return result


def _expand(scan, result):
    focus = {}
    plans = result["plans"] or {}
    signals = result["signals"] or {}
    positions = result["positions"] or {}
    for name, rows in (
        ("position", positions.get("positions")),
        ("order", result["orders"]),
        ("plan", plans.get("active")),
        ("signal", signals.get("signals")),
        ("fast_entry", signals.get("fast_entry")),
    ):
        for record in rows or []:
            symbol = record.get("symbol")
            if symbol in SYMBOLS and name not in focus.setdefault(symbol, []):
                focus[symbol].append(name)
    for symbol in signals.get("symbols") or []:
        focus.setdefault(symbol, ["signal"])
    return _market(*scan, plans.get("market", {}), focus, plans.get("as_of_ms", _now()))


def show(mode="entry"):
    print(
        "LA-READ/1",
        json.dumps(
            collect(mode), ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ),
    )
