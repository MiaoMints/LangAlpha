"""Stable projections of successful read results in one entry run only."""

import json
import re
from datetime import datetime, timedelta

from langchain_core.messages import AIMessage, ToolMessage

from src.robat_round import SHANGHAI, SYMBOLS

_TAIL = re.compile(r"tail\s+-(?:n\s*)?\d+\s+(?:\./)?(auto_entry/(\d{4}-\d\d-\d\d)\.md)")
_CANDIDATE = re.compile(r"([A-Z0-9]+USDT) (LONG|SHORT) ")
_REQUIRED = {
    "plans",
    "positions",
    "orders",
    "risk",
    "invalidate",
    "decision",
    "wait",
    "pending",
}


def _journal_tail(command, text):
    """Keep the latest complete round and any following partial append."""
    match = _TAIL.fullmatch(command.strip())
    if not match or text.count("LA_STATE ") < 2:
        return text
    lines = text.splitlines(keepends=True)
    checkpoints = [i for i, line in enumerate(lines) if line.startswith("LA_STATE ")]
    if len(checkpoints) < 2:
        return text
    # A malformed record before both boundaries belongs to a superseded run.
    previous = None
    for index in checkpoints[-2:]:
        state = json.loads(lines[index][9:])
        if not isinstance(state, dict) or not _REQUIRED.issubset(state):
            return text
        stamp = datetime.fromisoformat(state["at"])
        if (
            stamp.utcoffset() != timedelta(hours=8)
            or stamp.date().isoformat() != match[2]
            or stamp > datetime.now(SHANGHAI)
            or (previous and stamp <= previous)
        ):
            return text
        previous = stamp
    return (
        f"Historical journal {match[1]}: {len(checkpoints) - 1} earlier handoffs omitted. "
        "Read specific lines for evidence. Latest round and subsequent notes:\n"
        + "".join(lines[checkpoints[-2] + 1 :])
    )


def _order_changes(table, seen, location):
    """Compare against a visible full snapshot, never against a previous delta."""
    if not isinstance(table, dict) or set(table) != {"columns", "rows"}:
        return None
    columns, rows = table["columns"], table["rows"]
    required = {
        "order_key",
        "account_key",
        "symbol",
        "trader_id",
        "status",
        "executed_qty",
    }
    if not required.issubset(columns) or len(set(columns)) != len(columns):
        return None
    index = columns.index("order_key")
    current = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            return None
        key = row[index]
        if not isinstance(key, str) or not key or key in current:
            return None
        current[key] = json.dumps(row, ensure_ascii=False, allow_nan=False)
    identity = ("full-orders", tuple(columns))
    if identity not in seen:
        seen[identity] = (location, current)
        return None
    source, previous = seen[identity]
    same = [k for k, value in current.items() if previous.get(k) == value]
    if not same:
        return None
    unchanged = set(same)
    return {
        "compared_to": source,
        "current_count": len(rows),
        "unchanged_order_keys": same,
        "absent_order_keys": [k for k in previous if k not in current],
        "new_or_changed": {
            "columns": columns,
            "rows": [row for row in rows if row[index] not in unchanged],
        },
    }


def _valid_table(table):
    if not isinstance(table, dict) or set(table) != {"columns", "rows"}:
        return False
    names, rows = table["columns"], table["rows"]
    return (
        isinstance(names, list)
        and bool(names)
        and all(isinstance(key, str) and key for key in names)
        and len(names) == len(set(names))
        and isinstance(rows, list)
        and all(isinstance(row, list) and len(row) == len(names) for row in rows)
    )


def _pack_table(table, nested=()):
    """Factor only exact common values. Keep each row individually addressable."""
    if not _valid_table(table) or len(table["rows"]) < 2:
        return table
    names = table["columns"]
    common = {}
    columns = []
    data = []
    for key, values in zip(names, zip(*table["rows"], strict=True), strict=True):
        if (
            key not in ("symbol", "pair", "tf")
            and len({json.dumps(v, allow_nan=False) for v in values}) == 1
        ):
            common[key] = values[0]
        elif key in nested and all(isinstance(v, dict) and v for v in values):
            fields = list(dict.fromkeys(field for v in values for field in v))
            for field in fields:
                columns.append(f"{key}.{field}")
                # Missing and explicit null are different feed states.
                data.append([v.get(field, {"absent": True}) for v in values])
        else:
            columns.append(key)
            data.append(values)
    if not columns or len(set(columns)) != len(columns) or common.keys() & set(columns):
        return table
    result = {"columns": columns, "rows": list(zip(*data, strict=True))}
    if common:
        result["same_for_all_rows"] = common
    return result if len(json.dumps(result)) < len(json.dumps(table)) else table


def _share_headers(tables):
    """Keep every value and empty list; share only identical nonempty schemas."""
    if not all(_valid_table(t) and t["rows"] for t in tables):
        return None
    columns = tables[0]["columns"]
    if any(t["columns"] != columns for t in tables):
        return None
    return columns


def _case_tables(table):
    """Keep cases attached to their pair, with one header per type of evidence."""
    names = table["columns"]
    rows = table["rows"]
    shared = {}
    for field in ("decisions", "cases"):
        if field not in names:
            continue
        index = names.index(field)
        values = [row[index] for row in rows]
        if field == "cases":
            if not all(
                isinstance(v, dict) and set(v) == {"wins", "losses"} for v in values
            ):
                continue
            values = [group for v in values for group in v.values()]
        tables = [v for v in values if v != []]
        if len(tables) < 2 or not (columns := _share_headers(tables)):
            continue
        shared[field] = columns
        for row in rows:
            if field == "cases":
                row[index] = {
                    group: v["rows"] if v else [] for group, v in row[index].items()
                }
            else:
                row[index] = row[index]["rows"] if row[index] else []
    return shared


def _comparison_view(payload, seen, location):
    """A repeated pair may share an exact closed frame, never its live review."""
    data = json.loads(payload)
    if set(data) != {"candidates", "frames"} or not data["frames"]:
        return payload
    frames = data["frames"]
    if not _valid_table(frames) or not _valid_table(data["candidates"]):
        return payload
    if not frames["rows"] or not data["candidates"]["rows"]:
        return payload
    names = frames["columns"]
    if names[:3] != ["pair", "tf", "close_ms"] or len(set(names)) != len(names):
        return payload
    if data["candidates"]["columns"][0] != "pair":
        return payload
    pairs = {row[0] for row in data["candidates"]["rows"]}
    current = []
    repeated = []
    identities = set()
    for row in frames["rows"]:
        identity = tuple(row[:3])
        if not all(identity) or row[0] not in pairs or identity in identities:
            return payload
        identities.add(identity)
        key = ("frame", tuple(names), json.dumps(row, allow_nan=False))
        if key in seen:
            repeated.append([*row[:3], seen[key]])
        else:
            current.append(row)
    for row in current:
        seen[("frame", tuple(names), json.dumps(row, allow_nan=False))] = location
    if repeated:
        data["identical_frames"] = {
            "columns": [*names[:3], "identical_to"],
            "rows": repeated,
        }
    data["frames"] = _pack_table({"columns": names, "rows": current})
    shared = _case_tables(data["candidates"])
    data["candidates"] = _pack_table(data["candidates"], ("signals_15m",))
    if shared:
        data["candidates"]["shared_columns"] = shared
    result = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return result if len(result) < len(payload) else payload


def _pack_history(parent, key):
    """Share field names only for uniform historical rows, preserving nulls."""
    if not isinstance(parent, dict):
        return False
    rows = parent.get(key)
    if not isinstance(rows, list) or len(rows) < 2 or not isinstance(rows[0], dict):
        return False
    columns = list(rows[0])
    if not columns or any(
        not isinstance(row, dict) or list(row) != columns for row in rows
    ):
        return False
    table = {"columns": columns, "rows": [list(row.values()) for row in rows]}
    if len(json.dumps(table)) >= len(json.dumps(rows)):
        return False
    parent[key] = table
    return True


def _project_line(line, seen, location):
    """Refer only to exact, visible earlier values. Never infer freshness."""
    if line.startswith("LA-COMPARE/1 {"):
        return "LA-COMPARE/1 " + _comparison_view(line.split(" ", 1)[1], seen, location)
    if line.startswith(("LA-LIVE/1 ", "LA-READ/2 ", "LA-READ/1 ")):
        prefix, _, payload = line.partition(" ")
        fields = ("market", "history", "closed", "orders", "active", "accounts")
    elif line.startswith("LA-EXTRA/1 {"):
        data = json.loads(line.split(" ", 1)[1])
        bars = data.get("bars")
        if (
            not isinstance(bars, dict)
            or set(bars) != {"5m", "15m"}
            or "last3_columns" in data
        ):
            return line
        tables = [frame["last3"] for frame in bars.values()]
        if not (columns := _share_headers(tables)):
            return line
        data["last3_columns"] = columns
        for frame in bars.values():
            frame["last3"] = frame["last3"]["rows"]
        reduced = "LA-EXTRA/1 " + json.dumps(
            data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        return reduced if len(reduced) < len(line) else line
    elif (match := _CANDIDATE.match(line)) and match[1] in SYMBOLS:
        prefix = match[0].rstrip()
        payload = line[match.end() :]
        fields = ("frames", "cases", "decisions", "verified_simulations")
    else:
        return line
    data = json.loads(payload)
    if not isinstance(data, dict) or data.get("errors") or data.get("recheck"):
        return line
    if " " in prefix:
        if not data.get("as_of_ms") or not data.get("observed_ms"):
            return line
    elif not data.get("sampled_ms") or not data.get("finished_ms"):
        return line
    changed = False
    for key in fields:
        if not data.get(key):
            continue
        value = json.dumps(
            data[key], ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        if len(value) < 256:
            continue
        scope = prefix if " " in prefix else "account"
        identity = (scope, key, value)
        if identity in seen:
            data[key] = {"identical_to": seen[identity]}
            changed = True
            continue
        if key == "orders":
            delta = _order_changes(data[key], seen, location)
            if delta and len(json.dumps(delta, ensure_ascii=False)) < len(value):
                data[key] = delta
                changed = True
                continue
        seen[identity] = location
    market = data.get("market")
    if prefix == "LA-READ/2" and isinstance(market, dict) and market.get("universe"):
        for key in ("universe", "nearest"):
            if key in market:
                packed = _pack_table(market[key], ("sentinel_signals_15m",))
                changed |= packed is not market[key]
                market[key] = packed
    if prefix == "LA-READ/2":
        plans = data.get("plans")
        learning = plans.get("learning") if isinstance(plans, dict) else None
        if isinstance(learning, dict):
            changed |= _pack_history(learning, "latest")
            for field in ("filter_review_24h", "recent_disputes"):
                changed |= _pack_history(learning.get("quality"), field)
        for parent, key in (
            ("history", "items"),
            ("plans", "active"),
            ("plans", "recent"),
        ):
            section = data.get(parent)
            if isinstance(section, dict) and key in section:
                packed = _pack_table(section[key])
                changed |= packed is not section[key]
                section[key] = packed
    if not changed:
        return line
    return prefix + " " + json.dumps(data, ensure_ascii=False, separators=(",", ":"))


_PANEL_HEADER = re.compile(r"^=== ([A-Z0-9]+USDT) .*\[raw line \d+\]$")
_SECTION = re.compile(r"^(?:panel-\d+ )?\[[0-8]\. ")


def _panel_repeats(lines, seen, call_id):
    """Reference exact visible sections of archived panels within this run only."""
    if sum(line.startswith("=== round_snapshot ") for line in lines) != 1:
        return
    start = next(
        i for i, line in enumerate(lines) if line.startswith("=== round_snapshot ")
    )
    if not start or not lines[start - 1].startswith("Full historical panel: "):
        return
    end = next(
        (i for i in range(start, len(lines)) if lines[i].startswith("[elapsed] ")), None
    )
    if end is None:
        return
    symbol = None
    section = None
    for i in range(start + 1, end + 1):
        line = lines[i]
        if (
            i != end
            and not line.startswith(("=== ", "= panel-"))
            and not _SECTION.match(line)
        ):
            continue
        if symbol and section is not None:
            # Keep headings and line numbers stable, including panel-local references.
            block = tuple(lines[section:i])
            if sum(map(len, block[1:])) > 180:
                key = ("panel-section", symbol, block)
                source = seen.get(key)
                if source is None:
                    seen[key] = call_id
                elif source != call_id:
                    lines[section + 1] = (
                        f"Same displayed {symbol} section as call {source}. "
                        "See current archive for omitted details."
                    )
                    for index in range(section + 2, i):
                        lines[index] = ""
        if line.startswith("=== "):
            match = _PANEL_HEADER.fullmatch(line)
            symbol = match[1] if match and match[1] in SYMBOLS else None
        section = i if _SECTION.match(line) else None


def complete_read(code, text):
    """Do not transform a partial batch, a write, or a failed live check."""
    if (
        not isinstance(code, str)
        or not text.startswith("SUCCESS\n")
        or "robat_round" not in code
        or re.search(
            r"\b(?:submit_signal|manage_position|cancel_pending_entry|record_decision|save_entry_plan|append_round)\b",
            code,
        )
        or any(
            marker in text for marker in ("Traceback", "DETAIL_RECHECK", '"recheck":')
        )
    ):
        return False
    panel_finished = False
    for line in text.splitlines():
        if line.startswith("=== round_snapshot "):
            panel_finished = False
        elif line.startswith("[elapsed] "):
            panel_finished = True
        # The caller may print a negative diagnostic after the panel. Never
        # ignore a marker inside market data, a live result or a mixed line.
        if "SECTION_ERROR" in line and not (
            panel_finished
            and line.strip()
            in {"no SECTION_ERROR key", "SECTION_ERROR: None", "SECTION_ERROR None"}
        ):
            return False
        if line.startswith(("LA-LIVE/1 ", "LA-READ/2 ", "LA-READ/1 ")):
            data = json.loads(line.split(" ", 1)[1])
            if not isinstance(data, dict) or data.get("errors") or data.get("recheck"):
                return False
    return True


def entry_view(view, start):
    """Rebuild from the visible prefix each time, including after generic trims."""
    result = list(view)
    calls = {}
    seen = {}
    for index in range(start, len(view)):
        message = view[index]
        if isinstance(message, AIMessage):
            calls.update({tc["id"]: tc for tc in message.tool_calls})
            continue
        if not isinstance(message, ToolMessage) or message.status != "success":
            continue
        call = calls.get(message.tool_call_id)
        text = message.content
        if not call or not isinstance(text, str) or len(text) < 256:
            continue
        try:
            if call["name"] == "Bash":
                output = _journal_tail(call["args"]["command"], text)
            elif call["name"] == "ExecuteCode" and complete_read(
                call["args"]["code"], text
            ):
                pending = seen.copy()
                lines = text.split("\n")
                _panel_repeats(lines, pending, message.tool_call_id)
                output = "\n".join(
                    _project_line(
                        line, pending, f"call {message.tool_call_id} line {number}"
                    )
                    for number, line in enumerate(lines, start=1)
                )
                seen = pending
            else:
                continue
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RecursionError,
            OverflowError,
        ):
            # Partial, malformed or mixed output remains verbatim.
            continue
        if output != text:
            result[index] = message.model_copy(update={"content": output})
    return result
