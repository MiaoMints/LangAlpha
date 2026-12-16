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


def _project_line(line, seen, location):
    """Refer only to exact, visible earlier values. Never infer freshness."""
    if line.startswith(("LA-LIVE/1 ", "LA-READ/2 ", "LA-READ/1 ")):
        prefix, _, payload = line.partition(" ")
        fields = ("market", "history", "closed", "orders", "active", "accounts")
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
    if not changed:
        return line
    return prefix + " " + json.dumps(data, ensure_ascii=False, separators=(",", ":"))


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
            elif (
                call["name"] == "ExecuteCode"
                and text.startswith("SUCCESS\n")
                and "robat_round" in call["args"]["code"]
                and not re.search(
                    r"\b(?:submit_signal|manage_position|cancel_pending_entry|record_decision|save_entry_plan)\b",
                    call["args"]["code"],
                )
            ):
                pending = seen.copy()
                output = "\n".join(
                    _project_line(
                        line, pending, f"call {message.tool_call_id} line {number}"
                    )
                    for number, line in enumerate(text.split("\n"), start=1)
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
