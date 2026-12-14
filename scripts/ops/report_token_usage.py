"""Read-only token report. Run with the backend's DB_* environment.

    python -m scripts.ops.report_token_usage --hours 24

Each measured model call belongs to one stage. Tool counts describe model
requests and text seen in their inputs, not executions or separate charges.
Older calls without a profile still contribute to the unprofiled stage.
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

import psycopg

from scripts.ops._db import build_db_uri

_QUERY = """
    SELECT task.automation_id, a.name,
           u.token_usage::jsonb -> 'per_call_costs'
    FROM conversation_usages u
    LEFT JOIN (
        SELECT DISTINCT ON (conversation_response_id) conversation_response_id, automation_id
        FROM automation_executions WHERE conversation_response_id IS NOT NULL
        ORDER BY conversation_response_id, created_at DESC, automation_execution_id
    ) task USING (conversation_response_id)
    LEFT JOIN automations a ON a.automation_id = task.automation_id
    WHERE u.created_at >= %s AND u.created_at < %s
      AND u.token_usage IS NOT NULL
"""


def summarize(rows):
    tasks = {}
    totals = Counter()
    for task_id, name, calls in rows:
        task = tasks.setdefault(str(task_id) if task_id else "unlinked", {
            "name": name,
            "usage_rows": 0,
            "stages": defaultdict(Counter),
            "tools": defaultdict(Counter),
            "totals": Counter(),
        })
        task["usage_rows"] += 1
        for call in calls or ():
            profile = call.get("profile") or {}
            stage = profile.get("stage", "unprofiled")
            inputs = call.get("input_tokens") or 0
            cached = call.get("cached_tokens") or 0
            outputs = call.get("output_tokens") or 0
            usage = {
                "calls": 1,
                "profiled_calls": int(bool(profile)),
                "input_tokens": inputs,
                "cached_tokens": cached,
                "uncached_input_tokens": inputs - cached,
                "output_tokens": outputs,
                "total_tokens": inputs + outputs,
            }
            totals.update(usage)
            task["totals"].update(usage)
            task["stages"][stage].update(usage)
            for tool, counts in profile.get("tools", {}).items():
                task["tools"][tool].update(counts)
    for task in tasks.values():
        task["tools"] = dict(sorted(
            task["tools"].items(),
            key=lambda item: item[1]["result_tokens_est"] + item[1]["history_tokens_est"],
            reverse=True,
        ))
    return {"totals": totals, "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=24, help="Look back by usage creation time")
    args = parser.parse_args()
    if args.hours <= 0:
        parser.error("--hours must be positive")
    end = datetime.now(UTC)
    start = end - timedelta(hours=args.hours)
    with psycopg.connect(build_db_uri()) as conn:
        conn.read_only = True
        with conn.cursor(name="token_report") as cursor:
            cursor.execute(_QUERY, (start, end))
            report = summarize(cursor)
    print(json.dumps({
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "tool_estimate": "ceil(UTF-8 text bytes / 3) per result, included in input; history counts repeats",
        **report,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
