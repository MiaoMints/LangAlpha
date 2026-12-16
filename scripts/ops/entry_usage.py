"""Report per-run model usage from the existing ledger, without reading prompts."""

import argparse

import psycopg

from scripts.ops._db import build_db_uri


def usage(calls):
    if not calls:
        return None
    inputs = [row["input_tokens"] for row in calls]
    total = sum(inputs)
    hits = [row.get("cached_tokens") for row in calls]
    known = all(
        type(n) is int and 0 <= n <= size for n, size in zip(hits, inputs, strict=True)
    )
    return {
        "calls": len(inputs),
        "first": inputs[0],
        "peak": max(inputs),
        "input": total,
        "cached": sum(hits) if known else None,
        "uncached": total - sum(hits) if known else None,
        "output": sum(row["output_tokens"] for row in calls),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.limit <= 500:
        parser.error("limit must be between 1 and 500")
    with psycopg.connect(build_db_uri()) as db:
        db.read_only = True
        db.execute("SET LOCAL TIME ZONE 'Asia/Shanghai'")
        db.execute("SET LOCAL statement_timeout='10s'")
        rows = db.execute(
            """
            SELECT e.started_at, e.status, u.token_usage->'per_call_costs'
              FROM automation_executions e
              JOIN automations a USING (automation_id)
              LEFT JOIN conversation_usages u ON u.conversation_response_id=e.conversation_response_id
             WHERE starts_with(a.instruction, '[LA-ROUND/1:entry]')
               AND e.started_at IS NOT NULL
             ORDER BY e.started_at DESC LIMIT %s
            """,
            (args.limit,),
        )
        for stamp, status, calls in rows:
            print(
                stamp.isoformat(timespec="seconds"),
                status,
                usage(calls) or "unavailable",
            )


if __name__ == "__main__":
    main()
