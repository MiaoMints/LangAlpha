"""Paired, offline comparison of archived entry runs. No model or trading clients."""

import hashlib
import json
from collections import Counter
from statistics import fmean
from time import monotonic_ns

VARIANTS = ("original", "short", "modular", "independent")


def compare(runs):
    """Only compare matched snapshots. Accept outcome labels after the decision."""
    grouped = {}
    for run in runs:
        key = (run["snapshot_id"], run["as_of_ms"])
        group = grouped.setdefault(key, {})
        name = run["variant"]
        if name not in VARIANTS or name in group:
            raise ValueError("unknown or duplicate variant")
        if (
            not run["required"]
            or not run["evidence_ms"]
            or any(at > run["as_of_ms"] for at in run["evidence_ms"])
        ):
            raise ValueError("incomplete or future evidence")
        group[name] = run
    paired = [g for g in grouped.values() if set(g) == set(VARIANTS)]
    result = {
        "paired": len(paired),
        "unpaired": len(grouped) - len(paired),
        "variants": {},
    }
    for name in VARIANTS:
        totals = Counter()
        outcomes = []
        for group in paired:
            run = group[name]
            reference = group["original"]
            if (
                set(run["required"]) != set(reference["required"])
                or run["evidence_ms"] != reference["evidence_ms"]
            ):
                raise ValueError("mismatched snapshot")
            totals["misses"] += len(set(run["required"]) - set(run["checked"]))
            totals["disagreements"] += int(run["decision"] != reference["decision"])
            for field in ("input_tokens", "latency_ms"):
                totals[field] += run[field]
            # Compare only fully matured, unambiguous simulations in every arm.
            if all(
                r.get("net_r") is not None
                and not r.get("ambiguous")
                and r["outcome_ms"] > r["as_of_ms"]
                for r in group.values()
            ):
                outcomes.append(run["net_r"])
        result["variants"][name] = {
            **totals,
            "mature": len(outcomes),
            "mean_simulated_r": fmean(outcomes) if outcomes else None,
        }
    return result


def replay(snapshot, *, prompts, evaluate, score):
    """Run a frozen packet through four isolated readers before revealing any label.

    evaluate receives text only and returns a decision, checked items and measured
    input_tokens. score is the separate path simulator, called after all opinions.
    Never supply conversation history, execution clients or outcome data as facts.
    """
    stamp = snapshot["as_of_ms"]
    observations = snapshot["observations"]
    times = [row["observed_ms"] for row in observations]
    if not times or max(times) > stamp or not snapshot["required"]:
        raise ValueError("missing or future observations")
    packet = json.dumps(
        {"as_of_ms": stamp, "observations": observations},
        sort_keys=True,
        allow_nan=False,
        ensure_ascii=False,
    )
    snapshot_id = hashlib.sha256(packet.encode()).hexdigest()
    rows = []
    for name in VARIANTS:
        started = monotonic_ns()
        inputs = 0
        opinion = None
        if name == "independent":
            blind = evaluate(prompts["blind"], packet)
            inputs += blind["input_tokens"]
            opinion = blind["decision"]
        text = (
            packet
            if opinion is None
            else packet + "\nIndependent assessment: " + json.dumps(opinion)
        )
        answer = evaluate(prompts[name], text)
        rows.append(
            {
                "snapshot_id": snapshot_id,
                "variant": name,
                "as_of_ms": stamp,
                "evidence_ms": times,
                "required": snapshot["required"],
                "input_tokens": inputs + answer["input_tokens"],
                "latency_ms": (monotonic_ns() - started) / 1_000_000,
                "checked": answer["checked"],
                "decision": answer["decision"],
            }
        )
    for row in rows:
        outcome = score(row["decision"])
        if outcome:
            row.update({k: outcome[k] for k in ("net_r", "outcome_ms", "ambiguous")})
    return rows
