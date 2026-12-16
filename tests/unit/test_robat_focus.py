import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import HumanMessage

from ptc_agent.agent.middleware.compaction.rounds import _prompt
from ptc_agent.agent.middleware.runtime_context import pending_review, turn
from src.robat_round import SYMBOLS, _table, focus
from src.robat_round.comparison import VARIANTS, compare
from src.server.services import robat_entry as entry
from src.server.utils.directive_context import (
    build_directive_reminder,
    parse_directive_contexts,
)


def test_round_snapshot_is_ephemeral_but_other_directives_survive():
    task = "[LA-ROUND/1:entry]\n[ENTRY-FOCUS/1]\n[/LA-ROUND]\ncheck"
    ctx = [
        {
            "type": "directive",
            "content": 'ENTRY-FOCUS/1 {"as_of_ms":1,"status":"no_pending"}',
        }
    ]
    reminder = build_directive_reminder(parse_directive_contexts(ctx))
    message = HumanMessage(task + reminder)
    assert _prompt(message) == task and message.content.endswith(reminder)
    assert (
        _prompt(HumanMessage([{"type": "text", "text": s} for s in (task, reminder)]))
        == task
    )
    ctx.append({"type": "directive", "content": "late"})
    extra = build_directive_reminder(parse_directive_contexts(ctx))
    assert _prompt(HumanMessage(task + extra)) == task + extra
    assert _prompt(HumanMessage(task + reminder + " changed")) != task


@pytest.fixture(autouse=True)
def private_guides(monkeypatch, tmp_path):
    path = tmp_path / "sample.json"
    path.write_bytes(
        json.dumps({key: "sample " + key for key in focus.GUIDES}).encode()
    )
    monkeypatch.setattr(focus, "GUIDE_FILE", path)
    monkeypatch.setattr(
        focus, "GUIDE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )


def test_summary_preserves_all_symbols_errors_and_open_risk(monkeypatch, capsys):
    rows = [
        {
            "symbol": s,
            "price": 1,
            "sentinel_signals_15m": {"phase": "conflict"},
            "bulky": "x" * 1000,
        }
        for s in SYMBOLS
    ]
    snapshot = {
        "market": {
            "universe": _table(rows),
            "expanded": {"LTCUSDT": {"reasons": ["conflict"]}},
        },
        "errors": {"closed": "ValueError"},
        "risk": {"halted": True},
        "positions": None,
    }
    monkeypatch.setattr(focus, "collect", lambda mode: snapshot)
    snapshot_result = focus.overview()
    text = capsys.readouterr().out
    result = json.loads(text.split(" ", 1)[1])
    assert snapshot_result.get("market") == result["market"]
    assert focus.overview(emit=False) == result and not capsys.readouterr().out
    assert [row[0] for row in result["market"]["universe"]["rows"]] == list(SYMBOLS)
    assert result["risk"]["halted"] and result["errors"] and result["positions"] is None
    assert "conflict" in text and "bulky" not in text and "bulky" in str(snapshot)
    focus.guide(*focus.GUIDES)
    assert "sample pending" in capsys.readouterr().out
    focus.GUIDE_FILE.write_bytes(b"{}")
    with pytest.raises(ValueError, match="version mismatch"):
        focus.guide("pending")
    with pytest.raises(ValueError):
        focus.guide("../private")


@pytest.mark.parametrize("alert", [True, False])
def test_priority_precedes_panel(monkeypatch, capsys, alert):
    def read(name, **kwargs):
        if name == "get_opportunity_signals":
            return {"priority_exits": [{"decision_id": "px"}] if alert else []}
        if name == "review_entry_plans":
            return {
                "learning": {
                    "pending_review": {
                        "status": "ledger_snapshot",
                        "orders": [{"symbol": "LTCUSDT"}],
                    }
                },
                "as_of_ms": 10,
            }
        return {"halted": True}

    monkeypatch.setattr(focus, "_read", read)
    monkeypatch.setattr(
        focus, "overview", lambda: pytest.fail("full panel before priority")
    )
    focus.first()
    assert capsys.readouterr().out.startswith(
        "PROFIT_EXIT" if alert else "PENDING_FIRST"
    )


@pytest.mark.asyncio
async def test_independent_entry_is_scoped_validated_and_falls_back(monkeypatch):
    monkeypatch.setattr(entry, "time_ns", lambda: 1000 * 1_000_000)
    monkeypatch.setattr(pending_review, "time_ns", entry.time_ns)
    latest = {}
    brief = {
        "status": "ledger_snapshot",
        "as_of_ms": 1000,
        "orders": [],
        "benchmarks_5m": {"BTCUSDT": [], "ETHUSDT": []},
        "breadth_5m": {"down": 9},
    }

    def respond(request):
        assert request.method == "GET"
        if request.url.path.endswith("latest"):
            return httpx.Response(200, json=latest)
        assert not latest
        return httpx.Response(200, json=brief)

    service = SimpleNamespace(complete=AsyncMock())
    assert (
        await entry.entry_context({"automation_id": "other"}, has_byok=True, run_id="x")
        is None
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://test/"
    ) as client:

        async def run():
            return await entry._prepare(
                client, service, {"user_id": "u"}, run_id="this-run"
            )

        assert (await run())["status"] == "no_pending"
        latest["priority_exits"] = [{"id": 1}]
        assert (await run())["status"] == "exit_first"
        latest.clear()
        brief["as_of_ms"] = 1001
        assert (await run())["status"] == "unavailable"
        service.complete.assert_not_awaited()
        brief["as_of_ms"] = 1000
        order = {
            "entry_row": 19,
            "created_ms": 800,
            "side": "LONG",
            "symbol": "LTCUSDT",
            "limit": 40.9,
            "thesis": "private",
            "quote_ms": 999,
            "status": "NEW",
            "pulse_5m": [{"volume_x20": 3.12, "raw": "private"}],
            "relative": {k: {"vs_btc_bps": 1} for k in ["1h", "4h", "6h"]},
            "context": {"structure": {"5m": {"close": 41, "reason": "private"}}},
            "since_order_closed_bps": {"BTCUSDT": -100},
        }
        brief["orders"] = [
            order,
            {**order, "entry_row": 20, "status": "PARTIALLY_FILLED", "context": {}},
        ]
        opinions = [
            {"index": 1, "view": "supports", "basis": "structure"},
            {"index": 0, "view": "weak", "basis": "flow"},
        ]
        service.complete.return_value = (
            "```json\n" + json.dumps({"assessments": opinions}) + "\n```"
        )
        ready = asyncio.Event()

        async def slow(**kwargs):
            await ready.wait()
            return service.complete.return_value

        service.complete.side_effect = slow
        facts = await asyncio.wait_for(run(), 1)
        assert facts["status"] == "manual_review" and len(facts["review_first"]) == 2
        assert pending_review.take("this-run") is None
        ready.set()
        await asyncio.sleep(0)
        assert pending_review.take("other-run") is None
        monkeypatch.setattr(
            turn, "get_config", lambda: {"configurable": {"run_id": "this-run"}}
        )
        for is_subagent in [True, False]:
            middleware = turn.TurnContextMiddleware(
                surface_rules="[ROBAT-REVIEWED-MEMORY] entry", is_subagent=is_subagent
            )
            await middleware.abefore_agent({})
            result = await middleware.abefore_model({})
            if is_subagent:
                assert result is None
        message = result["messages"][0]
        assert "Independent opinion" in message.content
        result, _ = json.JSONDecoder().raw_decode(
            message.content[message.content.index('{"status"') :]
        )
        assert result["status"] == "advisory_only"
        assert await middleware.abefore_model({}) is None
        assert not any("view" in row for row in facts["review_first"])
        service.complete.side_effect = None
        assert [(r["entry_row"], r["view"]) for r in result["review_first"]] == [
            (20, "insufficient"),
            (19, "weak"),
        ]
        service.complete.assert_awaited_once()
        args = service.complete.call_args.kwargs
        assert (
            "private" not in args["user_prompt"]
            and "entry_row" not in args["user_prompt"]
            and "tools" not in args
        )
        for invalid in [
            opinions[:1],
            opinions[:1] * 2,
            [opinions[0], {**opinions[1], "action": "cancel"}],
        ]:
            service.complete.return_value = json.dumps({"assessments": invalid})
            assert (await run())["status"] == "manual_review"
            await asyncio.sleep(0)
            assert pending_review.take("this-run") is None
        service.complete.side_effect = TimeoutError
        assert (await run())["review_first"][0]["pulse_5m"][0]["volume_x20"] == 3.12
        await asyncio.sleep(0)
        assert pending_review.take("this-run") is None
        service.complete.side_effect = slow
        await run()
        await asyncio.sleep(0)
        monkeypatch.setattr(pending_review, "time_ns", lambda: 122_000 * 1_000_000)
        assert pending_review.take("this-run") is None
        ready.clear()
        await run()
        pending_review.discard("this-run")
        assert "this-run" not in pending_review._tasks


def test_compare_paired_no_future_and_no_ambiguous_labels():
    runs = [
        {
            "variant": v,
            "snapshot_id": "a",
            "as_of_ms": 10,
            "evidence_ms": [9],
            "required": ["risk"],
            "checked": ["risk"],
            "decision": "wait",
            "input_tokens": 2,
            "latency_ms": 30,
            "outcome_ms": 12,
            "net_r": 1,
        }
        for v in VARIANTS
    ]
    runs[0].update(checked=[], decision="keep")
    assert compare(runs[:-1])["paired"] == 0
    result = compare(runs)["variants"]
    assert (
        result["original"]["misses"] == 1
        and result["independent"]["disagreements"] == 1
    )
    assert result["modular"]["mean_simulated_r"] == 1
    runs[0]["ambiguous"] = True
    assert compare(runs)["variants"]["short"]["mature"] == 0
    runs[0]["evidence_ms"] = [11]
    with pytest.raises(ValueError):
        compare(runs)


def test_frozen_replay_separates_outcome_and_independent_reader():
    from src.robat_round.comparison import replay

    calls = []

    def evaluate(prompt, packet):
        assert "future_return" not in packet
        calls.append((prompt, packet))
        return {"input_tokens": 100, "checked": ["flow"], "decision": "wait"}

    def score(decision):
        assert len(calls) == 5
        return {"net_r": 0, "outcome_ms": 21, "ambiguous": False}

    snapshot = {
        "as_of_ms": 10,
        "observations": [{"observed_ms": 9, "close": 41}],
        "required": ["flow"],
        "future_return": 10,
    }
    prompts = {k: k for k in (*VARIANTS, "blind")}
    runs = replay(snapshot, prompts=prompts, evaluate=evaluate, score=score)
    assert calls[0][1] == calls[3][1] and "Independent assessment" in calls[4][1]
    assert compare(runs)["variants"]["independent"]["input_tokens"] == 200
    snapshot["observations"][0]["observed_ms"] = 11
    with pytest.raises(ValueError):
        replay(snapshot, prompts=prompts, evaluate=evaluate, score=score)
    assert len(calls) == 5


def test_candidate_reduces_duplicates_and_keeps_cases(monkeypatch, capsys):
    calls = []

    def read(name, **params):
        calls.append(params)
        return {
            "as_of_ms": 12,
            "market": {"LTCUSDT": {"evidence": {"frames": {"5m": {"close": 41}}}}},
            "active": [{"plan_id": "A", "thesis": "history"}],
            "learning": {"quality": {"notebook": "history"}},
            "cases": {"wins": [{"lot_id": "abc"}], "losses": [{"lot_id": "xyz"}]},
        }

    monkeypatch.setattr(focus, "_read", read)
    results = focus.candidates(("LTCUSDT", "LONG"), ("LTCUSDT", "LONG"))
    output = capsys.readouterr().out
    assert len(calls) == 1 and "history" not in output
    assert all(v in output for v in ("abc", "xyz", '"close"', "41", '"plan_id"', '"A"'))
    assert results["LTCUSDT LONG"]["market"]["evidence"]["frames"]["5m"]["close"] == 41
    assert focus.candidates([("LTCUSDT", "LONG")], emit=False) == results
    assert not capsys.readouterr().out
