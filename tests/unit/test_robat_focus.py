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
            "expanded": {"BNBUSDT": {"reasons": ["conflict"]}},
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
    text = focus.guide(*focus.GUIDES)
    assert "sample pending" in text and text == capsys.readouterr().out.rstrip()
    assert focus.guide("analysis")[:3000] == "analysis sample analysis"
    capsys.readouterr()
    assert focus.guide("analysis", "analysis", emit=False) == "analysis sample analysis"
    assert not capsys.readouterr().out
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
                        "orders": [{"symbol": "BNBUSDT"}],
                    }
                },
                "as_of_ms": 10,
            }
        return {"halted": True}

    monkeypatch.setattr(focus, "_read", read)
    monkeypatch.setattr(
        focus, "overview", lambda: pytest.fail("full panel before priority")
    )
    result = focus.first()
    assert result["priority_exits" if alert else "orders"]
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
            "symbol": SYMBOLS[0],
            "limit": 100,
            "initial_stop": 95,
            "first_target": 108,
            "thesis": "private",
            "quote_ms": 999,
            "status": "NEW",
            "pulse_5m": [{"volume_x20": 2.5, "raw": "private"}],
            "relative": {k: {"vs_btc_bps": 1} for k in ["1h", "4h", "6h"]},
            "context": {"structure": {"5m": {"close": 101, "reason": "private"}}},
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
            return service.complete.return_value, {"output_tokens": 36}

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
        assert args["return_token_usage"] and args["prefer_nonthinking_chat"]
        packet = json.loads(args["user_prompt"])
        assert packet["structure"]["rows"][0][:2] == [0, "5m"]
        assert [bar[0] for bar in packet["pulse_5m"]["rows"]] == [0, 1]
        table = packet["candidates"]
        assert table["rows"][0][table["columns"].index("gross_first_target_r")] == 1.6
        assert facts["review_first"][0]["gross_first_target_r"] == 1.6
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
            service.complete.return_value = (json.dumps({"assessments": invalid}), {})
            assert (await run())["status"] == "manual_review"
            await asyncio.sleep(0)
            assert pending_review.take("this-run") is None
        service.complete.side_effect = TimeoutError
        assert (await run())["review_first"][0]["pulse_5m"][0]["volume_x20"] == 2.5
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
            "market": {"BNBUSDT": {"evidence": {"frames": {"5m": {"close": 41}}}}},
            "active": [{"plan_id": "A", "thesis": "history"}],
            "learning": {"quality": {"notebook": "history"}},
            "cases": {"wins": [{"lot_id": "abc"}], "losses": [{"lot_id": "xyz"}]},
        }

    monkeypatch.setattr(focus, "_read", read)
    results = focus.candidates(("BNBUSDT", "LONG"), ("BNBUSDT", "LONG"))
    output = capsys.readouterr().out
    assert len(calls) == 1 and "history" not in output
    assert all(v in output for v in ("abc", "xyz", '"close"', "41", '"plan_id"', '"A"'))
    assert results["BNBUSDT LONG"]["market"]["evidence"]["frames"]["5m"]["close"] == 41
    assert focus.candidates([("BNBUSDT", "LONG")], emit=False) == results
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "stop,target,expected",
    [
        (102, 97, 1.5),
        (99, 97, None),
        (102, 103, None),
        (None, 97, None),
        ("NaN", 97, None),
    ],
)
def test_first_target_r_requires_valid_short_geometry(stop, target, expected):
    order = {
        "side": "SHORT",
        "limit": 100,
        "initial_stop": stop,
        "first_target": target,
    }
    assert entry._first_target_r(order) == expected


@pytest.mark.asyncio
async def test_review_skips_old_snapshot_and_uses_remaining_time(monkeypatch):
    service = SimpleNamespace(complete=AsyncMock(side_effect=TimeoutError))
    evidence = {
        "as_of_ms": 1000,
        "candidates": [],
        "breadth_5m": {},
        "benchmarks_5m": {},
    }
    monkeypatch.setattr(entry, "time_ns", lambda: 107_000 * 1_000_000)
    assert not await entry._opinions(service, {}, evidence, [])
    service.complete.assert_not_awaited()
    monkeypatch.setattr(entry, "time_ns", lambda: 11_000 * 1_000_000)
    deadlines = []
    timeout = asyncio.timeout

    def observe(delay):
        deadlines.append(delay)
        return timeout(delay)

    monkeypatch.setattr(asyncio, "timeout", observe)
    assert not await entry._opinions(service, {"user_id": "u"}, evidence, [])
    service.complete.assert_awaited_once()
    assert deadlines == [95]


def test_refresh_fresh_per_batch_bars_and_handoff(monkeypatch):
    from datetime import datetime

    from src.robat_round import SHANGHAI, _memory
    from src.server.services.automation_executor import _round_surface_rules

    instruction = "[LA-ROUND/1:entry]\n[ENTRY-FOCUS/1]\n[/LA-ROUND]\ncheck"
    rules = _round_surface_rules(instruction)
    assert "state_line" in rules
    assert "from robat_round.focus import first, overview, guide, candidates" in rules
    assert "row['market']['evidence']['frames']" in rules
    assert "tools.robat.list_active_alerts()" in rules
    assert "state_line" not in _round_surface_rules(
        instruction.replace(":entry]", ":patrol]")
    )
    pages = []
    monkeypatch.setattr(
        focus, "_all_pages", lambda name: pages.append(name) or [{"order_key": "one"}]
    )
    data = {
        "symbol": "BNBUSDT",
        "interval": "5m",
        "bars": [{"close_time": 100}],
        "count": 1,
    }

    def read(name, **kw):
        if name == "get_symbol_bars":
            assert kw["account_key"] == "primary"
            return data
        if name == "get_trader_open_positions":
            raise TimeoutError
        raise AssertionError(name)

    monkeypatch.setattr(focus, "_read", read)
    for _ in range(2):
        snapshot = focus.refresh("orders", "positions", "orders")
        assert snapshot["orders"][0]["order_key"] == "one"
        assert snapshot["positions"] is None and snapshot["errors"] == {
            "positions": "TimeoutError"
        }
    assert pages == ["list_open_orders"] * 2
    with pytest.raises(ValueError):
        focus.refresh("orders", "cancel_pending_entry")
    assert len(pages) == 2
    assert focus.bars("BNBUSDT", "5m")[:2] == data["bars"]
    data["bars"][0]["close_time"] = 10**15
    with pytest.raises(ValueError):
        focus.bars("BNBUSDT", "5m")
    state = {
        key: []
        for key in (
            "plans",
            "positions",
            "orders",
            "risk",
            "invalidate",
            "decision",
            "wait",
            "pending",
        )
    }
    state["at"] = "2099-01-01T00:00:00+08:00"
    line = focus.state_line(state)
    day = datetime.fromisoformat(json.loads(line[9:])["at"]).astimezone(SHANGHAI).date()
    path = focus.GUIDE_FILE.parent / f"{day}.md"
    path.write_text(line, encoding="utf-8")
    assert _memory(path.parent, day)["previous_only"]["state"]["at"] != state["at"]
    with pytest.raises(ValueError):
        focus.state_line({"plans": []})


@pytest.mark.asyncio
async def test_independent_transport_is_scoped_to_opted_in_gateway(monkeypatch):
    from langchain_openai import ChatOpenAI

    from ptc_agent.config.agent import CredentialSource
    from src.server.services.llm import service

    original = ChatOpenAI(
        model="auto-deepseek-v4-1-flash",
        api_key="test",
        output_version="responses/v1",
        use_responses_api=True,
    )
    config = SimpleNamespace(
        llm_client=original,
        llm=SimpleNamespace(name="flash"),
        credential_source=CredentialSource.BYOK,
    )
    monkeypatch.setattr(service, "resolve_llm_config", AsyncMock(return_value=config))
    call = AsyncMock(return_value="ok")
    monkeypatch.setattr(service, "make_api_call", call)
    client = service.LLMService(agent_config=config)
    options = {
        "user_id": "u",
        "slot": "primary",
        "user_prompt": "test",
        "reasoning_effort": "none",
    }
    await client.complete(**options, prefer_nonthinking_chat=True)
    review = call.call_args.args[0]
    payload = review._get_request_payload("test")
    assert "messages" in payload and payload["extra_body"]["thinking"] == {
        "type": "disabled"
    }
    assert review.root_async_client is original.root_async_client
    assert "input" in original._get_request_payload("test") and not original.extra_body
    await client.complete(**options)
    assert call.call_args.args[0] is original
    for update in (
        {"model_name": "other"},
        {"extra_body": {"thinking": {"type": "enabled"}}},
        {"use_previous_response_id": True},
    ):
        other = original.model_copy(update=update)
        assert service._nonthinking_chat(other) is other
    config.credential_source = CredentialSource.PLATFORM
    await client.complete(**options, prefer_nonthinking_chat=True)
    assert call.call_args.args[0] is original
