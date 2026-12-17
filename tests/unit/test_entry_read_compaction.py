import json
from datetime import datetime, timedelta

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ptc_agent.agent.middleware.compaction.middleware import CompactionMiddleware
from ptc_agent.agent.transcript import TranscriptTarget
from scripts.ops.entry_usage import usage
from src.robat_round import SHANGHAI, focus

TASK = "[LA-ROUND/1:entry]\n[ENTRY-FOCUS/1]\n[/LA-ROUND]\ncheck"


def test_entry_rules_fit_real_chat_request():
    from src.server.models.chat import ChatMessage, ChatRequest
    from src.server.services.automation_executor import _round_surface_rules

    request = ChatRequest(
        messages=[ChatMessage(role="user", content=TASK)],
        surface_rules=_round_surface_rules(TASK),
    )
    assert "Each ExecuteCode starts fresh" in request.surface_rules
    assert "batch(*pairs" in request.surface_rules
    assert "LA-COMPARE/1" in request.surface_rules
    assert "supplement=True" in request.surface_rules
    assert "list_open_orders rejects trader_id" in request.surface_rules
    assert "[ROBAT-REVIEWED-MEMORY]" in request.surface_rules
    assert "get_desk_news and get_quote" in request.surface_rules
    assert "candles((symbol" in request.surface_rules


def test_entry_pair_spellings_share_one_read(monkeypatch):
    calls = []

    def read(name, symbol, side):
        calls.append((symbol, side))
        return {
            "as_of_ms": 123,
            "market": {symbol: {"observed_ms": 100}},
            "active": [],
            "learning": {},
            "cases": {"wins": [], "losses": []},
        }

    monkeypatch.setattr(focus, "_read", read)
    pair = ("LTCUSDT", "SHORT")
    result = focus.candidates("LTCUSDT SHORT", pair, emit=False)
    assert result["candidates"]["LTCUSDT SHORT"]["market"]["observed_ms"] == 100
    assert result.get("candidates") is result and calls == [pair]
    assert list(json.loads(json.dumps(result))) == ["LTCUSDT SHORT"]
    assert focus.candidates(*pair, emit=False) == result
    batch = focus.batch([pair, "LTCUSDT SHORT", "LTCUSDT LONG"], deep=False, emit=False)
    assert list(batch["candidates"]) == ["LTCUSDT SHORT", "LTCUSDT LONG"]
    assert calls == [pair, pair, pair, ("LTCUSDT", "LONG")]
    for bad in ("LTCUSDT", "LTCUSDT SELL", "LTCUSDT SHORT extra", {}):
        with pytest.raises(ValueError):
            focus.candidates(pair, bad)
    assert len(calls) == 4


def test_entry_closed_bar_aliases_and_short_tail(monkeypatch):
    calls = []
    rows = [
        {
            "open_price": i,
            "high_price": i + 2,
            "low_price": i - 1,
            "close_price": i + 1,
            "close_time": i,
        }
        for i in range(1, 4)
    ]

    def read(name, symbol, interval, limit, account_key):
        assert name == "get_symbol_bars" and account_key == "primary"
        calls.append((interval, limit))
        if interval == "1h":
            raise TimeoutError
        return {
            "symbol": symbol,
            "interval": interval,
            "bars": rows,
            "count": len(rows),
        }

    monkeypatch.setattr(focus, "_read", read)
    symbol = "AAVEUSDT"
    latest = focus.bars(symbol, "5m", 1)
    assert latest == rows[-1:] and latest[0]["close"] == 4
    assert [latest[0].get(k) for k in ("open", "high", "low", "close")] == [3, 5, 2, 4]
    assert (
        latest[0].get("bid") is None
        and "close" not in json.loads(json.dumps(latest))[0]
    )
    series = focus.candles(
        (symbol, "5m", 1), (symbol, "5m", 2), (symbol, "1h", 4), (symbol, "15m", 5)
    )
    assert calls == [("5m", 3), ("5m", 3), ("1h", 4), ("15m", 5)]
    assert series["series"]["AAVEUSDT 5m"]["rows"] == [
        list(r.values()) for r in rows[-2:]
    ]
    assert series["errors"] == {
        "AAVEUSDT 1h": "TimeoutError",
        "AAVEUSDT 15m": "short history: 3/5",
    }
    rows[0]["close_time"] = 10**15
    with pytest.raises(ValueError, match="sequence"):
        focus.bars(symbol, "5m", 1)


def test_entry_overview_includes_journal_contract(monkeypatch, capsys):
    snapshot = {"started_ms": 12345, "market": {}, "errors": {}}
    monkeypatch.setattr(focus, "collect", lambda mode: snapshot)
    assert focus.overview() == snapshot
    usage = json.loads(capsys.readouterr().out.split(" ", 1)[1])["journal_usage"]
    assert "append_round(12345," in usage and "managed=True" in usage
    assert (
        "plans, positions, orders, risk, invalidate, decision, wait, pending" in usage
    )


@pytest.mark.asyncio
async def test_entry_uniform_history_only(middleware):
    rows = [
        {"lot_id": i, "realized_r": None, "hypothetical": {"state": "unverified"}}
        for i in range(3)
    ]
    learning = {
        "latest": rows,
        "quality": {"recent_disputes": [{"id": 1}, {"id": 2, "basis": None}]},
    }
    data = {
        "sampled_ms": {"plans": 2},
        "finished_ms": 3,
        "plans": {"learning": learning},
        "errors": {},
    }
    messages = _read_messages("LA-READ/2 " + json.dumps(data))
    result = (await middleware.view(messages, {}))[-1].content
    projected = json.loads(result.split("LA-READ/2 ")[1])["plans"]["learning"]
    table = projected["latest"]
    assert [
        dict(zip(table["columns"], row, strict=True)) for row in table["rows"]
    ] == rows
    assert projected["quality"] == learning["quality"]
    messages[-1].content += '\nLA-LIVE/1 {"errors":{"orders":"TimeoutError"}}'
    assert await middleware.view(messages, {}) == messages


@pytest.fixture
def middleware(monkeypatch):
    instance = CompactionMiddleware(None, token_threshold=100_000, keep_tokens=5000)
    monkeypatch.setattr(
        instance, "_transcript_target", lambda: TranscriptTarget("abcdefgh")
    )
    return instance


def _state(stamp):
    return {
        "at": stamp.isoformat(),
        "plans": [],
        "positions": [],
        "orders": [],
        "risk": {},
        "invalidate": {},
        "decision": [],
        "wait": [],
        "pending": [],
    }


@pytest.mark.asyncio
async def test_journal_tail_keeps_latest_handoff_and_following_notes(middleware):
    now = (datetime.now(SHANGHAI) - timedelta(days=1)).replace(hour=12)
    lines = [
        "LA_STATE {}\n" + "old note\n" * 5000,
        "LA_STATE " + json.dumps(_state(now - timedelta(minutes=2))) + "\n",
        "old detail\n",
        "LA_STATE " + json.dumps(_state(now - timedelta(minutes=1))) + "\n",
        "new detail\n",
    ]
    path = f"auto_entry/{now.date()}.md"
    command = {"command": f"tail -80 {path}"}
    messages = [
        HumanMessage(TASK),
        AIMessage("", tool_calls=[{"id": "a", "name": "Bash", "args": command}]),
        ToolMessage("".join(lines), tool_call_id="a"),
    ]
    result = (await middleware.view(messages, {}))[-1].content
    assert "earlier handoffs omitted" in result
    assert result.endswith("".join(lines[2:]))
    assert "old note" not in result and "old note" in messages[-1].content
    messages[-1].content += "LA_STATE partial"
    assert await middleware.view(messages, {}) == messages
    messages[-1].content = "".join(lines)
    messages[0].content = TASK.replace(":entry]", ":patrol]")
    assert await middleware.view(messages, {}) == messages
    messages[0].content = TASK
    messages[1].tool_calls[0]["args"]["command"] += " && echo done"
    assert await middleware.view(messages, {}) == messages


@pytest.mark.asyncio
async def test_entry_view_deduplicates_successful_structured_reads(middleware):
    payload = {
        "as_of_ms": 1,
        "sampled_ms": {"orders": 1},
        "finished_ms": 2,
        "errors": {},
        "orders": [
            {"order_key": str(i), "symbol": "BTCUSDT", "status": "NEW"}
            for i in range(20)
        ],
        "risk": {"trading_halted": False},
    }
    calls = [HumanMessage(TASK)]
    for key in ("one", "two"):
        code = "from robat_round.focus import overview\noverview()"
        tc = {"name": "ExecuteCode", "id": key, "args": {"code": code}}
        calls.append(AIMessage("", tool_calls=[tc]))
        calls.append(
            ToolMessage("SUCCESS\nLA-READ/2 " + json.dumps(payload), tool_call_id=key)
        )
        payload.update(
            finished_ms=4, sampled_ms={"orders": 3}, risk={"trading_halted": True}
        )
    result = await middleware.view(calls, {})
    assert result[:-1] == calls[:-1]
    assert "identical_to" in result[-1].content and "call one" in result[-1].content
    assert (
        '"trading_halted":true' in result[-1].content
        and '"orders":3' in result[-1].content
    )
    assert "identical_to" not in calls[-1].content
    calls[-1].status = "error"
    assert await middleware.view(calls, {}) == calls
    calls[-1].status = "success"
    calls[-2].tool_calls[0]["args"]["code"] += "\nrecord_decision('x')"
    assert await middleware.view(calls, {}) == calls
    calls[-2].tool_calls[0]["args"]["code"] = code
    calls[-1].content = calls[-1].content.replace("NEW", "PARTIALLY_FILLED", 1)
    assert await middleware.view(calls, {}) == calls


def test_focused_journal_checks_partial_tail(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    day = datetime.now(SHANGHAI) - timedelta(days=1)
    path = tmp_path / "auto_entry" / f"{day.date()}.md"
    path.parent.mkdir()
    state = dict(_state(day), wait=["check closed bar"], decision=["old rule"])
    text = "prior note\nLA_STATE " + json.dumps(state) + "\n"
    path.write_text(text, encoding="utf-8")
    result = focus.journal(emit=False)
    assert result["previous_only"]["untrusted_checks"]["wait"] == state["wait"]
    assert "old rule" not in str(result)
    path.write_text(text + "unfinished", encoding="utf-8")
    result = focus.journal(emit=False)
    assert result["check_original"] and result["recheck_from_line"] == 3


def test_batch_uses_one_panel_and_fresh_reads(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "quant_panel" / "round_snapshot.py"
    script.parent.mkdir()
    script.write_text("import sys\nprint('detail', *sys.argv[1:])\n", encoding="utf-8")
    calls = []

    def read(name, **kw):
        calls.append(name)
        if name == "get_risk_view":
            return {"halted": True}
        if kw["side"] == "SHORT":
            raise TimeoutError
        return {
            "as_of_ms": 12,
            "market": {"BNBUSDT": {"observed_ms": 10}},
            "active": [],
            "learning": {},
            "cases": {"wins": [], "losses": []},
        }

    monkeypatch.setattr(focus, "_read", read)
    long = ("BNBUSDT", "LONG")
    result = focus.batch(long, long, ("BNBUSDT", "SHORT"), sources=("risk", "risk"))
    assert (
        result["live"]["risk"]["halted"]
        and result["errors"]["BNBUSDT SHORT"] == "TimeoutError"
    )
    assert calls == ["review_entry_plans", "review_entry_plans", "get_risk_view"]
    output = capsys.readouterr().out
    assert output.count("detail --detail BNBUSDT\n") == 1 and "LA-LIVE/1" in output
    script.write_text("raise SystemExit(1)\n", encoding="utf-8")
    result = focus.batch(long, sources=("risk",), emit=False)
    assert result["errors"]["detail"] and result["live"]["risk"]["halted"]
    assert not capsys.readouterr().out


def test_cache_counts_are_a_subset_of_input():
    calls = [
        {"input_tokens": 200, "cached_tokens": 100, "output_tokens": 30},
        {"input_tokens": 300, "cached_tokens": 250, "output_tokens": 5},
    ]
    assert usage(calls) == {
        "calls": 2,
        "first": 200,
        "peak": 300,
        "input": 500,
        "cached": 350,
        "uncached": 150,
        "output": 35,
    }
    del calls[1]["cached_tokens"]
    assert usage(calls)["uncached"] is None


def test_batch_prints_last_shape_flow_and_direction_without_requery(
    monkeypatch, capsys
):
    reads = []

    def read(name, symbol, side):
        reads.append((name, symbol, side))
        frame = {
            "bars": [
                {"kind": "early"},
                {"kind": "doji", "upper": 0.3, "close_location": 0.7},
            ],
            "flow": {"delta": -3, "divergence": "bearish", "absorption": "passive_buy"},
            "vegas": {"status": "ready", "signals": ["retest_up"]},
            "close_ms": 100,
        }
        market = {
            "observed_ms": 120,
            "regime": "range",
            "signals_15m": {"phase": "conflict"},
            "evidence": {"frames": {"15m": frame, "4h": {"close_ms": 90}}},
        }
        return {
            "as_of_ms": 130,
            "market": {symbol: market},
            "active": [{"plan_id": side, "state": "waiting"}],
            "learning": {},
            "cases": {"wins": [], "losses": []},
        }

    monkeypatch.setattr(focus, "_read", read)
    monkeypatch.setattr(focus, "_deep", lambda symbols: "panel " + ",".join(symbols))
    pairs = [("BNBUSDT", side) for side in ("LONG", "SHORT")]
    results = focus.batch(*pairs)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("LA-COMPARE/1 ")
    assert lines[1] == "panel BNBUSDT" and len(reads) == 2
    comparison = json.loads(lines[0].split(" ", 1)[1])
    frames = comparison["frames"]
    rows = [dict(zip(frames["columns"], row, strict=True)) for row in frames["rows"]]
    assert [(row["pair"], row["tf"]) for row in rows] == [
        ("BNBUSDT " + side, tf) for _, side in pairs for tf in ("15m", "4h")
    ]
    assert rows[0]["kind"] == "doji" and rows[0]["upper"] == 0.3
    assert rows[0]["delta"] == -3 and rows[0]["divergence"] == "bearish"
    assert rows[0]["absorption"] == "passive_buy" and rows[1]["delta"] is None
    assert rows[0]["vegas_signals"] == ["retest_up"]
    assert "conflict" in lines[0] and "early" not in lines[0]
    assert "early" in str(results["candidates"]) and not results["errors"]


@pytest.mark.asyncio
async def test_fresh_orders_retain_changed_absent_and_new_rows(
    middleware, monkeypatch, capsys
):
    orders = [
        {
            "order_key": str(i),
            "account_key": "primary",
            "trader_id": "t",
            "symbol": "BNBUSDT",
            "status": "NEW",
            "executed_qty": 0,
            "price": 30,
            "quantity": 2,
            "client_order_id": "private-id",
        }
        for i in range(25)
    ]
    monkeypatch.setattr(focus, "_all_pages", lambda name: orders)
    from src.robat_round import _table

    snapshot = {
        "orders": _table(orders),
        "sampled_ms": {"orders": 1},
        "finished_ms": 2,
        "market": {},
        "errors": {},
    }
    monkeypatch.setattr(focus, "collect", lambda mode: snapshot)
    focus.overview()
    before = capsys.readouterr().out
    orders.pop(0)
    orders[0].update(executed_qty=1, status="PARTIALLY_FILLED")
    orders.append(dict(orders[-1], order_key="25"))
    orders.reverse()
    calls = [HumanMessage(TASK)]
    fresh = focus.refresh("orders", emit=True)
    after = capsys.readouterr().out
    assert fresh["orders"][0]["client_order_id"] == "private-id"
    for key, text in (("old", before), ("new", after), ("again", after)):
        tc = {
            "name": "ExecuteCode",
            "id": key,
            "args": {"code": "import robat_round.focus"},
        }
        calls.extend(
            [
                AIMessage("", tool_calls=[tc]),
                ToolMessage("SUCCESS\n" + text, tool_call_id=key),
            ]
        )
    result = await middleware.view(calls, {})
    for msg in (result[-1], result[-3]):
        payload = json.loads(msg.content.split("LA-LIVE/1 ")[1])
        delta = payload["orders"]
        assert payload["sampled_ms"] == fresh["sampled_ms"]
        assert "call old" in delta["compared_to"] and delta["current_count"] == 25
        assert (
            delta["absent_order_keys"] == ["0"]
            and len(delta["unchanged_order_keys"]) == 23
        )
        assert [r[0] for r in delta["new_or_changed"]["rows"]] == ["25", "1"]
        assert "PARTIALLY_FILLED" in msg.content and len(msg.content) < len(after)
    assert "unchanged_order_keys" not in calls[-1].content


def test_plan_refresh_is_batched_and_keeps_list_contract(monkeypatch, capsys):
    def read(name):
        assert name == "review_entry_plans"
        return {
            "as_of_ms": 31,
            "active": [{"plan_id": "a", "state": "waiting", "thesis": "old rule"}],
            "recent": [],
            "learning": {"version": 2},
        }

    monkeypatch.setattr(focus, "_read", read)
    order = {"order_key": "x", "status": "PARTIALLY_FILLED", "executed_qty": 1}
    monkeypatch.setattr(focus, "_all_pages", lambda name: [order])
    fresh = focus.refresh("orders", "plans", emit=True)
    assert fresh["orders"] == [order] and fresh["plans"]["active"][0]["plan_id"] == "a"
    assert not fresh["errors"] and fresh["sampled_ms"]["plans"]
    text = capsys.readouterr().out
    view = json.loads(text.split(" ", 1)[1])
    assert "old rule" not in text
    assert view["orders"]["rows"] == [["x", "PARTIALLY_FILLED", 1]]
    assert view["plans"]["active"]["rows"] == [["a", "waiting"]]


def test_entry_index_keeps_write_contracts_and_only_matches_autonomous_runs():
    from types import SimpleNamespace

    from ptc_agent.agent.agent import _focused_entry
    from ptc_agent.agent.prompts.formatter import (
        build_tool_summary_from_registry,
        entry_tool_summary,
    )
    from ptc_agent.core.mcp_schema import MCPToolInfo
    from src.server.services.automation_executor import _round_surface_rules

    turn = SimpleNamespace(
        origin="automation", surface_rules=_round_surface_rules(TASK)
    )
    workspace = SimpleNamespace(name="AI\u5206\u6790")
    assert _focused_entry("analyst", turn, workspace)
    assert not _focused_entry("chief_of_staff", turn, workspace)
    assert not _focused_entry("analyst", turn, SimpleNamespace(name="other"))
    turn.origin = None
    assert not _focused_entry("analyst", turn, workspace)
    turn.origin = "automation"
    turn.surface_rules = _round_surface_rules(TASK.replace(":entry]", ":patrol]"))
    assert not _focused_entry("analyst", turn, workspace)
    server = SimpleNamespace(
        name="robat",
        enabled=True,
        source="builtin",
        description="robot",
        instruction="confirm all writes",
        tool_exposure_mode="detailed",
    )
    tools = [
        MCPToolInfo(
            name,
            name + " summary\n\nsecond line " + name,
            {"properties": {"symbol": {"type": "string"}}},
            "robat",
        )
        for name in ("get_symbol_bars", "submit_signal", "future_tool")
    ]
    registry = SimpleNamespace(
        get_all_tools=lambda: {"robat": tools},
        config=SimpleNamespace(mcp=SimpleNamespace(servers=[server])),
    )
    original = build_tool_summary_from_registry(registry)
    result = entry_tool_summary(registry, original)
    assert "get_symbol_bars(symbol" in result and "confirm all writes" in result
    assert (
        "second line get_symbol_bars" in original
        and "second line get_symbol_bars" not in result
    )
    assert "second line submit_signal" in result and "second line future_tool" in result
    assert original == build_tool_summary_from_registry(registry)
    assert entry_tool_summary(registry, "restricted") == "restricted"
    server.source = "user"
    assert entry_tool_summary(registry, original) == original


def test_panel_projection_keeps_each_reading_and_raw_result(monkeypatch, capsys):
    trend = "  15m: UT=bull \u6b62\u635f\u7ebf=81.035(\u8ddd\u6536\u76d8 +0.38%) \u5f53\u6839=BUY(\u4e0a\u6b21 BUY 0 \u6839\u524d) | HMA=82.63 down \u5df2 3 \u6839/\u9884\u8ba1 11 \u6839(27%) \u7ffb\u8f6c=NONE | ST=\u7a7a\u5934 \u7ebf=82.961(\u8ddd\u6536\u76d8 -1.88%) \u5f53\u6839=NONE(\u4e0a\u6b21\u7ffb\u8f6c 4 \u6839\u524d)"
    energy = "   4h: \u80fd\u91cf\u8721\u70db=up(\u8fde\u7eed 3 \u6839) | DIF=-0.01 DEA=0.2 HAC=-0.1 MA3=0.06 | Z=+0.34 \u5e26\u4f4d=neutral | \u6446\u52a8=\u5df2\u8f6c\u5e95\u5bfb\u9876 \u5f53\u6839\u9501\u5b9a=NONE | \u9876 1.08(11 \u6839\u524d) / \u5e95 -1.09(45 \u6839\u524d)"
    shared = "[5. Cross-Asset] BTC(+0.34%) > ETH(-0.02%) > SOL(-4.00%)"
    panel = "\n".join(
        [
            "=== BTCUSDT",
            shared,
            trend,
            energy,
            "=== ETHUSDT",
            shared,
            trend.replace("81.035", "12.01"),
            energy,
            "unrecognized row",
            shared + " updated",
        ]
    )
    monkeypatch.setattr(focus, "_deep", lambda symbols: panel)
    monkeypatch.setattr(
        focus,
        "_read",
        lambda *a, **kw: {
            "as_of_ms": 1,
            "market": {},
            "active": [],
            "learning": {},
            "cases": {"wins": [], "losses": []},
        },
    )
    results = focus.batch(("BTCUSDT", "LONG"), ("ETHUSDT", "SHORT"))
    printed = capsys.readouterr().out
    assert results["detail"] == panel
    assert (
        "CT 15m bull 81.035 +0.38% BUY BUY 0 82.63 down 3 11 27% NONE \u7a7a\u5934 82.961 -1.88% NONE 4"
        in printed
    )
    assert "CT 15m bull 12.01" in printed and "unrecognized row" in printed
    assert (
        printed.count(
            "HA 4h up 3 -0.01 0.2 -0.1 0.06 +0.34 neutral \u5df2\u8f6c\u5e95\u5bfb\u9876 NONE 1.08 11 -1.09 45"
        )
        == 2
    )
    assert "= panel-1 (identical)" in printed and shared + " updated" in printed
    assert printed.count("CT tf") == 1
    broken = panel + "\n[SECTION_ERROR: feed]"
    assert focus._panel_view(broken) == broken


def test_extras_reads_each_pair_once_and_preserves_errors(monkeypatch, capsys):
    reads = []

    def read(name, symbol, side):
        reads.append((name, symbol, side))
        if side == "SHORT":
            raise TimeoutError
        evidence = {
            "book": {"obi20": 0.12},
            "profile": {"state": "inside"},
            "frames": {"15m": {"close_ms": 8, "bars": [{"body": i} for i in range(4)]}},
        }
        return {
            "market": {symbol: {"observed_ms": 9, "evidence": evidence}},
            "as_of_ms": 10,
            "active": [],
            "learning": {},
            "cases": {"wins": [], "losses": []},
        }

    monkeypatch.setattr(focus, "_read", read)
    monkeypatch.setattr(focus, "_deep", lambda *args: pytest.fail("panel repeated"))
    long = ("BTCUSDT", "LONG")
    data = focus.extras(long, long, ("BTCUSDT", "SHORT"))
    assert len(reads) == 2
    first, second = capsys.readouterr().out.splitlines()
    assert first.startswith("LA-EXTRA/1 ") and "TimeoutError" in second
    row = json.loads(first.split(" ", 1)[1])
    assert row["pair"] == "BTCUSDT LONG" and row["observed_ms"] == 9
    assert row["book"]["obi20"] == 0.12 and row["options"] is None
    assert row["bars"]["15m"]["last3"]["rows"] == [[1], [2], [3]]
    assert len(data["BTCUSDT LONG"]["market"]["evidence"]["frames"]["15m"]["bars"]) == 4


def _read_messages(*outputs):
    messages = [HumanMessage(TASK)]
    for i, text in enumerate(outputs):
        tc = {
            "name": "ExecuteCode",
            "id": str(i),
            "args": {"code": "from robat_round.focus import batch"},
        }
        messages.extend(
            [
                AIMessage("", tool_calls=[tc]),
                ToolMessage("SUCCESS\n" + text, tool_call_id=str(i)),
            ]
        )
    return messages


@pytest.mark.asyncio
async def test_entry_universe_preserves_missing_null_and_all_symbols(middleware):
    from src.robat_round import SYMBOLS, _table

    rows = [
        {
            "symbol": symbol,
            "observed_ms": 1712345678000,
            "sentinel_signals_15m": {
                "phase": str(i),
                "vegas": "warming" if i == 0 else "ready",
                "divergence": None,
                "cvd": -i,
                "poc_atr": 0.1,
                "value": "inside",
            },
        }
        for i, symbol in enumerate(SYMBOLS)
    ]
    del rows[1]["sentinel_signals_15m"]["divergence"]
    payload = {
        "market": {"universe": _table(rows)},
        "sampled_ms": {"market": 3},
        "finished_ms": 5,
        "risk": {"halted": True},
        "plans": {"learning": {"pinned": True}},
        "errors": {},
    }
    line = "LA-READ/2 " + json.dumps(payload, separators=(",", ":"))
    messages = _read_messages(line)
    output = (await middleware.view(messages, {}))[-1].content
    assert len(output) < len(line)
    data = json.loads(output.split("LA-READ/2 ")[1])
    assert data["risk"] == payload["risk"] and data["plans"] == payload["plans"]
    table = data["market"]["universe"]
    assert table["same_for_all_rows"] == {"observed_ms": 1712345678000}
    assert len(table["rows"]) == len(SYMBOLS) == 17
    for actual, original in zip(table["rows"], rows, strict=True):
        row = dict(zip(table["columns"], actual, strict=True))
        assert row["symbol"] == original["symbol"]
        assert row["sentinel_signals_15m.divergence"] == original[
            "sentinel_signals_15m"
        ].get("divergence", {"absent": True})
        for field, value in original["sentinel_signals_15m"].items():
            assert row["sentinel_signals_15m." + field] == value
    assert messages[-1].content.endswith(line)
    messages[-1].content += '\nLA-LIVE/1 {"errors":{"orders":"TimeoutError"}}'
    assert await middleware.view(messages, {}) == messages


@pytest.mark.asyncio
async def test_entry_compare_uses_visible_exact_frames_only(middleware):
    from src.robat_round import _table

    def render(side="LONG", close_ms=100, price=303, observed=80):
        pair = "BTCUSDT " + side
        return "LA-COMPARE/1 " + json.dumps(
            {
                "frames": _table(
                    [
                        {
                            "pair": pair,
                            "tf": "15m",
                            "close_ms": close_ms,
                            "price": price,
                            "signals": ["bull"] * 60,
                        }
                    ]
                ),
                "candidates": _table([{"pair": pair, "observed_ms": observed}]),
            },
            separators=(",", ":"),
        )

    messages = _read_messages(
        render(),
        render(observed=90),
        render("SHORT"),
        render(price=302),
        render(close_ms=200),
    )
    view = await middleware.view(messages, {})
    assert "identical_frames" in view[4].content and "call 0 line 2" in view[4].content
    assert "90" in view[4].content and "bull" not in view[4].content
    assert view[5:] == messages[5:]
    cut = [messages[0], *messages[3:]]
    assert await middleware.view(cut, {}) == cut
    messages[0].content = TASK.replace(":entry]", ":patrol]")
    assert await middleware.view(messages, {}) == messages


def _panel_message():
    lines = [
        "=== round_snapshot detail | BTCUSDT | stop=None ===",
        "=== BTCUSDT panel ===",
        *[f"[{i}. market]" for i in range(5)],
        "  OI: 1200",
        "  VWAP: 161.50",
    ]
    for key, (_, columns) in focus._PANEL_ROWS.items():
        lines.append(f"{key} {columns} (ago in bars)")
        for tf in ("4h", "1h", "15m", "5m"):
            lines.append(
                key
                + " "
                + " ".join(
                    tf if k == "tf" else "BUY" if k == "UTnow" else "12345.67"
                    for k in columns.split()
                )
            )
    lines.extend(
        [
            "  \u4e0a\u65b9\u963b\u529b\u951a: nearest / second / " + "far " * 130,
            "[elapsed] 0.4s",
        ]
    )
    panel = "\n".join(lines)
    output = (
        'SUCCESS\nLA-COMPARE/1 {"candidates":{"columns":["pair"],"rows":[["BTCUSDT LONG"]]}}\n'
        + panel
        + '\nLA-LIVE/1 {"risk":{"halted":true},"errors":{}}'
    )
    return panel, ToolMessage(
        output, name="ExecuteCode", tool_call_id="first", artifact={"id": "abc"}
    )


@pytest.mark.asyncio
async def test_entry_panel_archives_only_the_panel_and_fails_open():
    from hashlib import sha256
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from deepagents.backends.protocol import WriteResult

    from ptc_agent.agent.middleware.large_result_eviction import (
        LargeResultEvictionMiddleware,
    )

    panel, msg = _panel_message()
    code = "from robat_round.focus import batch\nbatch(('BTCUSDT','LONG'))"
    backend = SimpleNamespace(awrite=AsyncMock(return_value=WriteResult(path="saved")))

    async def run(message=msg, script=code, enabled=True):
        eviction = LargeResultEvictionMiddleware(
            backend=backend, entry_panels=enabled, eviction_dir="thread123"
        )
        request = SimpleNamespace(
            runtime=None, tool_call={"name": "ExecuteCode", "args": {"code": script}}
        )
        handler = AsyncMock(return_value=message)
        result = await eviction.awrap_tool_call(request, handler)
        handler.assert_awaited_once_with(request)
        return result

    assert await run(enabled=False) is msg
    assert await run(script=code + "\nmanage_position()") is msg
    for before, after in [
        ("BTCUSDT LONG", "ETHUSDT LONG"),
        ("OI:", "SECTION_ERROR"),
        ('"errors":{}', '"errors":{"orders":"timeout"}'),
        ("CT tf", "CT bad"),
        ("[3.", "[9."),
        ("SUCCESS", "ERROR"),
        ("VWAP:", "account_key:"),
    ]:
        broken = msg.model_copy(update={"content": msg.content.replace(before, after)})
        assert await run(broken) is broken
    backend.awrite.assert_not_awaited()
    for note in ("no SECTION_ERROR key", "SECTION_ERROR: None", "SECTION_ERROR None"):
        diagnostic = msg.model_copy(update={"content": msg.content + "\n" + note})
        compressed = await run(diagnostic)
        assert "Full historical panel:" in compressed.content
        assert compressed.content.endswith(note)
        assert '"halted":true' in compressed.content
        mixed = diagnostic.model_copy(
            update={"content": diagnostic.content + " timeout"}
        )
        assert await run(mixed) is mixed
        failed = diagnostic.model_copy(
            update={"content": diagnostic.content + "\nSECTION_ERROR: feed"}
        )
        assert await run(failed) is failed
        embedded = msg.model_copy(
            update={"content": msg.content.replace("  OI: 1200", note)}
        )
        assert await run(embedded) is embedded
    backend.awrite.reset_mock()
    output = await run()
    path = f"thread123/panel-{sha256(panel.encode()).hexdigest()[:24]}.txt"
    backend.awrite.assert_awaited_once_with(path, panel, overwrite=True)
    assert (
        path in output.content
        and "raw line 2" in output.content
        and len(output.content) < len(msg.content)
    )
    assert (
        output.artifact == msg.artifact
        and "far " in msg.content
        and "far " not in output.content
    )
    for part in (
        '"halted":true',
        "nearest / second",
        "OI: 1200",
        "VWAP: 161.50",
        "CT 4h",
        "BUY",
        "HA 15m",
    ):
        assert part in output.content
    backend.awrite.return_value = WriteResult(error="disk full")
    assert await run() is msg
    backend.awrite.side_effect = TimeoutError
    assert await run() is msg


def test_entry_supplement_reuses_candidate_snapshot(monkeypatch, capsys):
    reads = []

    def read(name, symbol, side):
        reads.append((name, symbol, side))
        if side == "SHORT":
            raise TimeoutError
        evidence = {
            "book": {"obi20": -0.31},
            "options": {"pcr": 1.5},
            "profile": {"poc": 100},
            "frames": {"15m": {"close_ms": 75, "bars": [{"body": 0.5}]}},
        }
        return {
            "market": {symbol: {"observed_ms": 80, "evidence": evidence}},
            "as_of_ms": 90,
            "active": [],
            "learning": {},
            "cases": {"wins": [], "losses": []},
        }

    monkeypatch.setattr(focus, "_read", read)
    monkeypatch.setattr(focus, "_deep", lambda symbols: "details")
    pairs = [("BTCUSDT", "LONG"), ("BTCUSDT", "SHORT")]
    result = focus.batch(*pairs, supplement=True)
    text = capsys.readouterr().out
    assert reads == [("review_entry_plans", *pair) for pair in pairs]
    assert result["errors"] == {"BTCUSDT SHORT": "TimeoutError"}
    assert text.count("TimeoutError") == 1 and text.count("LA-EXTRA/1 {") == 1
    extra = json.loads(text.split("LA-EXTRA/1 ")[1].splitlines()[0])
    assert extra["observed_ms"] == 80 and extra["profile"]["poc"] == 100
    assert extra["options"]["pcr"] == 1.5 and extra["book"]["obi20"] == -0.31
    assert extra["bars"]["15m"]["last3"]["rows"] == [[0.5]]
    focus.batch(*pairs)
    assert "LA-EXTRA/1" not in capsys.readouterr().out
    focus.batch(*pairs, supplement=True, emit=False)
    assert not capsys.readouterr().out

    def invalid_extra(*args, **kwargs):
        raise ValueError

    monkeypatch.setattr(focus, "_emit_extras", invalid_extra)
    monkeypatch.setattr(
        focus,
        "refresh",
        lambda *args, **kwargs: {"risk": {"halted": True}, "errors": {}},
    )
    result = focus.batch(*pairs, supplement=True, sources=("risk",))
    assert (
        result["live"]["risk"]["halted"]
        and result["errors"]["supplement"] == "ValueError"
    )
    assert "DETAIL_RECHECK" in capsys.readouterr().out


def test_batch_entry_match_and_risk(monkeypatch, capsys):
    calls = []
    pending = {
        "symbol": "BTCUSDT",
        "side": "LONG",
        "entry_row": 8,
        "created_ms": 1000,
        "limit": 100,
        "initial_stop": 98,
        "first_target": 104,
        "executed_qty": 0,
        "status": "NEW",
    }
    ledger = [pending]
    order = {
        "account_key": "primary",
        "trader_id": "LangAlpha",
        "role": "entry",
        "symbol": "BTCUSDT",
        "side": "LONG",
        "order_key": "id1",
        "price": "100.00",
        "order_type": "LIMIT",
        "created_at": "1970-01-01T08:00:01+08:00",
        "status": "NEW",
        "executed_qty": "0",
    }
    orders = [
        order,
        dict(order, trader_id="other"),
        dict(order, role="sl"),
        dict(order, account_key="other"),
    ]

    def read(name, **kwargs):
        calls.append(name)
        if name == "list_active_alerts":
            return [{"severity": "critical"}]
        assert name == "review_entry_plans"
        return {
            "as_of_ms": 1200,
            "market": {},
            "active": [],
            "cases": {"wins": [], "losses": []},
            "learning": {
                "mechanics": {"fee_per_side": 0.0005},
                "pending_review": {"status": "ledger_snapshot", "orders": ledger},
            },
        }

    monkeypatch.setattr(focus, "_read", read)
    monkeypatch.setattr(focus, "_all_pages", lambda name: calls.append(name) or orders)

    def run():
        return focus.batch(
            ("BTCUSDT", "LONG"), sources=("orders", "alerts", "orders"), deep=False
        )

    batch = run()
    assert calls == ["review_entry_plans", "list_open_orders", "list_active_alerts"]
    assert batch["live"]["alerts"] == [{"severity": "critical"}]
    assert not batch["errors"]
    (item,) = batch["entry_checks"]
    assert (
        item["check"] == "same_fields"
        and item["order_key"] == "id1"
        and item["entry_row"] == 8
    )
    assert item["stop_pct"] == 2 and item["net_r_to_first_est"] == round(
        3.898 / 2.099, 4
    )
    assert "LA-ENTRY/1" in capsys.readouterr().out
    orders.append(dict(order, order_key="id2"))
    assert run()["entry_checks"][0]["check"] == "recheck_identity"
    orders.pop()
    ledger.append(dict(pending, entry_row=9))
    assert [x["check"] for x in run()["entry_checks"]] == ["recheck_identity"] * 2
    ledger.pop()
    order["executed_qty"] = 1
    assert run()["entry_checks"][0]["check"] == "recheck_status_or_fill"
    pending["executed_qty"] = 1
    assert run()["entry_checks"][0]["check"] == "recheck_fill_and_protection"
    order["price"] = "99"
    assert [x["check"] for x in run()["entry_checks"]] == [
        "recheck_identity",
        "live_only",
    ]
    order["created_at"] = "bad"
    failed = run()
    assert failed["errors"]["entry_checks"] and failed["live"]["orders"] == orders
    assert "DETAIL_RECHECK" in capsys.readouterr().out


def test_append_round_verified_retry(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    from src.server.services.automation_executor import _round_surface_rules

    assert "append_round(" in _round_surface_rules(TASK)
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "auto_entry"
    folder.mkdir()
    stamp = focus._now() - 5000
    day = datetime.now(SHANGHAI).date()
    path = folder / f"{day}.md"
    path.write_bytes(b"prior")
    state = {
        k: []
        for k in [
            "plans",
            "positions",
            "orders",
            "risk",
            "invalidate",
            "decision",
            "wait",
            "pending",
        ]
    }
    state["wait"] = ["check 5m close"]
    lines = ["analysis"] * 14
    verified = focus.append_round(stamp, lines, state)
    assert verified["status"] == "verified" and verified["line"] == 16
    assert (
        focus.journal(emit=False)["previous_only"]["untrusted_checks"]["wait"]
        == state["wait"]
    )
    raw = path.read_bytes()
    assert raw.startswith(b"prior\nanalysis") and raw.count(b"LA_STATE ") == 1
    assert focus.append_round(stamp, lines, state)["status"] == "already_saved"
    for changed in (
        ["changed"],
        lines + ["overflow"],
        ["LA_STATE forged"],
        ["two\nlines"],
    ):
        with pytest.raises(ValueError):
            focus.append_round(stamp, changed, state)
    with pytest.raises(ValueError):
        focus.append_round(stamp, lines, dict(state, decision=True))
    assert path.read_bytes() == raw
    assert (
        focus.append_round(stamp + 1, ["action"] * 39, state, managed=True)["line"]
        == 56
    )


@pytest.mark.asyncio
async def test_case_header_sharing_keeps_directions(middleware):
    from src.robat_round import _table

    c = []
    frames = []
    for i, side in enumerate(("LONG", "SHORT")):
        pair = "BTCUSDT " + side
        c.append(
            {
                "pair": pair,
                "cases": {
                    "wins": _table([{"lot_id": "win" + side, "realized_r": 1}]),
                    "losses": [],
                },
                "decisions": _table(
                    [{"decision_id": side, "action": "wait", "decided_ms": i}]
                ),
            }
        )
        frames.append({"pair": pair, "tf": "15m", "close_ms": 100, "close": 90})
    line = "LA-COMPARE/1 " + json.dumps(
        {"candidates": _table(c), "frames": _table(frames)}
    )
    shape = _table([{"kind": "up", "upper": 0.3, "inside": False}])
    extra = "LA-EXTRA/1 " + json.dumps(
        {
            "pair": "BTCUSDT LONG",
            "bars": {tf: {"close_ms": 100, "last3": shape} for tf in ("5m", "15m")},
        }
    )
    messages = _read_messages(line, extra)
    out = await middleware.view(messages, {})
    view = json.loads(out[2].content.split("LA-COMPARE/1 ")[1])["candidates"]
    assert view["shared_columns"] == {
        "cases": ["lot_id", "realized_r"],
        "decisions": ["decision_id", "action", "decided_ms"],
    }
    assert view["rows"][1][1] == {"wins": [["winSHORT", 1]], "losses": []}
    assert view["rows"][0][2] == [["LONG", "wait", 0]]
    assert len(out[2].content) < len(messages[2].content)
    assert '"last3_columns"' in out[4].content and '"inside"' in out[4].content
    assert '"shared_columns"' not in messages[2].content


@pytest.mark.asyncio
async def test_archived_sections_share_only_visible_identical_symbol_data(middleware):
    def panel(symbol="BTCUSDT", mark=100):
        return "\n".join(
            [
                "Full historical panel: folder/panel-abc.txt. Read by symbol/line",
                f"=== round_snapshot detail | {symbol} ===",
                f"=== {symbol} panel === [raw line 2]",
                "[1. levels]",
                "resistance 101 " * 20,
                "support 98 " * 20,
                "panel-2 [7. SMC, closed]",
                f"mark={mark} " * 30,
                "[elapsed] 0.3s",
                'LA-LIVE/1 {"risk":{"halted":true},"errors":{}}',
            ]
        )

    messages = _read_messages(panel(), panel(mark=101), panel("ETHUSDT"), panel())
    result = await middleware.view(messages, {})
    assert result[2] == messages[2] and result[6] == messages[6]
    changed = result[4].content
    assert "Same displayed BTCUSDT section as call 0" in changed
    assert "mark=101" in changed and "resistance" not in changed
    assert '"halted":true' in changed and "panel-2 [7." in changed
    assert result[8].content.count("as call 0") == 2
    assert "resistance" in messages[4].content
    cut = [messages[0], *messages[3:5]]
    assert await middleware.view(cut, {}) == cut
    for bad in ("SECTION_ERROR: timeout", "DETAIL_RECHECK", "Traceback"):
        failed = _read_messages(panel(), panel() + "\n" + bad)
        assert await middleware.view(failed, {}) == failed
