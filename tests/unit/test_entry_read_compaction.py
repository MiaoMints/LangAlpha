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
    assert "batch(*pairs" in request.surface_rules
    assert "[ROBAT-REVIEWED-MEMORY]" in request.surface_rules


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
