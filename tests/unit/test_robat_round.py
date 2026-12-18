import json
from datetime import date, timedelta
from hashlib import sha256
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ptc_agent.agent.middleware.compaction.middleware import CompactionMiddleware
from ptc_agent.agent.transcript import TranscriptTarget
from src import robat_round as batch
from src.robat_round.market import summarize
from src.tools.desk_news import get_desk_news


@pytest.mark.asyncio
async def test_journal_view_is_reversible_and_respects_boundaries(monkeypatch):
    middleware = CompactionMiddleware(None, token_threshold=100_000, keep_tokens=5000)
    target = TranscriptTarget("abcdefgh")
    monkeypatch.setattr(middleware, "_transcript_target", lambda: target)
    instruction = "[LA-ROUND/1:entry]\n[/LA-ROUND]\nall constraints"
    messages = [
        HumanMessage(instruction, id="a"),
        AIMessage(
            "",
            id="b",
            tool_calls=[{"name": "Bash", "id": "one", "args": {"command": "read"}}],
        ),
        ToolMessage("old" * 2000, tool_call_id="one", id="c"),
        HumanMessage(
            "runtime", id="d", additional_kwargs={"lc_source": "runtime_update"}
        ),
        AIMessage("watch next close", id="e"),
        HumanMessage(instruction, id="f"),
        AIMessage(
            "",
            id="g",
            tool_calls=[{"name": "Bash", "id": "two", "args": {"command": "read"}}],
        ),
        ToolMessage("live", tool_call_id="two", id="h"),
    ]
    original = [m.model_dump() for m in messages]
    view = await middleware.view(messages, {})
    assert [m.id for m in view] == ["a", "d", "e", "f", "g", "h"]
    assert instruction not in view[0].content and view[3].content == instruction
    assert (
        "turn-0001.jsonl" in view[2].content and "watch next close" in view[2].content
    )
    assert view[-2:] == messages[-2:] and [m.model_dump() for m in messages] == original
    messages[5].content += " updated"
    assert await middleware.view(messages, {}) == messages
    digest = sha256(instruction.encode()).hexdigest()
    messages[
        5
    ].content = f"[LA-ROUND/1:review]\nprior-sha256 {digest}\n[/LA-ROUND]\nnew"
    migrated = await middleware.view(messages, {})
    assert len(migrated) == 6 and migrated[3].content == messages[5].content
    messages[2].status = "error"
    assert await middleware.view(messages, {}) == messages
    messages[2].status = "success"
    monkeypatch.setattr(middleware, "_transcript_target", lambda: None)
    assert await middleware.view(messages, {}) == messages


def test_entry_collect_keeps_every_symbol_and_exposes_missing_reads(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "auto_entry"
    folder.mkdir()
    (folder / "LESSONS.md").write_text("lessons", encoding="utf-8")
    yesterday = date.today() - timedelta(days=2)
    state = {
        "at": f"{yesterday}T22:00:00+08:00",
        "decision": "watch",
        "pending": ["check"],
        "plans": [],
        "orders": [],
        "positions": [],
        "risk": [],
        "invalidate": [],
        "wait": [],
    }
    (folder / f"{yesterday}.md").write_text(
        "LA_STATE " + json.dumps(state), encoding="utf-8"
    )
    memory = batch._memory(folder, yesterday + timedelta(days=1))
    assert memory["previous_only"]["state"] == state
    page = {"items": [], "total_count": 0, "total_pages": 1, "page": 1}
    data = {
        "get_risk_view": {"trading_halted": True},
        "list_open_orders": page,
        "list_closed_positions": page,
        "get_trader_open_positions": {"positions": [{"symbol": "BTCUSDT"}]},
        "review_entry_plans": {
            "as_of_ms": 500,
            "market": {"BTCUSDT": {"regime": "range", "observed_ms": 500, "er": 0.1}},
            "active": [{"symbol": "ETHUSDT"}],
            "recent": [],
            "learning": {"version": 4},
        },
        "list_accounts": {},
        "list_traders_risk": [{"trader_id": "LangAlpha", "trading_halted": True}],
        "get_opportunity_signals": {"fast_entry": [{"symbol": "SUIUSDT"}]},
    }
    monkeypatch.setattr(batch, "_read", lambda name, **kwargs: data[name])
    panel = SimpleNamespace(ct_summary=str, smc_summary=str, ha_macd_summary=str)
    scan = {
        "timestamp_utc": "utc",
        "cross_asset": {},
        "symbols": [
            {
                "symbol": "BTCUSDT",
                "ct_1h": {"alignment": "3/3_BULL"},
                "smc_struct_4h": {"bias": "bear", "supply_zones": [{"poi": 123}]},
            },
        ],
    }
    monkeypatch.setattr(batch, "_scan", lambda: (panel, scan))
    result = batch.collect()
    assert (
        result["errors"] == {"history": "KeyError"} and result["risk"]["trading_halted"]
    )
    assert result["history"] is None and result["plans"]["learning"]["version"] == 4
    universe = result["market"]["universe"]
    assert len(universe["rows"]) == 17
    assert "smc_struct_4h" not in universe["columns"]
    btc = dict(zip(universe["columns"], universe["rows"][0], strict=True))
    assert "bear" in btc["smc_4h"] and btc["sentinel_er"] == 0.1
    nearest = result["market"]["nearest"]
    assert nearest["rows"][0][nearest["columns"].index("supply_zones_poi")] == 123
    reasons = result["market"]["expanded"]
    assert {"conflict", "position", "missing"} <= set(reasons["BTCUSDT"]["reasons"])
    assert (
        "plan" in reasons["ETHUSDT"]["reasons"]
        and "fast_entry" in reasons["SUIUSDT"]["reasons"]
    )
    assert reasons["QQQUSDT"]["missing"]
    monkeypatch.setattr(batch, "_scan", lambda: 1 / 0)
    failed = batch.collect()
    assert "market" in failed["errors"] and len(failed["market"]["missing"]) == 17
    assert failed["market"]["sentinel"] == data["review_entry_plans"]["market"]
    active_page = {
        "items": [
            {
                "trader_id": "Other",
                "account_key": "primary",
                "symbol": "BTCUSDT",
                "side": "LONG",
                "idempotency_key": "trade-1",
                "mark_price": 100.0,
                "execution_mark_price": 100.0,
                "execution_price_source": "account_position_risk.markPrice",
                "execution_price_observed_at": "2026-12-18T01:00:00.000Z",
                "auxiliary_reference_price": 100.2,
                "auxiliary_reference_source": "account_current_price",
                "auxiliary_reference_observed_at": "2026-12-18T01:00:00.100Z",
                "price_delta_pct": 0.2,
                "price_source_conflict": True,
            }
        ],
        "total_count": 1,
        "total_pages": 1,
        "page": 1,
    }
    data["list_active_positions"] = active_page
    patrol = batch.collect("patrol")
    assert not patrol["errors"] and "memory" not in patrol and "plans" not in patrol
    del data["list_active_positions"]
    patrol = batch.collect("patrol")
    assert "active" in patrol["errors"] and patrol["positions"] is None


def test_patrol_collect_keeps_watch_handoff_compact(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    watch = tmp_path / "hourly_watch"
    watch.mkdir()
    (watch / ".state.json").write_text(
        json.dumps(
            {
                "last_check": "2026-12-18T01:00:00+08:00",
                "seen_fill_ids": ["a", "b"],
                "seen_alert_ids": ["c"],
            }
        ),
        encoding="utf-8",
    )
    (watch / f"{date.today()}.md").write_text(
        "hold BTCUSDT\nkeep existing stop\n", encoding="utf-8"
    )
    page = {"items": [], "total_count": 0, "total_pages": 1, "page": 1}
    active = [
        {
            "trader_id": "Other",
            "account_key": "primary",
            "symbol": "BTCUSDT",
            "side": "LONG",
            "idempotency_key": "trade-1",
            "mark_price": 100.0,
            "execution_mark_price": 100.0,
            "execution_price_source": "account_position_risk.markPrice",
            "execution_price_observed_at": "2026-12-18T01:00:00.000Z",
            "auxiliary_reference_price": 100.2,
            "auxiliary_reference_source": "account_current_price",
            "auxiliary_reference_observed_at": "2026-12-18T01:00:00.100Z",
            "price_delta_pct": 0.2,
            "price_source_conflict": True,
        }
    ]

    def read(name, **kwargs):
        if name == "get_risk_view":
            return {"trading_halted": False}
        if name == "list_open_orders":
            return page
        if name == "list_active_positions":
            return {"items": active, "total_count": 1, "total_pages": 1, "page": 1}
        if name == "get_trader_open_positions":
            return {"positions": active}
        raise AssertionError(name)

    monkeypatch.setattr(batch, "_read", read)
    result = batch.collect("patrol")

    assert "memory" not in result
    assert {
        "execution_mark_price",
        "execution_price_source",
        "execution_price_observed_at",
        "auxiliary_reference_price",
        "auxiliary_reference_source",
        "auxiliary_reference_observed_at",
        "price_delta_pct",
        "price_source_conflict",
    } <= set(result["active"]["columns"])
    row = dict(zip(result["active"]["columns"], result["active"]["rows"][0], strict=True))
    assert row["execution_mark_price"] == 100.0
    assert row["price_source_conflict"] is True
    assert result["watch"]["state"]["seen_fill_ids"] == {
        "count": 2,
        "tail": ["a", "b"],
    }
    assert result["watch"]["today_tail"] == ["hold BTCUSDT", "keep existing stop"]


def test_market_statistics_require_closed_contiguous_bars():
    hour = 3_600_000
    stamp = 600 * hour
    pair = {
        "1h": [
            [i * hour, "100", 120, 80, 105, 60, (i + 1) * hour - 1]
            for i in range(570, 601)
        ],
        "oi": [
            {"timestamp": i * hour, "sumOpenInterest": i - 494} for i in range(594, 601)
        ],
    }
    ticker = {
        "symbol": "BTCUSDT",
        "priceChangePercent": 3,
        "lastPrice": 110,
        "highPrice": 120,
        "lowPrice": 90,
    }
    result = summarize([ticker], {"BTCUSDT": pair}, stamp)
    assert result["up_share"] == 1 and result["BTCUSDT"]["oi6h_pct"] == pytest.approx(6)
    assert result["BTCUSDT"]["last6_change_pct"][-1] == [stamp - 1, 5]
    assert "ETHUSDT.1h" in result["errors"]
    pair["1h"].pop(20)
    assert "BTCUSDT.1h" in summarize([ticker], {"BTCUSDT": pair}, stamp)["errors"]


@pytest.mark.asyncio
async def test_news_keeps_independent_evidence(monkeypatch):
    from src import data_client

    async def provider():
        return SimpleNamespace(get_news=news)

    async def news(**kwargs):
        old = {
            "published_at": "2030-01-01T00:00:00Z",
            "source": "first",
            "title": "claim",
            "article_url": "a",
        }
        return {
            "results": [
                old,
                old,
                {
                    **old,
                    "published_at": "2030-01-01T01:00:00Z",
                    "source": "second",
                    "article_url": "b",
                },
            ]
        }

    monkeypatch.setattr(data_client, "get_news_data_provider", provider)
    output = await get_desk_news.ainvoke({})
    assert output.count("claim") == 2 and output.index("claim | b") < output.index(
        "claim | a"
    )
