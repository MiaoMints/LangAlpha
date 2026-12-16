import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from ptc_agent.agent.context_stack import (
    TurnContext,
    Workspace,
    build_context_middleware,
)
from src.robat_round import _entry_memory
from src.server.services.automation_executor import _round_surface_rules
from src.server.services.robat_review import _review


def test_entry_baseline_excludes_workspace_prose_and_old_handoff():
    session = object()
    for job in ("entry", "review", "patrol"):
        rules = _round_surface_rules(f"[LA-ROUND/1:{job}]\nread\n[/LA-ROUND]\nfull")
        stack = build_context_middleware(
            now=datetime.now(UTC),
            guidance=None,
            model_name=None,
            session=session,
            turn_context=TurnContext(surface_rules=rules),
            workspace=Workspace(name="AI\u5206\u6790"),
        )
        assert stack.baseline._session is (None if job == "entry" else session)
    raw = {"at": "2026-12-16T12:00:00+08:00", "decision": "0.6%", "risk": ["0.6%"]}
    result = _entry_memory(
        {"previous_only": {"source": "a:3", "state": raw}, "tail": "0.6%"}
    )
    from src.robat_round import _plans

    plans = _plans(
        {
            "as_of_ms": 1,
            "active": [{"plan_id": "a", "thesis": "0.6%"}],
            "recent": [],
            "learning": {"mechanics": {"fee": 0.1}},
        }
    )
    assert plans["active"] == [{"plan_id": "a"}] and plans["learning"]["mechanics"]
    assert result["previous_only"]["source"] == "a:3" and "0.6%" not in str(result)


@pytest.mark.asyncio
async def test_auditor_only_accepts_a_closed_vocabulary():
    requests = []
    case = {}

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=case)

    service = SimpleNamespace(complete=AsyncMock())
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://test/"
    ) as client:
        await _review(client, service, {})
        service.complete.assert_not_awaited()
        case = {"lease": "private", "evidence": {"reason": "0.6%"}}
        service.complete.return_value = '{"verdict":"trade","basis":"execution"}'
        with pytest.raises(ValidationError):
            await _review(client, service, {"user_id": "test"})
        assert len(requests) == 2
        service.complete.return_value = (
            '{"verdict":"contradiction","basis":"execution"}'
        )
        await _review(client, service, {"user_id": "test"})
        assert json.loads(requests[-1].content)["verdict"] == "contradiction"
        assert "private" not in service.complete.call_args.kwargs["user_prompt"]


@pytest.mark.asyncio
async def test_review_accepts_only_the_final_text_from_model_blocks():
    from langchain_core.messages import AIMessage

    from src.llms.content_utils import get_message_content

    receipts = []

    def respond(request):
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json={"lease": "test", "evidence": {"side": "SHORT"}})
        receipts.append(json.loads(request.content))
        return httpx.Response(200, json={})

    reasoning = {"type": "reasoning", "reasoning": '{"verdict":"consistent","basis":"risk"}'}
    text = '{"verdict":"contradiction","basis":"execution"}'
    service = SimpleNamespace(complete=AsyncMock())
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://test/"
    ) as client:
        for invalid in ([reasoning], text + text, text + " close", None):
            service.complete.return_value = invalid
            with pytest.raises(ValidationError):
                await _review(client, service, {"user_id": "test"})
        assert not receipts
        for answer in (text, f"```json\n{text}\n```"):
            message = AIMessage(content=[reasoning, {"type": "text", "text": answer}])
            service.complete.return_value = get_message_content(message)
            assert isinstance(service.complete.return_value, list)
            await _review(client, service, {"user_id": "test"})
        assert receipts == [{"lease": "test", **json.loads(text)}] * 2


@pytest.mark.asyncio
async def test_review_can_finish_after_25_seconds_within_its_lease(monkeypatch):
    from contextlib import asynccontextmanager

    from src.server.app import setup
    from src.server.database import workspace_file
    from src.server.services import robat_review

    deadlines = []
    receipts = []

    @asynccontextmanager
    async def timeout(seconds):
        deadlines.append(seconds)
        yield

    async def classify(**kwargs):
        if deadlines[0] <= 30:
            raise TimeoutError
        return '{"verdict":"unsupported","basis":"execution"}'

    def respond(request):
        if request.url.path.endswith("/claim"):
            return httpx.Response(200, json={"lease": "test", "evidence": {"side": "SHORT"}})
        receipts.append(json.loads(request.content))
        return httpx.Response(200, json={})

    service = SimpleNamespace(complete=AsyncMock(side_effect=classify))
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond), base_url="http://test/")
    monkeypatch.setattr(robat_review, "asyncio", SimpleNamespace(timeout=timeout))
    monkeypatch.setattr(robat_review, "httpx", SimpleNamespace(AsyncClient=lambda **kw: client))
    monkeypatch.setattr(workspace_file, "get_file", AsyncMock(return_value=None))
    monkeypatch.setattr(setup, "llm_service", service)
    monkeypatch.setenv("ROBAT_API_TOKEN", "unit")
    await robat_review.review_dispute(
        {"automation_id": robat_review.ENTRY_JOB, "user_id": "u", "workspace_id": "w"},
        has_byok=True,
    )
    assert receipts == [{"lease": "test", "verdict": "unsupported", "basis": "execution"}]
    assert deadlines[0] < 60
    service.complete.assert_awaited_once()
    assert service.complete.call_args.kwargs["reasoning_effort"] == "none"


def test_limit_offset_does_not_imply_a_fill(monkeypatch):
    from src.robat_round import mechanics

    monkeypatch.setattr(mechanics, "time_ns", lambda: 5000 * 1_000_000)
    args = {
        "bid": 55.84,
        "ask": 55.86,
        "observed_ms": 4990,
        "max_age_ms": 100,
        "budget": 10,
        "fee": 0.0005,
        "tick": 0.01,
    }
    for side, price, stop in [("SHORT", 56.30, 57), ("LONG", 55.40, 54)]:
        result = mechanics.check_order(side, "LIMIT", entry=price, stop=stop, **args)
        assert (
            result["book"] == "resting_at_snapshot" and result["fill"] == "unverified"
        )
        assert float(result["fee_to_stop"]) > 0
    assert (
        mechanics.check_order("SHORT", "LIMIT", entry=55.84, stop=57, **args)["book"]
        == "marketable"
    )
    args["observed_ms"] = 0
    assert (
        mechanics.check_order("SHORT", "LIMIT", entry=56.3, stop=57, **args)["book"]
        == "unknown"
    )
    with pytest.raises(ValueError):
        mechanics.check_order("LONG", "MARKET", entry=55, stop=57, **args)
