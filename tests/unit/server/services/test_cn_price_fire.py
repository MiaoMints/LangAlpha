"""A-share alerts reach evaluation through the REST poll, and only on a current quote.

The monitor skips a non-US row whose ``printed_at`` is None, so an A-share
snapshot without a stamp could never fire. These tests drive ``_poll_snapshots``
with snapshots shaped as the A-share vendors return them: stamped, stale, and
unstamped.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest

from src.server.models.automation import MarketType
from src.server.services.market_data_feed import MarketDataFeed
from src.server.services.price_monitor import PriceMonitorService, printed_at

_PROVIDER = "src.data_client.get_market_data_provider"
_SERVICE_USER = "langalpha-service"


# A Shanghai afternoon, inside the regular session, so the poll does not skip
# a non-US listing for being closed.
_SESSION_NOW = datetime(2026, 12, 1, 14, 30, tzinfo=ZoneInfo("Asia/Shanghai"))


def _now_ms() -> int:
    """A stamp inside the same session the poll runs in."""
    return int(_SESSION_NOW.timestamp() * 1000)


def _frozen_poll(svc):
    """Patch the monitor's clock so its session gate sees the session above."""
    return patch("src.server.services.price_monitor._now_utc", return_value=_SESSION_NOW)


def _automation(symbol: str, market: str, value: float) -> dict:
    return {
        "automation_id": f"auto-{symbol}",
        "name": f"{symbol} alert",
        "symbol": symbol,
        "market": market,
        "conditions": [{"type": "price_above", "value": value}],
        "retrigger": {"mode": "one_shot"},
        "armed_at": None,
    }


def _snapshot(symbol: str, price: float, as_of: int | None) -> dict:
    snap = {
        "symbol": symbol,
        "price": price,
        "previous_close": price - 10.0,
        "open": price - 5.0,
    }
    if as_of is not None:
        snap["as_of"] = as_of
        snap["last_trade_at"] = as_of
    return snap


def _service(symbol: str, market: MarketType, value: float):
    svc = PriceMonitorService()
    listing = (symbol, market)
    svc._symbol_automations = {listing: [_automation(symbol, market.value, value)]}
    svc._listings = {listing}
    return svc


class TestA_shareSnapshotReachesEvaluation:
    def setup_method(self):
        PriceMonitorService._instance = None
        MarketDataFeed._instances.clear()

    @pytest.mark.asyncio
    async def test_a_stamped_mainland_stock_is_evaluated(self):
        svc = _service("600519.SH", MarketType.STOCK, 1400.0)
        stamp = _now_ms()
        snap = _snapshot("600519.SH", 1481.06, stamp)
        assert printed_at(snap) == stamp  # used to be None, and then skipped

        provider = AsyncMock()
        provider.get_snapshots = AsyncMock(return_value=[snap])
        with (
            _frozen_poll(svc),
            patch(_PROVIDER, AsyncMock(return_value=provider)),
            patch.object(svc, "_evaluate_and_trigger", new_callable=AsyncMock) as evaluate,
        ):
            await svc._poll_snapshots(poll_stock=True, poll_index=False)

        provider.get_snapshots.assert_called_once_with(
            ["600519.SH"], asset_type="stocks", user_id=_SERVICE_USER
        )
        evaluate.assert_awaited_once()
        assert evaluate.await_args.args[1] == 1481.06

    @pytest.mark.asyncio
    async def test_a_stamped_mainland_index_is_evaluated(self):
        svc = _service("000300.SH", MarketType.INDEX, 4000.0)
        snap = _snapshot("000300.SH", 4082.27, _now_ms())

        provider = AsyncMock()
        provider.get_snapshots = AsyncMock(return_value=[snap])
        with (
            _frozen_poll(svc),
            patch(_PROVIDER, AsyncMock(return_value=provider)),
            patch.object(svc, "_evaluate_and_trigger", new_callable=AsyncMock) as evaluate,
        ):
            await svc._poll_snapshots(poll_stock=False, poll_index=True)

        provider.get_snapshots.assert_called_once_with(
            ["000300.SH"], asset_type="indices", user_id=_SERVICE_USER
        )
        evaluate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_an_unstamped_mainland_row_never_reaches_evaluation(self):
        """Reverse case: without a stamp the quote cannot prove it is today's."""
        svc = _service("600519.SH", MarketType.STOCK, 1400.0)
        snap = _snapshot("600519.SH", 1481.06, None)
        assert printed_at(snap) is None

        provider = AsyncMock()
        provider.get_snapshots = AsyncMock(return_value=[snap])
        with (
            _frozen_poll(svc),
            patch(_PROVIDER, AsyncMock(return_value=provider)),
            patch.object(svc, "_evaluate_and_trigger", new_callable=AsyncMock) as evaluate,
        ):
            await svc._poll_snapshots(poll_stock=True, poll_index=False)

        evaluate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_yesterdays_stamp_never_reaches_evaluation(self):
        svc = _service("600519.SH", MarketType.STOCK, 1400.0)
        snap = _snapshot("600519.SH", 1481.06, _now_ms() - 3 * 24 * 3600 * 1000)

        provider = AsyncMock()
        provider.get_snapshots = AsyncMock(return_value=[snap])
        with (
            _frozen_poll(svc),
            patch(_PROVIDER, AsyncMock(return_value=provider)),
            patch.object(svc, "_evaluate_and_trigger", new_callable=AsyncMock) as evaluate,
        ):
            await svc._poll_snapshots(poll_stock=True, poll_index=False)

        evaluate.assert_not_awaited()
