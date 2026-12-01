"""A-share price alerts: the quote stamp, the index classification, and firing.

A-share rows used to arrive without ``as_of``, and the monitor skips a non-US
row with no print time, so an alert on an A-share could never fire. These tests
pin the stamp, the spelling, and the skip rule apart.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.data_client.desk.market import _SH, _epoch_ms, _quote_ms
from src.server.models.automation import MarketType, PriceTriggerConfig, bare_alert_listing
from src.server.services.market_targets.listing import target_listing

SHANGHAI = ZoneInfo("Asia/Shanghai")
HONG_KONG = ZoneInfo("Asia/Hong_Kong")

CN_INDICES = [
    "000001.SH",
    "000016.SH",
    "000300.SH",
    "000688.SH",
    "000905.SH",
    "000852.SH",
    "399001.SZ",
    "399006.SZ",
    "399673.SZ",
]
CN_STOCKS = ["600519.SH", "000001.SZ", "300750.SZ"]


class TestQuoteStamp:
    def test_a_share_stamp_is_shanghai_time(self):
        # Tencent prints A-share quotes as YYYYMMDDHHMMSS on the venue clock.
        ms = _quote_ms("20261201150003", SHANGHAI)

        assert ms is not None
        assert datetime.fromtimestamp(ms / 1000, SHANGHAI).strftime("%Y-%m-%d %H:%M:%S") == "2026-12-01 15:00:03"

    def test_hong_kong_stamp_keeps_its_slashes(self):
        ms = _quote_ms("2026/12/01 15:00:03", HONG_KONG)

        assert ms == _quote_ms("20261201150003", HONG_KONG)
        assert datetime.fromtimestamp(ms / 1000, HONG_KONG).hour == 15

    @pytest.mark.parametrize("raw", ["", None, "   ", "2026-12-01", "20261332250003", "150003", "abcdefghijklmn"])
    def test_unreadable_stamps_are_none_not_a_guess(self, raw):
        assert _quote_ms(raw, SHANGHAI) is None

    def test_eastmoney_seconds_become_millis(self):
        assert _epoch_ms("1764572403") == 1764572403000
        assert _epoch_ms(1764572403) == 1764572403000

    def test_a_stamp_already_in_millis_is_not_scaled_twice(self):
        # Some gateways answer epoch milliseconds. Scaling that again would put
        # the quote in the year 57000, far past the session the monitor checks.
        assert _epoch_ms(1764572403000) == 1764572403000
        assert _epoch_ms("1764572403000") == 1764572403000
        assert _epoch_ms(100000000000) == 100000000000

    @pytest.mark.parametrize(
        "raw",
        [
            "inf",
            "-inf",
            "1e309",
            float("inf"),
            float("-inf"),
            float("nan"),
            "nan",
            1764572403000000,
            1e16,
        ],
    )
    def test_an_unusable_stamp_is_none_not_an_overflow(self, raw):
        # A broken upstream used to reach int() with infinity and raise
        # OverflowError, and a value past the millis ceiling has no real date.
        assert _epoch_ms(raw) is None

    @pytest.mark.parametrize("raw", ["-", 0, None, "", "abc", -5])
    def test_a_missing_eastmoney_stamp_is_none(self, raw):
        assert _epoch_ms(raw) is None


class TestIndexClassification:
    @pytest.mark.parametrize("symbol", CN_INDICES)
    def test_mainland_indices_are_indices(self, symbol):
        assert bare_alert_listing(symbol) == (symbol, MarketType.INDEX)

    @pytest.mark.parametrize("symbol", CN_STOCKS)
    def test_mainland_stocks_stay_stocks(self, symbol):
        assert bare_alert_listing(symbol) == (symbol, MarketType.STOCK)

    def test_the_share_class_decides_not_the_digits(self):
        # 000001 is Ping An Bank in Shenzhen and the Shanghai Composite in Shanghai.
        assert bare_alert_listing("000001.SZ") == ("000001.SZ", MarketType.STOCK)
        assert bare_alert_listing("000001.SH") == ("000001.SH", MarketType.INDEX)

    def test_mainland_configs_take_their_market_from_the_symbol(self):
        for symbol in CN_INDICES:
            config = PriceTriggerConfig(symbol=symbol, conditions=[{"type": "price_above", "value": 1.0}])
            assert config.market is MarketType.INDEX, symbol
        for symbol in CN_STOCKS:
            config = PriceTriggerConfig(symbol=symbol, conditions=[{"type": "price_above", "value": 1.0}])
            assert config.market is MarketType.STOCK, symbol

    @pytest.mark.parametrize("symbol", CN_STOCKS + CN_INDICES)
    def test_every_mainland_target_resolves(self, symbol):
        listing, error = target_listing(symbol)

        assert error is None, symbol
        assert listing is not None
        assert listing.key == symbol
        expected = MarketType.INDEX if symbol in CN_INDICES else MarketType.STOCK
        assert listing.market is expected

    def test_a_share_aliases_resolve_to_the_same_listing(self):
        # 600519.SS is the vendor's Shanghai spelling of 600519.SH.
        listing, error = target_listing("600519.SS")

        assert error is None
        assert listing.key == "600519.SS"

    def test_us_and_hk_targets_are_untouched(self):
        for symbol, market in (("AAPL", MarketType.STOCK), ("SPX", MarketType.INDEX), ("HSI.HK", MarketType.STOCK)):
            listing, error = target_listing(symbol)
            assert error is None, symbol
            assert listing.market is market, symbol
