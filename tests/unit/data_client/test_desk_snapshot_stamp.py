"""The vendor snapshot parsers carry the quote stamp the monitor needs.

The monitor skips a non-US row whose ``printed_at`` is None, so a parser that
drops the vendor's clock makes every A-share alert unfirable. These tests drive
the parsers with a vendor-shaped payload rather than a hand-built snapshot, so
removing ``as_of`` from a parser fails here.
"""
from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest

from src.data_client.desk.market import DeskMarketSource

SHANGHAI = ZoneInfo("Asia/Shanghai")
HONG_KONG = ZoneInfo("Asia/Hong_Kong")

def _tencent_row(stamp: str, name: str = "贵州茅台", price: str = "1481.06") -> str:
    """A qt.gtimg.cn row: 88 vendor fields, the stamp at index 30.

    The real row is ``v_sh600519="1~贵州茅台~600519~1481.06~...~"``; only the
    fields the parser reads are set, the rest stay empty so the indices hold.
    """
    fields = [""] * 88
    fields[0] = "1"
    fields[1] = name
    fields[2] = "600519"
    fields[3] = price
    fields[4] = "1470.00"
    fields[5] = "1475.00"
    fields[6] = "30000"
    fields[30] = stamp
    fields[31] = "5.85"
    fields[32] = "0.40"
    fields[33] = "1490.00"
    fields[34] = "1460.00"
    return "~".join(fields)


_TENCENT_CN = _tencent_row("20261201150003")
_TENCENT_HK = _tencent_row("2026/12/01 15:00:03", name="HSI", price="25700.00")


_WIRE = {"600519.SH": "sh600519", "HSI.HK": "hkHSI"}


def _response(text: str, status: int = 200, payload: dict | None = None, wire: str = "sh600519"):
    response = MagicMock()
    response.status_code = status
    # The vendor answers ``v_<wire>="<fields>"``; the parser matches that shape.
    body = f'v_{wire}="{text}"' if text else ""
    response.content = body.encode("gbk")
    if payload is not None:
        response.json.return_value = payload
    return response


def _source(tencent: MagicMock | None, eastmoney: MagicMock | None = None) -> DeskMarketSource:
    source = DeskMarketSource.__new__(DeskMarketSource)
    direct = MagicMock()
    direct.get = AsyncMock()
    if tencent is not None:
        direct.get.return_value = tencent
    source._direct = direct
    return source


def _fields(text: str) -> list[str]:
    return text.split("~")


class TestTencentStamp:
    @pytest.mark.asyncio
    async def test_a_share_stamp_is_parsed_in_shanghai_time(self):
        fields = _fields(_TENCENT_CN)
        assert len(fields) > 34, len(fields)
        assert fields[30] == "20261201150003", fields[30]
        source = _source(_response(_TENCENT_CN))

        row = await source._tencent_snapshot("600519.SH", "cn")

        assert row is not None
        assert row["price"] == 1481.06
        assert row["as_of"] is not None
        assert datetime.fromtimestamp(row["as_of"] / 1000, SHANGHAI).strftime("%Y-%m-%d %H:%M:%S") == "2026-12-01 15:00:03"

    @pytest.mark.asyncio
    async def test_hong_kong_stamp_is_parsed_in_hong_kong_time(self):
        fields = _fields(_TENCENT_HK)
        assert fields[30] == "2026/12/01 15:00:03", fields[30]
        source = _source(_response(_TENCENT_HK, wire="hkHSI"))

        row = await source._tencent_snapshot("HSI.HK", "hk")

        assert row is not None
        assert row["as_of"] is not None
        assert datetime.fromtimestamp(row["as_of"] / 1000, HONG_KONG).hour == 15

    @pytest.mark.asyncio
    async def test_a_blank_stamp_is_none_not_a_guess(self):
        fields = _fields(_TENCENT_CN)
        fields[30] = ""
        source = _source(_response("~".join(fields)))

        row = await source._tencent_snapshot("600519.SH", "cn")

        assert row is not None
        assert row["as_of"] is None


class TestEastmoneyStamp:
    @pytest.mark.asyncio
    async def test_the_request_asks_for_f86_and_the_stamp_is_millis(self):
        payload = {
            "data": {
                "f43": 148106,
                "f58": "贵州茅台",
                "f60": 147000,
                "f86": 1764572403,
                "f169": 1106,
                "f170": 75,
            }
        }
        source = _source(None, None)
        source._direct.get = AsyncMock(return_value=_response("", payload=payload))

        row = await source._eastmoney_snapshot("600519.SH")

        assert row is not None
        assert row["price"] == 1481.06
        assert row["as_of"] == 1764572403 * 1000
        params = source._direct.get.await_args.kwargs["params"]
        assert "f86" in params["fields"].split(",")

    @pytest.mark.asyncio
    async def test_a_missing_f86_leaves_the_stamp_none(self):
        payload = {"data": {"f43": 148106, "f58": "贵州茅台", "f60": 147000, "f86": "-"}}
        source = _source(None, None)
        source._direct.get = AsyncMock(return_value=_response("", payload=payload))

        row = await source._eastmoney_snapshot("600519.SH")

        assert row is not None
        assert row["as_of"] is None


class TestSnapshotEntryPoint:
    @pytest.mark.asyncio
    async def test_get_snapshots_carries_the_stamp_through(self):
        source = _source(_response(_TENCENT_CN))

        rows = await source.get_snapshots(["600519.SH"], asset_type="stocks")

        assert [row["symbol"] for row in rows] == ["600519.SH"]
        assert rows[0]["as_of"] is not None
