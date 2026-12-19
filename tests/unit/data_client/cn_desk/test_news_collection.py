from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import httpx
import pytest

from src.config.models import NewsPollFeedConfig
from src.data_client.cn_desk import news_source as desk
from src.server.services.news_refresh_service import NewsRefreshService, _merge_delta


def _row(key, age):
    stamp = datetime.now(UTC) - timedelta(seconds=age)
    return desk._article(key, key, "", stamp.isoformat(), "", "test")


@pytest.fixture
def cache(monkeypatch):
    values = {}

    async def acquire(key, token, ttl_ms):
        if key in values:
            return False
        values[key] = token
        return True

    async def store(key, value, ttl):
        values[key] = value
        return True

    client = AsyncMock()
    client.acquire_lock.side_effect = acquire
    client.get.side_effect = values.get
    client.set.side_effect = store
    monkeypatch.setattr(desk, "get_cache_client", lambda: client, raising=False)
    return client, values


@pytest.mark.asyncio
async def test_coindesk_rate_limit_uses_only_attributed_items_and_obeys_retry(cache):
    client, _ = cache
    requests = []

    def handle(request):
        requests.append(request.url.host)
        if request.url.host == "www.coindesk.com":
            return httpx.Response(429, headers={"Retry-After": "1800"})
        assert request.url.host == "news.google.com"
        return httpx.Response(
            200,
            text="""<rss><channel>
            <item><title>Markets &amp; news - CoinDesk</title>
            <link>https://news.google.com/rss/articles/one</link>
            <source url="https://www.coindesk.com">CoinDesk</source>
            <pubDate>Mon, 14 Dec 2026 09:15:00 GMT</pubDate></item>
            <item><title>Another story</title><link>https://example.org</link>
            <source url="https://example.org">CoinDesk</source>
            <pubDate>Mon, 14 Dec 2026 10:15:00 GMT</pubDate></item>
        </channel></rss>""",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        rows = await desk._coindesk(http)
        assert [row["title"] for row in rows] == ["Markets & news"]
        assert rows[0]["source"]["name"] == "CoinDesk"
        assert await desk._coindesk(http) == rows
    assert requests == ["www.coindesk.com", "news.google.com"]
    client.set.assert_any_await("cndesk:coindesk:poll", True, ttl=3600)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_auth_failures_use_a_long_shared_cooldown(cache, status):
    client, _ = cache
    fetch = AsyncMock(
        side_effect=httpx.HTTPStatusError(
            "upstream rejected the request",
            request=httpx.Request("GET", "https://example.test"),
            response=httpx.Response(status),
        )
    )

    assert await desk._snapshot("wublock", fetch) == []

    client.set.assert_awaited_once_with("cndesk:wublock:poll", True, ttl=21600)


@pytest.mark.asyncio
async def test_public_feeds_keep_publication_time_and_links(cache):
    def handle(request):
        if request.url.host == "wublock.substack.com":
            return httpx.Response(
                200,
                text="""<rss><channel><item>
                <title><![CDATA[Wu Blockchain]]></title>
                <link>https://wublock.substack.com/p/article</link>
                <pubDate>Mon, 14 Dec 2026 11:34:51 GMT</pubDate>
            </item></channel></rss>""",
            )
        assert request.url.host == "api-one-wscn.awtmt.com"
        return httpx.Response(
            200,
            json={
                "data": {
                    "items": [
                        {"id": 1, "content": "invalid", "display_time": "NaN"},
                        {
                            "id": 2,
                            "content_text": "fresh",
                            "display_time": 1797249600000,
                            "uri": "https://wallstreetcn.com/live/2",
                        },
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        wu = await desk._rss(http, desk._WUBLOCK, "Wu Blockchain", "cnd-wu-")
        assert wu[0]["published_at"] == "2026-12-14T11:34:51+00:00"
        wall = await desk._snapshot("wallstcn", desk._wallstcn, http)
        assert [row["id"] for row in wall] == ["cnd-wscn-2"]
        assert wall[0]["article_url"] == "https://wallstreetcn.com/live/2"
        assert desk._published_ts(wall[0]) == 1797249600


@pytest.mark.asyncio
async def test_timeout_keeps_last_good_batch_without_renewing_it(cache):
    client, values = cache
    initial = [_row("first", 40)]
    fetch = AsyncMock(
        side_effect=[initial, httpx.ConnectTimeout("timeout"), [_row("next", 0)]]
    )
    assert await desk._snapshot("cls", fetch) == initial
    del values["cndesk:cls:poll"]
    assert await desk._snapshot("cls", fetch) == initial
    del values["cndesk:cls"]
    assert await desk._snapshot("cls", fetch) == []
    assert fetch.await_count == 2
    assert sum(call.args[0] == "cndesk:cls" for call in client.set.await_args_list) == 1
    del values["cndesk:cls:poll"]
    assert (await desk._snapshot("cls", fetch))[0]["id"] == "next"


@pytest.mark.asyncio
async def test_full_feed_sorts_before_paging(cache, monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: AsyncMock())
    for name in (
        "_exchange_announcements",
        "_rss",
        "_odaily",
        "_chaincatcher",
        "_jinse",
        "_blockbeats",
        "_ths",
        "_sina",
        "_wallstcn",
        "_cls",
    ):
        monkeypatch.setattr(desk, name, AsyncMock(return_value=[]))
    batch = [_row("a", 1), _row("b", 2), _row("c", 3), _row("old", 90)]
    monkeypatch.setattr(desk, "_panews", AsyncMock(return_value=batch))
    monkeypatch.setattr(desk, "_jin10", AsyncMock(return_value=[_row("d", 45)]))
    monkeypatch.setattr(desk, "_EAST_PAGE_SIZE", 2)
    pages = {1: [_row("e", 4), _row("f", 5)], 2: [_row("g", 6)]}
    east = AsyncMock(side_effect=lambda client, page: pages[page])
    monkeypatch.setattr(desk, "_eastmoney", east)
    source = desk.CnDeskNewsSource()
    first = await source.get_news(limit=2)
    assert [row["id"] for row in first["results"]] == ["a", "b"]
    assert first["next_cursor"] == "b"
    assert east.await_count == 1
    second = await source.get_news(limit=4, cursor=first["next_cursor"])
    assert [row["id"] for row in second["results"]] == ["c", "e", "f", "g"]
    assert second["next_cursor"] == "g"


def test_refresh_merges_china_and_utc_by_instant():
    older = {"id": "local", "published_at": "2026-12-14T19:00:00+08:00"}
    newer = {"id": "utc", "published_at": "2026-12-14T11:05:00Z"}
    merged, count = _merge_delta(
        [older, {"id": "bad", "published_at": "?"}], [newer], 2
    )
    assert [row["id"] for row in merged] == ["utc", "local"]
    assert count == 1


@pytest.mark.asyncio
async def test_refresh_keeps_full_page_in_sync_with_its_cursor(monkeypatch):
    service = NewsRefreshService()
    service._cache = AsyncMock()
    service._cache.acquire_lock.return_value = True
    service._cache.get.return_value = {
        "results": [_row("a", 1), _row("stale", 2), _row("tail", 20)]
    }
    source = AsyncMock()
    source.get_news.return_value = {
        "results": [_row("a", 1), _row("b", 3), _row("c", 4)],
        "next_cursor": "c",
    }
    monkeypatch.setattr(service, "_resolve_source", AsyncMock(return_value=source))
    await service._refresh_feed(NewsPollFeedConfig(provider=None, limit=3))
    data = service._cache.set.await_args.args[0]
    assert [row["id"] for row in data["results"]] == ["a", "b", "c", "tail"]
    assert data["next_cursor"] == data["results"][2]["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.ReadTimeout])
async def test_flash_timeout_recovers_inside_one_lease(cache, failure):
    calls = []

    def handle(request):
        calls.append(request.url)
        if len(calls) == 1:
            raise failure("transient")
        return httpx.Response(200, json={"data": {"items": [
            {"id": 7, "content_text": "recovered", "display_time": 1797249600}
        ]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        rows = await desk._snapshot("wallstcn", desk._wallstcn, http)
        assert [r["id"] for r in rows] == ["cnd-wscn-7"]
        assert await desk._snapshot("wallstcn", desk._wallstcn, http) == rows
    assert len(calls) == 2 and calls[0] == calls[1]


@pytest.mark.asyncio
async def test_flash_never_retries_rate_limit_or_renews_stale_cache(cache):
    client, values = cache
    values["cndesk:cls"] = [_row("last", 300)]
    get = AsyncMock(return_value=httpx.Response(
        429, request=httpx.Request("GET", desk._CLS), headers={"Retry-After": "1800"}
    ))
    rows = await desk._snapshot("cls", desk._cls, AsyncMock(get=get))
    assert [r["id"] for r in rows] == ["last"]
    assert get.await_count == 1
    client.set.assert_awaited_once_with("cndesk:cls:poll", True, ttl=3600)


@pytest.mark.asyncio
async def test_timeout_uses_a_long_shared_cooldown(cache):
    client, _ = cache
    fetch = AsyncMock(side_effect=TimeoutError("upstream stalled"))

    assert await desk._snapshot("wallstcn", fetch) == []

    client.set.assert_any_await("cndesk:wallstcn:poll", True, ttl=600)
