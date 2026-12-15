"""Deterministic calculations on the daily report's existing public feed responses."""

import math
from time import time_ns

MAJORS = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "SUI", "TRX", "TON"]


def _finite(value):
    n = float(value)
    if not math.isfinite(n):
        raise ValueError("non-finite market value")
    return n


def _bars(raw, count, interval, stamp):
    closed = sorted((r for r in raw if int(r[6]) < stamp), key=lambda r: int(r[0]))[
        -count:
    ]
    if len(closed) != count or stamp - int(closed[-1][6]) > interval:
        raise ValueError("missing or stale candles")
    for i, row in enumerate(closed):
        if int(row[6]) + 1 - int(row[0]) != interval or (
            i and int(row[0]) != int(closed[i - 1][6]) + 1
        ):
            raise ValueError("non-contiguous candles")
    return closed


def summarize(tickers, pairs, as_of_ms=None):
    """pairs maps BTCUSDT/ETHUSDT to raw 1h, 4h, 1d and oi (hourly) lists."""
    stamp = time_ns() // 1_000_000 if as_of_ms is None else as_of_ms
    hour = 3_600_000
    changes = {}
    prices = {}
    errors = []
    for row in tickers:
        symbol = row["symbol"]
        if not symbol.endswith("USDT") or "_" in symbol:
            continue
        try:
            changes[symbol] = _finite(row["priceChangePercent"])
            prices[symbol] = [
                row[key]
                for key in ("lastPrice", "highPrice", "lowPrice", "priceChangePercent")
            ]
        except (KeyError, TypeError, ValueError):
            errors.append(symbol)
    up = sum(value > 0 for value in changes.values())
    down = sum(value < 0 for value in changes.values())
    total = len(changes)
    majors = {s: prices.get(s + "USDT") for s in MAJORS}
    errors.extend(s for s, row in majors.items() if row is None)
    result = {
        "as_of_ms": stamp,
        "errors": errors,
        "total": total,
        "up": up,
        "down": down,
        "flat": total - up - down,
        "up_share": up / total if total else None,
        "down_share": down / total if total else None,
        "last_high_low_change24pct": majors,
    }
    for symbol in ("BTCUSDT", "ETHUSDT"):
        data = pairs.get(symbol, {})
        info = {}
        result[symbol] = info
        for tf, length, hours in (("1h", 30, 1), ("4h", 21, 4), ("1d", 21, 24)):
            try:
                bars = _bars(data[tf], length, hours * hour, stamp)
                if tf == "1h":
                    info["hourly_end_close_volume"] = [[r[6], r[4], r[5]] for r in bars]
                    info["last6_change_pct"] = [
                        [r[6], round(100 * (_finite(r[4]) / _finite(r[1]) - 1), 5)]
                        for r in bars[-6:]
                    ]
                else:
                    low = min(_finite(r[3]) for r in bars[:-1])
                    high = max(_finite(r[2]) for r in bars[:-1])
                    close = _finite(bars[-1][4])
                    info[tf] = {
                        "previous20": [low, high],
                        "close": close,
                        "end": bars[-1][6],
                        "above": close > high,
                        "below": close < low,
                    }
            except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
                errors.append(f"{symbol}.{tf}")
        try:
            oi = sorted(data["oi"], key=lambda r: int(r["timestamp"]))[-7:]
            latest = int(oi[-1]["timestamp"])
            if (
                len(oi) != 7
                or not 0 <= stamp - latest <= hour
                or any(
                    int(r["timestamp"]) != latest - (6 - i) * hour
                    for i, r in enumerate(oi)
                )
            ):
                raise ValueError("missing OI window")
            info["oi6h_pct"] = 100 * (
                _finite(oi[-1]["sumOpenInterest"]) / _finite(oi[0]["sumOpenInterest"])
                - 1
            )
            info["oi_end_ms"] = latest
        except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
            errors.append(f"{symbol}.oi")
    return result
