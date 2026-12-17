"""Keep an addressable copy of each market panel before sending its stable view."""

import asyncio
import hashlib
import json
import re

from ptc_agent.agent.middleware.compaction.entry_reads import complete_read
from src.robat_round import SYMBOLS
from src.robat_round.focus import _PANEL_ROWS

_PANEL = re.compile(
    r"^=== round_snapshot [^\n]+\n.*?^\[elapsed\] [0-9.]+s[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_SYMBOL = re.compile(r"^=== ([A-Z0-9]+USDT) ")
# Prices of the nearest anchors remain explicit. Keep the complete inventory
# in the source, including the ages and frozen status of distant zones.
_ANCHORS = ("  \u4e0a\u65b9\u963b\u529b\u951a: ", "  \u4e0b\u65b9\u652f\u6491\u951a: ")
_ZONES = (
    "     \u4f9b\u7ed9\u533a(\u7531\u8fd1\u5230\u8fdc): ",
    "     \u9700\u6c42\u533a(\u7531\u8fd1\u5230\u8fdc): ",
)
_KEEP = {
    "CT": "tf UT UTstop UTnow UTlast UTago dir bars progress flip ST STline STnow flipAgo",
    "HA": "tf candle run HAC Z band swing lockNow topAgo bottomAgo",
}


def _indicator(line, headers):
    key = line.split(" ", 1)[0]
    columns = _PANEL_ROWS[key][1]
    if line == f"{key} {columns} (ago in bars)":
        headers.add(key)
        return f"{key} {_KEEP[key]} (ago in bars)"
    values = line.split()[1:]
    if key not in headers or len(values) != len(columns.split()):
        return None
    row = dict(zip(columns.split(), values, strict=True))
    return key + " " + " ".join(row[name] for name in _KEEP[key].split())


def _summary(panel, expected):
    output = []
    headers = set()
    symbols = []
    sections = set()
    required = {"[0.", "[1.", "[2.", "[3.", "[4.", "CT", "HA"}
    for number, line in enumerate(panel.split("\n"), 1):
        match = _SYMBOL.match(line)
        if match:
            symbol = match[1]
            if symbol not in SYMBOLS or symbol in symbols:
                return None
            if symbols and not required.issubset(sections):
                return None
            sections.clear()
            symbols.append(symbol)
            line += f" [raw line {number}]"
        elif line.startswith("["):
            sections.add(line[:3])
        elif line.startswith(("CT ", "HA ")):
            if not line.startswith(("CT tf ", "HA tf ")):
                sections.add(line[:2])
            line = _indicator(line, headers)
            if line is None:
                return None
        elif line.startswith(_ANCHORS + _ZONES):
            separator = " / " if line.startswith(_ANCHORS) else " | "
            parts = line.split(separator)
            if len(parts) > 2:
                line = separator.join(parts[:2]) + f" (+{len(parts) - 2} more)"
        elif line.startswith(("     OB: ", "     FVG(")):
            # Keep the first level on each side, even when the counts are present.
            sides = line.split(" | ")
            line = " | ".join(
                side.split("), ")[0] + (") +more" if "), " in side else "")
                for side in sides
            )
        elif line.startswith("  ") and re.match(r"  \d\d:\d\d .+? \| \d\d:\d\d ", line):
            bars = line.split(" | ")
            if len(bars) == 6:
                line = "  last 3 of 6: " + " | ".join(bars[-3:])
        elif "[5. " in line and "24h " in line and " > " in line:
            head, sep, ranking = line.partition("24h ")
            label, colon, tail = ranking.partition(": ")
            assets = tail.split(" > ")
            names = [a.partition("(")[0] for a in assets]
            if (
                colon
                and symbols
                and set(names) == set(SYMBOLS)
                and len(names) == len(SYMBOLS)
            ):
                # A later panel may reference this line, so keep the full order.
                line = (
                    head + sep + label + colon + ">".join(names) + " (returns in raw)"
                )
        # Keep panel numbers intact so identical-section pointers still resolve.
        heading = re.fullmatch(r"(panel-\d+ )?\[([678])\. [^\]]+\].*", line)
        if heading:
            label = {"6": "Custom Trend", "7": "SMC", "8": "HA-MACD"}[heading[2]]
            line = f"{heading[1] or ''}[{heading[2]}. {label}, closed]"
        output.append(line)
    if (
        headers != {"CT", "HA"}
        or not symbols
        or set(symbols) != expected
        or not required.issubset(sections)
        or set(re.findall(r"\b[A-Z0-9]+USDT\b", output[0])) != set(symbols)
    ):
        return None
    return "\n".join(output)


async def project_panel(message, code, backend, folder):
    """Never persist the surrounding account, code, review or live risk output."""
    text = message.content
    if (
        message.status != "success"
        or not isinstance(text, str)
        or not isinstance(code, str)
        or "batch(" not in code
        or text.count("=== round_snapshot ") != 1
    ):
        return message
    match = _PANEL.search(text)
    if not match:
        return message
    preceding = text[: match.start()].removesuffix("\n").rpartition("\n")[2]
    if not preceding.startswith("LA-COMPARE/1 {"):
        return message
    panel = match[0]
    if (
        "\nLA-" in panel
        or len(panel) > 150_000
        or "ERROR" in panel
        or re.search(
            r"(?i)\b(?:authorization|password|api_key|access_token|account_key|order_key|wallet_balance)\b",
            panel,
        )
    ):
        return message
    try:
        if not complete_read(code, text):
            return message
        comparison = json.loads(preceding.split(" ", 1)[1])
        candidates = comparison["candidates"]
        index = candidates["columns"].index("pair")
        expected = {row[index].split()[0] for row in candidates["rows"]}
        summary = _summary(panel, expected)
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
        RecursionError,
    ):
        return message
    if not summary:
        return message
    digest = hashlib.sha256(panel.encode()).hexdigest()[:24]
    path = f"{folder}/panel-{digest}.txt"
    note = (
        f"Full historical panel: {path}. Read by symbol/line for earlier bars, "
        "exact indicator components, returns, further anchors and OB/FVG/EQ levels. "
        "Check omitted levels before relying on them. Refresh live data before action.\n"
    )
    if len(summary) + len(note) >= len(panel):
        return message
    try:
        async with asyncio.timeout(3):
            saved = await backend.awrite(path, panel, overwrite=True)
    except Exception:  # noqa: BLE001 - optional archive must fail open
        # A failed optional archive must never retry a tool or block protection.
        return message
    if saved is None or saved.error:
        return message
    tail = text[match.end() :].replace(
        "FULL result: detail=str (already printed)",
        "FULL result: detail=str (archived above)",
        1,
    )
    return message.model_copy(
        update={"content": text[: match.start()] + note + summary + tail}
    )
