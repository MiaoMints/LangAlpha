"""Measure model-visible tool text without retaining results, arguments or IDs."""

import re
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


class ToolCounts(TypedDict):
    requested: int
    result_messages: int
    result_chars: int
    result_tokens_est: int
    history_messages: int
    history_chars: int
    history_tokens_est: int
    nontext_blocks: int


class CallProfile(TypedDict):
    stage: str
    tools: dict[str, ToolCounts]


def _bucket(tools: dict[str, ToolCounts], name: Any) -> ToolCounts:
    if not isinstance(name, str) or not re.fullmatch(r"[\w.:-]{1,128}", name):
        name = "(unknown)"
    if name not in tools:
        if len(tools) >= 64:
            name = "(other)"
        if name not in tools:
            tools[name] = ToolCounts(
                requested=0, result_messages=0, result_chars=0, result_tokens_est=0,
                history_messages=0, history_chars=0, history_tokens_est=0, nontext_blocks=0,
            )
    return tools[name]


def profile_input(messages: list[list[Any]]) -> CallProfile:
    """Separate the latest tool batch from older results carried into this request.

    The callback runs inline. Use a rough UTF-8 bytes / 3 text estimate without
    loading a tokenizer, fetching its vocabulary, or encoding image payloads.
    """
    tools: dict[str, ToolCounts] = {}
    after_tools = False
    for batch in messages:
        # The agent may append a reminder in the human role after a tool
        # batch. These stamps belong to the request that received the results.
        boundary = -1
        for index in range(len(batch) - 1, -1, -1):
            candidate = batch[index]
            if isinstance(candidate, AIMessage) or (
                isinstance(candidate, HumanMessage)
                and candidate.additional_kwargs.get("lc_source")
                not in ("runtime_update", "runtime_context", "market_watch")
            ):
                boundary = index
                break
        names = {}
        for index, message in enumerate(batch):
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    if call.get("id"):
                        names[call["id"]] = call.get("name")
            if not isinstance(message, ToolMessage):
                continue
            counts = _bucket(tools, message.name or names.get(message.tool_call_id))
            content = message.content
            blocks = [content] if isinstance(content, str) else content
            chars = byte_count = 0
            for block in blocks:
                text = block.get("text") if isinstance(block, dict) else block
                if isinstance(text, str):
                    chars += len(text)
                    byte_count += len(text) if text.isascii() else len(text.encode("utf-8", "replace"))
                else:
                    counts["nontext_blocks"] += 1
            if index > boundary:
                after_tools = True
                counts["result_messages"] += 1
                counts["result_chars"] += chars
                counts["result_tokens_est"] += (byte_count + 2) // 3
            else:
                counts["history_messages"] += 1
                counts["history_chars"] += chars
                counts["history_tokens_est"] += (byte_count + 2) // 3
    return {"stage": "after_tools" if after_tools else "prompt", "tools": tools}


def finish_profile(profile: CallProfile, message: AIMessage) -> CallProfile:
    for call in message.tool_calls:
        _bucket(profile["tools"], call.get("name"))["requested"] += 1
    profile["stage"] += "_to_tools" if message.tool_calls else "_to_answer"
    return profile
