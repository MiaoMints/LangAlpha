"""Roll completed, explicitly journaled automation turns out of the model view."""

from __future__ import annotations

import json
from hashlib import sha256

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ptc_agent.agent.middleware.compaction.entry_reads import entry_view
from ptc_agent.agent.middleware.runtime_context import pending_review
from ptc_agent.agent.middleware.runtime_context.durable import (
    runtime_update_from_message,
)
from ptc_agent.agent.middleware.thinking_binding import checked_thinking_end
from ptc_agent.agent.transcript import Window
from ptc_agent.agent.transcript.classify import human_kind, is_run_boundary_message
from ptc_agent.agent.transcript.pointer import TranscriptTurns
from ptc_agent.agent.transcript.render import visible_text

HEADERS = {"[LA-ROUND/1:entry]", "[LA-ROUND/1:review]"}


def _prompt(message):
    content = message.content
    if isinstance(content, list):
        if not all(
            isinstance(b, dict)
            and b.get("type") == "text"
            and isinstance(b.get("text"), str)
            for b in content
        ):
            return ""
        if len(content) == 1:
            content = content[0]["text"]
        elif len(content) == 2 and content[1]["text"].startswith(
            "\n\n<system-reminder>\nENTRY-FOCUS/1 "
        ):
            content = content[0]["text"] + content[1]["text"]
        else:
            return ""
    if not isinstance(content, str):
        return ""
    # Strip only a standalone, single-line market snapshot for version matching.
    # Keep the current user message intact and never drop other directives.
    if content.startswith("[LA-ROUND/1:entry]\n") and "[ENTRY-FOCUS/1]" in content:
        base, _, suffix = content.partition("\n\n<system-reminder>\nENTRY-FOCUS/1 ")
        payload = suffix.removesuffix("\n</system-reminder>")
        if suffix != payload and "\n" not in payload:
            try:
                value = json.loads(payload)
            except ValueError:
                return content
            if isinstance(value, dict) and "status" in value:
                return base
    return content


def _finished(run):
    """Keep uncertain runs verbatim, including interrupts and mid-run user edits."""
    if (
        not isinstance(run[-1], AIMessage)
        or run[-1].tool_calls
        or not visible_text(run[-1].content)
    ):
        return False
    calls = set()
    for message in run[1:]:
        if isinstance(message, HumanMessage) and human_kind(message) not in {
            "runtime-context",
            "market-watch",
        }:
            return False
        if isinstance(message, AIMessage):
            if message.invalid_tool_calls:
                return False
            calls.update(tc["id"] for tc in message.tool_calls)
        if isinstance(message, ToolMessage):
            if message.status == "error" or message.tool_call_id not in calls:
                return False
            calls.remove(message.tool_call_id)
    return not calls


def round_view(view, messages, state, target):
    """Keep the stable instruction once, plus final answers and transcript locations.

    Only a byte-identical task can reuse instructions. Earlier journaled reviews
    can be recognized by a digest listed in the current task's migration header.
    Compute transcript numbering from the uncut checkpoint, never from this view.
    """
    if target is None or target.task_id:
        return view
    last = next((m for m in reversed(view) if is_run_boundary_message(m)), None)
    if last is None:
        return view
    prompt = _prompt(last)
    header, _, _ = prompt.partition("\n")
    if header not in HEADERS or "\n[/LA-ROUND]\n" not in prompt:
        return view
    starts = [i for i, message in enumerate(view) if is_run_boundary_message(message)]
    if checked_thinking_end(view):
        return view
    if header == "[LA-ROUND/1:entry]" and "[ENTRY-FOCUS/1]" in prompt:
        view = entry_view(view, starts[-1])
    if len(starts) < 2:
        return view
    review = header == "[LA-ROUND/1:review]"
    legacy = set()
    for line in prompt.split("\n[/LA-ROUND]\n", 1)[0].splitlines():
        if line.startswith("prior-sha256 "):
            legacy.update(line.split()[1:])
    version = sha256(prompt.encode()).hexdigest()[:16]
    turns = TranscriptTurns.of(target, messages, window=Window.of(state))
    output = view[: starts[0]]
    changed = False
    for number, start in enumerate(starts):
        if number == len(starts) - 1:
            # A later generic compaction may discard any earlier instruction.
            output.extend(view[start:])
            break
        run = view[start : starts[number + 1]]
        instruction = _prompt(run[0])
        same = instruction == prompt
        if not same and not (
            instruction and sha256(instruction.encode()).hexdigest() in legacy
        ):
            output.extend(run)
            continue
        path = turns.path(run[0].id)
        if not path or not _finished(run):
            output.extend(run)
            continue
        text = (
            f"Previous journaled round ({version})."
            if same
            else "Previous journaled round."
        )
        output.append(run[0].model_copy(update={"content": text}))
        for msg in run[1:-1]:
            if isinstance(msg, HumanMessage) and human_kind(msg) == "runtime-context":
                update = runtime_update_from_message(msg)
                if update is None or update.kind != pending_review.KIND:
                    output.append(msg)
        # The review ledger and its last report carry open issues across days.
        # Earlier reports stay individually addressable without resending them.
        summary = (
            visible_text(run[-1].content)
            if not review or number == len(starts) - 2
            else ""
        )
        output.append(
            AIMessage(
                id=run[-1].id,
                response_metadata={"journal_view": True},
                content=f"Historical only. Read {path} for evidence.\n{summary}",
            )
        )
        changed = True
    return output if changed else view
