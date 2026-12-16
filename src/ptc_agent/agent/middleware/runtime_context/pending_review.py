"""Run-local handoff of a delayed, optional order assessment to the main agent."""

import asyncio
import logging
from collections.abc import Coroutine
from time import time_ns
from typing import Any

from .durable import DurableUpdate, build_update_message

logger = logging.getLogger(__name__)
KIND = "entry_review"
_tasks: dict[str, asyncio.Task[tuple[int, str] | None]] = {}


def start(run_id: str, review: Coroutine[Any, Any, tuple[int, str] | None]) -> None:
    discard(run_id)
    task = asyncio.create_task(review)
    _tasks[run_id] = task
    # Also release the slot if admission or request construction is interrupted.
    asyncio.get_running_loop().call_later(120, discard, run_id, task)


def discard(run_id: str, expected=None) -> None:
    if expected is not None and _tasks.get(run_id) is not expected:
        return
    task = _tasks.pop(run_id, None)
    if task is None or task.cancelled():
        return
    if not task.done():
        task.cancel()
    elif task.exception() is not None:
        logger.warning("robat_entry.discarded_failed_review")


def take(run_id: str):
    task = _tasks.get(run_id)
    if task is None or not task.done():
        return None
    del _tasks[run_id]
    if (
        task.cancelled()
        or task.exception() is not None
        or not (result := task.result())
    ):
        return None
    stamp, text = result
    if not 0 <= time_ns() // 1_000_000 - stamp <= 120_000:
        return None
    logger.info("robat_entry.delivered")
    return build_update_message(
        DurableUpdate(
            kind=KIND, schema_version=1, text=text, provenance={"source": "harness"}
        )
    )
