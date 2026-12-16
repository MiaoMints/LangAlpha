"""The automation cleanup must share the guarded deletion transaction."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.server.database.conversation import threads_write
from src.server.services.commands import control
from src.server.services.thread_mutation import ThreadMutationRunner

THREAD = "11111111-1111-1111-1111-111111111111"


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["finished", "busy", "retained", "write_error"])
async def test_rotation_clears_only_unreferenced_history_in_one_transaction(state):
    conn = MagicMock()
    cur = AsyncMock()
    cur.rowcount = 7
    conn.cursor.return_value.__aenter__.return_value = cur
    cur.fetchone.side_effect = [None if state == "busy" else (1,), (1,) if state == "retained" else None]
    events = []

    @asynccontextmanager
    async def exclusive(thread_id, verb):
        assert (thread_id, verb) == (THREAD, "delete")
        yield MagicMock(conn=conn)

    @asynccontextmanager
    async def transaction():
        events.append("begin")
        try:
            yield
        except Exception:
            events.append("rollback")
            raise
        events.append("commit")

    async def execute(query, params):
        assert params == (THREAD,)
        if query.strip().startswith("DELETE FROM"):
            table = query.split()[2]
            events.append(table)
            if state == "write_error" and table == "checkpoint_blobs":
                raise RuntimeError("write error")

    conn.transaction = transaction
    cur.execute.side_effect = execute
    with (
        patch.object(ThreadMutationRunner, "get_instance", return_value=MagicMock(exclusive=exclusive)),
        patch.object(control.cr_db, "list_running", new=AsyncMock(return_value=[])),
    ):
        call = control.delete_thread_ending_commands(THREAD, prune_automation=True)
        if state == "finished":
            await call
            assert events == ["begin", "conversation_threads", "checkpoint_writes",
                              "checkpoint_blobs", "checkpoints", "commit"]
        else:
            with pytest.raises(RuntimeError):
                await call
            assert events[-1] == "rollback"
            assert ("conversation_threads" in events) == (state != "busy")
            assert ("checkpoint_writes" in events) == (state == "write_error")


@pytest.mark.asyncio
async def test_separate_checkpoint_store_keeps_original_delete():
    @asynccontextmanager
    async def exclusive(thread_id, verb):
        yield MagicMock(conn=None)

    with (
        patch.object(ThreadMutationRunner, "get_instance", return_value=MagicMock(exclusive=exclusive)),
        patch.object(control.cr_db, "list_running", new=AsyncMock(return_value=[])),
        patch.object(threads_write, "delete_thread", new=AsyncMock()) as delete,
        patch.object(threads_write, "delete_rotated_thread", new=AsyncMock()) as prune,
    ):
        await control.delete_thread_ending_commands(THREAD, prune_automation=True)
        delete.assert_awaited_once_with(THREAD, conn=None)
        prune.assert_not_awaited()
