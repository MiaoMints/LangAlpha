"""Rotation: one thread serves N turns before a 'new' automation opens the next.

Covers the opt-in shape (``thread_strategy='new'`` +
``metadata.prune_previous_threads`` + ``metadata.rotate_after_turns``), the
fallback when the recorded thread is gone or already full, the untouched
default behaviour for every value that does not opt in, and the fail-closed
contract on the re-read that guards against a stale scheduler snapshot.
"""

import asyncio
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.server.services import automation_executor as ex_mod
from src.server.services.automation_executor import (
    AutomationExecutor,
    RotationRefreshFailed,
    _Place,
    _rotate_after_turns,
)

_AID = "8e67b587-5a32-4bcf-bdef-8f722defd7f2"
_USER = "user-1"
_WS = "e9407665-5bdb-47a4-b203-781d24838c16"
_OLD = "11111111-1111-1111-1111-111111111111"
_NEWER = "33333333-3333-3333-3333-333333333333"


def _automation(**overrides):
    return {
        "automation_id": _AID,
        "user_id": _USER,
        "thread_strategy": "new",
        "metadata": {"prune_previous_threads": True},
        **overrides,
    }


def _rotating(turns, **overrides):
    return _automation(
        metadata={"prune_previous_threads": True, "rotate_after_turns": turns},
        **overrides,
    )


def _db_row(**overrides):
    """A row as ``get_automation`` returns it, i.e. the persisted state."""
    return {
        "automation_id": _AID,
        "user_id": _USER,
        "thread_strategy": "new",
        "metadata": {"prune_previous_threads": True, "rotate_after_turns": 4},
        **overrides,
    }


# ---------------------------------------------------------------------------
# Parsing the setting
# ---------------------------------------------------------------------------
def test_rotate_after_turns_reads_a_positive_int():
    assert _rotate_after_turns(_rotating(4)) == 4
    assert _rotate_after_turns(_rotating(2)) == 2
    assert _rotate_after_turns(_rotating(100)) == 100


@pytest.mark.parametrize(
    "value",
    [None, 1, 0, -3, True, False, "4", 4.0, "", [], {}, 101, 10**9],
)
def test_rotate_after_turns_rejects_everything_else(value):
    """Missing, too small, bool, wrong type and out-of-range all mean "off"."""
    assert _rotate_after_turns(_rotating(value)) is None


def test_rotate_after_turns_needs_a_pruning_new_automation():
    # 'continue' reuses one thread already; rotation is meaningless there.
    assert _rotate_after_turns(_rotating(4, thread_strategy="continue")) is None
    # A 'new' automation that does not prune keeps its old behaviour.
    assert _rotate_after_turns(
        _automation(metadata={"rotate_after_turns": 4})
    ) is None
    assert _rotate_after_turns(_automation(metadata=None)) is None
    assert _rotate_after_turns(_automation(metadata={})) is None
    # A non-dict metadata blob must not explode.
    assert _rotate_after_turns(_automation(metadata="nope")) is None


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def env():
    """Patch the lookups _resolve_thread depends on and record what it does.

    ``get_automation`` defaults to a row with rotation enabled and no thread
    yet, which is the state a fresh rotating automation is in. Tests that need
    a different persisted state override it with ``db_says``.
    """
    ex = AutomationExecutor.get_instance()
    created: list[str] = []
    pruned: list[tuple[str, str]] = []
    pinned: list[str] = []
    with patch.object(
        ex_mod, "_stored_workspace",
        new=AsyncMock(return_value={"workspace_id": _WS}),
    ), patch.object(
        ex, "_precreate_titled_thread",
        new=AsyncMock(side_effect=lambda a, tid, ws: created.append(tid) or True),
    ), patch.object(
        ex, "_prune_finished_threads",
        new=AsyncMock(side_effect=lambda a, keep: pruned.append((a.get("automation_id"), keep)) or 1),
    ), patch.object(
        ex_mod.auto_db, "update_automation",
        new=AsyncMock(side_effect=lambda *a, **kw: pinned.append(kw["conversation_thread_id"])),
    ), patch.object(
        ex_mod.auto_db, "get_automation",
        new=AsyncMock(return_value=_db_row()),
    ), patch(
        "src.server.database.conversation.get_thread_auth_meta",
        new=AsyncMock(return_value={"workspace_id": _WS, "user_id": _USER}),
    ):
        yield ex, created, pruned, pinned


@contextmanager
def db_says(row=None, *, raises=None):
    """Make the re-read return ``row`` (or raise ``raises``)."""
    if raises is not None:
        mock = AsyncMock(side_effect=raises)
    else:
        mock = AsyncMock(return_value=row)
    with patch.object(ex_mod.auto_db, "get_automation", new=mock):
        yield mock


def _place():
    return _Place({"workspace_id": _WS}, None)


# ---------------------------------------------------------------------------
# Choosing the thread
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_rotation_reuses_the_thread_for_the_first_n_turns(env):
    ex, created, pruned, pinned = env
    for served in (0, 1, 2, 3):
        with db_says(_db_row(conversation_thread_id=_OLD)), patch.object(
            ex_mod.exec_db, "count_executions_on_thread",
            new=AsyncMock(return_value=served),
        ):
            thread_id = await ex._resolve_thread(
                _rotating(4, conversation_thread_id=_OLD), _place(), _WS
            )
        assert thread_id == _OLD, f"turn {served + 1} must reuse the thread"
    assert created == [], "no thread is created during the first four turns"
    assert pruned == [], "the in-use thread is never pruned"
    assert pinned == [], "reuse does not repin"


@pytest.mark.asyncio
async def test_rotation_opens_a_new_thread_once_the_limit_is_reached(env):
    ex, created, pruned, pinned = env
    with db_says(_db_row(conversation_thread_id=_OLD)), patch.object(
        ex_mod.exec_db, "count_executions_on_thread",
        new=AsyncMock(return_value=4),
    ):
        thread_id = await ex._resolve_thread(
            _rotating(4, conversation_thread_id=_OLD), _place(), _WS
        )
    assert thread_id != _OLD
    assert created == [thread_id], "exactly one new thread"
    assert pinned == [thread_id], "the new thread is pinned for the next turn"
    assert pruned == [(_AID, thread_id)], "the old thread is pruned against the new"


@pytest.mark.asyncio
async def test_rotation_starts_fresh_when_nothing_is_recorded(env):
    ex, created, pruned, pinned = env
    with db_says(_db_row()), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=0)
    ):
        thread_id = await ex._resolve_thread(_rotating(4), _place(), _WS)
    assert created == [thread_id]
    assert pinned == [thread_id]


@pytest.mark.asyncio
async def test_rotation_falls_back_when_the_thread_is_gone(env):
    """A deleted thread must not be continued: open a new one instead."""
    ex, created, pruned, pinned = env
    with db_says(_db_row(conversation_thread_id=_OLD)), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=1)
    ), patch(
        "src.server.database.conversation.get_thread_auth_meta",
        new=AsyncMock(return_value=None),
    ):
        thread_id = await ex._resolve_thread(
            _rotating(4, conversation_thread_id=_OLD), _place(), _WS
        )
    assert thread_id != _OLD
    assert created == [thread_id]
    assert pinned == [thread_id]


@pytest.mark.asyncio
async def test_rotation_falls_back_when_the_thread_moved_away(env):
    ex, created, pruned, pinned = env
    with db_says(_db_row(conversation_thread_id=_OLD)), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=1)
    ), patch(
        "src.server.database.conversation.get_thread_auth_meta",
        new=AsyncMock(return_value={"workspace_id": "other-ws", "user_id": _USER}),
    ):
        thread_id = await ex._resolve_thread(
            _rotating(4, conversation_thread_id=_OLD), _place(), _WS
        )
    assert thread_id != _OLD
    assert created == [thread_id]


@pytest.mark.asyncio
async def test_rotation_falls_back_when_the_count_fails(env):
    """An unreadable count rotates rather than risking an endless thread."""
    ex, created, pruned, pinned = env
    with db_says(_db_row(conversation_thread_id=_OLD)), patch.object(
        ex_mod.exec_db, "count_executions_on_thread",
        new=AsyncMock(side_effect=RuntimeError("db down")),
    ):
        thread_id = await ex._resolve_thread(
            _rotating(4, conversation_thread_id=_OLD), _place(), _WS
        )
    assert thread_id != _OLD
    assert created == [thread_id]


@pytest.mark.asyncio
async def test_rotation_falls_back_when_the_thread_lookup_fails(env):
    ex, created, pruned, pinned = env
    with db_says(_db_row(conversation_thread_id=_OLD)), patch(
        "src.server.database.conversation.get_thread_auth_meta",
        new=AsyncMock(side_effect=RuntimeError("boom")),
    ):
        thread_id = await ex._resolve_thread(
            _rotating(4, conversation_thread_id=_OLD), _place(), _WS
        )
    assert thread_id != _OLD
    assert created == [thread_id]


# ---------------------------------------------------------------------------
# The default behaviour must stay exactly as it was
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [None, 1, 0, True, "4"])
async def test_without_rotation_a_new_thread_is_made_every_turn(env, bad):
    """No rotation configured: every firing creates and prunes, as before."""
    ex, created, pruned, pinned = env
    automation = _automation(
        conversation_thread_id=_OLD,
        metadata={"prune_previous_threads": True, "rotate_after_turns": bad},
    )
    with patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=1)
    ) as counter:
        thread_id = await ex._resolve_thread(automation, _place(), _WS)
    assert thread_id != _OLD, "a fresh thread is created even though one is recorded"
    assert created == [thread_id]
    assert pruned == [(_AID, thread_id)]
    assert pinned == [], "the pre-existing behaviour never repins"
    counter.assert_not_called()


@pytest.mark.asyncio
async def test_continue_automation_still_reuses_its_pinned_thread(env):
    """A 'continue' automation is untouched by the rotation code path."""
    ex, created, pruned, pinned = env
    automation = _automation(
        thread_strategy="continue", conversation_thread_id=_OLD,
        metadata={"rotate_after_turns": 4},
    )
    with patch.object(
        ex_mod, "_pinned_thread", return_value=_OLD
    ):
        thread_id = await ex._resolve_thread(
            automation, _Place({"workspace_id": _WS}, _OLD), _WS
        )
    assert thread_id == _OLD
    assert created == []
    assert pinned == []


@pytest.mark.asyncio
async def test_reverse_probe_without_the_guard_every_turn_rotates(env):
    """Reverse check: neuter the count and the same setup stops reusing.

    Proves the reuse assertions above are load-bearing rather than always
    true: with the count reported at the limit from the first turn, the very
    first call already opens a new thread.
    """
    ex, created, pruned, pinned = env
    with db_says(_db_row(conversation_thread_id=_OLD)), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=999)
    ):
        thread_id = await ex._resolve_thread(
            _rotating(4, conversation_thread_id=_OLD), _place(), _WS
        )
    assert thread_id != _OLD
    assert created == [thread_id]


# ---------------------------------------------------------------------------
# The scheduler's snapshot is stale by the time admission clears
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_stale_snapshot_still_reuses_the_thread_the_db_records(env):
    """The snapshot has no thread, but DB says one was just pinned: reuse it.

    Without the re-read this exact shape opens a new thread and prunes the one
    the previous firing is still using — the race the review caught.
    """
    ex, created, pruned, pinned = env
    snapshot = _rotating(4)  # conversation_thread_id is absent

    with db_says(_db_row(conversation_thread_id=_OLD)), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=1)
    ):
        thread_id = await ex._resolve_thread(snapshot, _place(), _WS)

    assert thread_id == _OLD, "must reuse the persisted thread, not open a new one"
    assert created == [], "no new thread is created"
    assert pruned == [], "the in-use thread is never pruned"
    assert pinned == [], "reuse does not repin"


@pytest.mark.asyncio
async def test_stale_snapshot_naming_an_old_full_thread_uses_the_newer_one(env):
    """The snapshot still names a thread that already served its turns.

    The DB has moved on to a thread with one turn served, so the firing must
    continue *that* one instead of rotating early.
    """
    ex, created, pruned, pinned = env
    snapshot = _rotating(4, conversation_thread_id=_OLD)

    with db_says(_db_row(conversation_thread_id=_NEWER)), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=1)
    ):
        thread_id = await ex._resolve_thread(snapshot, _place(), _WS)

    assert thread_id == _NEWER
    assert created == []
    assert pruned == []


@pytest.mark.asyncio
async def test_rotation_refresh_timeout_fails_closed(env):
    """A timed-out re-read must fail the firing, not act on the stale pin.

    Falling back to the snapshot here is what the re-read exists to prevent: a
    snapshot without a thread would open a new thread, rebind the pin and prune
    the conversation that is one turn old.
    """
    ex, created, pruned, pinned = env
    snapshot = _rotating(4)  # stale: no thread recorded

    with db_says(raises=TimeoutError("database read timed out")), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=1)
    ):
        with pytest.raises(RotationRefreshFailed):
            await ex._resolve_thread(snapshot, _place(), _WS)

    assert created == [], "no thread is created"
    assert pinned == [], "the pin is not rebound"
    assert pruned == [], "nothing is pruned"


@pytest.mark.asyncio
async def test_rotation_refresh_missing_row_fails_closed(env):
    """A vanished automation row must also stop the firing."""
    ex, created, pruned, pinned = env
    snapshot = _rotating(4, conversation_thread_id=_OLD)

    with db_says(None), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=1)
    ):
        with pytest.raises(RotationRefreshFailed):
            await ex._resolve_thread(snapshot, _place(), _WS)

    assert created == []
    assert pinned == []
    assert pruned == []


@pytest.mark.asyncio
async def test_reverse_probe_fallback_would_have_destroyed_the_thread(env):
    """Reverse check: the old fallback really does create and prune.

    Same failing read, but the refresh returns the snapshot instead of raising
    — the pre-fix behaviour. This is what the fail-closed contract prevents, so
    the assertions above are not vacuous.
    """
    ex, created, pruned, pinned = env
    snapshot = _rotating(4)  # no thread in the snapshot

    with patch.object(
        ex, "_fresh_automation", new=AsyncMock(side_effect=lambda a: a)
    ), patch.object(
        ex_mod.exec_db, "count_executions_on_thread", new=AsyncMock(return_value=1)
    ):
        thread_id = await ex._resolve_thread(snapshot, _place(), _WS)

    assert created == [thread_id], "the old fallback opens a thread"
    assert pinned == [thread_id], "and rebinds the pin"
    assert pruned == [(_AID, thread_id)], "and prunes the live conversation"


@pytest.mark.asyncio
async def test_non_rotating_automation_does_not_pay_for_the_refresh(env):
    """Only rotating automations re-read; everything else keeps its query count."""
    ex, created, pruned, pinned = env
    automation = _automation(thread_strategy="continue", conversation_thread_id=_OLD)
    with db_says(_db_row()) as getter:
        await ex._resolve_thread(
            automation, _Place({"workspace_id": _WS}, _OLD), _WS
        )
    getter.assert_not_called()


@pytest.mark.asyncio
async def test_pruning_without_rotation_does_not_pay_for_the_refresh(env):
    """A 'new' automation that prunes but does not rotate needs no re-read."""
    ex, created, pruned, pinned = env
    automation = _automation(metadata={"prune_previous_threads": True})
    with db_says(_db_row()) as getter:
        thread_id = await ex._resolve_thread(automation, _place(), _WS)
    getter.assert_not_called()
    assert created == [thread_id], "it still opens a thread every firing"

# ---------------------------------------------------------------------------
# The settlement tail: a firing that resolved no thread must not prune
# ---------------------------------------------------------------------------
def _settled_row(**overrides):
    """What ``settle_execution`` answers for the firing this test fails."""
    return {
        "conversation_thread_id": None,
        "conversation_response_id": None,
        "settled_from": "running",
        "delivery": None,
        **overrides,
    }


def _route():
    """A bound turn route: the workspace the turn would have run in."""
    route = MagicMock()
    route.workspace_id = _WS
    route.role = "default"
    route.bind = AsyncMock(return_value=route)
    return route


@contextmanager
def _firing_that_cannot_read_its_automation():
    """Patch everything ``execute()`` touches before the rotation re-read.

    The re-read raises a read timeout, so the firing fails before it resolves
    a thread. Everything after that point is patched to record rather than
    act, so the only thing under test is what the settlement tail does.

    ``ExitStack`` rather than one long ``with``: Python caps statically nested
    blocks at 20, which the stacked form exceeded.
    """
    standing = MagicMock()
    standing.refuse_if_suspended = MagicMock()
    route = _route()

    async def _heartbeat_that_never_wakes(*_args, **_kwargs):
        # ``execute()`` wraps this in ``asyncio.create_task`` and cancels it in
        # ``finally``; it must be a coroutine function, not a ready Task.
        await asyncio.sleep(3600)

    spies = SimpleNamespace(
        pruner=AsyncMock(return_value=[]),
        finisher=AsyncMock(return_value=0),
        deleter=AsyncMock(),
        creator=AsyncMock(return_value=True),
        rebinder=AsyncMock(),
    )

    def patch_(*args, **kwargs):
        return stack.enter_context(patch(*args, **kwargs))

    with ExitStack() as stack:
        patch_("src.server.services.account.read_standing",
               AsyncMock(return_value=standing))
        patch_("src.server.services.automation_settlement.WebhookClient",
               MagicMock(return_value=MagicMock(
                   fire_event=AsyncMock(return_value=None))))
        stack.enter_context(patch.object(
            ex_mod.exec_db, "try_admit_prune_execution",
            AsyncMock(return_value="admitted")))
        stack.enter_context(patch.object(
            ex_mod.exec_db, "transition_execution",
            AsyncMock(return_value={"conversation_thread_id": None,
                                    "checked_computer_id": None})))
        stack.enter_context(patch.object(
            ex_mod.exec_db, "settle_execution",
            AsyncMock(return_value=_settled_row())))
        stack.enter_context(patch.object(ex_mod, "late_note", AsyncMock(return_value=None)))
        stack.enter_context(patch.object(
            ex_mod, "_keep_alive", _heartbeat_that_never_wakes))
        stack.enter_context(patch.object(
            ex_mod, "_active_prune_busy", AsyncMock(return_value=None)))
        stack.enter_context(patch.object(
            ex_mod, "_turn_place",
            AsyncMock(return_value=_Place({"workspace_id": _WS}, None))))
        stack.enter_context(patch.object(ex_mod, "turn_route", MagicMock(return_value=route)))
        stack.enter_context(patch.object(
            ex_mod, "park_for_computer", AsyncMock(return_value=False)))
        stack.enter_context(patch.object(
            ex_mod, "_credentials", AsyncMock(return_value=(False, True))))
        stack.enter_context(patch.object(ex_mod, "enforce_credit_limit", AsyncMock()))
        stack.enter_context(patch.object(
            AutomationExecutor, "_left_to_run", AsyncMock(return_value=False)))
        stack.enter_context(patch.object(AutomationExecutor, "_start_delivery_unstarted", AsyncMock()))
        stack.enter_context(patch.object(
            ex_mod.auto_db, "get_automation",
            AsyncMock(side_effect=TimeoutError("database read timed out"))))
        stack.enter_context(patch.object(
            ex_mod, "prune_superseded_threads", spies.pruner))
        stack.enter_context(patch.object(
            AutomationExecutor, "_prune_finished_threads", spies.finisher))
        stack.enter_context(patch.object(
            ex_mod, "_delete_pruned_thread", spies.deleter))
        stack.enter_context(patch.object(
            AutomationExecutor, "_precreate_titled_thread", spies.creator))
        stack.enter_context(patch.object(
            ex_mod.auto_db, "update_automation", spies.rebinder))
        yield spies


@pytest.mark.asyncio
async def test_execute_that_cannot_read_its_automation_settles_without_pruning():
    """A rotation re-read that times out must not delete the live thread.

    The firing fails at ``_fresh_automation``, so it never resolves a thread
    and never records one. Its settlement then must not ask for a prune: the
    prune keeps "the newest thread this automation owns", which with rotation
    is the conversation the next firing continues.
    """
    automation = _rotating(4, name="自主开单（8 品种）", trigger_type="cron")
    executor = AutomationExecutor()

    with _firing_that_cannot_read_its_automation() as spies:
        # Returns normally: the failure is settled, not raised to the caller.
        assert await executor.execute(automation, "exec-1") is None

    assert spies.pruner.await_count == 0, "prune must not even be asked"
    assert spies.finisher.await_count == 0, "_prune_finished_threads"
    assert spies.deleter.await_count == 0, "no thread deleted"
    assert spies.creator.await_count == 0, "no new thread created"
    assert spies.rebinder.await_count == 0, "conversation_thread_id not rebound"


@pytest.mark.asyncio
async def test_reverse_probe_the_same_firing_prunes_once_it_resolves_a_thread():
    """The guard is the thread: with one resolved, the same firing does prune.

    Proves the assertions above are load-bearing rather than an artefact of a
    harness that never reaches the tail.
    """
    automation = _rotating(4, name="自主开单（8 品种）", trigger_type="cron")
    executor = AutomationExecutor()

    # The thread resolves, then the turn itself fails: same settlement tail,
    # but now it has a thread and therefore a reason to prune.
    with _firing_that_cannot_read_its_automation() as spies:
        with patch.object(AutomationExecutor, "_resolve_thread",
                          AsyncMock(return_value=_NEWER)), \
             patch.object(AutomationExecutor, "_start_delivery", AsyncMock()), \
             patch.object(AutomationExecutor, "_run_turn",
                          AsyncMock(side_effect=RuntimeError("turn exploded"))):
            await executor.execute(automation, "exec-1")

    assert spies.pruner.await_count == 1, "a resolved thread does prune"
    assert spies.creator.await_count == 0


@pytest.mark.asyncio
async def test_settlement_tail_skips_the_prune_without_a_thread():
    """``_after_settling`` is where the gate lives; it keys off ``thread_id``."""
    from src.server.services import automation_settlement as st_mod
    from src.server.services.automation_outcomes import Outcome

    automation = _rotating(4, name="自主开单（8 品种）", trigger_type="cron")
    with patch.object(ex_mod, "prune_superseded_threads",
                      AsyncMock(return_value=[])) as pruner, \
         patch.object(st_mod, "WebhookClient",
                      MagicMock(return_value=MagicMock(
                          fire_event=AsyncMock(return_value=None)))):
        await st_mod._after_settling(
            Outcome.FAILED, automation, "exec-1", _settled_row(),
            None, None, _WS, "boom", None, None, False,
        )
    pruner.assert_not_awaited()

    with patch.object(ex_mod, "prune_superseded_threads",
                      AsyncMock(return_value=[])) as pruner, \
         patch.object(st_mod, "WebhookClient",
                      MagicMock(return_value=MagicMock(
                          fire_event=AsyncMock(return_value=None)))):
        await st_mod._after_settling(
            Outcome.FAILED, automation, "exec-1", _settled_row(),
            _NEWER, None, _WS, "boom", None, None, False,
        )
    assert pruner.await_count == 1


def test_a_rotation_read_failure_is_not_a_strike():
    """A database read failure is ours, so it must not count toward auto-disable."""
    from src.server.services.automation_outcomes import Outcome

    assert ex_mod._our_failure(RotationRefreshFailed("no re-read"))
    # The classification the executor walks to, without a strike of its own.
    policy = ex_mod.OutcomePolicy if hasattr(ex_mod, "OutcomePolicy") else None
    from src.server.services.automation_outcomes import POLICIES

    assert POLICIES[Outcome.FAILED_OURS].strike is None
    assert POLICIES[Outcome.FAILED].strike == "count"
