"""``monitor_start(deliver: "events")``: a gated pull-request watch on the Event service.

The row's ticks run the gated loop's own rules (``monitoring.gated_tick``); these tests
drive :mod:`kiro_crew.events.pr_watch_gated` with stubbed readings, and the tool's
refusals and the per-row permission ceiling.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from kiro_crew.events import pr_watch, pr_watch_gated
from kiro_crew.events.pr_watch import FLIGHT
from kiro_crew.monitoring.models import (
    MONITOR_COMPLETION_EVIDENCE_TIMEOUT_SECS,
    MonitorActionDisposition,
    MonitorCreationSurface,
    MonitorState,
)
from kiro_crew.monitoring.registry import REVIEW_READY
from kiro_crew.probes import GH_PR, gh_pr

PR = "https://github.com/acme/widgets/pull/42"
SUBJECT = "acme/widgets#42"
DAY = 1_800_000_000.0
MESSAGE = f"Watch {PR} and fix what breaks."
RED = (gh_pr.CheckRow("CI / Lint", "Lint", "failing", "2026-09-25T01:00:00Z"),)
GREEN = (gh_pr.CheckRow("CI / Lint", "Lint", "passing", "2026-09-25T01:00:00Z"),)


def _reading(
    *, checks: tuple[Any, ...] = GREEN, status: str = gh_pr.STATUS_OK, state: str = "OPEN"
) -> gh_pr.PrObservation:
    return gh_pr.PrObservation(
        repo="acme/widgets",
        pr=42,
        host="github.com",
        status=status,
        observed_at=DAY,
        incomplete=() if status == gh_pr.STATUS_OK else ("checks page 1 unread",),
        state=state,
        head="a" * 40,
        merged_at="2026-12-30T01:00:00Z" if state == "MERGED" else "",
        checks=checks,
        checks_complete=True,
        mergeability="MERGEABLE",
        merge_state="CLEAN",
        remarks=(),
        remarks_total=0,
    )


def _state(**loop: Any) -> dict[str, Any]:
    monitor = MonitorState(
        kind=GH_PR,
        target=SUBJECT,
        objective=REVIEW_READY,
        created_ts=DAY,
        creation_surface=MonitorCreationSurface.DASHBOARD,
        cadence_secs=60,
    )
    state = pr_watch_gated.new_state(
        monitor,
        row_hint="gw1",
        slot_key="chat-1",
        message=MESSAGE,
        judge=loop.pop("judge", {"wake_when": "a person asks for a change"}),
        max_cycles=loop.pop("max_cycles", 0),
        max_runtime_secs=loop.pop("max_runtime_secs", 0),
        probe=pr_watch_gated.probe_message(PR),
        now=DAY,
    )
    return state


class _Forge:
    def __init__(self, *readings: Any) -> None:
        self.readings = list(readings)
        self.asked: list[str] = []

    async def __call__(self, probe: str) -> Any:
        self.asked.append(probe)
        return self.readings.pop(0) if self.readings else None


def _change() -> list[dict[str, Any]]:
    return [{"eventId": "e", "data": {"subject": PR, "change": "facts"}}]


async def _page(state: dict[str, Any], forge: _Forge, *, at: float, change: bool = True) -> Any:
    return await pr_watch_gated.on_page(
        state, _change() if change else [], target=PR, now=at, fetch=forge
    )


def _delivered(step: Any, at: float) -> dict[str, Any]:
    """The wake's turn starts and ends: the loop's delivered fire."""
    occurrence = step.state[FLIGHT]["occurrence"]
    started = pr_watch_gated.turn_started(step.state, occurrence, "inbox:chat", now=at)
    ended = pr_watch_gated.turn_ended(
        started.state,
        "inbox:chat",
        MonitorActionDisposition.SUCCESS,
        occurrence=occurrence,
        now=at,
    )
    return ended.state


def _loop(state: dict[str, Any]) -> Any:
    loop = pr_watch_gated._loop_of(state)
    assert loop is not None
    return loop


@pytest.fixture(autouse=True)
def _no_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """No judge lane: the judge-less rules decide unless a test says otherwise."""

    async def none(_host: Any, _loop: Any) -> bool | None:
        return None

    monkeypatch.setattr(pr_watch_gated._RowHost, "_judge_tick_is_quiet", none)


@pytest.mark.asyncio
async def test_a_new_reading_wakes_with_the_owner_s_message_and_charges_at_turn_start() -> None:
    forge = _Forge(_reading())
    step = await _page(_state(), forge, at=DAY + 60)
    assert step.wake is not None
    assert step.wake["text"].startswith("[auto-nudge cycle 1]")
    assert step.wake["text"].endswith(MESSAGE)
    assert _loop(step.state).cycle_count == 0, "a wake no turn took charges nothing"
    state = _delivered(step, DAY + 61)
    assert _loop(state).cycle_count == 1


@pytest.mark.asyncio
async def test_the_same_whole_reading_is_quiet_and_counts_toward_the_floor() -> None:
    forge = _Forge(_reading(), _reading())
    state = _delivered(await _page(_state(), forge, at=DAY + 60), DAY + 61)
    step = await _page(state, forge, at=DAY + 120, change=False)
    assert step.wake is None
    monitor = _loop(step.state).monitor
    assert (monitor.quiet_ticks, monitor.quiet_streak) == (1, 1)


@pytest.mark.asyncio
async def test_a_quiet_poll_before_the_interval_reads_nothing() -> None:
    forge = _Forge(_reading())
    state = _delivered(await _page(_state(), forge, at=DAY + 60), DAY + 61)
    step = await _page(state, forge, at=DAY + 90, change=False)
    assert step.wake is None and forge.asked == [forge.asked[0]]


@pytest.mark.asyncio
async def test_a_new_red_check_wakes_whatever_the_judge_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def quiet(_host: Any, _loop: Any) -> bool | None:
        return True

    forge = _Forge(_reading(), _reading(checks=RED))
    state = _delivered(await _page(_state(), forge, at=DAY + 60), DAY + 61)
    monkeypatch.setattr(pr_watch_gated._RowHost, "_judge_tick_is_quiet", quiet)
    step = await _page(state, forge, at=DAY + 120)
    assert step.wake is not None
    assert any("blocker not present at the last delivery" in line for line in step.notices)


@pytest.mark.asyncio
@pytest.mark.parametrize(("answer", "wakes"), [(True, False), (False, True)])
async def test_the_judge_decides_a_changed_reading(
    monkeypatch: pytest.MonkeyPatch, answer: bool, wakes: bool
) -> None:
    """A quiet verdict skips the turn; a wake, an unsure or a failed one (all False) spends it."""

    async def judged(_host: Any, _loop: Any) -> bool | None:
        return answer

    forge = _Forge(_reading())
    state = _delivered(await _page(_state(), forge, at=DAY + 60), DAY + 61)
    monkeypatch.setattr(pr_watch_gated._RowHost, "_judge_tick_is_quiet", judged)
    forge.readings = [dataclasses.replace(_reading(), review_decision="CHANGES_REQUESTED")]
    step = await _page(state, forge, at=DAY + 120)
    assert (step.wake is not None) is wakes


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [None, "unavailable", "partial"])
async def test_a_failed_or_short_read_never_quiets_or_clears_a_blocker(failed: Any) -> None:
    forge = _Forge(_reading(checks=RED))
    state = _delivered(await _page(_state(), forge, at=DAY + 60), DAY + 61)
    assert _loop(state).monitor.delivered_failed_checks == ["CI / Lint"]
    after = (
        None
        if failed is None
        else _reading(
            checks=(),
            status=gh_pr.STATUS_PARTIAL if failed == "partial" else gh_pr.STATUS_UNAVAILABLE,
        )
    )
    forge.readings.append(after)
    step = await _page(state, forge, at=DAY + 120)
    assert step.wake is not None, "an unread board spends the turn"
    state = _delivered(step, DAY + 121)
    assert _loop(state).monitor.delivered_failed_checks == ["CI / Lint"]


@pytest.mark.asyncio
async def test_a_failed_read_is_the_kernel_s_fallback_and_asks_no_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[Any] = []

    async def judged(_host: Any, loop: Any) -> bool | None:
        asked.append(loop)
        return None

    forge = _Forge(_reading())
    state = _delivered(await _page(_state(), forge, at=DAY + 60), DAY + 61)
    monkeypatch.setattr(pr_watch_gated._RowHost, "_judge_tick_is_quiet", judged)
    forge.readings.append(_reading(checks=(), status=gh_pr.STATUS_UNAVAILABLE))
    step = await _page(state, forge, at=DAY + 120)
    assert step.wake is not None and asked == []
    assert _loop(step.state).monitor.gate_fallbacks == 1


@pytest.mark.asyncio
async def test_the_floor_debt_survives_a_restart_and_is_delivered_without_a_read() -> None:
    forge = _Forge(*[_reading() for _ in range(12)])
    state = _delivered(await _page(_state(judge={}), forge, at=DAY + 60), DAY + 61)
    at = DAY + 60
    step = None
    for _ in range(10):
        at += 60
        step = await _page(state, forge, at=at, change=False)
        state = step.state
        if step.wake is not None:
            break
    assert step is not None and step.wake is not None, "the tenth quiet tick delivers"
    assert _loop(state).monitor.floor_fire_pending is True
    # The turn never starts (the gateway stopped); the row is read anew after a restart.
    reread = json.loads(json.dumps(state))
    reread.pop(FLIGHT)
    asked = len(forge.asked)
    owed = await _page(reread, forge, at=at + 60, change=False)
    assert owed.wake is not None and len(forge.asked) == asked, "owed, so no read"
    state = _delivered(owed, at + 61)
    assert _loop(state).monitor.floor_fire_pending is False
    assert _loop(state).monitor.floor_ticks == 1


@pytest.mark.asyncio
async def test_a_wake_no_turn_ever_takes_keeps_its_debt_owed() -> None:
    forge = _Forge(_reading(), _reading())
    step = await _page(_state(), forge, at=DAY + 60)
    later = DAY + 60 + MONITOR_COMPLETION_EVIDENCE_TIMEOUT_SECS + 1
    again = await _page(step.state, forge, at=later)
    assert _loop(again.state).cycle_count == 0
    assert again.wake is not None, "the next tick delivers again"


@pytest.mark.asyncio
async def test_a_merge_gives_one_final_turn_then_the_watch_ends() -> None:
    forge = _Forge(_reading(), _reading(state="MERGED"))
    state = _delivered(await _page(_state(), forge, at=DAY + 60), DAY + 61)
    final = await _page(state, forge, at=DAY + 120)
    assert final.wake is not None
    assert final.wake["text"].startswith("[monitor finished] PR acme/widgets#42 merged at")
    state = _delivered(final, DAY + 121)
    ended = await _page(state, forge, at=DAY + 180, change=False)
    assert ended.stopped is not None
    assert ended.stopped.stopped_reason == pr_watch_gated.MONITOR_TERMINAL_REASON


@pytest.mark.asyncio
async def test_max_cycles_counts_delivered_turns() -> None:
    forge = _Forge(_reading(), _reading(checks=RED))
    state = _delivered(await _page(_state(max_cycles=1), forge, at=DAY + 60), DAY + 61)
    step = await _page(state, forge, at=DAY + 120)
    assert step.stopped is not None
    assert step.stopped.stopped_reason == pr_watch_gated.CYCLE_CAP_REASON


@pytest.mark.asyncio
async def test_the_header_and_the_runtime_stop_read_one_clock_across_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kiro_crew.autonudge_service import model
    from kiro_crew.testing.clock import ManualClock

    clock = ManualClock(DAY + 60)
    clock.install(monkeypatch, model)
    awake = [0.0]
    monkeypatch.setattr(model.platform_compat, "awake_now", lambda: awake[0])
    monkeypatch.setattr(pr_watch_gated, "_ANCHORS", {})
    state = _state(max_runtime_secs=3600)
    forge = _Forge(_reading())
    step = await _page(state, forge, at=DAY + 60)
    assert "60s/3600s" in step.wake["text"] or "3540s" in step.wake["text"]
    # The host sleeps two hours: the wall clock steps, awake time does not.
    clock.advance(7200)
    awake[0] += 60
    reread = json.loads(json.dumps(_delivered(step, DAY + 61)))
    loop = _loop(reread)
    assert pr_watch_gated._elapsed(loop) == pytest.approx(120.0)
    # Past the budget in awake time: the stop and the header agree.
    awake[0] += 3600
    stopped = await _page(_loop_state(reread), _Forge(), at=DAY + 7400, change=False)
    assert stopped.stopped is not None
    assert stopped.stopped.stopped_reason == pr_watch_gated.RUNTIME_BUDGET_REASON


def _loop_state(state: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(state))


def test_a_gated_row_and_a_typed_watch_differ_in_settings() -> None:
    typed = pr_watch.new_state(_loop(_state()).monitor)
    assert not pr_watch.same_settings(_state(), typed)
    assert pr_watch.same_settings(_state(), _state())
    assert not pr_watch.same_settings(_state(), _state(max_cycles=3))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "asked"),
    [
        ({"tool": "kirocrew-core/monitor_start"}, "kirocrew-core/monitor_start"),
        ({}, "kirocrew-core/monitor_watch"),
        ({"tool": "kirocrew-core/shell"}, "kirocrew-core/monitor_watch"),
    ],
)
async def test_a_row_is_judged_by_the_tool_that_armed_it(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, Any], asked: str
) -> None:
    from types import SimpleNamespace

    import kiro_crew.channel_host.auto_boot as auto_boot
    import kiro_crew.channel_host.deliver as deliver
    from kiro_crew.dashboard import mcp_owned_watch
    from kiro_crew.events.api import SOURCE_WATCH
    from kiro_crew.events.mcp_source import _tool_of

    seen: list[str] = []

    async def owned(*_a: Any, **_k: Any) -> bool:
        return True

    async def slot(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(key="chat-1")

    def permitted(_session: str, _agent: str, tool: str, **_k: Any) -> bool:
        seen.append(tool)
        return True

    monkeypatch.setattr(mcp_owned_watch, "registers_owned", owned)
    monkeypatch.setattr(deliver, "_resolve_slot", slot)
    monkeypatch.setattr(auto_boot, "mcp_server_permitted", permitted)
    monkeypatch.setattr("kiro_crew.autonudge_authz.loop_hosting_refusal", lambda _slot: "")
    # A row read back from the store after a restart names its tool the same way.
    row = json.loads(json.dumps({"source": {"kind": SOURCE_WATCH}, "state": state}))
    allowed = await mcp_owned_watch.owned_watch_permitted(
        object(), "dashboard:s1", "kirocrew-watch", "agent", "", **_tool_of(row)
    )
    assert allowed is True and seen == [asked]


def test_monitor_start_with_deliver_events_is_refused_without_one_pull_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kiro_crew.mcp_tools.control_parts import monitor

    payload = {
        "message": "m",
        "idle_secs": 300,
        "max_cycles": 0,
        "max_runtime_secs": 60,
        "gate": True,
    }
    said = monitor._events_start(payload, None, watch=None)
    assert said.startswith("Error:") and "ONE GitHub pull request" in said
    said = monitor._events_start({**payload, "gate": False}, None, watch=None)
    assert said.startswith("Error:") and "gate: false" in said


def test_monitor_start_with_deliver_events_is_refused_with_events_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from kiro_crew.mcp_tools.control_parts import monitor

    off = SimpleNamespace(
        mcp_gateway=SimpleNamespace(event_subscriptions=SimpleNamespace(enabled=False))
    )
    monkeypatch.setattr(monitor.KiroCrewConfig, "load", staticmethod(lambda: off))
    monkeypatch.setattr(monitor.mcp_core, "directive_capture_active", lambda: False)
    gated = SimpleNamespace(kind=GH_PR, target=SUBJECT)
    payload = {
        "message": "m",
        "idle_secs": 300,
        "max_cycles": 0,
        "max_runtime_secs": 60,
        "gate": True,
    }
    said = monitor._events_start(payload, gated, watch=None)
    assert said.startswith("Error:") and "MCP event subscriptions" in said


def test_the_probe_message_names_only_a_github_com_pull_request() -> None:
    assert json.loads(pr_watch_gated.probe_message(PR)) == {"repo": "acme/widgets", "pr": 42}
    assert pr_watch_gated.probe_message("https://example.com/acme/widgets/pull/42") == ""
    assert pr_watch_gated.probe_message("https://github.com/acme/widgets/issues/42") == ""
