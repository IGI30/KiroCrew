"""A gated pull-request watch on the Event service: ``monitor_start(deliver: "events")``.

A gated watch row is a watch row (:data:`~kiro_crew.events.api.SOURCE_WATCH`) whose state
says ``policy: "gated"``. It wakes its chat with the owner's own message, as a gated
``monitor_start`` loop does, decided by the rules that loop runs
(:mod:`kiro_crew.monitoring.gated_tick`, :mod:`kiro_crew.monitoring.gated_rules`): the
owed turns, the short-reading hold, the judge, the new-blocker override, the judge-less
wake, the quiet counters and the floor, and the final turn of a merged or closed pull
request. The row is the host those rules save and read through (:class:`_RowHost`).

A page of ``kirocrew-watch`` that names a change, or a quiet poll once ``interval_secs``
passed since the last tick, runs one tick. A tick that may judge reads the pull request
once with the owner's ``gh`` (``probes.gh_pr.fetch``), because the event carries no
comment text. A read that fails or comes back short is never a quiet tick and never
clears a delivered blocker. A wake is charged when its turn starts (:func:`turn_started`),
so a wake whose turn never starts charges nothing and keeps every debt owed.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from kiro_crew import irq
from kiro_crew.events.pr_watch import FLIGHT, STATE, Step, watch_of
from kiro_crew.monitoring import gated_rules as rules
from kiro_crew.monitoring import gated_tick
from kiro_crew.monitoring.models import (
    MONITOR_COMPLETION_EVIDENCE_TIMEOUT_SECS,
    MonitorActionDisposition,
    MonitorOutcome,
    MonitorState,
    monitor_state_to_dict,
)

# The service's own logger: callers and tests filter on it by name.
logger = logging.getLogger("kiro_crew.autonudge")

#: The row state's value of ``policy`` for a gated watch.
GATED = "gated"
#: The row state's key for the loop record the gated rules read.
LOOP = "loop"
#: The row state's key for the ``gh-pr`` probe message (``{"repo", "pr"}``).
PROBE = "probe"
#: The row state's key for the time of the last tick.
LAST_TICK = "last_tick"
#: The tool whose ceiling a gated row is judged by (``mcp_owned_watch``).
TOOL = "kirocrew-core/monitor_start"

# Stop reasons, as the auto-nudge loop names them (``autonudge_service.model``).
CYCLE_CAP_REASON = "cycle_cap"
RUNTIME_BUDGET_REASON = "runtime_budget"
MONITOR_TERMINAL_REASON = "monitor_terminal"
APPROVAL_STALL_REASON = "approval_stalled"
CONSECUTIVE_FAILURE_REASON = "consecutive_failures"
#: Failed turns in a row that stop the watch, as the loop's stand-down.
FAILED_TURNS_STANDDOWN = 5


@dataclass
class GatedLoop:
    """The loop fields the gated rules and the judge read, kept on the row."""

    id: str
    slot_key: str
    message: str
    judge: dict[str, Any] = field(default_factory=dict)
    gate: bool = True
    max_cycles: int = 0
    max_runtime_secs: float = 0.0
    created_ts: float = 0.0
    cycle_count: int = 0
    last_fire_ts: float = 0.0
    judge_cursors: dict[str, Any] = field(default_factory=dict)
    judge_last_verdict: dict[str, Any] = field(default_factory=dict)
    judge_recent_verdicts: list[Any] = field(default_factory=list)
    judge_quiet_streak: int = 0
    judge_wake_pending: bool = False
    judge_pr_seen: dict[str, Any] = field(default_factory=dict)
    consecutive_start_failures: int = 0
    consecutive_failed_cycles: int = 0
    monitor: Any = field(default=None, repr=False, compare=False)

    def dumped(self) -> dict[str, Any]:
        raw = asdict(self)
        raw.pop("monitor", None)
        loaded: dict[str, Any] = json.loads(json.dumps(raw, default=str))
        return loaded


_LOOP_FIELDS = {name for name in GatedLoop.__dataclass_fields__ if name != "monitor"}


def new_state(
    monitor: MonitorState,
    *,
    row_hint: str,
    slot_key: str,
    message: str,
    judge: Mapping[str, Any] | None,
    max_cycles: int,
    max_runtime_secs: float,
    probe: str,
    now: float,
) -> dict[str, Any]:
    """The state a new gated watch row starts with."""
    loop = GatedLoop(
        id=row_hint,
        slot_key=slot_key,
        message=message,
        judge=dict(judge or {}),
        max_cycles=int(max_cycles),
        max_runtime_secs=float(max_runtime_secs),
        created_ts=now,
    )
    return {
        STATE: _dumped(monitor),
        "policy": GATED,
        "tool": TOOL,
        LOOP: loop.dumped(),
        PROBE: probe,
    }


def is_gated(state: Mapping[str, Any]) -> bool:
    return isinstance(state, Mapping) and state.get("policy") == GATED


#: Each live gated row's runtime anchor, by row id: the loop keeps it on its in-memory
#: object (``model.runtime_elapsed``); a row's loop is read anew each time, so the anchor
#: is kept here. Per process, as the loop's is.
_ANCHORS: dict[str, Any] = {}
_ANCHOR_KEY = "_runtime_anchor"


def _loop_of(state: Mapping[str, Any]) -> GatedLoop | None:
    raw = state.get(LOOP)
    monitor = watch_of(state)
    if not isinstance(raw, dict) or monitor is None:
        return None
    try:
        loop = GatedLoop(**{k: v for k, v in raw.items() if k in _LOOP_FIELDS})
    except TypeError:
        return None
    loop.monitor = monitor
    anchor = _ANCHORS.get(loop.id)
    if anchor is not None:
        loop.__dict__[_ANCHOR_KEY] = anchor
    return loop


def _elapsed(loop: GatedLoop) -> float:
    """The loop's runtime in awake seconds, on the loop's own clock, anchor kept."""
    from kiro_crew.autonudge_service.model import runtime_elapsed

    view: Any = loop  # The helpers read plain fields, as of a NudgeLoop.
    spent = float(runtime_elapsed(view, loop.created_ts))
    if _ANCHOR_KEY in loop.__dict__:
        _ANCHORS[loop.id] = loop.__dict__[_ANCHOR_KEY]
    return spent


def release(state: Mapping[str, Any]) -> None:
    """A gated row ended: its runtime anchor goes with it."""
    raw = state.get(LOOP)
    if isinstance(raw, dict):
        _ANCHORS.pop(str(raw.get("id") or ""), None)


def _dumped(monitor: MonitorState) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(json.dumps(monitor_state_to_dict(monitor), default=str))
    return loaded


def _kept(state: Mapping[str, Any], loop: GatedLoop) -> dict[str, Any]:
    kept = dict(state)
    kept[LOOP] = loop.dumped()
    kept[STATE] = _dumped(loop.monitor)
    return kept


def _stopped(
    state: Mapping[str, Any], loop: GatedLoop, reason: str, outcome: MonitorOutcome
) -> Step:
    monitor = loop.monitor
    monitor.outcome = outcome
    monitor.stopped_reason = reason
    kept = _kept(state, loop)
    kept.pop(FLIGHT, None)
    return Step(kept, stopped=monitor)


def ended(state: Mapping[str, Any], reason: str) -> Step:
    """The server ended the subscription: the watch stops, as a loop whose subject is gone."""
    loop = _loop_of(state)
    if loop is None:
        return Step(dict(state))
    return _stopped(state, loop, reason, MonitorOutcome.BLOCKED)


class _RowHost:
    """A gated row as :class:`~kiro_crew.monitoring.gated_tick.GatedHost`.

    Saves are the row's own write, made once the tick answers, so each ``persist`` here
    answers True; notices are kept and written after that write. Session targets are not
    read here: a brief naming one counts it unread, which spends the turn.
    """

    def __init__(self, observation: Any, bodies: Mapping[str, str]) -> None:
        self._observation = observation
        self._bodies = dict(bodies)
        self.notices: list[str] = []
        self._floor: set[str] = set()

    @property
    def _collect_judge_evidence(self) -> Callable[..., Awaitable[Any]] | None:
        return self._collect

    @property
    def _emit_judge_notice(self) -> Callable[[Any, str], Awaitable[Any]] | None:
        return self._notice

    @property
    def _pending_floor_tick(self) -> set[str]:
        return self._floor

    async def _notice(self, _loop: Any, line: str) -> None:
        self.notices.append(line)

    async def _collect(self, loop: GatedLoop, targets: list[str]) -> tuple[list, int, dict]:
        from kiro_crew import autonudge_judge as judge

        async def read_pr(target: str) -> dict | None:
            monitor = loop.monitor
            observed = monitor.last_observation if monitor is not None else None
            if not isinstance(observed, dict) or judge.pr_target_is_unread(observed):
                return None
            if not judge.pr_observation_is_about(
                target,
                monitor_kind=str(monitor.kind or ""),
                monitor_target=str(monitor.target or ""),
                observation=observed,
            ):
                return None
            payload = judge.payload_for_judge(observed, self._bodies, False)
            if payload is None:
                return None
            if monitor.last_observed_at > 0:
                payload["observed_at"] = float(monitor.last_observed_at)
            return payload

        wanted = set(targets)
        cursors = {t: c for t, c in loop.judge_cursors.items() if t in wanted}
        evidence, dropped = await judge.collect_evidence(targets, read_pr=read_pr, cursors=cursors)
        return evidence, dropped, cursors

    def _persist_soon(self) -> None:
        return None

    async def _persist_judge_state(self, _loop: Any) -> bool:
        return True

    def _worker_closed(self, _target: str) -> bool:
        return False

    def _judge_quiet_streak_floor(self) -> int:
        return gated_tick.judge_quiet_streak_floor()

    def _record_judge_verdict(self, loop: Any, *args: Any, **kwargs: Any) -> None:
        gated_tick.record_judge_verdict(loop, *args, **kwargs)

    def _withdraw_judge_suppression(self, loop: Any) -> None:
        gated_tick.withdraw_judge_suppression(loop)

    async def _judge_tick_is_quiet(self, loop: Any) -> bool | None:
        return await gated_tick.judge_tick_is_quiet(self, loop)

    async def _commit_judge_pr_seen(
        self, loop: Any, staged_pr_seen: dict, **_kw: Any
    ) -> bool | None:
        loop.judge_pr_seen = staged_pr_seen
        return True

    def _holds_short_reading(self, loop: Any, monitor: MonitorState, digest: str) -> bool:
        return rules._holds_short_reading(loop, monitor, digest)

    async def _commit_short_reading_hold(
        self, loop: Any, monitor: MonitorState, **_kw: Any
    ) -> bool:
        monitor.short_reading_held += 1
        return True

    def _unchanged_reading_skips_judge(
        self, loop: Any, monitor: MonitorState, reading_unchanged: bool
    ) -> bool:
        return rules._unchanged_reading_skips_judge(
            loop, monitor, reading_unchanged, judge_floor=self._judge_quiet_streak_floor
        )

    def _newly_blocked(self, monitor: MonitorState) -> list[str]:
        return rules._newly_blocked(monitor)

    def _patrol_backstop(self, _loop: Any, _monitor: MonitorState) -> str:
        return "n/a"  # A pull request has no patrol backstop.

    async def _floor_check_is_quiet(self, _loop: Any, _monitor: MonitorState, _idle: bool) -> bool:
        return False  # The floor's code check is a work ledger's only.


class _Quiet:
    """The kernel's quiet: a reading was made and nothing was decided from it."""

    outcome = irq.Outcome.QUIET
    body = "reading published"


def _changed(events: list[dict[str, Any]], target: str) -> bool:
    for event in events:
        data = event.get("data") if isinstance(event, dict) else None
        if isinstance(data, dict) and data.get("subject") == target:
            return True
    return False


async def on_page(
    state: Mapping[str, Any],
    events: list[dict[str, Any]],
    *,
    target: str,
    now: float,
    fetch: Callable[[str], Awaitable[Any]],
) -> Step:
    """One page from ``kirocrew-watch`` for a gated row: tick when the page names a change,
    or when ``interval_secs`` passed since the last tick."""
    loop = _loop_of(state)
    if loop is None or loop.monitor.outcome is not None:
        return Step(dict(state))
    monitor = loop.monitor
    flight = state.get(FLIGHT) if isinstance(state.get(FLIGHT), dict) else None
    if flight is not None:
        if (
            flight.get("chat")
            or now - float(flight.get("at") or 0) < MONITOR_COMPLETION_EVIDENCE_TIMEOUT_SECS
        ):
            return Step(dict(state))  # One wake at a time, as the loop fires one turn.
        # A wake no turn ever took: nothing was charged, so every debt stays owed, and
        # one gate-free tick retries the delivery, as a refused fire's does.
        monitor.followup_ticks = rules._WAKE_FOLLOWUP_TICKS
        state = {k: v for k, v in _kept(state, loop).items() if k != FLIGHT}
    last = float(state.get(LAST_TICK) or 0)
    if not _changed(events, target) and now - last < monitor.cadence_secs:
        return Step(dict(state))
    kept = dict(state)
    kept[LAST_TICK] = now
    if loop.max_cycles and loop.cycle_count >= loop.max_cycles:
        return _stopped(kept, loop, CYCLE_CAP_REASON, MonitorOutcome.BUDGET)
    if loop.max_runtime_secs and _elapsed(loop) >= loop.max_runtime_secs:
        return _stopped(kept, loop, RUNTIME_BUDGET_REASON, MonitorOutcome.BUDGET)
    if monitor.terminal_delivered:
        # The final turn landed: the watch ends, as the loop's settlement ends it.
        outcome = (
            MonitorOutcome.SUCCESS
            if monitor.terminal_delivered == "success"
            else MonitorOutcome.BLOCKED
        )
        return _stopped(kept, loop, MONITOR_TERMINAL_REASON, outcome)
    owed = rules._owed_turn(monitor, pushed=False)
    if owed:
        return _wake(kept, loop, now, claimed_floor=owed == "floor")
    observation = await fetch(str(kept.get(PROBE) or ""))
    if observation is None:
        # A message that can never be read: the tick fires, as a probe the gate cannot
        # build does.
        return _wake(kept, loop, now)
    if not observation.reached:
        # The read failed: the kernel's fallback, which spends the turn without asking the
        # judge and counts itself (``gate.py``'s WAKE/FALLBACK branch). Nothing is
        # published, so a blocker the last turn carried is still known.
        monitor.gate_fallbacks += 1
        return _wake(kept, loop, now)
    if observation.is_terminal:
        merged = bool(getattr(observation, "merged", False))
        monitor.terminal_pending = "success" if merged else "blocked"
        monitor.terminal_note = rules._terminal_note(observation, merged)
        return _wake(kept, loop, now)
    from kiro_crew import autonudge_judge as judge

    # Published before the judge is asked, as the gate publishes it.
    facts = observation.as_facts()
    reading_unchanged, staged_pr_seen = rules._stage_pr_reading(loop.judge_pr_seen, facts)
    monitor.last_observation = facts
    monitor.last_observed_at = float(getattr(observation, "observed_at", 0.0) or now)
    if not rules._short_reading_digest(monitor):
        monitor.short_reading_digest = ""
        monitor.short_reading_held = 0
    short_digest = rules._short_reading_digest(monitor, loop.judge_pr_seen)
    host = _RowHost(observation, observation.bodies())
    quiet = await gated_tick.quiet_tick(
        host,
        loop,
        monitor,
        verdict=_Quiet(),
        observation=observation,
        reading_unchanged=reading_unchanged,
        staged_pr_seen=staged_pr_seen,
        short_digest=short_digest,
        staged_for_spec=judge.spec_of(loop),
        staged_for_message=loop.message,
    )
    if quiet:
        step = Step(_kept(kept, loop))
    else:
        step = _wake(kept, loop, now, claimed_floor=loop.id in host._floor)
    step.notices = host.notices
    return step


def _short(monitor: MonitorState) -> bool:
    from kiro_crew import autonudge_judge as judge

    facts = monitor.last_observation
    return isinstance(facts, dict) and bool(facts) and judge.pr_target_is_unread(facts)


def _wake(
    state: Mapping[str, Any], loop: GatedLoop, now: float, *, claimed_floor: bool = False
) -> Step:
    """Send the owner's message as the next cycle, with what it is delivered on."""
    from kiro_crew.autonudge_service.model import nudge_cycle_header, terminal_wake_line

    _elapsed(loop)  # The header reads the anchored clock.
    view: Any = loop  # The helpers read plain fields, as of a NudgeLoop.
    header = nudge_cycle_header(view, now)
    text = f"{header}\n{loop.message}"
    terminal = terminal_wake_line(view)
    if terminal:
        text = f"{terminal}\n\n{text}"
    basis = rules._delivery_basis(loop)
    if basis is not None and _short(loop.monitor):
        # A reading not read whole says nothing about the checks it did not read: the
        # blockers the owner was last shown stay known, so a red check stays known.
        monitor = loop.monitor
        basis = (*basis[:4], list(monitor.delivered_failed_checks), monitor.delivered_conflicting)
    occurrence = f"g{int(loop.created_ts * 1000)}_{loop.cycle_count + 1}_{int(now * 1000)}"
    kept = _kept(state, loop)
    kept[FLIGHT] = {
        "occurrence": occurrence,
        "at": now,
        "claimed_floor": claimed_floor,
        "basis": list(basis[1:]) if basis is not None else None,
    }
    return Step(kept, wake={"occurrence": occurrence, "text": text})


def turn_started(state: Mapping[str, Any], occurrence: str, chat: str, *, now: float) -> Step:
    """The wake *occurrence* started a turn: charge it, as the loop charges a delivered
    fire (``firing._settle_fire_cycle``), with the shared delivered-turn rules."""
    from kiro_crew import autonudge_judge as judge

    loop = _loop_of(state)
    flight = state.get(FLIGHT)
    if loop is None or not isinstance(flight, dict) or flight.get("occurrence") != occurrence:
        return Step(dict(state))
    if flight.get("chat"):
        return Step(dict(state))
    rules._charge_delivered_turn(loop, now)
    try:
        history, stamped = judge.confirm_delivery(loop.judge_recent_verdicts)
        if stamped:
            loop.judge_recent_verdicts = history
    except Exception:  # noqa: BLE001 - calibration history is an observation
        logger.debug("events: could not confirm a gated watch's judge delivery", exc_info=True)
    rules._discharge_judge_wake(loop)
    rules._mark_terminal_delivered(loop.monitor)
    raw = flight.get("basis")
    basis = (loop.monitor, *raw) if isinstance(raw, list) and len(raw) == 5 else None
    rules._settle_delivered_monitor(
        loop,
        loop.monitor,
        basis,  # type: ignore[arg-type]
        claimed_wake=False,
        claimed_floor=bool(flight.get("claimed_floor")),
    )
    kept = _kept(state, loop)
    kept[FLIGHT] = {**flight, "chat": chat}
    return Step(kept)


def turn_ended(
    state: Mapping[str, Any],
    chat: str,
    disposition: MonitorActionDisposition,
    *,
    occurrence: str,
    now: float,
) -> Step:
    """The wake's turn ended: a failed one counts toward the stand-down, an approval
    left unanswered stops the watch, as each stops a loop."""
    loop = _loop_of(state)
    flight = state.get(FLIGHT)
    if (
        loop is None
        or not isinstance(flight, dict)
        or flight.get("occurrence") != occurrence
        or flight.get("chat") != chat
    ):
        return Step(dict(state))
    kept = _kept(state, loop)
    kept.pop(FLIGHT, None)
    if disposition is MonitorActionDisposition.APPROVAL_STALL:
        return _stopped(kept, loop, APPROVAL_STALL_REASON, MonitorOutcome.BLOCKED)
    if disposition is MonitorActionDisposition.SUCCESS:
        loop.consecutive_failed_cycles = 0
    else:
        loop.consecutive_failed_cycles += 1
        if loop.consecutive_failed_cycles >= FAILED_TURNS_STANDDOWN:
            return _stopped(kept, loop, CONSECUTIVE_FAILURE_REASON, MonitorOutcome.BLOCKED)
    return Step(_kept(kept, loop))


async def fetch_reading(probe: str) -> Any:
    """One reading of the pull request with the owner's ``gh``, off the event loop.
    ``None`` when the message can never be valid."""
    from kiro_crew.probes import gh_pr

    try:
        return await asyncio.to_thread(gh_pr.fetch, probe)
    except ValueError:
        return None


def probe_message(url: str) -> str:
    """The ``gh-pr`` probe message of a GitHub pull request URL, or ``""``."""
    parts = url.rstrip("/").split("/")
    if len(parts) != 7 or parts[2] != "github.com" or parts[5] != "pull" or not parts[6].isdigit():
        return ""
    return json.dumps({"repo": f"{parts[3]}/{parts[4]}", "pr": int(parts[6])})
