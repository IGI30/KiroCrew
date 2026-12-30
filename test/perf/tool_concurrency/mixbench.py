"""bench.py with a filled knowledge library and memory_recall measured during searches.

Throwaway, for one measurement. One process is one arm for one round: it starts
the arm's gateway, warms every session's servers with both tools (not counted),
then times memory_recall alone and while 20 local_knowledge_search calls run,
and writes every call's row. Run like bench.py with ``--tools mix`` and
BENCH_DIR=<the arm's test/perf/tool_concurrency>, ARM=<name>, ROUND=<n>,
MIX_OUT=<folder for logs>.

Besides the calls it records, per cell, the CPU the gateway's process tree used,
and the tree's CPU over an idle window right after the warm-up (background work
shows there), plus the gateway's log files.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["BENCH_DIR"])
import bench  # noqa: E402

SEARCH, RECALL = "local_knowledge_search", "memory_recall"
ARM, ROUND = os.environ["ARM"], int(os.environ["ROUND"])
GATEWAY: dict = {}
_TICK = os.sysconf("SC_CLK_TCK")


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _stat(pid: int) -> tuple[int, float] | None:
    """(ppid, cpu seconds) of one process, or None when it is gone."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    fields = raw[raw.rindex(")") + 2 :].split()
    return int(fields[1]), (int(fields[11]) + int(fields[12])) / _TICK


def _tree_cpu(root: int) -> tuple[float, float]:
    """(gateway's own CPU s, whole tree's CPU s), live processes only."""
    procs = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            got = _stat(int(entry))
            if got:
                procs[int(entry)] = got
    kids: dict[int, list[int]] = {}
    for pid, (ppid, _) in procs.items():
        kids.setdefault(ppid, []).append(pid)
    total, todo = 0.0, [root]
    while todo:
        pid = todo.pop()
        if pid in procs:
            total += procs[pid][1]
        todo.extend(kids.get(pid, []))
    return (procs.get(root, (0, 0.0))[1], total)


@contextlib.contextmanager
def _cpu(record: dict):
    pid = GATEWAY["handle"].proc.pid
    own0, tree0 = _tree_cpu(pid)
    t0 = time.monotonic()
    try:
        yield
    finally:
        own1, tree1 = _tree_cpu(pid)
        wall = time.monotonic() - t0
        record.update(
            wall_s=round(wall, 2),
            gateway_cpu_s=round(own1 - own0, 2),
            tree_cpu_s=round(tree1 - tree0, 2),
            load1=round(os.getloadavg()[0], 2),
        )


_orig_seed = bench._seed


def _seed(store_copy, models, index_mode, member, store, history):
    inner = _orig_seed(store_copy, models, index_mode, member, store, history)

    def seed(env, cwd):
        inner(env, cwd)
        out = subprocess.run(
            [
                sys.executable,
                str(HERE / "seed_knowledge.py"),
                os.environ.get("KNOWLEDGE_CHUNKS", "2000"),
                str(store_copy),
            ],
            env=env,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        print(out.stdout.strip(), flush=True)

    return seed


bench._seed = _seed


def _capture_gateway(module):
    orig = module.spawn_feature_gateway

    @contextlib.contextmanager
    def spawn(*args, **kwargs):
        with orig(*args, **kwargs) as handle:
            GATEWAY["handle"] = handle
            try:
                yield handle
            finally:
                logs = Path(os.environ["MIX_OUT"]) / f"logs-{ARM}-{ROUND}"
                logs.mkdir(parents=True, exist_ok=True)
                for path in Path(handle.home).rglob("*.log"):
                    with contextlib.suppress(OSError):
                        shutil.copyfile(path, logs / path.name)

    module.spawn_feature_gateway = spawn


def _mixed_round(client, slots, plan, work, tag):
    outs = []
    for index, (slot, tool) in enumerate(zip(slots, plan)):
        spec = bench.TOOLS[tool]
        out = work / f"{tag}-{index}.json"
        path = work / f"{tag}-{index}.spec.json"
        path.write_text(
            json.dumps(
                {
                    "server": spec["server"],
                    "tool": tool,
                    "arguments": spec["arguments"],
                    "vary_key": spec.get("vary_key", ""),
                    "queries": bench.QUERIES if spec.get("vary_key") == "query" else [],
                    "round": int(tag.rsplit("-", 1)[-1]),
                    "calls": 1,
                    "wait_secs": float(os.environ.get("BENCH_WAIT", "300")),
                    "out": str(out),
                }
            ),
            encoding="utf-8",
        )
        outs.append((slot, path, out, tool))
    limit = float(os.environ.get("BENCH_WAIT", "300"))
    with concurrent.futures.ThreadPoolExecutor(len(outs)) as pool:
        sends = [pool.submit(bench._prompt, client, s, p) for s, p, _, _ in outs]
        ready = [o.with_suffix(".ready") for _, _, o, _ in outs]
        deadline = time.monotonic() + limit
        while not all(r.exists() for r in ready):
            if time.monotonic() > deadline:
                (work / f"{tag}.go").write_text(str(time.time()), encoding="utf-8")
                raise RuntimeError(f"round {tag} did not start together")
            time.sleep(0.01)
        tmp = work / f"{tag}.go.tmp"
        tmp.write_text(str(time.time() + 0.2), encoding="utf-8")
        os.replace(tmp, work / f"{tag}.go")
        for s in sends:
            s.result()
    results = bench._wait([o for _, _, o, _ in outs], limit)
    rows = []
    for (_, _, _, tool), result in zip(outs, results):
        if result.get("error"):
            raise RuntimeError(result["error"][:300])
        for row in result["rows"]:
            rows.append(dict(row, tool=tool))
    return rows


def _cell(report, phase, level, rows, cpu):
    picked = [
        {"tool": r.get("tool", RECALL), "ms": r["ms"], "ok": r["ok"], "reason": r["reason"]}
        for r in rows
    ]
    line = {"arm": ARM, "round": ROUND, "phase": phase, "level": level, "calls": picked, **cpu}
    report["rows"].append(line)
    recall = sorted(c["ms"] for c in picked if c["tool"] == RECALL)
    print(
        json.dumps(
            {k: v for k, v in line.items() if k != "calls"}
            | {"recall_n": len(recall), "recall_max": round(max(recall)) if recall else None}
        ),
        flush=True,
    )


def _settle(record: dict) -> None:
    """Wait until the gateway's own CPU share stays under SETTLE_SHARE of one core
    for SETTLE_WINDOW seconds, at most SETTLE_LIMIT seconds. Records the wait."""
    pid = GATEWAY["handle"].proc.pid
    share = float(os.environ.get("SETTLE_SHARE", "0.10"))
    window = float(os.environ.get("SETTLE_WINDOW", "3"))
    limit = float(os.environ.get("SETTLE_LIMIT", "90"))
    t0 = time.monotonic()
    settled, last = False, None
    while time.monotonic() - t0 < limit:
        own0 = _tree_cpu(pid)[0]
        time.sleep(window)
        last = (_tree_cpu(pid)[0] - own0) / window
        if last < share:
            settled = True
            break
    record.update(settle_wait_s=round(time.monotonic() - t0, 1), settled=settled,
                  settle_last_share=round(last or 0.0, 3))


def _timed(fn):
    t0 = time.monotonic()
    rows = fn()
    return t0, time.monotonic(), rows


def _recall_loop(client, slots, level, work, tag, busy, out):
    """Recall at *level* back to back on *slots* while *busy* is set."""
    n = 0
    while busy.is_set():
        t0, t1, rows = _timed(
            lambda: bench._round(client, slots, RECALL, "per-session", level, work, f"{tag}-{n}")
        )
        out.append((t0, t1, rows))
        n += 1


def _during(client, slots, level, work, tag, stagger):
    """20 searches (at once, or one every *stagger* s) and recall x*level* back to back
    while they run. Returns (recall rows started before the last search ended, search rows)."""
    import threading

    busy = threading.Event()
    busy.set()
    recalls: list = []
    searches: list = []
    recall_slots = slots[25 - level : 25]

    def one_search(i):
        if stagger:
            time.sleep(i * stagger)
        searches.append(
            _timed(lambda: bench._round(client, [slots[i]], SEARCH, "per-session", 1, work, f"{tag}s{i}-0"))
        )

    with concurrent.futures.ThreadPoolExecutor(21) as pool:
        loop = pool.submit(_recall_loop, client, recall_slots, level, work, f"{tag}r", busy, recalls)
        if stagger:
            futs = [pool.submit(one_search, i) for i in range(20)]
        else:
            futs = [pool.submit(lambda: searches.append(_timed(
                lambda: bench._round(client, slots[:20], SEARCH, "per-session", 20, work, f"{tag}a-0"))))]
        for f in futs:
            f.result()
        busy.clear()
        loop.result()
    end = max(t1 for _, t1, _ in searches)
    start = min(t0 for t0, _, _ in searches)
    kept = [r for t0, _, rows in recalls if t0 < end for r in rows]
    srows = [dict(r, tool=SEARCH) for _, _, rows in searches for r in rows]
    return kept, srows, round(end - start, 1)


_orig_measure = bench._measure


def _measure(client, slots, tool, args, levels, work, report, *rest):
    if tool != "mix":
        return _orig_measure(client, slots, tool, args, levels, work, report, *rest)
    while len(slots) < 25:
        slots.append(bench._new_slot(client, len(slots), args.member))
    for t in (SEARCH, RECALL):
        bench._round(client, slots, t, "per-session", 25, work, f"{t}-warm")
    stagger = float(os.environ.get("SAME_RATE_STAGGER", "3.5"))
    for level in (1, 5):
        rows, cpu = [], {}
        _settle(cpu)
        with _cpu(cpu):
            for n in range(_env_int(f"ALONE{level}_ROUNDS", 6 if level == 1 else 2)):
                rows += bench._round(client, slots[25 - level :], RECALL, "per-session", level, work, f"a{level}-{n}")
        _cell(report, "alone", level, rows, cpu)
    for phase, gap in (("fast", 0.0), ("same-rate", stagger)):
        for level in (1, 5):
            # A round whose searches end in seconds gives few recalls: repeat it
            # (settled each time) until MIN_KEPT recalls, at most MAX_REPEATS times.
            for rep in range(_env_int("MAX_REPEATS", 4)):
                cpu = {"repeat": rep}
                _settle(cpu)
                with _cpu(cpu):
                    kept, srows, span = _during(
                        client, slots, level, work, f"{phase[0]}{level}x{rep}", gap
                    )
                cpu["search_span_s"] = span
                _cell(report, phase, level, kept + srows, cpu)
                total = sum(
                    sum(c["tool"] == RECALL for c in r["calls"])
                    for r in report["rows"]
                    if r.get("phase") == phase and r.get("level") == level
                )
                if total >= _env_int("MIN_KEPT", 12):
                    break


bench._measure = _measure

if __name__ == "__main__":
    import kiro_crew.testing.harness as harness

    _capture_gateway(harness)
    sys.argv[0] = str(Path(os.environ["BENCH_DIR"]) / "bench.py")
    sys.exit(bench.main())
