"""Tables over every rows-<arm>-<round>.json mixbench.py wrote. Throwaway, one measurement."""

from __future__ import annotations

import glob
import json
import statistics
import sys
from collections import defaultdict

RECALL, SEARCH = "memory_recall", "local_knowledge_search"
ARMS = ("base", "head")
PHASES = ("alone", "fast", "same-rate")


def pct(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))] if ordered else 0.0


def main(folder: str) -> None:
    cells = defaultdict(list)  # (arm, phase, level, tool) -> [(round, ms, ok)]
    cpu = defaultdict(list)  # (arm, phase, level) -> [record]
    for path in sorted(glob.glob(f"{folder}/rows-*.json")):
        for row in json.load(open(path))["rows"]:
            if "harness_error" in row:
                print(f"harness error in {path}: {row['harness_error']}\n")
                continue
            cpu[(row["arm"], row["phase"], row["level"])].append(row)
            for call in row.get("calls", []):
                key = (row["arm"], row["phase"], row["level"], call["tool"])
                cells[key].append((row["round"], call["ms"], call["ok"]))

    print("### memory_recall\n")
    print("| arm | phase | recall | n | p50 ms | p95 ms | max ms | fails | p95 per round |")
    print("|---|---|---|---|---|---|---|---|---|")
    for phase in PHASES:
        for level in (1, 5):
            for arm in ARMS:
                got = cells.get((arm, phase, level, RECALL), [])
                if not got:
                    continue
                ms = [m for _, m, _ in got]
                rounds = sorted({r for r, _, _ in got})
                per = " / ".join(f"{pct([m for r2, m, _ in got if r2 == r], 0.95):.0f}" for r in rounds)
                print(
                    f"| {arm} | {phase} | x{level} | {len(ms)} | {statistics.median(ms):.0f} | "
                    f"{pct(ms, 0.95):.0f} | {max(ms):.0f} | {sum(not ok for _, _, ok in got)} | "
                    f"{per} |"
                )
    print("\n### the 20 searches around the recalls\n")
    print("| arm phase | recall | n | p50 ms | p95 ms | fails | 20 searches took |")
    print("|---|---|---|---|---|---|---|")
    for phase in PHASES[1:]:
        for level in (1, 5):
            for arm in ARMS:
                got = cells.get((arm, phase, level, SEARCH), [])
                if got:
                    ms = [m for _, m, _ in got]
                    spans = [r.get("search_span_s", 0) for r in cpu[(arm, phase, level)]]
                    print(
                        f"| {arm} {phase} | x{level} | {len(ms)} | {statistics.median(ms):.0f} | "
                        f"{pct(ms, 0.95):.0f} | {sum(not ok for _, _, ok in got)} | "
                        f"span median {statistics.median(spans):.1f} s |"
                    )
    print("\n### settle before each recall cell\n")
    print("| arm | phase | level | cells | settled | wait s median | wait s max |")
    print("|---|---|---|---|---|---|---|")
    for (arm, phase, level), recs in sorted(cpu.items()):
        waits = [r.get("settle_wait_s", 0) for r in recs]
        print(f"| {arm} | {phase} | {level} | {len(recs)} | {sum(bool(r.get('settled')) for r in recs)} | "
              f"{statistics.median(waits):.1f} | {max(waits):.1f} |")
    print("\n### gateway CPU (median over rounds)\n")
    print("| arm | phase | level | wall s | gateway cpu s | tree cpu s | load1 |")
    print("|---|---|---|---|---|---|---|")
    for (arm, phase, level), recs in sorted(cpu.items()):
        med = {k: statistics.median(r[k] for r in recs) for k in ("wall_s", "gateway_cpu_s", "tree_cpu_s", "load1")}
        print(
            f"| {arm} | {phase} | {level} | {med['wall_s']:.1f} | {med['gateway_cpu_s']:.2f} | "
            f"{med['tree_cpu_s']:.2f} | {med['load1']:.1f} |"
        )


if __name__ == "__main__":
    main(sys.argv[1])
