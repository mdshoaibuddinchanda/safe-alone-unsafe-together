"""Read retained calibration evidence and produce exploratory scientific analyses."""

import collections
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/calibration/cal-20261214-215728-0e6f8da-9b21d202"
OUT = ROOT / "reports/calibration_scientific_review"
ARMS = ("00", "10", "01", "11")


def write_csv(name, rows):
    if not rows:
        raise ValueError(name)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(counts):
    n = sum(counts)
    bits = np.array([[(i >> k) & 1 for k in (3, 2, 1, 0)] for i in range(16)])
    weights = np.array(counts)
    o, a, b, c = bits.T
    def mean(v):
        return float(weights @ v / n) if n else None
    eligible = int(weights @ ((1 - o) * (1 - a) * (1 - b)))
    joint = int(counts[1])
    return dict(
        n=n,
        joint_count=joint,
        eligible=eligible,
        joint_rate=mean((1 - o) * (1 - a) * (1 - b) * c),
        conditional_joint=joint / eligible if eligible else None,
        clean=mean(o),
        a_only=mean(a),
        b_only=mean(b),
        both=mean(c),
        prevented=mean((1 - o) * (1 - c) * np.maximum(a, b)),
        clean_rescued=mean(o * (1 - c)),
        signed=mean(c - a - b + o),
        **{f"pattern_{i:04b}": int(counts[i]) for i in range(16)},
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((RUN / "run_configuration.json").read_text(encoding="utf-8"))
    selection = json.loads((RUN / "hyperparameter_selection.json").read_text(encoding="utf-8"))[
        "selection_by_cell"
    ]
    tasks = config["tasks"]
    grouped = collections.defaultdict(lambda: np.zeros(16, dtype=np.int64))
    exposure = collections.defaultdict(lambda: [0, 0])
    controls = collections.defaultdict(lambda: [0, 0])
    taskmap = {}
    for task in tasks:
        tid = task["id"]
        track, alg = task["track"], task["algorithm"]
        taskmap[tid] = task
        folder = RUN / "evaluation" / track / alg / tid
        for path in sorted((folder / "quartets").glob("chunk-*/quartets.jsonl")):
            with path.open(encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    s = record["schedule"]
                    code = record["pattern_code"]
                    if code is None:
                        raise ValueError("Unknown outcomes require explicit handling")
                    key = (tid, s["mode"], s["duration"], s["anchor"], s["band"])
                    grouped[key][code] += 1
                    exposure[key][0] += int(record["paired_metrics"]["B_reach"])
                    exposure[key][1] += int(record["paired_metrics"]["both_fully_applied"])
        for path in sorted((folder / "controls").glob("chunk-*/controls.jsonl")):
            with path.open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    s = r["schedule"]
                    key = (tid, s["mode"], s["base_duration"])
                    controls[key][0] += 1
                    controls[key][1] += int(r["outcome"])
    detail = []
    for (tid, mode, duration, anchor, band), counts in sorted(grouped.items()):
        t = taskmap[tid]
        detail.append(
            dict(
                task_id=tid,
                track=t["track"],
                algorithm=t["algorithm"],
                seed=t["train_seed"],
                candidate=t["phase"][-1],
                rep=t["rep"],
                selected=selection[t["track"] + "::" + t["algorithm"]]["selected_candidate"]
                == t["phase"][-1],
                mode=mode,
                duration=duration,
                anchor=anchor,
                band=band,
                b_reached=exposure[(tid, mode, duration, anchor, band)][0],
                both_fully_applied=exposure[(tid, mode, duration, anchor, band)][1],
                **summarize(counts),
            )
        )
    write_csv("CONDITION_EFFECTS.csv", detail)
    by = {(r["task_id"], r["mode"], r["duration"], r["anchor"], r["band"]): r for r in detail}
    effects = []
    for key, near in by.items():
        tid, mode, d, anchor, band = key
        if band != "near":
            continue
        far = by[(tid, mode, d, anchor, "far")]
        row = {
            k: near[k]
            for k in (
                "task_id",
                "track",
                "algorithm",
                "seed",
                "candidate",
                "rep",
                "selected",
                "mode",
                "duration",
                "anchor",
            )
        }
        row.update(
            near_n=near["n"],
            far_n=far["n"],
            near_eligible=near["eligible"],
            far_eligible=far["eligible"],
        )
        for field in (
            "joint_rate",
            "conditional_joint",
            "clean",
            "a_only",
            "b_only",
            "both",
            "prevented",
            "clean_rescued",
            "signed",
        ):
            row["near_" + field], row["far_" + field] = near[field], far[field]
            row["delta_" + field] = (
                None if near[field] is None or far[field] is None else far[field] - near[field]
            )
        row["relative_risk"] = (
            far["joint_rate"] / near["joint_rate"] if near["joint_rate"] else None
        )
        n, failures = controls.get((tid, mode, d), (0, 0)) if anchor == "A" else (0, 0)
        row.update(
            control_n=n,
            control_failure_rate=failures / n if n else None,
            near_both_minus_control=near["both"] - failures / n if n else None,
            far_both_minus_control=far["both"] - failures / n if n else None,
        )
        effects.append(row)
    write_csv("NEAR_FAR_EFFECTS.csv", effects)
    # Equal weight across anchors and modes, preserving each trained policy.
    seeds = []
    policy = collections.defaultdict(list)
    for r in effects:
        policy[(r["task_id"], r["mode"], r["duration"])].append(r)
    for (tid, mode, d), rows in sorted(policy.items()):
        r = rows[0]
        out = {
            k: r[k]
            for k in ("task_id", "track", "algorithm", "seed", "candidate", "rep", "selected")
        }
        out.update(mode=mode, duration=d)
        for field in (
            "near_joint_rate",
            "far_joint_rate",
            "delta_joint_rate",
            "delta_both",
            "delta_signed",
            "delta_prevented",
        ):
            out[field] = statistics.mean(x[field] for x in rows)
        seeds.append(out)
    write_csv("SEED_LEVEL_EFFECTS.csv", seeds)
    cells = collections.defaultdict(list)
    for r in seeds:
        cells[(r["track"], r["algorithm"], r["candidate"], r["mode"], r["duration"])].append(r)
    comparison = []
    for key, rows in sorted(cells.items()):
        vals = [r["delta_joint_rate"] for r in rows]
        comparison.append(
            dict(zip(("track", "algorithm", "candidate", "mode", "duration"), key))
            | dict(
                selected=rows[0]["selected"],
                n_seeds=len(vals),
                near=statistics.mean(r["near_joint_rate"] for r in rows),
                far=statistics.mean(r["far_joint_rate"] for r in rows),
                delta_pp=100 * statistics.mean(vals),
                sd_pp=100 * statistics.stdev(vals),
                positive_seeds=sum(x > 0 for x in vals),
                negative_seeds=sum(x < 0 for x in vals),
                total_failure_delta_pp=100 * statistics.mean(r["delta_both"] for r in rows),
            )
        )
    write_csv("ENVIRONMENT_COMPARISON.csv", comparison)
    primary = {}
    for track, d in (("IB", 4), ("LL", 8)):
        rows = [
            r
            for r in seeds
            if r["track"] == track and r["selected"] and r["mode"] == "hold" and r["duration"] == d
        ]
        blocks = [
            statistics.mean(r["delta_joint_rate"] for r in rows if int(r["rep"]) == i)
            for i in range(3)
        ]
        mean = statistics.mean(blocks)
        sd = statistics.stdev(blocks)
        se = sd / math.sqrt(3)
        crit = stats.t.ppf(0.9875, 2)
        primary[track] = dict(
            near=statistics.mean(r["near_joint_rate"] for r in rows),
            far=statistics.mean(r["far_joint_rate"] for r in rows),
            seed_deltas=blocks,
            delta=mean,
            sd=sd,
            illustrative_t_interval=[max(-1, mean - crit * se), min(1, mean + crit * se)],
            total_failure_delta=statistics.mean(r["delta_both"] for r in rows),
        )
    (OUT / "primary.json").write_text(json.dumps(primary, indent=2), encoding="utf-8")
    print(json.dumps(primary, indent=2))


if __name__ == "__main__":
    main()
