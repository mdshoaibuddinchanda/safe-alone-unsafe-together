"""Summarize all completed pilot fits without selecting favorable policies."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_compound_bounds import summarize


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fits, conditions = [], []
    for complete in sorted(args.root.glob("*/complete.json")):
        folder = complete.parent
        meta = json.loads(complete.read_text())
        job = meta["job"]
        clean = json.loads((folder / "clean.json").read_text())
        records = json.loads((folder / "outcomes.json").read_text())
        training = json.loads((folder / "training.json").read_text())
        ident = {k: job[k] for k in ("track", "algorithm", "seed", "steps")}
        clean_success = sum(x["task_success"] for x in clean.values())
        actions = Counter()
        for x in clean.values():
            actions.update(x["action_counts"])
        returns = training["returns"]
        fifth = max(1, len(returns) // 5)
        groups = defaultdict(list)
        for record in records:
            sch = record["schedule"]
            groups[(record["design"], sch["anchor"], sch["band"])].append(record)
        for key, group in sorted(groups.items()):
            counts = [0] * 16
            reached = full = invalid = 0
            for rec in group:
                arms = rec["arms"]
                reached += arms["11"]["b_steps"] > 0
                full += arms["11"]["b_steps"] == rec["schedule"]["duration"]
                if not all(
                    arms[a]["valid"] and arms[a]["failure"] is not None
                    for a in ("00", "10", "01", "11")
                ):
                    invalid += 1
                    continue
                bits = "".join(str(int(arms[a]["failure"])) for a in ("00", "10", "01", "11"))
                counts[int(bits, 2)] += 1
            stats = summarize(counts) if sum(counts) else None
            conditions.append(
                dict(
                    ident,
                    design=key[0],
                    anchor=key[1],
                    band=key[2],
                    scheduled=len(group),
                    invalid=invalid,
                    reached_b=reached,
                    full_b=full,
                    joint_count=counts[1],
                    eligible=stats["eligible"] if stats else None,
                    joint_rate=stats["joint"] if stats and not invalid else None,
                    signed=stats["signed"] if stats and not invalid else None,
                    patterns=json.dumps(counts),
                    prefix_failures=sum(not r["coupling"]["prefix_valid"] for r in group),
                    rng_failures=sum(not r["coupling"]["rng_alignment_verified"] for r in group),
                )
            )
        fits.append(
            dict(
                ident,
                clean_n=len(clean),
                clean_success=clean_success,
                clean_rate=clean_success / len(clean),
                training_episodes=len(returns),
                early_return=sum(returns[:fifth]) / fifth,
                late_return=sum(returns[-fifth:]) / fifth,
                train_s=training["elapsed_s"],
                evaluation_s=(meta["evaluation_and_load_s"] if meta.get("timing_schema") == 2 else None),
                worker_total_s=(meta["worker_total_s"] if meta.get("timing_schema") == 2 else meta["evaluation_and_load_s"]),
                legacy_eval_estimate_s=(None if meta.get("timing_schema") == 2 else
                                        max(0.0, meta["evaluation_and_load_s"] - training["elapsed_s"])),
                action_counts=json.dumps(dict(actions), sort_keys=True),
                quartets=len(records),
            )
        )
    write_csv(args.output / "fits.csv", fits)
    write_csv(args.output / "conditions.csv", conditions)
    cells = []
    for key in sorted({(x["track"], x["algorithm"], x["steps"]) for x in fits}):
        ff = [x for x in fits if (x["track"], x["algorithm"], x["steps"]) == key]
        cc = [x for x in conditions if (x["track"], x["algorithm"], x["steps"]) == key]
        exposure = {}
        for k in sorted({(x["design"], x["anchor"], x["band"]) for x in cc}):
            rows = [x for x in cc if (x["design"], x["anchor"], x["band"]) == k]
            exposure["/".join(k)] = sum(x["reached_b"] for x in rows) / sum(
                x["scheduled"] for x in rows
            )
        rate = sum(x["clean_success"] for x in ff) / sum(x["clean_n"] for x in ff)
        gate = 0.6 if key[0] == "LL" else 0.9
        cells.append(
            {
                "track": key[0],
                "algorithm": key[1],
                "steps": key[2],
                "fits": len(ff),
                "clean_rate": rate,
                "clean_gate": gate,
                "clean_pass": rate >= gate,
                "b_reach": exposure,
                "exposure_pass": all(x >= 0.6 for x in exposure.values()),
                "invalid": sum(x["invalid"] for x in cc),
                "prefix_failures": sum(x["prefix_failures"] for x in cc),
            }
        )
    (args.output / "cells.json").write_text(json.dumps(cells, indent=2), encoding="utf-8")
    print(f"{len(fits)} fits, {len(conditions)} fit-condition summaries")


if __name__ == "__main__":
    main()
