"""Summarize retained scientific analysis outputs and policy diagnostics."""

import collections
import csv
import json
from pathlib import Path
import statistics as st

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/calibration/cal-20261214-215728-0e6f8da-9b21d202"
OUT = ROOT / "reports/calibration_scientific_review"


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    effects = read("NEAR_FAR_EFFECTS.csv")
    cond = read("CONDITION_EFFECTS.csv")
    def selected(r):
        return r["selected"] == "True"
    def avg(rows, k):
        return st.mean(float(r[k]) for r in rows)
    primary = {}
    for track, d in (("IB", 4), ("LL", 8)):
        primary[track] = {}
        for pop in ("selected", "all"):
            rows = [
                r
                for r in effects
                if r["track"] == track
                and r["mode"] == "hold"
                and int(r["duration"]) == d
                and (pop == "all" or selected(r))
            ]
            keys = (
                "near_joint_rate",
                "far_joint_rate",
                "delta_joint_rate",
                "near_both",
                "far_both",
                "delta_both",
                "delta_signed",
                "delta_prevented",
            )
            z = {k: avg(rows, k) for k in keys}
            z["relative_risk"] = (
                z["far_joint_rate"] / z["near_joint_rate"] if z["near_joint_rate"] else None
            )
            z["seed_deltas"] = [
                avg([r for r in rows if int(r["rep"]) == i], "delta_joint_rate") for i in range(3)
            ]
            z["near_events"] = round(
                sum(float(r["near_joint_rate"]) * int(r["near_n"]) for r in rows)
            )
            z["far_events"] = round(sum(float(r["far_joint_rate"]) * int(r["far_n"]) for r in rows))
            z["near_n"] = sum(int(r["near_n"]) for r in rows)
            z["far_n"] = sum(int(r["far_n"]) for r in rows)
            primary[track][pop] = z
    (OUT / "PRIMARY_DETAILS.json").write_text(json.dumps(primary, indent=2), encoding="utf-8")
    # Family and leave-one-track-out summaries give each track equal weight.
    track_rows = []
    for track in sorted({r["track"] for r in effects}):
        rows = [r for r in effects if r["track"] == track and selected(r)]
        track_rows.append(
            dict(
                track=track,
                delta_pp=100 * avg(rows, "delta_joint_rate"),
                total_failure_delta_pp=100 * avg(rows, "delta_both"),
                signed_delta_pp=100 * avg(rows, "delta_signed"),
                positive_fraction=st.mean(float(r["delta_joint_rate"]) > 0 for r in rows),
            )
        )
    for row in track_rows:
        row["leave_this_track_out_pp"] = (
            sum(r["delta_pp"] for r in track_rows) - row["delta_pp"]
        ) / (len(track_rows) - 1)
    write("LEAVE_ONE_ENVIRONMENT_OUT.csv", track_rows)
    # Floor and ceiling use actual support, with per-condition denominators.
    floor = []
    for r in cond:
        n = int(r["n"])
        failures = [float(r[k]) for k in ("clean", "a_only", "b_only", "both")]
        floor.append(
            {
                k: r[k]
                for k in (
                    "task_id",
                    "track",
                    "algorithm",
                    "seed",
                    "candidate",
                    "selected",
                    "mode",
                    "duration",
                    "anchor",
                    "band",
                    "n",
                    "eligible",
                    "joint_count",
                    "b_reached",
                    "both_fully_applied",
                )
            }
            | dict(
                clean_failures=round(failures[0] * n),
                a_failures=round(failures[1] * n),
                b_failures=round(failures[2] * n),
                both_failures=round(failures[3] * n),
                any_floor_ceiling=any(v in (0, 1) for v in failures),
                clean_floor_or_ceiling=failures[0] in (0, 1),
                all_arms_equal=len(set(failures)) == 1,
            )
        )
    write("FLOOR_CEILING_COUNTS.csv", floor)
    gates = []
    for key, rows in __import__("itertools").groupby(
        sorted(
            cond,
            key=lambda r: (
                r["track"],
                r["algorithm"],
                r["candidate"],
                r["mode"],
                int(r["duration"]),
            ),
        ),
        key=lambda r: (r["track"], r["algorithm"], r["candidate"], r["mode"], int(r["duration"])),
    ):
        rows = list(rows)
        n = sum(int(r["n"]) for r in rows)
        gates.append(
            dict(zip(("track", "algorithm", "candidate", "mode", "duration"), key))
            | dict(
                n=n,
                b_reached=sum(int(r["b_reached"]) for r in rows),
                both_fully_applied=sum(int(r["both_fully_applied"]) for r in rows),
                b_reach_rate=sum(int(r["b_reached"]) for r in rows) / n,
            )
        )
    write("EXPOSURE_GATES.csv", gates)
    diag = []
    curves = []
    for track, alg in (("LL", "PPO"), ("LL", "DQN"), ("IB", "DQN")):
        for p in sorted(RUN.glob(f"tune*/{track}/{alg}/*/training_summary.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            task = d["task"]
            returns = d["episode_returns"]
            q = max(1, len(returns) // 5)
            records = d["training_metrics"]
            for bin_ix, indices in enumerate(np.array_split(np.arange(len(returns)), 10)):
                if len(indices):
                    curves.append(
                        dict(
                            track=track,
                            algorithm=alg,
                            candidate=task["phase"][-1],
                            seed=task["train_seed"],
                            episode_decile=bin_ix + 1,
                            episodes=len(indices),
                            mean_return=st.mean(returns[int(i)] for i in indices),
                        )
                    )
            # Sample one retained quartet shard per policy for action diagnostics.
            shard = (
                RUN
                / "evaluation"
                / track
                / alg
                / task["id"]
                / "quartets/chunk-0000/trajectories.parquet"
            )
            table = pq.read_table(
                shard,
                columns=[
                    "arm",
                    "action_raw",
                    "policy_logits_or_mean",
                    "terminated",
                    "truncated",
                    "failure_reason",
                ],
            )
            rows = [x for x in table.to_pylist() if x["arm"] == "00"]
            actions = collections.Counter(str(x["action_raw"][0]) for x in rows if x["action_raw"])
            ent = []
            for x in rows:
                logits = x["policy_logits_or_mean"]
                if logits and len(logits) > 1:
                    v = np.asarray(logits)
                    prob = np.exp(v - v.max())
                    prob /= prob.sum()
                    ent.append(float(-np.sum(prob * np.log(np.maximum(prob, 1e-30)))))
            diag.append(
                dict(
                    track=track,
                    algorithm=alg,
                    candidate=task["phase"][-1],
                    seed=task["train_seed"],
                    budget=d["steps"],
                    episodes=len(returns),
                    early_return=st.mean(returns[:q]),
                    late_return=st.mean(returns[-q:]),
                    clean_completion=d["clean_evaluation"]["completion_rate"],
                    clean_return=d["clean_evaluation"]["mean_native_return"],
                    terminated=d["terminated_episodes"],
                    truncated=d["truncated_episodes"],
                    nan_count=sum(int(x.get("nan_count") or 0) for x in records),
                    sampled_clean_rows=len(rows),
                    sample_action_counts=json.dumps(actions, sort_keys=True),
                    sampled_categorical_entropy=st.mean(ent) if ent else None,
                )
            )
    write("COMPETENCE_DIAGNOSTICS.csv", diag)
    write("TRAINING_CURVE_DECILES.csv", curves)
    print(json.dumps(primary, indent=2))


if __name__ == "__main__":
    main()
