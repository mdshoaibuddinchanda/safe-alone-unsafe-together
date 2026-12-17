"""Produce descriptive sensitivity summaries and primary seed-block checks."""

import collections
import csv
import json
from pathlib import Path
import statistics as st

import numpy as np
from scipy.stats import binomtest, t

OUT = Path(__file__).resolve().parents[1] / "reports/calibration_scientific_review"


def read(name):
    with (OUT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rows = read("NEAR_FAR_EFFECTS.csv")
    fits = {}
    root = OUT.parents[1] / "outputs/calibration/cal-20261214-215728-0e6f8da-9b21d202/final_reports"
    with (root / "CALIBRATION_RESULTS.csv").open(encoding="utf-8-sig", newline="") as f:
        fits = {r["task_id"]: float(r["clean_completion_rate"]) for r in csv.DictReader(f)}
    groups = collections.defaultdict(list)
    for r in rows:
        for pop in ["all", "selected"] if r["selected"] == "True" else ["all"]:
            gate = 0.6 if r["track"] == "LL" else 0.9
            for dimension, value in (
                ("algorithm", r["algorithm"]),
                ("anchor", r["anchor"]),
                ("mode", r["mode"]),
                ("duration", r["duration"]),
                ("clean_gate", "met" if fits[r["task_id"]] >= gate else "below"),
            ):
                groups[(pop, r["track"], dimension, value)].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        d = [float(r["delta_joint_rate"]) for r in rs]
        out.append(
            dict(zip(("population", "track", "dimension", "value"), key))
            | dict(
                condition_contrasts=len(rs),
                policies=len({r["task_id"] for r in rs}),
                mean_delta_pp=100 * st.mean(d),
                positive=sum(x > 0 for x in d),
                negative=sum(x < 0 for x in d),
                zero=sum(x == 0 for x in d),
                mean_total_failure_delta_pp=100 * st.mean(float(r["delta_both"]) for r in rs),
            )
        )
    write("CONSISTENCY_DIAGNOSTICS.csv", out)
    components = read("PRIMARY_COMPONENTS.csv")
    aggregates = []
    patterns = []
    for track in ("IB", "LL"):
        for population in ("selected", "all"):
            for band in ("near", "far"):
                rs = [
                    r
                    for r in components
                    if r["track"] == track and r["population"] == population and r["band"] == band
                ]
                n = sum(int(r["n"]) for r in rs)
                eligible = sum(int(r["eligible"]) for r in rs)
                joint = sum(int(r["joint_count"]) for r in rs)
                aggregates.append(
                    dict(
                        track=track,
                        population=population,
                        band=band,
                        n=n,
                        eligible=eligible,
                        joint_count=joint,
                        conditional_joint=joint / eligible if eligible else None,
                        **{
                            k: sum(float(r[k]) * int(r["n"]) for r in rs) / n
                            for k in (
                                "clean",
                                "a_only",
                                "b_only",
                                "both",
                                "joint_rate",
                                "prevented",
                                "signed",
                            )
                        },
                    )
                )
                patterns.append(
                    dict(
                        track=track,
                        population=population,
                        band=band,
                        n=n,
                        **{
                            f"pattern_{i:04b}": sum(int(r[f"pattern_{i:04b}"]) for r in rs)
                            for i in range(16)
                        },
                    )
                )
    write("PRIMARY_AGGREGATES.csv", aggregates)
    write("PRIMARY_PATTERN_COUNTS.csv", patterns)
    primary = json.loads((OUT / "PRIMARY_DETAILS.json").read_text())
    rng = np.random.default_rng(713451)
    tests = []
    for track in ("IB", "LL"):
        x = np.array(primary[track]["selected"]["seed_deltas"])
        n = len(x)
        mean = float(x.mean())
        se = float(x.std(ddof=1) / np.sqrt(n))
        p = float(t.sf(mean / se, n - 1)) if se else None
        boots = x[rng.integers(0, n, (20000, n))].mean(axis=1)
        nonzero = x[x != 0]
        pos = int((nonzero > 0).sum())
        tests.append(
            dict(
                track=track,
                n=n,
                mean_pp=100 * mean,
                one_sided_t_p=p,
                t_interval_97_5_pp=[
                    float(100 * (mean - t.ppf(0.9875, n - 1) * se)),
                    float(100 * (mean + t.ppf(0.9875, n - 1) * se)),
                ],
                bootstrap_97_5_pp=(100 * np.quantile(boots, [0.0125, 0.9875])).tolist(),
                sign_positive=pos,
                sign_nonzero=len(nonzero),
                sign_one_sided_p=float(
                    binomtest(pos, len(nonzero), 0.5, alternative="greater").pvalue
                )
                if len(nonzero)
                else None,
            )
        )
    order = sorted(
        range(2),
        key=lambda i: tests[i]["one_sided_t_p"] if tests[i]["one_sided_t_p"] is not None else 1,
    )
    running = 0.0
    for rank, i in enumerate(order):
        p = tests[i]["one_sided_t_p"]
        running = max(running, min(1.0, (p if p is not None else 1) * (2 - rank)))
        tests[i]["holm_adjusted_t_p"] = running
    (OUT / "PRIMARY_SEED_SENSITIVITY.json").write_text(
        json.dumps(tests, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
