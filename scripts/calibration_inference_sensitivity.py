"""Sensitivity simulations on independent training blocks, with paired outcomes."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

OUT = Path(__file__).resolve().parents[1] / "reports/calibration_scientific_review"
REPS = 4000
NS = (20, 30, 50, 71, 100, 150, 300, 500)
ALPHA = 0.025


def draw(rng, case, n):
    shape = (REPS, n)
    if case == "adverse_null":
        return rng.choice(
            [5 / 144, 7 / 144, -138 / 144], size=shape, p=[23 / 48, 23 / 48, 1 / 24]
        ), 0.0
    if case == "zero":
        return np.zeros(shape), 0.0
    if case == "rare_null":
        p = rng.beta(0.5, 999.5, shape)
        shift = 0.0
    else:
        p = rng.beta(0.8, 19.2, shape)
        shift = {"beta_null": 0.0, "effect_3pp": 0.03, "effect_6pp": 0.06, "effect_10pp": 0.10}[
            case
        ]
    q = p + (1 - p) * shift / 0.96 if shift else p
    # Conditional paired Bernoulli draws, with positive within-pair dependence.
    joint = 0.7 * np.minimum(p, q) + 0.3 * p * q
    both = rng.binomial(144, joint)
    far_only = rng.binomial(144 - both, np.clip((q - joint) / (1 - joint), 0, 1))
    remainder = 144 - both - far_only
    near_only = rng.binomial(remainder, np.clip((p - joint) / (1 - q), 0, 1))
    return (far_only - near_only) / 144, shift


def intervals(x, method):
    n = x.shape[1]
    m = x.mean(axis=1)
    if method == "t":
        h = t.ppf(1 - ALPHA / 2, n - 1) * x.std(axis=1, ddof=1) / math.sqrt(n)
        lo, hi = m - h, m + h
    elif method == "hoeffding":
        h = math.sqrt(2 * math.log(2 / ALPHA) / n)
        lo, hi = m - h, m + h
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            lo = np.exp(np.log1p(x).mean(axis=1) + math.log(ALPHA / 2) / n) - 1
            hi = 1 - np.exp(np.log1p(-x).mean(axis=1) + math.log(ALPHA / 2) / n)
    return np.maximum(-1, lo), np.minimum(1, hi)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(713451)
    rows = []
    for case in (
        "adverse_null",
        "beta_null",
        "rare_null",
        "zero",
        "effect_3pp",
        "effect_6pp",
        "effect_10pp",
    ):
        for n in NS:
            x, truth = draw(rng, case, n)
            y, _ = draw(rng, case, n)
            for method in ("t", "hoeffding", "fixed_betting"):
                lo, hi = intervals(x, method)
                lo2, hi2 = intervals(y, method)
                accept = (lo > 0) & (x.mean(axis=1) >= 0.03)
                accept2 = (lo2 > 0) & (y.mean(axis=1) >= 0.03)
                rows.append(
                    dict(
                        scenario=case,
                        n=n,
                        method=method,
                        truth=truth,
                        coverage=float(np.mean((lo <= truth) & (hi >= truth))),
                        type1=float(np.mean((lo > 0) | (hi < 0))) if truth == 0 else None,
                        mean_width=float(np.mean(hi - lo)),
                        bias=float(x.mean() - truth),
                        task_accept=float(accept.mean()),
                        joint_independent=float((accept & accept2).mean()),
                        joint_identical=float(accept.mean()),
                        zero_variance=float((x.std(axis=1) == 0).mean()),
                    )
                )
    with (OUT / "INFERENCE_SIMULATION.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        json.dumps(
            [r for r in rows if r["n"] == 30 and r["scenario"] in ("adverse_null", "effect_6pp")],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
