"""Operating characteristics for a hypothetical frozen paired Brier comparison."""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import t

OUT = Path(__file__).resolve().parents[1] / "reports/research_redesign"
REPS = 4000
ALPHA = 0.025
PRACTICAL = 0.0004


def simulate(rng, n, p0, delta, gamma, corr, second_gamma, clustered=False):
    shape = (REPS, n)
    common_z, common_u = rng.normal(size=shape), rng.normal(size=shape)
    out = []
    for g in (gamma, second_gamma):
        z = np.where(
            math.sqrt(corr) * common_z + math.sqrt(1 - corr) * rng.normal(size=shape) >= 0,
            1.0,
            -1.0,
        )
        uniform = ndtr(math.sqrt(corr) * common_u + math.sqrt(1 - corr) * rng.normal(size=shape))
        base = p0 + g * z
        # The mixture preserves the mean and induces substantial within-seed
        # dependence in the clustered stress scenarios.
        risk = (
            0.5 * base + 0.5 * (uniform < base)
            if clustered
            else base + 0.2 * p0 * (2 * uniform - 1)
        )
        if risk.min() < 0 or risk.max() > 1:
            raise ValueError("Invalid Bernoulli risk")
        observed = rng.binomial(144, risk) / 144
        out.append(2 * delta * z * (observed - p0) - delta**2)
    return out


def interval(x, method, bound):
    n = x.shape[1]
    mean = x.mean(axis=1)
    if method == "t":
        half = t.ppf(1 - ALPHA / 2, n - 1) * x.std(axis=1, ddof=1) / math.sqrt(n)
        return mean - half, mean + half
    if method == "hoeffding":
        half = bound * math.sqrt(2 * math.log(2 / ALPHA) / n)
        return np.maximum(-bound, mean - half), np.minimum(bound, mean + half)
    v = np.clip(x / bound, -1, 1)
    with np.errstate(divide="ignore"):
        low = np.exp(np.log1p(v).mean(axis=1) + math.log(ALPHA / 2) / n) - 1
        high = 1 - np.exp(np.log1p(-v).mean(axis=1) + math.log(ALPHA / 2) / n)
    return bound * low, bound * high


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(194167)
    rows = []
    cases = [
        ("equal_null", 0.08, 0.06, 0.03, 0.03),
        ("partial_null", 0.08, 0.06, 0.03, 0.06),
        ("small_gain", 0.08, 0.02, 0.02, 0.02),
        ("larger_gain", 0.12, 0.06, 0.06, 0.06),
        ("sparse_null", 0.005, 0.002, 0.001, 0.001),
        ("sparse_gain", 0.005, 0.002, 0.002, 0.002),
        ("clustered_null", 0.08, 0.06, 0.03, 0.03),
        ("clustered_gain", 0.12, 0.06, 0.06, 0.06),
        ("zero_events", 0.0, 0.002, 0.0, 0.0),
    ]
    for case, p0, delta, g1, g2 in cases:
        truth = [2 * delta * g - delta**2 for g in (g1, g2)]
        bound = 2 * delta * max(p0, 1 - p0) + delta**2
        if case == "zero_events":
            truth = [0.0, 0.0]
            bound = 0.01
        for corr in (0.0, 0.8):
            for n in (30, 100, 300, 1000):
                xs = (
                    [np.zeros((REPS, n)), np.zeros((REPS, n))]
                    if case == "zero_events"
                    else simulate(rng, n, p0, delta, g1, corr, g2, case.startswith("clustered"))
                )
                for method in ("t", "hoeffding", "fixed_betting"):
                    bounds = [interval(x, method, bound) for x in xs]
                    passed = [
                        (lo > 0) & (x.mean(axis=1) >= PRACTICAL) for x, (lo, hi) in zip(xs, bounds)
                    ]
                    rows.append(
                        dict(
                            scenario=case,
                            correlation=corr,
                            seeds=n,
                            method=method,
                            truth_1=truth[0],
                            truth_2=truth[1],
                            coverage_1=float(
                                np.mean((bounds[0][0] <= truth[0]) & (bounds[0][1] >= truth[0]))
                            ),
                            coverage_2=float(
                                np.mean((bounds[1][0] <= truth[1]) & (bounds[1][1] >= truth[1]))
                            ),
                            simultaneous_coverage=float(
                                np.mean(
                                    (bounds[0][0] <= truth[0])
                                    & (bounds[0][1] >= truth[0])
                                    & (bounds[1][0] <= truth[1])
                                    & (bounds[1][1] >= truth[1])
                                )
                            ),
                            width_1=float(np.mean(bounds[0][1] - bounds[0][0])),
                            zero_variance_frequency=float(np.mean(xs[0].std(axis=1) == 0)),
                            bias_1=float(xs[0].mean() - truth[0]),
                            decision_rate=float(np.mean(passed[0] & passed[1])),
                            false_positive_any_null=float(
                                np.mean(
                                    (passed[0] if truth[0] <= 0 else False)
                                    | (passed[1] if truth[1] <= 0 else False)
                                )
                            )
                            if min(truth) <= 0
                            else None,
                            type_II=float(1 - np.mean(passed[0] & passed[1]))
                            if min(truth) >= PRACTICAL
                            else None,
                        )
                    )
    # Reproduce the prior asymmetric adverse null as a bounded block-loss
    # stress test. Its mean is exactly zero.
    support = np.array([5 / 144, 7 / 144, -138 / 144])
    probabilities = np.array([23 / 48, 23 / 48, 1 / 24])
    assert abs(support @ probabilities) < 1e-14
    for corr in (0.0, 0.8):
        for n in (30, 100, 300, 1000):
            shape = (REPS, n)
            first = rng.choice(support, size=shape, p=probabilities)
            independent = rng.choice(support, size=shape, p=probabilities)
            second = np.where(rng.random(shape) < corr, first, independent)
            xs = (first, second)
            for method in ("t", "hoeffding", "fixed_betting"):
                bounds = [interval(x, method, 1.0) for x in xs]
                passed = [
                    (lo > 0) & (x.mean(axis=1) >= PRACTICAL) for x, (lo, hi) in zip(xs, bounds)
                ]
                rows.append(
                    dict(
                        scenario="adverse_null",
                        correlation=corr,
                        seeds=n,
                        method=method,
                        truth_1=0.0,
                        truth_2=0.0,
                        coverage_1=float(np.mean((bounds[0][0] <= 0) & (bounds[0][1] >= 0))),
                        coverage_2=float(np.mean((bounds[1][0] <= 0) & (bounds[1][1] >= 0))),
                        simultaneous_coverage=float(
                            np.mean(
                                (bounds[0][0] <= 0)
                                & (bounds[0][1] >= 0)
                                & (bounds[1][0] <= 0)
                                & (bounds[1][1] >= 0)
                            )
                        ),
                        width_1=float(np.mean(bounds[0][1] - bounds[0][0])),
                        zero_variance_frequency=float(np.mean(first.std(axis=1) == 0)),
                        bias_1=float(first.mean()),
                        decision_rate=float(np.mean(passed[0] & passed[1])),
                        false_positive_any_null=float(np.mean(passed[0] | passed[1])),
                        type_II=None,
                    )
                )
    with (OUT / "INFERENCE_SIMULATION.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
