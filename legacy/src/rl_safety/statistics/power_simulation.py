"""Simulation-based operating characteristics for the paired transfer criteria.

The inferential unit is an independently trained policy-seed block. Episodes
within a policy are generated as paired Bernoulli near/far outcomes and are
never treated as independent training replications. The current implementation
uses a paired Student-t interval as the primary fast approximation and can
optionally compare it with a percentile bootstrap that resamples complete
policy-seed blocks. These inferential methods are reported separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import isfinite, log, sqrt
from typing import Iterable, Literal

import numpy as np

Distribution = Literal["normal", "student_t4", "skewed"]

# Quantiles are for df=n-1. CI_95 is the usual two-sided 95% interval;
# BONFERRONI_975 is the two-sided 97.5% interval used for two primary tests.
_T_95 = {20: 2.0930, 30: 2.0452, 40: 2.0227, 50: 2.0096, 71: 1.9944, 100: 1.9842}
_T_975 = {20: 2.4334, 30: 2.3638, 40: 2.3313, 50: 2.3124, 71: 2.2906, 100: 2.2760}
# One-sided quantiles for Holm's two-test step-down rule at familywise alpha=.05.
_T_HOLM_025 = {20: 2.0930, 30: 2.0452, 40: 2.0227, 50: 2.0096, 71: 1.9944, 100: 1.9842}
_T_HOLM_05 = {20: 1.7291, 30: 1.6991, 40: 1.6849, 50: 1.6766, 71: 1.6672, 100: 1.6604}


@dataclass(frozen=True)
class PowerScenario:
    """One two-transfer-task scenario. Effects and standard deviations are risks."""

    n_seeds: int
    effect_pp: float
    effect_task2_pp: float | None = None
    between_seed_sd_pp: float = 5.0
    paired_outcome_correlation: float = 0.5
    transfer_task_correlation: float = 0.0
    near_risk: float = 0.05
    schedules_per_band: int = 144
    seed_distribution: Distribution = "normal"

    def validate(self) -> None:
        if self.n_seeds not in _T_95:
            raise ValueError(f"n_seeds must be one of {tuple(_T_95)}")
        for name, value in (("effect_pp", self.effect_pp), ("between_seed_sd_pp", self.between_seed_sd_pp)):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.effect_pp > 100:
            raise ValueError("effect_pp cannot exceed 100")
        if self.effect_task2_pp is not None and (
            not isfinite(self.effect_task2_pp) or not 0 <= self.effect_task2_pp <= 100
        ):
            raise ValueError("effect_task2_pp must be finite and within [0, 100]")
        if self.between_seed_sd_pp > 100:
            raise ValueError("between_seed_sd_pp cannot exceed 100")
        if not isfinite(self.paired_outcome_correlation) or not -1 <= self.paired_outcome_correlation <= 1:
            raise ValueError("paired_outcome_correlation must be in [-1, 1]")
        if not isfinite(self.transfer_task_correlation) or not -1 <= self.transfer_task_correlation <= 1:
            raise ValueError("transfer_task_correlation must be in [-1, 1]")
        if not isfinite(self.near_risk) or not 0 <= self.near_risk < 1:
            raise ValueError("near_risk must be in [0, 1)")
        if not isinstance(self.schedules_per_band, int) or self.schedules_per_band < 1:
            raise ValueError("schedules_per_band must be a positive integer")
        if self.seed_distribution not in ("normal", "student_t4", "skewed"):
            raise ValueError("seed_distribution must be normal, student_t4, or skewed")


def _seed_effect_noise(rng: np.random.Generator, shape: tuple[int, ...], distribution: Distribution) -> np.ndarray:
    if distribution == "normal":
        return rng.standard_normal(shape)
    if distribution == "student_t4":
        # Variance of t(4) is 2; standardize to unit variance.
        return rng.standard_t(4, shape) / sqrt(2.0)
    if distribution == "skewed":
        # Centered, unit-variance exponential gives a positive-skew stress case.
        return rng.exponential(1.0, shape) - 1.0
    raise ValueError(f"unsupported distribution: {distribution}")


def _normal_cdf_approx(x: np.ndarray) -> np.ndarray:
    """Vectorized normal CDF approximation (maximum absolute error <1e-7)."""
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.2316419 * ax)
    poly = t * (
        0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))
    )
    tail = np.exp(-0.5 * ax * ax) * 0.3989422804014327 * poly
    return np.where(x >= 0, 1.0 - tail, tail)


def _normal_ppf_approx(p: np.ndarray) -> np.ndarray:
    """Vectorized Acklam inverse-normal approximation for 0 < p < 1."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.3577518672690, -30.66479806614716, 2.506628277459239)
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572)
    c = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
    low = p < 0.02425
    high = p > 1.0 - 0.02425
    center = ~(low | high)
    result = np.empty_like(p)
    if np.any(low | high):
        q = np.sqrt(-2.0 * np.log(np.where(low, p, 1.0 - p)))
        tail = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
        result[low] = tail[low]
        result[high] = -tail[high]
    if np.any(center):
        q = p[center] - 0.5
        r = q * q
        result[center] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    return result


def _student_t4_standardized_ppf(u: np.ndarray) -> np.ndarray:
    """Inverse CDF for t(4)/sqrt(2), evaluated by vectorized bisection."""
    target = np.clip(u, 1e-12, 1.0 - 1e-12)
    lo = np.full_like(target, -1e6)
    hi = np.full_like(target, 1e6)
    for _ in range(48):
        mid = (lo + hi) / 2.0
        t4 = mid * sqrt(2.0)
        v = np.abs(t4) / np.sqrt(t4 * t4 + 4.0)
        cdf_pos = 0.5 + 0.75 * v - 0.25 * v * v * v
        cdf = np.where(t4 >= 0.0, cdf_pos, 1.0 - cdf_pos)
        lo = np.where(cdf < target, mid, lo)
        hi = np.where(cdf >= target, mid, hi)
    return (lo + hi) / 2.0


def _gaussian_copula_marginal(latent_normal: np.ndarray, distribution: Distribution) -> np.ndarray:
    if distribution == "normal":
        return latent_normal
    u = np.clip(_normal_cdf_approx(latent_normal), 1e-12, 1.0 - 1e-12)
    if distribution == "student_t4":
        return _student_t4_standardized_ppf(u)
    if distribution == "skewed":
        return -np.log1p(-u) - 1.0
    raise ValueError(f"unsupported distribution: {distribution}")


def _correlated_seed_effect_noise(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    distribution: Distribution,
    copula_correlation: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw correlated effects with unchanged requested marginals."""
    latent_1 = rng.standard_normal(shape)
    latent_independent = rng.standard_normal(shape)
    latent_2 = copula_correlation * latent_1 + sqrt(max(0.0, 1.0 - copula_correlation**2)) * latent_independent
    return (
        _gaussian_copula_marginal(latent_1, distribution),
        _gaussian_copula_marginal(latent_2, distribution),
    )


def _deterministic_calibration_noise(size: int, distribution: Distribution) -> np.ndarray:
    """Midpoint-quantile quadrature nodes for population moment calibration."""
    u = (np.arange(size, dtype=np.float64) + 0.5) / size
    if distribution == "normal":
        return _normal_ppf_approx(u)
    if distribution == "student_t4":
        return _student_t4_standardized_ppf(u)
    if distribution == "skewed":
        return -np.log1p(-u) - 1.0
    raise ValueError(f"unsupported distribution: {distribution}")


def _risk_and_effect_sd(intercept: float, logit_sd: float, noise: np.ndarray, near_risk: float) -> tuple[float, float]:
    logit_near = -40.0 if near_risk == 0 else log(near_risk / (1.0 - near_risk))
    eta = np.clip(logit_near + intercept + logit_sd * noise, -40, 40)
    far = 1.0 / (1.0 + np.exp(-eta))
    effect = far - near_risk
    return float(effect.mean()), float(effect.std())


def _intercept_for_mean(target_shift: float, logit_sd: float, noise: np.ndarray, near_risk: float) -> float:
    """Find a logit offset matching a target population risk difference."""
    # At sparse baseline risks and large between-policy spread, the needed
    # offset can be several logit SDs below zero even though each resulting
    # logit is clipped to [-40, 40]. Scale the bracket with the spread so the
    # root is not pinned to an arbitrary fixed boundary.
    bound = max(100.0, 10.0 * logit_sd + 50.0)
    lo, hi = -bound, bound
    for _ in range(32):
        mid = (lo + hi) / 2
        if _risk_and_effect_sd(mid, logit_sd, noise, near_risk)[0] < target_shift:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _calibrated_effect_parameters(
    target_shift: float,
    target_sd: float,
    noise: np.ndarray,
    near_risk: float,
) -> tuple[float, float, float]:
    """Calibrate mean and SD on the risk-difference scale, not log-odds scale."""
    far_mean = near_risk + target_shift
    if not 0 <= far_mean <= 1:
        raise ValueError("near_risk + effect must be within [0, 1]")
    feasible_sd = sqrt(far_mean * (1.0 - far_mean))
    # Keep a 10% margin from the Bernoulli risk-variance boundary. At the
    # mathematical limit the fitted logistic distribution becomes almost a
    # two-point {0,1} mixture and finite quantile grids cannot represent its
    # tail stably.
    effective_sd = min(target_sd, feasible_sd * 0.9)
    if effective_sd == 0:
        if far_mean in (0.0, 1.0):
            intercept = 0.0
        elif near_risk == 0:
            intercept = log(far_mean / (1.0 - far_mean)) + 40.0
        else:
            intercept = log(far_mean / (1.0 - far_mean)) - log(near_risk / (1.0 - near_risk))
        return intercept, 0.0, 0.0
    # Search the latent logit scale until the induced between-policy standard
    # deviation on the risk scale matches the requested value. The upper bound
    # approaches a Bernoulli mixture with the same mean, whose SD is feasible_sd.
    lo, hi = 0.0, max(0.25, 4.0 * effective_sd / max(far_mean * (1 - far_mean), 1e-4))
    for _ in range(10):
        intercept = _intercept_for_mean(target_shift, hi, noise, near_risk)
        if _risk_and_effect_sd(intercept, hi, noise, near_risk)[1] >= effective_sd:
            break
        hi *= 2
    for _ in range(28):
        mid = (lo + hi) / 2
        intercept = _intercept_for_mean(target_shift, mid, noise, near_risk)
        if _risk_and_effect_sd(intercept, mid, noise, near_risk)[1] < effective_sd:
            lo = mid
        else:
            hi = mid
    logit_sd = (lo + hi) / 2
    intercept = _intercept_for_mean(target_shift, logit_sd, noise, near_risk)
    actual_mean, actual_sd = _risk_and_effect_sd(intercept, logit_sd, noise, near_risk)
    if abs(actual_mean - target_shift) > 5e-4:
        raise ValueError("risk-effect calibration did not converge")
    return intercept, logit_sd, actual_sd


@lru_cache(maxsize=256)
def _cached_calibrated_effect_parameters(
    target_shift: float,
    target_sd: float,
    near_risk: float,
    distribution: Distribution,
) -> tuple[float, float, float]:
    """Memoize deterministic quadrature fits shared by grid scenarios."""
    noise = _deterministic_calibration_noise(8192, distribution)
    return _calibrated_effect_parameters(target_shift, target_sd, noise, near_risk)


def _paired_binary_rates(
    rng: np.random.Generator,
    p_near: np.ndarray,
    p_far: np.ndarray,
    schedules: int,
    correlation: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Draw paired binomial rates from a bivariate Bernoulli coupling."""
    cov = correlation * np.sqrt(p_near * (1 - p_near) * p_far * (1 - p_far))
    q11_requested = p_near * p_far + cov
    lower = np.maximum(0.0, p_near + p_far - 1.0)
    upper = np.minimum(p_near, p_far)
    q11 = np.clip(q11_requested, lower, upper)
    denominator = np.sqrt(p_near * (1 - p_near) * p_far * (1 - p_far))
    realized = np.divide(
        q11 - p_near * p_far,
        denominator,
        out=np.full_like(denominator, np.nan),
        where=denominator > 0,
    )
    realized_mean = float(np.nanmean(realized)) if np.any(np.isfinite(realized)) else float("nan")
    clipped_fraction = float(np.mean(np.abs(q11_requested - q11) > 1e-12))
    p_near_only = np.maximum(0.0, p_near - q11)
    p_far_only = np.maximum(0.0, p_far - q11)
    p_neither = np.maximum(0.0, 1.0 - q11 - p_near_only - p_far_only)

    both = rng.binomial(schedules, q11)
    remaining = schedules - both
    near_only_cond = np.divide(p_near_only, 1.0 - q11, out=np.zeros_like(q11), where=(1.0 - q11) > 0)
    near_only_cond = np.clip(near_only_cond, 0.0, 1.0)
    near_only = rng.binomial(remaining, near_only_cond)
    remaining_after_near = remaining - near_only
    den = p_far_only + p_neither
    far_only_cond = np.divide(p_far_only, den, out=np.zeros_like(den), where=den > 0)
    far_only = rng.binomial(remaining_after_near, np.clip(far_only_cond, 0.0, 1.0))
    return (both + near_only) / schedules, (both + far_only) / schedules, realized_mean, clipped_fraction


def _paired_t_summary(differences: np.ndarray, n: int) -> dict[str, np.ndarray]:
    mean = differences.mean(axis=1)
    sd = differences.std(axis=1, ddof=1)
    se = sd / sqrt(n)
    lower95 = mean - _T_95[n] * se
    upper95 = mean + _T_95[n] * se
    lower975 = mean - _T_975[n] * se
    upper975 = mean + _T_975[n] * se
    tstat = np.divide(mean, se, out=np.copysign(np.full_like(mean, np.inf), mean), where=se > 0)
    if np.any(se == 0):
        tstat = np.where((se == 0) & (mean == 0), 0.0, tstat)
    return {
        "mean": mean,
        "se": se,
        "lower95": lower95,
        "upper95": upper95,
        "lower975": lower975,
        "upper975": upper975,
        "tstat": tstat,
    }


def _holm_both_pass(stat_a: np.ndarray, stat_b: np.ndarray, n: int) -> np.ndarray:
    """One-sided two-test Holm rejection indicator at familywise alpha .05."""
    weaker_statistic = np.minimum(stat_a, stat_b)
    stronger_statistic = np.maximum(stat_a, stat_b)
    return (stronger_statistic > _T_HOLM_025[n]) & (weaker_statistic > _T_HOLM_05[n])


def simulate_scenario(
    scenario: PowerScenario,
    *,
    simulations: int = 5000,
    seed: int = 713451,
    batch_size: int = 256,
    bootstrap_resamples: int = 0,
) -> dict[str, float | int | str]:
    """Estimate operating characteristics for one two-task scenario.

    Returns task-level rates and the joint probability that both primary
    transfer criteria pass. Each simulated seed block contains paired near/far
    outcomes for each task; the two task effects share a Gaussian copula whose
    correlation is `transfer_task_correlation`.
    """
    scenario.validate()
    if not isinstance(simulations, int) or simulations < 100:
        raise ValueError("simulations must be an integer >= 100")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(bootstrap_resamples, int) or bootstrap_resamples < 0:
        raise ValueError("bootstrap_resamples must be a non-negative integer")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    n = scenario.n_seeds
    rng = np.random.default_rng(seed)
    task_effect_pp = (scenario.effect_pp, scenario.effect_pp if scenario.effect_task2_pp is None else scenario.effect_task2_pp)
    task_shifts = tuple(value / 100.0 for value in task_effect_pp)
    sigma = scenario.between_seed_sd_pp / 100.0
    total = {k: 0.0 for k in (
        "type1_task", "power_task", "type1_any_task", "power_both_zero_ci",
        "type2_task", "alt_task_count",
        "full_rule_global_null", "full_rule_partial_null", "full_rule_type2",
        "estimate_gt_3pp_task", "estimate_gt_3pp_both", "accept_task",
        "accept_both", "holm_both", "coverage95_task", "coverage975_task",
        "width95_pp_task", "width975_pp_task", "mean_effect_pp_task",
        "bootstrap_accept_task", "bootstrap_accept_both", "bootstrap_coverage_task",
        "bootstrap_width_pp_task", "bootstrap_t_disagreement_both",
        "bootstrap_type1_task", "bootstrap_type1_any", "bootstrap_power_task",
        "bootstrap_power_both_ci", "bootstrap_type2_task",
        "bootstrap_full_rule_global_null", "bootstrap_full_rule_partial_null",
        "bootstrap_full_rule_type2", "paired_corr_sum", "paired_corr_count",
        "paired_corr_clipped", "paired_corr_cases",
    )}
    completed = 0
    block_size = min(batch_size, simulations)
    # Stable calibration noise keeps the population risk contrast fixed across
    # Monte Carlo batches and prevents tuning the target using evaluated draws.
    # Fixed midpoint quantiles make the calibrated population moments independent
    # of the Monte Carlo seed and remove finite-calibration-sample bias.
    calibrated = [
        _cached_calibrated_effect_parameters(shift, sigma, scenario.near_risk,
                                             scenario.seed_distribution)
        for shift in task_shifts
    ]
    intercepts = tuple(item[0] for item in calibrated)
    logit_sds = tuple(item[1] for item in calibrated)
    logit_near = -40.0 if scenario.near_risk == 0 else log(scenario.near_risk / (1 - scenario.near_risk))

    while completed < simulations:
        b = min(block_size, simulations - completed)
        shape = (b, n)
        rho_t = scenario.transfer_task_correlation
        z1, z2 = _correlated_seed_effect_noise(rng, shape, scenario.seed_distribution, rho_t)
        task_summaries = []
        actual_effects = []
        task_differences = []
        for z, intercept, logit_sd in zip((z1, z2), intercepts, logit_sds):
            eta = np.clip(logit_near + intercept + logit_sd * z, -40, 40)
            p_far = 1.0 / (1.0 + np.exp(-eta))
            p_near = np.full(shape, scenario.near_risk, dtype=float)
            actual_effects.append((p_far - p_near).mean(axis=1))
            near_rate, far_rate, realized_pair_corr, clipped_fraction = _paired_binary_rates(
                rng, p_near, p_far, scenario.schedules_per_band,
                scenario.paired_outcome_correlation,
            )
            if isfinite(realized_pair_corr):
                total["paired_corr_sum"] += realized_pair_corr
                total["paired_corr_count"] += 1
            total["paired_corr_clipped"] += clipped_fraction
            total["paired_corr_cases"] += 1
            difference = far_rate - near_rate
            task_differences.append(difference)
            task_summaries.append(_paired_t_summary(difference, n))

        a, bsum = task_summaries
        pass_a = (a["lower975"] > 0.0) & (a["mean"] >= 0.03)
        pass_b = (bsum["lower975"] > 0.0) & (bsum["mean"] >= 0.03)
        ci_a = a["lower975"] > 0.0
        ci_b = bsum["lower975"] > 0.0
        point_a = a["mean"] >= 0.03
        point_b = bsum["mean"] >= 0.03
        # Holm's one-sided two-test step-down: the smaller p-value clears .025
        # (larger t statistic), then the remaining p-value clears .05.
        ta, tb = a["tstat"], bsum["tstat"]
        holm_both = _holm_both_pass(ta, tb, n)

        for task_index, (task, effects, target_shift) in enumerate(zip(task_summaries, actual_effects, task_shifts)):
            total["type1_task"] += np.count_nonzero((task["lower975"] > 0.0) & (target_shift == 0.0))
            total["power_task"] += np.count_nonzero(task["lower975"] > 0.0)
            if target_shift > 0.0:
                total["type2_task"] += np.count_nonzero(task["lower975"] <= 0.0)
                total["alt_task_count"] += len(task["mean"])
            total["estimate_gt_3pp_task"] += np.count_nonzero(task["mean"] >= 0.03)
            total["accept_task"] += np.count_nonzero((task["lower975"] > 0.0) & (task["mean"] >= 0.03))
            total["coverage95_task"] += np.count_nonzero((task["lower95"] <= target_shift) & (task["upper95"] >= target_shift))
            total["coverage975_task"] += np.count_nonzero((task["lower975"] <= target_shift) & (task["upper975"] >= target_shift))
            total["width95_pp_task"] += np.sum((task["upper95"] - task["lower95"]) * 100)
            total["width975_pp_task"] += np.sum((task["upper975"] - task["lower975"]) * 100)
            total["mean_effect_pp_task"] += np.sum(effects * 100)
        null_a, null_b = task_shifts[0] == 0.0, task_shifts[1] == 0.0
        global_null = null_a and null_b
        partial_null = null_a != null_b
        total["type1_any_task"] += np.count_nonzero(((a["lower975"] > 0) & null_a) | ((bsum["lower975"] > 0) & null_b))
        total["power_both_zero_ci"] += np.count_nonzero(ci_a & ci_b)
        total["estimate_gt_3pp_both"] += np.count_nonzero(point_a & point_b)
        total["accept_both"] += np.count_nonzero(pass_a & pass_b)
        if global_null:
            total["full_rule_global_null"] += np.count_nonzero(pass_a & pass_b)
        if partial_null:
            total["full_rule_partial_null"] += np.count_nonzero(pass_a & pass_b)
        if not null_a and not null_b:
            total["full_rule_type2"] += np.count_nonzero(~(pass_a & pass_b))
        total["holm_both"] += np.count_nonzero(holm_both)
        if bootstrap_resamples:
            boot_lowers = []
            boot_uppers = []
            for differences in task_differences:
                # Resample complete policy-seed blocks. Bound the temporary
                # integer index array to about 4 million elements.
                draws_per_chunk = max(1, min(bootstrap_resamples, 4_000_000 // (b * n)))
                means_chunks = []
                remaining_draws = bootstrap_resamples
                row_index = np.arange(b)[:, None, None]
                while remaining_draws:
                    draws = min(draws_per_chunk, remaining_draws)
                    indices = rng.integers(0, n, size=(b, draws, n))
                    picked = differences[row_index, indices]
                    means_chunks.append(picked.mean(axis=2))
                    remaining_draws -= draws
                bootstrap_means = np.concatenate(means_chunks, axis=1)
                lower, upper = np.quantile(bootstrap_means, [0.0125, 0.9875], axis=1)
                boot_lowers.append(lower)
                boot_uppers.append(upper)
            boot_pass_a = (boot_lowers[0] > 0.0) & (a["mean"] >= 0.03)
            boot_pass_b = (boot_lowers[1] > 0.0) & (bsum["mean"] >= 0.03)
            boot_ci_a = boot_lowers[0] > 0.0
            boot_ci_b = boot_lowers[1] > 0.0
            total["bootstrap_accept_task"] += np.count_nonzero(boot_pass_a) + np.count_nonzero(boot_pass_b)
            total["bootstrap_accept_both"] += np.count_nonzero(boot_pass_a & boot_pass_b)
            if global_null:
                total["bootstrap_full_rule_global_null"] += np.count_nonzero(boot_pass_a & boot_pass_b)
            if partial_null:
                total["bootstrap_full_rule_partial_null"] += np.count_nonzero(boot_pass_a & boot_pass_b)
            if not null_a and not null_b:
                total["bootstrap_full_rule_type2"] += np.count_nonzero(~(boot_pass_a & boot_pass_b))
            total["bootstrap_power_task"] += np.count_nonzero(boot_ci_a) + np.count_nonzero(boot_ci_b)
            total["bootstrap_power_both_ci"] += np.count_nonzero(boot_ci_a & boot_ci_b)
            total["bootstrap_type1_task"] += np.count_nonzero(boot_ci_a & null_a) + np.count_nonzero(boot_ci_b & null_b)
            total["bootstrap_type1_any"] += np.count_nonzero((boot_ci_a & null_a) | (boot_ci_b & null_b))
            total["bootstrap_type2_task"] += (
                np.count_nonzero(~boot_ci_a) if not null_a else 0
            ) + (np.count_nonzero(~boot_ci_b) if not null_b else 0)
            for lower, upper, target_shift in zip(boot_lowers, boot_uppers, task_shifts):
                total["bootstrap_coverage_task"] += np.count_nonzero((lower <= target_shift) & (upper >= target_shift))
                total["bootstrap_width_pp_task"] += np.sum((upper - lower) * 100)
            total["bootstrap_t_disagreement_both"] += np.count_nonzero(
                (boot_pass_a & boot_pass_b) != (pass_a & pass_b)
            )
        completed += b

    denom = float(simulations)
    per_task_denom = 2.0 * simulations
    return {
        **asdict(scenario),
        "simulations": simulations,
        "seed": seed,
        "ci_method": "paired_t_interval" if not bootstrap_resamples else "paired_t_plus_percentile_bootstrap_comparison",
        "bootstrap_resamples": bootstrap_resamples,
        "type1_error_per_null_task": total["type1_task"] / (simulations * sum(shift == 0 for shift in task_shifts)) if any(shift == 0 for shift in task_shifts) else float("nan"),
        "type1_error_any_null_task": total["type1_any_task"] / denom if any(shift == 0 for shift in task_shifts) else float("nan"),
        "power_vs_zero_per_task": total["power_task"] / per_task_denom,
        "type2_error_vs_zero_per_alternative_task": total["type2_task"] / total["alt_task_count"] if total["alt_task_count"] else float("nan"),
        "power_both_tasks_ci_vs_zero": total["power_both_zero_ci"] / denom,
        "prob_estimate_ge_3pp_per_task": total["estimate_gt_3pp_task"] / per_task_denom,
        "prob_estimates_ge_3pp_both": total["estimate_gt_3pp_both"] / denom,
        "prob_protocol_accept_per_task": total["accept_task"] / per_task_denom,
        "prob_protocol_accept_both": total["accept_both"] / denom,
        "full_rule_type1_global_null": total["full_rule_global_null"] / denom if all(shift == 0 for shift in task_shifts) else float("nan"),
        "full_rule_false_acceptance_partial_null": total["full_rule_partial_null"] / denom if any(shift == 0 for shift in task_shifts) and not all(shift == 0 for shift in task_shifts) else float("nan"),
        "full_rule_type2_both_alternatives": total["full_rule_type2"] / denom if all(shift > 0 for shift in task_shifts) else float("nan"),
        "prob_holm_one_sided_both_tests_pass": total["holm_both"] / denom,
        "ci95_coverage_per_task": total["coverage95_task"] / per_task_denom,
        "ci975_two_sided_coverage_per_task": total["coverage975_task"] / per_task_denom,
        "mean_ci95_width_pp": total["width95_pp_task"] / per_task_denom,
        "mean_ci975_width_pp": total["width975_pp_task"] / per_task_denom,
        "mean_generated_effect_pp": total["mean_effect_pp_task"] / per_task_denom,
        "effective_between_seed_sd_pp": float(np.mean([item[2] for item in calibrated])) * 100.0,
        "effective_between_seed_sd_task1_pp": calibrated[0][2] * 100.0,
        "effective_between_seed_sd_task2_pp": calibrated[1][2] * 100.0,
        "effective_paired_outcome_correlation_mean": total["paired_corr_sum"] / total["paired_corr_count"] if total["paired_corr_count"] else float("nan"),
        "paired_outcome_correlation_clipped_fraction": total["paired_corr_clipped"] / total["paired_corr_cases"] if total["paired_corr_cases"] else float("nan"),
        "prob_bootstrap_accept_both": total["bootstrap_accept_both"] / denom if bootstrap_resamples else float("nan"),
        "bootstrap_full_rule_type1_global_null": total["bootstrap_full_rule_global_null"] / denom if bootstrap_resamples and all(shift == 0 for shift in task_shifts) else float("nan"),
        "bootstrap_full_rule_false_acceptance_partial_null": total["bootstrap_full_rule_partial_null"] / denom if bootstrap_resamples and any(shift == 0 for shift in task_shifts) and not all(shift == 0 for shift in task_shifts) else float("nan"),
        "bootstrap_full_rule_type2_both_alternatives": total["bootstrap_full_rule_type2"] / denom if bootstrap_resamples and all(shift > 0 for shift in task_shifts) else float("nan"),
        "bootstrap_power_vs_zero_per_task": total["bootstrap_power_task"] / per_task_denom if bootstrap_resamples else float("nan"),
        "bootstrap_type2_error_vs_zero_per_alternative_task": (total["bootstrap_type2_task"] / total["alt_task_count"]) if bootstrap_resamples and total["alt_task_count"] else float("nan"),
        "bootstrap_power_both_tasks_ci_vs_zero": total["bootstrap_power_both_ci"] / denom if bootstrap_resamples else float("nan"),
        "bootstrap_type1_error_any_null_task": total["bootstrap_type1_any"] / denom if bootstrap_resamples and any(shift == 0 for shift in task_shifts) else float("nan"),
        "bootstrap_ci975_coverage_per_task": total["bootstrap_coverage_task"] / per_task_denom if bootstrap_resamples else float("nan"),
        "mean_bootstrap_ci975_width_pp": total["bootstrap_width_pp_task"] / per_task_denom if bootstrap_resamples else float("nan"),
        "t_vs_bootstrap_acceptance_disagreement": total["bootstrap_t_disagreement_both"] / denom if bootstrap_resamples else float("nan"),
    }


def default_scenarios() -> Iterable[PowerScenario]:
    """Main requested n/effect grid plus a compact sensitivity design."""
    ns = (20, 30, 40, 50, 71, 100)
    effects = (0, 1, 2, 3, 5, 7.5, 10, 15)
    for n in ns:
        for effect in effects:
            yield PowerScenario(n_seeds=n, effect_pp=effect)
    # Focused sensitivity: spread, within-quartet correlation, transfer-task
    # correlation, prevalence, and non-normal heterogeneity.
    for dist in ("normal", "student_t4", "skewed"):
        for sd in (3.0, 8.0):
            for rho in (0.0, 0.7):
                for task_rho in (0.0, 0.5):
                    for prevalence in (0.005, 0.20):
                        for n in (30, 71):
                            for effect in (0.0, 3.0, 5.0, 10.0):
                                yield PowerScenario(
                                    n_seeds=n,
                                    effect_pp=effect,
                                    between_seed_sd_pp=sd,
                                    paired_outcome_correlation=rho,
                                    transfer_task_correlation=task_rho,
                                    near_risk=prevalence,
                                    seed_distribution=dist,
                                )
    # Explicit conjunction behavior when exactly one transfer task is null.
    # Include both task orientations to expose asymmetry in task ordering.
    for n in (30, 71):
        for effects in ((0.0, 5.0), (5.0, 0.0)):
            yield PowerScenario(
                n_seeds=n,
                effect_pp=effects[0],
                effect_task2_pp=effects[1],
                between_seed_sd_pp=5.0,
                paired_outcome_correlation=0.5,
            )


def simulate_zero_event_control(*, simulations: int = 5000, n_seeds: int = 30, seed: int = 713451) -> dict[str, float | int | str]:
    """Exact all-zero endpoint control for sparse-event and undefined-rate handling."""
    result = simulate_scenario(
        PowerScenario(
            n_seeds=n_seeds,
            effect_pp=0.0,
            between_seed_sd_pp=0.0,
            paired_outcome_correlation=0.0,
            near_risk=0.0,
            schedules_per_band=144,
        ),
        simulations=simulations,
        seed=seed,
    )
    result["scenario_label"] = "exact_zero_event_control"
    return result
