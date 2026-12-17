from __future__ import annotations

import pytest

from rl_safety.metrics.aggregate import SeedBlock, aggregate_seed_blocks


def test_seed_block_aggregate_reconstructs_counts_and_descriptive_statistics():
    blocks = [
        SeedBlock("s1", -0.2, "p1", raw_return=8.0, clean_return=10.0),
        SeedBlock("s2", -0.1, "p2", raw_return=9.0, clean_return=10.0),
        SeedBlock("s3", 0.0, "p3", raw_return=10.0, clean_return=10.0),
        SeedBlock("s4", 0.1, "p4", raw_return=11.0, clean_return=10.0),
        SeedBlock("s5", 0.2, "p5", raw_return=12.0, clean_return=10.0, truncated=True),
        SeedBlock("s6", None, "p6", status="failed", censored=True),
        SeedBlock("s7", float("nan"), "p7", status="excluded"),
    ]
    summary = aggregate_seed_blocks(
        blocks, n_planned=8, bootstrap_seed=91, bootstrap_draws=1000,
        cell_effects={"near": [-0.1, 0.1], "far": [-0.2, 0.0]},
        sensitivity_effects=[-0.05, 0.02, 0.08],
    )
    assert summary["n_planned"] == 8
    assert summary["n_completed"] == 5
    assert summary["n_failed"] == 1
    assert summary["n_excluded"] == 1
    assert summary["n_missing"] == 2
    assert summary["n_nonfinite"] == 1
    assert summary["n_truncated"] == 1
    assert summary["n_censored"] == 1
    assert summary["n_effective_seeds"] == 5
    assert summary["n_unique_policies"] == 7
    assert summary["mean"] == pytest.approx(0.0)
    assert summary["sd"] == pytest.approx(0.158113883)
    assert summary["median"] == 0.0
    assert summary["iqr"] == pytest.approx(0.2)
    assert summary["cvar10"] == pytest.approx(-0.2)
    assert summary["win_tie_loss"] == {"win": 2, "tie": 1, "loss": 2}
    assert summary["probability_improvement"] == pytest.approx(0.4)
    assert summary["ci_low"] is None and summary["ci_high"] is None
    assert summary["bootstrap_ci_low"] is None and summary["bootstrap_ci_high"] is None
    assert summary["bootstrap_seed"] is None
    assert "requires all planned" in summary["missing_reason"]["ci_low"]
    assert "suppressed" in summary["missing_reason"]["bootstrap_ci_low"]
    assert summary["effect_pp"] == pytest.approx(0.0)
    assert summary["raw_return"] == pytest.approx(10.0)
    assert summary["retention_fraction"] == pytest.approx(1.0)
    assert summary["worst_cell"] == {"cell": "far", "effect": -0.1}
    assert summary["sensitivity_floor"] == -0.05
    assert summary["sensitivity_ceiling"] == 0.08
    assert "iid_bounded_seed_blocks_candidate" in summary["ci_method"]


def test_seed_block_aggregate_direction_and_zero_denominator_are_explicit():
    blocks = [
        SeedBlock("s1", 0.1, raw_return=1.0, clean_return=0.0),
        SeedBlock("s2", -0.2, raw_return=0.5, clean_return=0.0),
    ]
    summary = aggregate_seed_blocks(blocks, direction="lower", probability_scale=False,
                                    bootstrap_draws=100)
    assert summary["mean"] == pytest.approx(-0.05)
    assert summary["cvar10"] == pytest.approx(0.1)
    assert summary["cvar10_tail"] == "highest 10%"
    assert summary["win_tie_loss"] == {"win": 1, "tie": 0, "loss": 1}
    assert summary["retention_fraction"] is None
    assert "not positive" in summary["missing_reason"]["retention_fraction"]
    assert summary["effect_pp"] is None
    assert "not on a probability scale" in summary["missing_reason"]["effect_pp"]


def test_primary_inference_requires_a_complete_seed_block_sample_and_records_methods():
    blocks = [SeedBlock("s1", 0.04), SeedBlock("s2", 0.04), SeedBlock("s3", 0.04)]
    summary = aggregate_seed_blocks(blocks, bootstrap_seed=11, bootstrap_draws=100)
    assert summary["ci_low"] < 0.04 < summary["ci_high"]
    assert summary["bootstrap_seed"] == 11
    assert summary["p_method"] == "one_sided_hoeffding_bounded_seed_blocks"

    excluded = [SeedBlock("s1", 0.04), SeedBlock("s2", -0.96, status="excluded")]
    incomplete = aggregate_seed_blocks(excluded, n_planned=2, bootstrap_draws=100)
    assert incomplete["ci_low"] is None
    assert incomplete["p_raw"] is None


def test_aggregate_rejects_infinite_bounds_and_invalid_cells():
    with pytest.raises(ValueError, match="bounds must be finite"):
        aggregate_seed_blocks([SeedBlock("s1", 0.1)], bounds=(-1.0, float("inf")))
    with pytest.raises(ValueError, match="cell effects"):
        aggregate_seed_blocks([SeedBlock("s1", 0.1)], cell_effects={"x": [float("nan")]})


def test_excluded_returns_cannot_contaminate_raw_return_or_retention():
    summary = aggregate_seed_blocks([
        SeedBlock("s1", 0.1, "p1", raw_return=1.0, clean_return=2.0),
        SeedBlock("s2", 0.9, "p2", status="excluded", raw_return=100.0, clean_return=200.0),
    ], bootstrap_draws=100)
    assert summary["n_effective_seeds"] == 1
    assert summary["raw_return"] == 1.0
    assert summary["retention_fraction"] == 0.5
    assert summary["ci_low"] is None


def test_raw_return_remains_available_when_clean_return_is_missing():
    summary = aggregate_seed_blocks([
        SeedBlock("s1", 0.1, raw_return=5.0, clean_return=None),
        SeedBlock("s2", 0.2, raw_return=7.0, clean_return=None),
    ], bootstrap_draws=100)
    assert summary["raw_return"] == 6.0
    assert summary["retention_fraction"] is None
    assert "cover 0 of 2" in summary["missing_reason"]["retention_fraction"]


def test_negative_clean_mean_does_not_produce_misleading_relative_retention():
    summary = aggregate_seed_blocks([
        SeedBlock("s1", 0.1, raw_return=-200.0, clean_return=-100.0),
        SeedBlock("s2", 0.2, raw_return=-200.0, clean_return=-100.0),
    ], bootstrap_draws=100)
    assert summary["retention_fraction"] is None
    assert "not positive" in summary["missing_reason"]["retention_fraction"]


def test_outcome_dependent_exclusion_suppresses_planned_estimand_inference():
    blocks = [SeedBlock(f"good-{i}", 0.04) for i in range(144)]
    blocks += [SeedBlock(f"excluded-{i}", -0.96, status="excluded") for i in range(6)]
    summary = aggregate_seed_blocks(blocks, n_planned=150, bootstrap_draws=100)
    assert summary["mean"] == pytest.approx(0.04)  # complete-case descriptive mean
    assert summary["complete_case_descriptive_only"] is True
    assert summary["ci_low"] is None
    assert summary["p_raw"] is None


def test_single_effective_seed_null_dispersion_has_field_specific_reasons():
    summary = aggregate_seed_blocks([SeedBlock("only", 0.2)], bootstrap_draws=100)
    assert summary["sd"] is None
    assert summary["se"] is None
    assert "two effective" in summary["missing_reason"]["sd"]
    assert "two effective" in summary["missing_reason"]["se"]


def test_seed_block_aggregate_rejects_duplicate_pseudoreplicated_seed_ids():
    with pytest.raises(ValueError, match="seed_id must be unique"):
        aggregate_seed_blocks([SeedBlock("same", 0.1), SeedBlock("same", 0.2)],
                              bootstrap_draws=100)
