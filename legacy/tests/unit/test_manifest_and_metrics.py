from __future__ import annotations

import csv

import numpy as np

from rl_safety.metrics import measure_quartets
from rl_safety.scheduling.manifest import EXPECTED_BASELINE, baseline_counts, verify_existing_training_csv


def test_frozen_manifest_count_contract():
    assert baseline_counts() == EXPECTED_BASELINE
    verify_existing_training_csv("manifest/training.csv")


def test_quartet_primary_patterns_and_degenerate_support():
    outcomes = np.asarray([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 1]], dtype=np.uint8)
    result = measure_quartets(outcomes)
    assert result.joint_only_count == 1
    assert result.joint_only_rate == 0.25
    assert result.conditional_joint_only_rate == 0.5
    assert sum(result.pattern_counts) == 4
    assert result.signed_interaction == 0.5
    assert result.excess_over_single_union == 0.5

    no_support = measure_quartets(np.asarray([[1, 0, 0, 1], [1, 1, 0, 1]], dtype=np.uint8))
    assert no_support.eligible_joint_only_denominator == 0
    assert no_support.conditional_joint_only_rate is None


def test_original_manifest_file_header_is_readable():
    with open("manifest/training.csv", newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    assert len(rows) == EXPECTED_BASELINE["fits"] + 1
