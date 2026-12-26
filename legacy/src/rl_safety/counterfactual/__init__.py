"""Matched four-arm deterministic counterfactual evaluation."""

from .evaluator import (
    ARM_ORDER,
    CouplingMismatch,
    CouplingReport,
    EpisodeTrace,
    PolicyEvaluationOutput,
    StepRecord,
    run_episode,
    run_quartet,
    validate_prefix_coupling,
)

__all__ = [
    "ARM_ORDER",
    "CouplingMismatch",
    "CouplingReport",
    "EpisodeTrace",
    "PolicyEvaluationOutput",
    "StepRecord",
    "run_episode",
    "run_quartet",
    "validate_prefix_coupling",
]
