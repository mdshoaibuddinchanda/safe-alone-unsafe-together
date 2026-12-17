# Safe Alone, Unsafe Together

![Safe Alone, Unsafe Together — reinforcement learning safety evaluation](assets/banner.svg)

Code for an exploratory study of compound disturbances in simulated reinforcement
learning control. Matched four-arm evaluations measure failures observed only
under the combined disturbance. The calibration did not justify the planned
production study. Predictions and recovery features were explored after calibration
and lack independent confirmation. No real-world safety guarantee is implied.

## Setup and inexpensive checks

Use Python 3.12 and uv. Windows PowerShell commands are shown from the repository
root. Linux and macOS native simulator installation can require system libraries.
The lockfile pins dependencies. Box2D installation may require a C++ toolchain
on platforms without a compatible wheel.

```powershell
uv sync --frozen --extra dev --extra analysis
uv run --no-sync python scripts/quick_check.py
uv run --no-sync python -m pytest -q
uv run --no-sync python -m compileall -q src scripts
uv run --no-sync python scripts/run_calibration.py --help
```

These commands do not train policies. The included manifest contains 504 input
rows, of which 84 are calibration fits and 420 were planned but never run.
The production runner is disabled. Generated outputs are ignored.

## Calibration regeneration

Full regeneration is expensive and creates outputs. It requires an explicit
authorization flag. The completed historical run used CPU execution and about
9,043,968 training transitions. Hardware and simulator versions can affect
numerical reproducibility. The following is an opt-in command for a new run:

```powershell
New-Item -ItemType Directory -Force outputs/calibration/new-calibration
uv run --no-sync python scripts/run_calibration.py --run-id new-calibration --authorize-calibration
```

The supervisor runs training, four-arm evaluation and finalization. Outputs
are under `outputs/calibration/<run-id>`. To inspect a single task or the
separate evaluation interface, use `scripts/run_fit.py --help` and
`scripts/evaluate_calibration_fit.py --help`. Existing trained checkpoints
are required for evaluation. The frozen production schedule is retained as
input provenance only.

## Analysis and evidence

The completed evidence is retained separately and is not included in this
code-only release. For historical replay, copy the complete run into
`outputs/calibration/<run-id>/` in a disposable checkout. Preserve the original
run ID for the scientific scripts, which use the historical ID by default.
The finalizer additionally expects the historical
`reports/METRIC_COMPLETENESS_FINAL.csv` and the run's
`resource_summary.json`. Obtain these from the evidence custodian before
running it. `scripts/finalize_calibration.py --run-id <run-id>` reconstructs
calibration summaries from a run directory. The
scientific analysis scripts in `scripts/` read the calibration run and produce
reports under `reports/`. The redesign and generalization scripts operate on
the retained intermediate landmark and prediction artifacts under
`outputs/research_redesign/` and `outputs/generalization_audit/`. Inspect their
module-level input paths before running them and preserve a copy of evidence
because some scripts write their outputs in place. The original metric audit
and environment/resource reports are evidence inputs, and cannot be recreated
from source alone.

Reading retained evidence does not retrain RL policies. Supervised predictor
reconstruction can fit statistical models. Evidence replay and fresh training
are different reproducibility checks. No public evidence archive or DOI is
asserted here.

See `LICENSE_STATUS.md` for the unresolved source licensing decision.
