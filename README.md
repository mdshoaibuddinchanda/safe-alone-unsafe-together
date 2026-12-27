# Safe Alone, Unsafe Together

![Safe Alone, Unsafe Together](assets/banner.svg)

This repository implements a matched four-arm audit of compound failures in reinforcement learning. It includes the frozen main configuration, simulator wrappers, policy training, evaluation, reconstruction and analysis code. The study uses simulated control tasks and provides no real-world safety guarantee.

## Overview

The evaluator records safety failure and task completion in the clean, first-disturbance-only, second-disturbance-only and combined arms. It reconstructs original joint-only failures and failures restricted to successful control arms. The outputs retain scheduled and eligible denominators, exposure, recovery and coupling comparisons.

## Experimental design

The main protocol covers Lunar Lander with wind off and on, and a pendulum with indexed actuator noise. The two wind settings share one environment family. Each of nine track-budget groups has 30 independently trained PPO policies. The 48 schedule cells, 12 reset blocks and four couplings produce 622,080 scheduled quartets. Historical calibration and the feasibility pilot are separate development cohorts.

## Requirements

The frozen implementation uses Python 3.12, Windows and the CPU configuration in `uv.lock`. Gymnasium, Box2D, MuJoCo and PyTorch are installed by the locked environment. A GPU is not required. The full study used 32 GB installed RAM and approximately 50.5 GB of main-result storage, including checkpoints. Allow additional space for outputs and keep at least 40 GB free. Runtime and storage vary by machine.

## Installation

```powershell
uv sync --locked --extra dev --python 3.12
uv run --locked --extra dev python study/check_config.py
```

The historical implementation has its own source snapshot and lockfile. Install it separately when reproducing those stages.

```powershell
uv sync --project legacy --locked --extra dev --python 3.12
uv run --project legacy --locked python legacy/scripts/verify_manifest.py
Push-Location legacy
try { uv run --locked --extra dev python -m pytest } finally { Pop-Location }
```

## Quick start and testing

```powershell
uv run --locked --extra dev python -m pytest
uv run --locked --extra dev python -m compileall -q src study tests
```

The tests use numerical fixtures and configuration checks. They do not launch training. The configuration check verifies the frozen protocol, source hashes, seed separation and schedule dimensions.

## Running experiments

The following commands initiate expensive work. Run them only with authorization and sufficient resources. The parallel supervisor uses six slots, a Windows execution lock and verified checkpoints.

```powershell
uv run --locked python study/parallel_supervisor.py --authorize-main
```

Restart the same command after an interruption. The supervisor validates existing results and resumes only verified checkpoints. Attempt and resource limits remain in force. Do not run multiple supervisors on the same output directory. The default output root is `outputs/`. Set `RL_SAFETY_OUTPUT` to an absolute alternative root if needed. A sequential supervisor is also available at `study/main_supervisor.py` with the same authorization flag.

Historical calibration and the 24-fit feasibility pilot use the separate legacy environment. Create an isolated calibration run directory before launching the calibration supervisor.

```powershell
New-Item -ItemType Directory -Force outputs/calibration/historical
uv run --project legacy --locked python legacy/scripts/run_calibration.py --run-id historical --authorize-calibration
uv run --project legacy --locked python legacy/scripts/run_revision_pilot.py --authorize
```

These commands reproduce the historical procedures with their own locked implementation. They are not needed to inspect the main study. The legacy production path is disabled.

## Evaluation and analysis

The main supervisor performs training and the frozen four-arm evaluations. After a complete run, reconstruct the tables from locally generated records.

```powershell
uv run --locked python study/analyze_main.py
uv run --locked python study/audit_evidence.py
uv run --locked python study/scientific_summary.py
uv run --locked python study/reconstruct.py
uv run --locked python study/analysis_extensions.py
uv run --locked python study/secondary_analysis.py
uv run --locked python study/resources.py
uv run --locked python study/prepare_figures.py
```

The deep audit reads and checks the trajectory shards. It can take substantial time and disk I/O. The analyses read only generated evidence and write derived tables under `outputs/main/tables/` and `outputs/main/audit/`.

```powershell
uv sync --project tools/figures --locked --python 3.12
uv run --project tools/figures --locked python study/figures.py
uv run --project tools/figures --locked python study/supp_figures.py
```

Figure generation reads the derived tables. The preparation command extracts the illustrative trajectory from the generated shards.

The marginal-bound tables use the shared-stream rows of the policy-cell file.
They report pooled and policy-cell-weighted identification limits, observed
events, signed factorial contrasts and violations. These descriptive plug-in
bounds are not confidence intervals. After running analyze_main.py:

    uv run --locked python study/build_marginal_tables.py --input outputs/main/analysis/policy_cell_metrics.csv --out outputs/main/tables/marginal --tex outputs/main/tables/marginal/bounds_tables.tex

This also produces policy, condition, policy-by-condition and grouped CSV
tables. It requires complete valid cells and does not run a simulator.

## Data generation and outputs

The simulator generates the trajectories. No external research dataset is required. The repository excludes trained policies, checkpoints, trajectory shards, result tables and logs. Main outputs are grouped under `outputs/main/` with `fits/`, `analysis/`, `audit/`, `tables/` and execution journals. Legacy outputs also reside under `outputs/`.

## Reproducibility

The original frozen protocol and manifest retain their recorded hashes and historical status. Source snapshot hashes are checked before execution. Training seeds are listed in the manifest, while reset blocks and coupling rules are defined in the evaluation code and configuration. Checkpoints are written atomically and verified before recovery. A different simulator build or platform can affect numerical reproducibility.

## License

The project code is distributed under the MIT license in `LICENSE`. Third-party dependencies retain their own licenses.
