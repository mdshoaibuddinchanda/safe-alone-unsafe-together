"""Extract pre-B predictors and quartet endpoints from immutable calibration shards."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/calibration/cal-20261214-215728-0e6f8da-9b21d202"
OUT = ROOT / "outputs/research_redesign"
ANGLES = {"CP": (2,), "PB": (0,), "PC": (0,), "IB": (1,), "IC": (1,), "ID": (1, 2), "LL": (4,)}
WIDTH = 8


def extract():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted((RUN / "evaluation").rglob("quartets.jsonl"))
    if not paths:
        raise RuntimeError("No quartet shards")
    rows, checks = (
        [],
        {
            "shards": 0,
            "quartets": 0,
            "missing_pre_b": 0,
            "prefix_mismatch": 0,
            "outcome_code_mismatch": 0,
        },
    )
    for path in paths:
        records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        checks["shards"] += 1
        if not records:
            continue
        targets = set()
        for r in records:
            s = r["schedule"]
            targets.add(s["onset_A"] - 1)
            targets.update(range(max(0, s["onset_B"] - 5), s["onset_B"]))
        targets.discard(-1)
        table = pq.read_table(
            path.with_name("trajectories.parquet"),
            columns=[
                "job_id",
                "arm",
                "t",
                "state_after",
                "state_margin",
                "terminated",
                "truncated",
                "failure",
            ],
        )
        mask = pc.and_(
            pc.is_in(table["t"], value_set=pa.array(sorted(targets), type=pa.int32())),
            pc.is_in(table["arm"], value_set=pa.array(["00", "10"])),
        )
        snapshots = {}
        for v in table.filter(mask).to_pylist():
            snapshots[(v["job_id"], v["t"])] = v
        for r in records:
            s, task = r["schedule"], r["task"]
            a, b = s["onset_A"], s["onset_B"]
            key = r["logical_id"]
            clean_a = snapshots.get((key + "-00", a - 1))
            pert_a = snapshots.get((key + "-10", a - 1))
            clean = snapshots.get((key + "-00", b - 1))
            pert = snapshots.get((key + "-10", b - 1))
            reached = bool(r["paired_metrics"]["B_reach"])
            alive = bool(
                pert
                and not (pert["terminated"] or pert["truncated"])
                and clean
                and not (clean["terminated"] or clean["truncated"])
            )
            # Reach is an outcome of the combined arm. Only A-only and clean prefixes
            # are used for features; their relationship to B_reach is audited.
            if clean_a and pert_a:
                if not np.allclose(
                    clean_a["state_after"], pert_a["state_after"], atol=1e-10, rtol=0
                ):
                    checks["prefix_mismatch"] += 1
            outcomes = r["outcomes_00_10_01_11"]
            code = sum(int(v) << (3 - i) for i, v in enumerate(outcomes))
            checks["outcome_code_mismatch"] += int(code != r["pattern_code"])
            delta = np.full((5, WIDTH), np.nan)
            cstate = np.full(WIDTH, np.nan)
            for lag in range(5):
                p = snapshots.get((key + "-10", b - 1 - lag))
                c = snapshots.get((key + "-00", b - 1 - lag))
                if p is None or c is None:
                    continue
                pv, cv = np.asarray(p["state_after"]), np.asarray(c["state_after"])
                if pv.shape != cv.shape or len(pv) > WIDTH:
                    raise ValueError("Unexpected physical state dimensions")
                d = pv - cv
                for i in ANGLES[task["track"]]:
                    d[i] = (d[i] + np.pi) % (2 * np.pi) - np.pi
                delta[lag, : len(d)] = d
                if lag == 0:
                    cstate[: len(cv)] = cv

            def margin(v):
                return v["state_margin"] if v is not None else None

            row = dict(
                track=task["track"],
                algorithm=task["algorithm"],
                phase=task["phase"],
                seed=int(task["train_seed"]),
                rep=s["rep"],
                task=task["id"],
                index=s["index"],
                mode=s["mode"],
                anchor=s["anchor"],
                band=s["band"],
                duration=s["duration"],
                gap=s["gap"],
                onset_a=a,
                onset_b=b,
                horizon=s["horizon"],
                dt=r["simulator_dt_s"],
                reached=reached,
                prefix_alive=alive,
                margin_a=margin(pert_a),
                margin_b=margin(pert),
                clean_margin_b=margin(clean),
                pre_b_observed=bool(clean and pert),
                a_exposure=max(0, min(r["trace_length_by_arm"]["10"], a + s["duration"]) - a),
                pattern=code,
                clean=int(outcomes[0]),
                a=int(outcomes[1]),
                b=int(outcomes[2]),
                both=int(outcomes[3]),
                joint=int(code == 1),
                delta=delta.ravel().tolist(),
                clean_state=cstate.tolist(),
            )
            rows.append(row)
            checks["missing_pre_b"] += int(not (clean and pert))
    checks["quartets"] = len(rows)
    if (
        checks["outcome_code_mismatch"]
        or checks["prefix_mismatch"]
        or checks["missing_pre_b"] == len(rows)
    ):
        raise ValueError(f"Prefix or outcome consistency failed: {checks}")
    pq.write_table(pa.Table.from_pylist(rows), OUT / "landmarks.parquet", compression="zstd")
    (OUT / "extraction_audit.json").write_text(json.dumps(checks, indent=2), encoding="utf8")
    print(json.dumps(checks))


if __name__ == "__main__":
    extract()
