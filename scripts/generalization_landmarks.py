"""Extract pre-B disturbance-end snapshots from immutable calibration shards."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from redesign_landmarks import RUN, ANGLES, WIDTH

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/generalization_audit"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((RUN / "evaluation").rglob("quartets.jsonl")):
        records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        targets = sorted(
            {r["schedule"]["onset_A"] + r["schedule"]["duration"] - 1 for r in records}
        )
        if not targets:
            continue
        table = pq.read_table(
            path.with_name("trajectories.parquet"), columns=["job_id", "arm", "t", "state_after"]
        )
        mask = pc.and_(
            pc.is_in(table["t"], value_set=pa.array(targets, type=pa.int32())),
            pc.is_in(table["arm"], value_set=pa.array(["00", "10"])),
        )
        snap = {(v["job_id"], v["t"]): v["state_after"] for v in table.filter(mask).to_pylist()}
        for r in records:
            s, task = r["schedule"], r["task"]
            t = s["onset_A"] + s["duration"] - 1
            c = snap.get((r["logical_id"] + "-00", t))
            p = snap.get((r["logical_id"] + "-10", t))
            d = np.full(WIDTH, np.nan)
            if c is not None and p is not None:
                v = np.asarray(p) - np.asarray(c)
                for j in ANGLES[task["track"]]:
                    v[j] = (v[j] + np.pi) % (2 * np.pi) - np.pi
                d[: len(v)] = v
            rows.append(
                dict(
                    task=task["id"],
                    mode=s["mode"],
                    duration=s["duration"],
                    anchor=s["anchor"],
                    band=s["band"],
                    index=s["index"],
                    delta_end=d.tolist(),
                )
            )
    pq.write_table(pa.Table.from_pylist(rows), OUT / "disturbance_end.parquet", compression="zstd")
    print("Extracted", len(rows), "disturbance-end snapshots")


if __name__ == "__main__":
    main()
