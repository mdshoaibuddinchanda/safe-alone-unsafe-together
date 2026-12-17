"""Independently check grouping, source prefixes and prediction alignment."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from redesign_landmarks import RUN, ANGLES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/generalization_audit"


def snapshot(rows, logical_id, a, b, duration, track):
    """Independent prefix-only reconstruction from retained transition rows."""
    prefix = {
        (r["arm"], r["t"]): r
        for r in rows
        if r["job_id"] in (logical_id + "-00", logical_id + "-10") and r["t"] < b
    }
    prefix = {("00" if r["job_id"].endswith("-00") else "10", r["t"]): r for r in prefix.values()}

    def diff(t):
        if ("00", t) not in prefix or ("10", t) not in prefix:
            return None
        x = np.array(prefix["10", t]["state_after"]) - np.array(prefix["00", t]["state_after"])
        for j in ANGLES[track]:
            x[j] = (x[j] + np.pi) % (2 * np.pi) - np.pi
        return x

    count = sum(bool(prefix["10", t]["event_a_active"]) for t in range(a, b) if ("10", t) in prefix)
    return diff(a + duration - 1), diff(b - 1), count


def main():
    land = pq.read_table(ROOT / "outputs/research_redesign/landmarks.parquet").to_pydict()
    ends = pq.read_table(DATA / "disturbance_end.parquet").to_pydict()
    lookup = {}
    for i in range(len(land["joint"])):
        key = tuple(land[k][i] for k in ("task", "mode", "duration", "anchor", "band", "index"))
        assert key not in lookup
        lookup[key] = i
    reset_rep, seed_rep, sampled = defaultdict(set), defaultdict(set), set()
    checked = shards = 0
    for p in sorted((RUN / "evaluation").rglob("quartets.jsonl")):
        records = [json.loads(line) for line in p.read_text(encoding="utf8").splitlines()]
        for r in records:
            reset_rep[r["schedule"]["reset_seed"]].add(r["schedule"]["rep"])
            seed_rep[r["task"]["train_seed"]].add(r["schedule"]["rep"])
        track = records[0]["task"]["track"]
        if track in sampled:
            continue
        sampled.add(track)
        shards += 1
        rows = pq.read_table(
            p.with_name("trajectories.parquet"),
            columns=["job_id", "arm", "t", "state_after", "event_a_active"],
        ).to_pylist()
        for r in records:
            s = r["schedule"]
            a, b, duration = s["onset_A"], s["onset_B"], s["duration"]
            key = (r["task"]["id"], s["mode"], duration, s["anchor"], s["band"], s["index"])
            i = lookup[key]
            end, pre, count = snapshot(rows, r["logical_id"], a, b, duration, track)
            assert count == land["a_exposure"][i]
            for expected, actual in ((end, ends["delta_end"][i]), (pre, land["delta"][i][:8])):
                actual = np.asarray(actual, dtype=float)
                if expected is None:
                    assert not np.isfinite(actual).any()
                else:
                    assert np.allclose(expected, actual[: len(expected)], atol=1e-10, rtol=0)
            # Suffix values are deliberately altered and must not affect the prefix.
            changed = (
                [
                    dict(v, state_after=[999.0] * len(v["state_after"]), event_a_active=True)
                    if v["t"] >= b and v["job_id"].startswith(r["logical_id"] + "-")
                    else v
                    for v in rows
                ]
                if checked < 3
                else None
            )
            if changed is not None:
                e2, p2, c2 = snapshot(changed, r["logical_id"], a, b, duration, track)
                assert c2 == count
                assert (end is None and e2 is None) or np.array_equal(end, e2)
                assert (pre is None and p2 is None) or np.array_equal(pre, p2)
            checked += 1
    assert all(len(v) == 1 for v in reset_rep.values())
    assert all(len(v) == 1 for v in seed_rep.values())
    assert len(sampled) == 7
    for pop in ("landmark_alive", "scheduled"):
        p = pq.read_table(
            DATA / (pop + "_predictions.parquet"),
            columns=["population", "scheme", "row_id", "outcome"],
        ).to_pydict()
        for scheme in ("rep", "family"):
            ids = [i for i, s in zip(p["row_id"], p["scheme"]) if s == scheme]
            expected = [
                i
                for i in range(len(land["joint"]))
                if pop == "scheduled" or land["prefix_alive"][i]
            ]
            assert ids == expected
            y = [v for v, s in zip(p["outcome"], p["scheme"]) if s == scheme]
            assert y == [land["joint"][i] for i in ids]
    print(
        f"PASS {len(reset_rep)} reset groups, {len(seed_rep)} training seeds, "
        f"{shards} source shards, {checked} prefix/exposure checks and prediction alignment"
    )


if __name__ == "__main__":
    main()
