"""Deterministic manifest reconstruction and baseline count checks."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class Track:
    code: str
    env_id: str
    action_kind: str
    horizon: int
    train_steps: int
    durations: tuple[int, int]


TRACKS = (
    Track("CP", "CartPole-v1", "discrete", 80, 32_768, (4, 5)),
    Track("PB", "Pendulum-v1", "binary", 80, 65_536, (2, 3)),
    Track("PC", "Pendulum-v1", "continuous", 80, 65_536, (2, 3)),
    Track("IB", "InvertedPendulum-v5", "binary", 120, 65_536, (2, 4)),
    Track("IC", "InvertedPendulum-v5", "continuous", 120, 65_536, (2, 4)),
    Track("ID", "InvertedDoublePendulum-v5", "continuous", 160, 196_608, (2, 4)),
    Track("LL", "LunarLander-v3", "discrete", 400, 262_144, (4, 8)),
)


def stable_id(*parts: object, length: int = 20) -> str:
    data = json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:length]


def training_rows() -> Iterator[tuple[str, str, str, str, str, int, int, int, int]]:
    for j, track in enumerate(TRACKS):
        alg = "DQN" if track.action_kind in {"discrete", "binary"} else "SAC"
        for algorithm in ("PPO", alg):
            for phase, n, base in (("tuneA", 3, 1_100_000), ("tuneB", 3, 1_100_000), ("main", 30, 2_100_000)):
                for rep in range(n):
                    seed = base + j * 10_000 + (0 if algorithm == "PPO" else 100) + rep
                    task_id = stable_id("v1", track.code, algorithm, phase, seed)
                    yield (task_id, phase, track.code, track.env_id, algorithm, rep, seed,
                           track.train_steps, track.horizon)


def schedule_rows(track: Track, repetition: int, *, development: bool = False) -> Iterator[dict[str, object]]:
    base_seed = 3_100_000 if development else 4_100_000
    j = [t.code for t in TRACKS].index(track.code)
    for duration in track.durations:
        for mode in ("hold", "lag1", "freeze_obs"):
            for anchor in ("A", "B"):
                for r in range(36):
                    reset = base_seed + j * 100_000 + repetition * 100 + r
                    ix = (r + repetition) % 36
                    fixed = (4, 12, 20)[(ix // 6) % 3]
                    for band, gap in (("near", 1 + ix % 6), ("far", 19 + ix % 6)):
                        onset_a = fixed if anchor == "A" else fixed + 25 + max(track.durations) - duration - gap
                        onset_b = onset_a + duration + gap
                        if onset_a <= 0 or onset_b + duration + 10 > track.horizon:
                            raise ValueError(f"Schedule exceeds horizon for {track.code}")
                        yield {
                            "track": track.code, "rep": repetition, "reset_seed": reset, "index": r,
                            "duration": duration, "mode": mode, "anchor": anchor, "band": band,
                            "gap": gap, "onset_A": onset_a, "onset_B": onset_b,
                            "horizon": track.horizon,
                        }


def baseline_counts() -> dict[str, int]:
    rows = list(training_rows())
    phase_counts = Counter(r[1] for r in rows)
    fits = len(rows)
    quartets_per_fit = 2 * 3 * 2 * 2 * 36
    episodes_per_fit = quartets_per_fit * 4 + 216
    train_steps = sum(r[7] for r in rows)
    max_eval_steps = sum(r[8] * episodes_per_fit for r in rows)
    return {
        "fits": fits,
        "calibration_fits": phase_counts["tuneA"] + phase_counts["tuneB"],
        "production_fits": phase_counts["main"],
        "training_steps": train_steps,
        "quartets": quartets_per_fit * fits,
        "logical_episodes": episodes_per_fit * fits,
        "max_eval_steps": max_eval_steps,
    }


EXPECTED_BASELINE = {
    "fits": 504, "calibration_fits": 84, "production_fits": 420,
    "training_steps": 54_263_808, "quartets": 435_456,
    "logical_episodes": 1_850_688, "max_eval_steps": 274_959_360,
}


def verify_baseline() -> dict[str, int]:
    counts = baseline_counts()
    if counts != EXPECTED_BASELINE:
        raise AssertionError(f"Baseline manifest count drift: {counts}")
    return counts


def verify_existing_training_csv(path: str | Path) -> None:
    expected = list(training_rows())
    with Path(path).open(newline="", encoding="utf-8") as stream:
        actual = list(csv.reader(stream))
    if actual[0] != "id phase track env algorithm rep train_seed steps horizon".split():
        raise ValueError("Unexpected frozen training manifest header")
    rows = [tuple([r[0], r[1], r[2], r[3], r[4], *map(int, r[5:])]) for r in actual[1:]]
    if rows != expected:
        raise ValueError("Existing manifest differs from deterministic baseline")
