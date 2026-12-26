import csv
from pathlib import Path

from rl_safety.scheduling.manifest import verify_existing_training_csv


def test_frozen_manifest():
    root = Path(__file__).resolve().parents[1]
    verify_existing_training_csv(root / "manifest" / "training.csv")
    with (root / "manifest" / "training.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 504
    assert sum(row["phase"] in {"tuneA", "tuneB"} for row in rows) == 84
