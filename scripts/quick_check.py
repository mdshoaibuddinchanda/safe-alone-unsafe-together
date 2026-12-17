"""Check the frozen input manifest without training or writing outputs."""

from pathlib import Path

from rl_safety.scheduling.manifest import verify_existing_training_csv

if __name__ == "__main__":
    verify_existing_training_csv(Path(__file__).resolve().parents[1] / "manifest" / "training.csv")
    print("Frozen training manifest verified. No training started.")
