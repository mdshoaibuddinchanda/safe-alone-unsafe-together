"""Portable configuration and output locations."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "main"
OUTPUT = Path(os.environ.get("RL_SAFETY_OUTPUT", ROOT / "outputs")).resolve() / "main"
