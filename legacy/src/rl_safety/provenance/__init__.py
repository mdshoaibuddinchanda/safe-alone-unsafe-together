"""Run identity and provenance capture."""
from .git import collect_git_provenance

__all__ = ["collect_git_provenance"]
