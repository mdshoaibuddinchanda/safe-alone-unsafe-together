"""Frozen benchmark definitions and Gymnasium-compatible task wrappers."""

from .tracks import TRACKS, TrackSpec, TrackEnvironment, make_track

__all__ = ["TRACKS", "TrackSpec", "TrackEnvironment", "make_track"]
