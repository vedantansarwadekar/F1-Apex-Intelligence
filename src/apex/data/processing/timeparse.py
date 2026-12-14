"""Parsing helpers for lap-time strings."""

from __future__ import annotations

import math


def laptime_to_seconds(value: str | float | None) -> float:
    """Parse ``"1:29.708"`` / ``"89.708"`` / ``"1:02:03.123"`` into seconds. Returns NaN if invalid."""
    if value is None:
        return math.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return math.nan
    try:
        parts = text.split(":")
        total = 0.0
        for p in parts:
            total = total * 60 + float(p)
        return total
    except ValueError:
        return math.nan
