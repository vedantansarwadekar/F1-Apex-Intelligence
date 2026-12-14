"""Mapping of Ergast/Jolpica free-text result statuses to analysis categories.

Mechanical failures, accidents (single car) and collisions (multi-car) are distinguished so that
DNF models can target different causes. Ambiguous statuses (e.g. plain "Retired") map to ``other``.
"""

from __future__ import annotations

import re

_MECHANICAL = {
    "engine", "gearbox", "transmission", "clutch", "hydraulics", "electrical", "electronics", "power unit",
    "power loss", "ers", "turbo", "brakes", "brake duct", "suspension", "wheel", "wheel nut", "wheel rim",
    "exhaust", "oil leak", "oil pressure", "water leak", "water pressure", "water pump", "fuel pressure",
    "fuel system", "fuel pump", "fuel leak", "fuel", "out of fuel", "overheating", "driveshaft", "halfshaft",
    "battery", "mechanical", "technical", "steering", "throttle", "cooling system", "radiator", "vibrations",
    "differential", "spark plugs", "pneumatics", "drivetrain", "mgu", "energy store", "rear wing",
    "front wing", "undertray", "seat", "hydraulic", "car problem", "fuel rig", "launch control", "tyre",
    "axle", "chassis", "distributor", "alternator", "injection", "ignition", "magneto", "handling",
    "refuelling", "stalled", "physical", "safety concerns", "power steering", "broken wing", "track rod",
    "crankshaft", "piston", "valve", "cv joint", "heat shield fire", "fire", "oil line", "water", "oil pump",
    "fuel injection", "electrical failure",
}
_ACCIDENT = {"accident", "spun off", "fatal accident", "spun", "crash"}
_COLLISION = {"collision", "collision damage", "damage", "debris", "puncture"}
_DSQ = {"disqualified", "excluded", "underweight"}
_DNS = {"did not start", "did not qualify", "did not prequalify", "not classified - did not start"}
_WITHDRAWN = {"withdrew", "withdrawn", "injured", "injury", "illness", "eye injury", "driver unwell"}


def categorise_status(status: str | None, position_text: str | None = None) -> str:
    """Return one of the STATUS_CATEGORIES for a result status string."""
    if not status:
        return "other"
    s = status.strip().lower()
    if s == "finished":
        return "finished"
    if s == "lapped" or re.fullmatch(r"\+\s*\d+\s+laps?", s):
        return "lapped"
    if s in _DSQ:
        return "disqualified"
    if s in _DNS:
        return "did_not_start"
    if s in _WITHDRAWN:
        return "withdrawn"
    if s in _ACCIDENT:
        return "accident"
    if s in _COLLISION:
        return "collision"
    if s in _MECHANICAL:
        return "mechanical"
    if any(k in s for k in ("engine", "gearbox", "hydraul", "electr", "power", "brake", "suspension", "leak")):
        return "mechanical"
    if "collision" in s:
        return "collision"
    if "accident" in s:
        return "accident"
    return "other"


def is_dnf(category: str, position_text: str | None = None) -> bool:
    """A DNF is a driver who started but did not finish (retired / not classified)."""
    if category in ("mechanical", "accident", "collision"):
        return True
    if category in ("finished", "lapped", "did_not_start", "withdrawn", "disqualified"):
        return False
    return (position_text or "").upper() in ("R", "N", "")


def dnf_cause(category: str) -> str:
    """Coarse retirement cause used as a DNF target: mechanical | incident | other | none."""
    if category == "mechanical":
        return "mechanical"
    if category in ("accident", "collision"):
        return "incident"
    if category == "other":
        return "other"
    return "none"
