"""Dynamic theme engine (constructor / driver / circuit) for the Apex Holographic Intelligence System.

* The registry (``configs/themes.yaml``) maps constructor ids to identity colours.
* :func:`resolve_theme` turns the global selection (driver, constructor, circuit, season) into a theme:
  driver -> their constructor in the selected season; circuit -> default accent + track watermark.
* Accents are contrast-corrected against the panel background: marks >= 3:1, text >= 4.5:1, so dark
  liveries (navy, burgundy) are lightened and never used as low-contrast text.
* :func:`css_vars` returns CSS custom properties applied to the app shell by a server-side callback
  (React supports ``--var`` keys in ``style``), so no custom JavaScript is needed.
"""

from __future__ import annotations

import colorsys
from functools import lru_cache
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import yaml

from apex.config import get_settings

PANEL_BG = "#101A27"


# ------------------------------------------------------------------ colour maths
def hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{int(round(max(0, min(1, c)) * 255)):02X}" for c in rgb)


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(h: str) -> float:
    r, g, b = hex_to_rgb(h)
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def ensure_contrast(h: str, bg: str = PANEL_BG, minimum: float = 3.0) -> str:
    """Lighten (HLS) a colour until it reaches ``minimum`` contrast on ``bg`` (dark UI)."""
    r, g, b = hex_to_rgb(h)
    hue, light, sat = colorsys.rgb_to_hls(r, g, b)
    out = h
    while contrast(out, bg) < minimum and light < 0.97:
        light = min(0.97, light + 0.03)
        out = rgb_to_hex(colorsys.hls_to_rgb(hue, light, sat))
    return out


def rgba(h: str, alpha: float) -> str:
    r, g, b = hex_to_rgb(h)
    return f"rgba({int(r * 255)},{int(g * 255)},{int(b * 255)},{alpha})"


# ------------------------------------------------------------------ registry
@lru_cache(maxsize=1)
def registry() -> dict[str, dict[str, str]]:
    path = get_settings().project_root / "configs" / "themes.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def team_colors(constructor_id: str | None) -> dict[str, str]:
    reg = registry()
    base = reg.get(str(constructor_id), reg["default"]) if constructor_id else reg["default"]
    return {**reg["default"], **base}


def team_accent(constructor_id: str | None) -> str:
    """Mark-safe (>= 3:1) identity colour of a constructor."""
    return ensure_contrast(team_colors(constructor_id)["primary"], minimum=3.0)


def team_text(constructor_id: str | None) -> str:
    """Text-safe (>= 4.5:1) identity colour of a constructor."""
    return ensure_contrast(team_colors(constructor_id)["primary"], minimum=4.5)


# ------------------------------------------------------------------ theme resolution
def resolve_theme(state: dict[str, Any] | None, cat: Any | None = None) -> dict[str, Any]:
    state = state or {}
    constructor = state.get("constructor_id")
    source, label = "default", "APEX"
    if state.get("focus") == "driver" and state.get("driver_id") and cat is not None:
        constructor = driver_constructor(cat, state["driver_id"], state.get("season")) or constructor
        source, label = "driver", state["driver_id"]
    elif state.get("focus") == "constructor" and constructor:
        source, label = "constructor", constructor
    elif state.get("focus") == "circuit":
        constructor, source, label = None, "circuit", state.get("circuit_id") or ""
    elif state.get("focus") != "constructor":
        constructor = None
    cols = team_colors(constructor)
    accent = ensure_contrast(cols["primary"], minimum=3.0)
    accent2 = ensure_contrast(cols["secondary"], minimum=3.0)
    return {"source": source, "label": label, "constructor_id": constructor, "accent": accent, "accent_2": accent2,
            "accent_text": ensure_contrast(cols["primary"], minimum=4.5), "monogram": cols.get("monogram", "AX")}


def driver_constructor(cat: Any, driver_id: str, season: int | None = None) -> str | None:
    res = cat.results()
    r = res[res["driver_id"] == driver_id]
    if r.empty:
        return None
    if season is not None and (r["season"] == season).any():
        r = r[r["season"] == season]
    return str(r.sort_values(["season", "round"]).iloc[-1]["constructor_id"])


def css_vars(theme: dict[str, Any], watermark: str | None = None) -> dict[str, str]:
    a = theme["accent"]
    out = {"--accent": a, "--accent-2": theme["accent_2"], "--accent-text": theme["accent_text"],
           "--accent-soft": rgba(a, 0.10), "--accent-line": rgba(a, 0.45), "--accent-glow": rgba(a, 0.28)}
    if watermark:
        out["--watermark"] = f'url("{watermark}")'
    else:
        out["--watermark"] = "none"
    return out


# ------------------------------------------------------------------ circuit geometry
def circuit_xy(cat: Any, circuit_id: str) -> pd.DataFrame:
    """Track outline (MultiViewer layout) or, if missing, the marshal-sector polygon. Empty if neither."""
    if cat.wh.has("circuit_layouts"):
        lay = cat.table("circuit_layouts")
        lay = lay[lay["circuit_key"] == circuit_id]
        if not lay.empty:
            return lay.sort_values("idx")[["x", "y"]].reset_index(drop=True)
    ms = cat.circuit_corners(circuit_id, "marshal_sector")
    if not ms.empty:
        return ms.sort_values("number")[["x", "y"]].reset_index(drop=True)
    # synthetic dataset: use the generated corner + marshal geometry if present
    return pd.DataFrame(columns=["x", "y"])


def track_length_m(xy: pd.DataFrame, decimetres: bool = True) -> float | None:
    """Polyline length of the circuit outline. MultiViewer / timing-feed coordinates are decimetres; the synthetic
    generator writes metres (``decimetres=False``)."""
    if len(xy) < 20:
        return None
    d = np.hypot(np.diff(xy["x"].to_numpy(float)), np.diff(xy["y"].to_numpy(float))).sum()
    return float(d / 10.0) if decimetres else float(d)


@lru_cache(maxsize=64)
def _watermark_cached(key: str, pts: tuple[tuple[float, float], ...], color: str) -> str:
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = (x1 - x0) or 1, (y1 - y0) or 1
    s = 1000 / max(w, h)
    path = " ".join(f"{(x - x0) * s:.1f},{(y1 - y) * s:.1f}" for x, y in zip(xs, ys, strict=False))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-40 -40 {w * s + 80:.0f} {h * s + 80:.0f}">'
           f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="14" stroke-linejoin="round" '
           f'stroke-opacity="0.9"/></svg>')
    return "data:image/svg+xml;utf8," + quote(svg)


def circuit_watermark(cat: Any, circuit_id: str | None, color: str = "#00E5FF") -> str | None:
    """SVG data URI of the circuit outline used as a subtle background visual."""
    if not circuit_id:
        return None
    xy = circuit_xy(cat, circuit_id)
    if len(xy) < 8:
        return None
    step = max(1, len(xy) // 400)
    pts = tuple((float(x), float(y)) for x, y in xy.iloc[::step].to_numpy())
    return _watermark_cached(f"{circuit_id}:{color}", pts + (pts[0],), color)
