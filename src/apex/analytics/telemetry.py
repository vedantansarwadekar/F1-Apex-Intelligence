"""Telemetry analytics.

Measured channels (as published in the F1 live-timing car/position feeds via FastF1): speed, throttle, brake
(on/off), gear, RPM, DRS, X/Y position, session time.
Derived quantities computed here: distance (integrated from speed by FastF1), delta time, longitudinal
acceleration, braking points, apex/entry/exit speeds, throttle re-application points, mini-sector dominance.

Limitations: brake is a boolean flag (no pressure), sample rate is ~4-5 Hz for car data, and there are no tyre
force, suspension, steering or aerodynamic load channels - so this is *not* a vehicle-dynamics reconstruction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CHANNEL_INFO = {
    "speed": ("km/h", "measured"), "throttle": ("%", "measured"), "brake": ("on/off", "measured"),
    "gear": ("-", "measured"), "rpm": ("rpm", "measured"), "drs": ("code", "measured"),
    "distance": ("m", "derived"), "delta_time": ("s", "derived"), "acceleration": ("m/s²", "derived"),
}


def fastest_lap(laps: pd.DataFrame, driver_code: str) -> int | None:
    d = laps[(laps["driver_code"] == driver_code) & laps["lap_time_s"].notna()]
    if "deleted" in d:
        d = d[~d["deleted"].eq(True)]
    if d.empty:
        return None
    return int(d.loc[d["lap_time_s"].idxmin(), "lap_number"])


def prepare_lap(tel: pd.DataFrame) -> pd.DataFrame:
    """Sort, de-duplicate distance and add derived acceleration for one lap of telemetry."""
    t = tel.sort_values("distance").drop_duplicates("distance").reset_index(drop=True).copy()
    t["distance"] = t["distance"] - t["distance"].iloc[0]
    v = t["speed"].to_numpy(dtype=float) / 3.6
    dt = np.gradient(t["time_s"].to_numpy(dtype=float))
    dt[dt == 0] = np.nan
    t["acceleration"] = np.gradient(v) / dt
    t["brake"] = t["brake"].astype(bool)
    return t


def resample(tel: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    out = {"distance": grid}
    d = tel["distance"].to_numpy(dtype=float)
    for ch in ("time_s", "speed", "throttle", "rpm", "x", "y", "acceleration"):
        if ch in tel:
            out[ch] = np.interp(grid, d, tel[ch].to_numpy(dtype=float))
    for ch in ("gear", "drs", "brake"):
        if ch in tel:
            idx = np.clip(np.searchsorted(d, grid), 0, len(d) - 1)
            out[ch] = tel[ch].to_numpy()[idx]
    return pd.DataFrame(out)


def compare_laps(tel_a: pd.DataFrame, tel_b: pd.DataFrame, step_m: float = 5.0) -> pd.DataFrame:
    """Resample two laps on a common distance grid and compute delta = t_B(d) - t_A(d) (positive: B slower)."""
    a, b = prepare_lap(tel_a), prepare_lap(tel_b)
    length = min(a["distance"].max(), b["distance"].max())
    grid = np.arange(0, length, step_m)
    ra, rb = resample(a, grid), resample(b, grid)
    out = pd.DataFrame({"distance": grid})
    for ch in ("speed", "throttle", "brake", "gear", "rpm", "drs", "time_s", "x", "y", "acceleration"):
        if ch in ra:
            out[f"{ch}_a"] = ra[ch]
            out[f"{ch}_b"] = rb[ch]
    out["delta_time"] = (rb["time_s"] - rb["time_s"].iloc[0]) - (ra["time_s"] - ra["time_s"].iloc[0])
    return out


def corner_metrics(tel: pd.DataFrame, corners: pd.DataFrame, before_m: float = 200.0,
                   after_m: float = 120.0) -> pd.DataFrame:
    """Entry/apex/exit speeds, braking point and throttle re-application per corner for one lap."""
    t = prepare_lap(tel)
    d = t["distance"].to_numpy(dtype=float)
    lap_len = d.max()
    rows = []
    cs = corners.sort_values("distance").reset_index(drop=True)
    dists = cs["distance"].to_numpy(dtype=float)
    for k, c in enumerate(cs.itertuples()):
        cd = float(c.distance)
        if np.isnan(cd) or cd > lap_len:
            continue
        # shrink the window between close corners (chicanes) so each corner gets its own apex
        gap_prev = cd - dists[k - 1] if k > 0 else np.inf
        gap_next = dists[k + 1] - cd if k + 1 < len(dists) else np.inf
        before_m_k = min(before_m, max(30.0, 0.5 * gap_prev))
        after_m_k = min(after_m, max(30.0, 0.5 * gap_next))
        win = (d >= cd - before_m_k) & (d <= cd + after_m_k)
        if win.sum() < 3:
            continue
        w = t[win]
        apex_i = w["speed"].idxmin()
        apex = t.loc[apex_i]
        pre = t[(d >= cd - before_m_k) & (d <= apex["distance"])]
        brake_on = pre[pre["brake"]]
        braking_point = float(brake_on["distance"].iloc[0]) if not brake_on.empty else np.nan
        post = t[(d >= apex["distance"]) & (d <= cd + after_m_k)]
        full = post[post["throttle"] >= 95]
        throttle_point = float(full["distance"].iloc[0]) if not full.empty else np.nan
        rows.append({
            "corner": f"T{int(c.number)}{getattr(c, 'letter', '') or ''}", "corner_distance": cd,
            "entry_speed": float(np.interp(cd - before_m_k, d, t["speed"])),
            "apex_speed": float(apex["speed"]), "apex_distance": float(apex["distance"]),
            "exit_speed": float(np.interp(min(cd + after_m_k, lap_len), d, t["speed"])),
            "braking_point": braking_point,
            "braking_distance_to_apex": float(apex["distance"] - braking_point) if not np.isnan(braking_point) else np.nan,
            "throttle_reapply": throttle_point,
            "min_gear": int(w["gear"].min()) if "gear" in w else None,
            "time_in_window": float(np.interp(min(cd + after_m_k, lap_len), d, t["time_s"]) -
                                    np.interp(max(cd - before_m_k, 0), d, t["time_s"])),
        })
    return pd.DataFrame(rows)


def corner_comparison(tel_a: pd.DataFrame, tel_b: pd.DataFrame, corners: pd.DataFrame) -> pd.DataFrame:
    """Per-corner metrics for both drivers and the time gained/lost by B relative to A in each corner window."""
    ma, mb = corner_metrics(tel_a, corners), corner_metrics(tel_b, corners)
    if ma.empty or mb.empty:
        return pd.DataFrame()
    m = ma.merge(mb, on=["corner", "corner_distance"], suffixes=("_a", "_b"))
    m["time_delta_b_minus_a"] = m["time_in_window_b"] - m["time_in_window_a"]
    m["apex_speed_delta"] = m["apex_speed_b"] - m["apex_speed_a"]
    m["braking_point_delta_m"] = m["braking_point_b"] - m["braking_point_a"]  # >0: B brakes later
    return m


def minisector_dominance(cmp: pd.DataFrame, n_sectors: int = 25) -> pd.DataFrame:
    """Split the lap into equal-distance mini-sectors; report which driver was faster in each."""
    edges = np.linspace(cmp["distance"].min(), cmp["distance"].max(), n_sectors + 1)
    rows = []
    for k in range(n_sectors):
        seg = cmp[(cmp["distance"] >= edges[k]) & (cmp["distance"] <= edges[k + 1])]
        if len(seg) < 2:
            continue
        ta = seg["time_s_a"].iloc[-1] - seg["time_s_a"].iloc[0]
        tb = seg["time_s_b"].iloc[-1] - seg["time_s_b"].iloc[0]
        rows.append({"sector": k + 1, "start_m": edges[k], "end_m": edges[k + 1], "time_a": ta, "time_b": tb,
                     "faster": "A" if ta < tb else "B", "margin_s": abs(ta - tb)})
    return pd.DataFrame(rows)


def section_comparison(cmp: pd.DataFrame, start_m: float, end_m: float) -> dict[str, Any]:
    """Compare two resampled laps (output of :func:`compare_laps`) over a distance window [start_m, end_m].

    Time in section and the B-A difference are DERIVED from integrated timing; speeds/throttle/brake/gear are the
    MEASURED channels resampled on the distance grid."""
    seg = cmp[(cmp["distance"] >= start_m) & (cmp["distance"] <= end_m)]
    if len(seg) < 2:
        return {}
    out: dict[str, Any] = {"start_m": float(seg["distance"].iloc[0]), "end_m": float(seg["distance"].iloc[-1]),
                           "length_m": float(seg["distance"].iloc[-1] - seg["distance"].iloc[0])}
    for s in ("a", "b"):
        t = seg[f"time_s_{s}"].to_numpy(dtype=float)
        dt = np.diff(t, prepend=t[0])
        tot = t[-1] - t[0]
        out[f"time_{s}"] = float(tot)
        out[f"entry_speed_{s}"] = float(seg[f"speed_{s}"].iloc[0])
        out[f"min_speed_{s}"] = float(seg[f"speed_{s}"].min())
        out[f"max_speed_{s}"] = float(seg[f"speed_{s}"].max())
        out[f"exit_speed_{s}"] = float(seg[f"speed_{s}"].iloc[-1])
        out[f"full_throttle_pct_{s}"] = float(dt[seg[f"throttle_{s}"].to_numpy(dtype=float) >= 98].sum() / tot * 100) if tot > 0 else np.nan
        out[f"braking_pct_{s}"] = float(dt[seg[f"brake_{s}"].astype(bool).to_numpy()].sum() / tot * 100) if tot > 0 else np.nan
        if f"gear_{s}" in seg:
            out[f"min_gear_{s}"] = int(np.nanmin(seg[f"gear_{s}"].astype(float)))
            out[f"max_gear_{s}"] = int(np.nanmax(seg[f"gear_{s}"].astype(float)))
    out["delta_b_minus_a"] = out["time_b"] - out["time_a"]
    return out


def sector_distances(tel: pd.DataFrame, sector1_s: float | None, sector2_s: float | None) -> list[float]:
    """Distances (m) of the sector 1/2 boundaries along a lap: where elapsed lap time reaches the official sector
    times (DERIVED - the timing loops' exact positions are not published)."""
    if sector1_s is None or sector2_s is None or pd.isna(sector1_s) or pd.isna(sector2_s):
        return []
    t = prepare_lap(tel)
    el = t["time_s"].to_numpy(dtype=float) - float(t["time_s"].iloc[0])
    d = t["distance"].to_numpy(dtype=float)
    return [float(np.interp(sector1_s, el, d)), float(np.interp(sector1_s + sector2_s, el, d))]


def lap_summary(tel: pd.DataFrame) -> dict[str, Any]:
    t = prepare_lap(tel)
    dt = np.diff(t["time_s"].to_numpy(dtype=float), prepend=t["time_s"].iloc[0])
    total = dt.sum() or np.nan
    gear_changes = int((t["gear"].diff().fillna(0) != 0).sum()) if "gear" in t else None
    return {
        "lap_time_from_telemetry_s": float(t["time_s"].iloc[-1] - t["time_s"].iloc[0]),
        "top_speed": float(t["speed"].max()), "min_speed": float(t["speed"].min()),
        "mean_speed": float(np.average(t["speed"], weights=np.maximum(dt, 1e-3))),
        "full_throttle_pct": float(dt[t["throttle"].to_numpy() >= 98].sum() / total * 100),
        "braking_pct": float(dt[t["brake"].to_numpy()].sum() / total * 100),
        "gear_changes": gear_changes,
        "drs_open_pct": float(dt[t["drs"].to_numpy() >= 10].sum() / total * 100) if "drs" in t else None,
    }


def sector_comparison(laps: pd.DataFrame, driver_a: str, lap_a: int, driver_b: str, lap_b: int) -> pd.DataFrame:
    rows = []
    for drv, lap in ((driver_a, lap_a), (driver_b, lap_b)):
        r = laps[(laps["driver_code"] == drv) & (laps["lap_number"] == lap)]
        if r.empty:
            continue
        r = r.iloc[0]
        rows.append({"driver": drv, "lap": lap, "lap_time_s": r["lap_time_s"], "sector1_s": r.get("sector1_s"),
                     "sector2_s": r.get("sector2_s"), "sector3_s": r.get("sector3_s"),
                     "compound": r.get("compound"), "tyre_life": r.get("tyre_life")})
    return pd.DataFrame(rows)


def corners_on_lap(corners: pd.DataFrame, tel: pd.DataFrame) -> pd.DataFrame:
    """Assign each corner a distance along this lap by projecting its X/Y onto the nearest trace point.
    (Corner positions and car positions share the timing-feed coordinate frame.)"""
    if corners.empty or tel.empty or tel[["x", "y"]].isna().all().any():
        return corners
    t = prepare_lap(tel).dropna(subset=["x", "y"])
    xy = t[["x", "y"]].to_numpy(dtype=float)
    dist = t["distance"].to_numpy(dtype=float)
    out = corners.copy()
    out["distance"] = [float(dist[np.argmin((xy[:, 0] - c.x) ** 2 + (xy[:, 1] - c.y) ** 2)])
                       for c in corners.itertuples()]
    return out.sort_values("distance").reset_index(drop=True)


def track_outline(tel: pd.DataFrame) -> pd.DataFrame:
    t = prepare_lap(tel)
    return t[["distance", "x", "y", "speed", "gear", "throttle", "brake"]]


def rotate_xy(x: np.ndarray, y: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.radians(degrees)
    return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
