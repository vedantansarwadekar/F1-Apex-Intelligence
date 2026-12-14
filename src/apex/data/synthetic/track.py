"""Procedural circuit geometry and a quasi-steady-state speed model for synthetic telemetry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GEAR_BANDS_KMH = np.array([0, 85, 120, 150, 182, 215, 252, 290, 400])


@dataclass
class Track:
    x: np.ndarray
    y: np.ndarray
    distance: np.ndarray
    curvature: np.ndarray
    speed_ms: np.ndarray  # reference speed profile (m/s)
    ds: float

    @property
    def length(self) -> float:
        return float(self.ds * len(self.x))

    @property
    def lap_time(self) -> float:
        return float(np.sum(self.ds / self.speed_ms))

    def sector_fractions(self) -> np.ndarray:
        """Fraction of reference lap time spent in each third of the lap distance."""
        t = self.ds / self.speed_ms
        n = len(t)
        b = [0, n // 3, 2 * n // 3, n]
        parts = np.array([t[b[i]:b[i + 1]].sum() for i in range(3)])
        return parts / parts.sum()


def _periodic_smooth(a: np.ndarray, width: int) -> np.ndarray:
    k = np.ones(width) / width
    padded = np.concatenate([a[-width:], a, a[:width]])
    return np.convolve(padded, k, mode="same")[width:-width]


def make_track(rng: np.random.Generator, length_m: float = 5000.0, n: int = 1600) -> Track:
    theta = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    r = np.ones_like(theta)
    for k in range(2, 9):
        amp = rng.uniform(0.015, 0.11) / np.sqrt(k)
        r += amp * np.sin(k * theta + rng.uniform(0, 2 * np.pi))
    x, y = r * np.cos(theta), r * np.sin(theta)
    seg = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    cum = np.concatenate([[0], np.cumsum(seg)[:-1]])
    total = seg.sum()
    scale = length_m / total
    # resample uniformly in distance
    s_new = np.linspace(0, total, n, endpoint=False)
    xs = np.interp(s_new, cum, x) * scale
    ys = np.interp(s_new, cum, y) * scale
    ds = length_m / n
    dx = (np.roll(xs, -1) - np.roll(xs, 1)) / (2 * ds)
    dy = (np.roll(ys, -1) - np.roll(ys, 1)) / (2 * ds)
    ddx = (np.roll(xs, -1) - 2 * xs + np.roll(xs, 1)) / ds**2
    ddy = (np.roll(ys, -1) - 2 * ys + np.roll(ys, 1)) / ds**2
    curv = (dx * ddy - dy * ddx) / np.power(dx**2 + dy**2, 1.5)
    curv = _periodic_smooth(curv, 9)
    # Rescale so the tightest corner has ~20 m radius and corner peaks are sharp (hairpins to fast sweepers).
    rel = np.abs(curv) / np.abs(curv).max()
    curv = np.sign(curv) * rel**2.4 / rng.uniform(16.0, 26.0)
    speed = speed_profile(curv, ds)
    return Track(xs, ys, np.arange(n) * ds, curv, speed, ds)


def speed_profile(curv: np.ndarray, ds: float, a_lat: float = 34.0, v_max: float = 92.0,
                  a_acc: float = 12.0, a_brk: float = 42.0) -> np.ndarray:
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(np.abs(curv), 1e-6)))
    n = len(v)
    for _ in range(2):  # periodic boundary: two passes
        for i in range(n):
            j = (i + 1) % n
            acc = a_acc * max(0.15, 1 - v[i] / (v_max * 1.08))
            v[j] = min(v[j], np.sqrt(v[i] ** 2 + 2 * acc * ds))
        for i in range(n - 1, -1, -1):
            j = (i - 1) % n
            v[j] = min(v[j], np.sqrt(v[i] ** 2 + 2 * a_brk * ds))
    return v


def detect_corners(track: Track, min_sep_m: float = 180.0, threshold: float = 0.004) -> list[dict[str, float]]:
    k = np.abs(track.curvature)
    n = len(k)
    candidates = [i for i in range(n) if k[i] > threshold and k[i] >= k[(i - 1) % n] and k[i] >= k[(i + 1) % n]]
    candidates.sort(key=lambda i: -k[i])
    chosen: list[int] = []
    for i in candidates:
        if all(min(abs(i - j), n - abs(i - j)) * track.ds > min_sep_m for j in chosen):
            chosen.append(i)
    chosen.sort()
    corners = []
    for num, i in enumerate(chosen, start=1):
        heading = np.degrees(np.arctan2(track.y[(i + 1) % n] - track.y[i - 1], track.x[(i + 1) % n] - track.x[i - 1]))
        corners.append({"number": num, "x": float(track.x[i]), "y": float(track.y[i]),
                        "distance": float(track.distance[i]), "angle": float(heading), "index": i})
    return corners


def lap_channels(track: Track, target_lap_s: float, rng: np.random.Generator, corner_skill: float = 0.0,
                 brake_offset_m: float = 0.0, samples: int = 500, drs_allowed: bool = True) -> dict[str, np.ndarray]:
    """Synthetic telemetry for one lap scaled to ``target_lap_s``.

    corner_skill > 0 raises minimum corner speeds slightly; brake_offset_m shifts braking points later.
    """
    v = track.speed_ms.copy()
    slow = v < np.percentile(v, 35)
    v[slow] *= 1 + corner_skill
    if brake_offset_m:
        v = np.roll(v, int(round(brake_offset_m / track.ds)) % len(v)) * 0.5 + v * 0.5
    v *= (np.sum(track.ds / v) / target_lap_s)
    v = v * (1 + rng.normal(0, 0.004, len(v)))
    t = np.concatenate([[0], np.cumsum(track.ds / v)[:-1]])
    idx = np.linspace(0, len(v) - 1, samples).astype(int)
    v_s, t_s = v[idx], t[idx]
    dv = np.gradient(v_s)
    kmh = v_s * 3.6
    throttle = np.where(dv > 0.02, 100.0, np.where(dv < -0.25, 0.0, 55 + 45 * (kmh / kmh.max())))
    throttle = np.clip(throttle + rng.normal(0, 2, samples), 0, 100)
    brake = dv < -0.25
    gear = np.clip(np.searchsorted(GEAR_BANDS_KMH, kmh, side="right"), 1, 8)
    lo, hi = GEAR_BANDS_KMH[gear - 1], GEAR_BANDS_KMH[np.minimum(gear, 8)]
    rpm = 9800 + 2000 * (kmh - lo) / np.maximum(hi - lo, 1)
    straight = np.abs(track.curvature[idx]) < 0.0012
    drs = np.where(straight & (kmh > 250) & drs_allowed, 12, 0)
    return {"time_s": t_s, "distance": track.distance[idx], "speed": kmh, "throttle": throttle,
            "brake": brake, "gear": gear.astype(int), "rpm": rpm, "drs": drs,
            "x": track.x[idx], "y": track.y[idx]}
