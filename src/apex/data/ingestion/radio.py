"""Team-radio ingestion: OpenF1 clip metadata -> local audio cache -> Whisper transcripts -> lap alignment.

No public F1 radio *transcript* dataset was found (searched Hugging Face / web, 2026-11). OpenF1 lists the
clips broadcast via the official live-timing archive. Audio and transcripts are copyright of Formula One
and are processed here for personal, non-commercial research only; they are stored locally (git-ignored)
and never redistributed. Transcription uses faster-whisper (CTranslate2) on CPU.

Alignment: a clip's UTC timestamp is mapped to the lap whose [lap_start_utc, next lap start) interval
contains it, using FastF1 lap timing for the same driver.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from apex.config import get_settings
from apex.data.ingestion.openf1 import OpenF1Client
from apex.data.storage import MetadataStore, Warehouse
from apex.utils.logging import get_logger
from apex.utils.paths import get_paths

log = get_logger(__name__)

_WHISPER: Any = None


def _whisper_model() -> Any:
    global _WHISPER
    if _WHISPER is None:
        from faster_whisper import WhisperModel

        cfg = get_settings().section("data").get("radio", {}).get("transcription", {})
        _WHISPER = WhisperModel(cfg.get("model", "base.en"), device="cpu", compute_type=cfg.get("compute_type", "int8"),
                                cpu_threads=int(cfg.get("cpu_threads", 2)))
    return _WHISPER


def transcribe_file(path: Path) -> dict[str, Any]:
    model = _whisper_model()
    segments, info = model.transcribe(str(path), language="en", beam_size=1, vad_filter=True,
                                      condition_on_previous_text=False)
    segs = list(segments)
    text = " ".join(s.text.strip() for s in segs).strip()
    return {
        "transcript": text,
        "asr_avg_logprob": float(np.mean([s.avg_logprob for s in segs])) if segs else np.nan,
        "asr_no_speech_prob": float(np.mean([s.no_speech_prob for s in segs])) if segs else np.nan,
        "duration_s": float(getattr(info, "duration", np.nan)),
    }


def _download(url: str, dest: Path, session: requests.Session) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        resp = session.get(url, timeout=30)
    except requests.RequestException:
        return False
    if resp.status_code != 200:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return True


def align_to_laps(radio: pd.DataFrame, laps: pd.DataFrame) -> pd.Series:
    """Return lap_number for each radio row (NaN when the driver's lap timing is unavailable)."""
    out = pd.Series(np.nan, index=radio.index)
    if laps.empty or radio.empty:
        return out
    laps = laps.dropna(subset=["lap_start_utc"])
    for (rid, code), grp in radio.groupby(["race_id", "driver_code"]):
        dl = laps[(laps["race_id"] == rid) & (laps["driver_code"] == code)].sort_values("lap_start_utc")
        if dl.empty:
            continue
        starts = dl["lap_start_utc"].astype("int64").to_numpy()
        nums = dl["lap_number"].to_numpy()
        t = pd.to_datetime(grp["date_utc"], utc=True).astype("int64").to_numpy()
        idx = np.searchsorted(starts, t, side="right") - 1
        valid = idx >= 0
        res = np.where(valid, nums[np.clip(idx, 0, len(nums) - 1)], np.nan)
        # clips after the final lap start belong to the final lap / post race; keep them, flagged by lap number
        out.loc[grp.index] = res
    return out


def ingest_radio(seasons: list[int] | None = None, transcribe: bool = True,
                 progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    settings = get_settings()
    paths = get_paths()
    wh = Warehouse(paths.dataset_dir("real"), "real")
    meta = MetadataStore(paths.metadata_db)
    say = progress or (lambda m: log.info(m))
    lo, hi = settings.get("data.radio.seasons", [2024, 2025])
    seasons = seasons or list(range(int(lo), int(hi) + 1))
    max_clips = int(settings.get("data.radio.transcription.max_clips", 3000))
    api = OpenF1Client()
    races = wh.read("races")
    rows: list[dict[str, Any]] = []
    for year in seasons:
        sessions = api.sessions(year, "Race")
        if sessions.empty:
            continue
        sessions["date_start"] = pd.to_datetime(sessions["date_start"], utc=True)
        yr = races[races["season"] == year].copy()
        for _, s in sessions.iterrows():
            # match OpenF1 session to Jolpica round by race date (same calendar day +-1)
            if yr.empty:
                continue
            delta = (yr["date"] - s["date_start"]).abs()
            best = yr.loc[delta.idxmin()]
            if delta.min() > pd.Timedelta(days=2):
                continue
            rid = best["race_id"]
            clips = api.team_radio(int(s["session_key"]))
            drivers = api.drivers(int(s["session_key"]))
            code_of = dict(zip(drivers["driver_number"].astype(str), drivers["name_acronym"], strict=False)) \
                if not drivers.empty else {}
            for _, c in clips.iterrows():
                rows.append({"race_id": rid, "session_type": "R", "driver_number": str(c["driver_number"]),
                             "driver_code": code_of.get(str(c["driver_number"])),
                             "date_utc": pd.to_datetime(c["date"], utc=True), "recording_url": c["recording_url"],
                             "session_key": int(s["session_key"]), "source": "openf1"})
            say(f"OpenF1 radio {rid}: {len(clips)} clips")
    radio = pd.DataFrame(rows)
    if radio.empty:
        return {"clips": 0}
    existing = wh.read("radio")
    if not existing.empty and "transcript" in existing:
        keep = existing[["recording_url", "transcript", "asr_avg_logprob", "asr_no_speech_prob"]]
        radio = radio.merge(keep, on="recording_url", how="left")
    for col in ("transcript", "asr_avg_logprob", "asr_no_speech_prob"):
        if col not in radio:
            radio[col] = np.nan if col != "transcript" else None
    n_new = 0
    if transcribe and settings.get("data.radio.transcription.enabled", True):
        http = requests.Session()
        todo = radio[radio["transcript"].isna()].head(max_clips)
        say(f"Transcribing {len(todo)} clips with faster-whisper (CPU)...")
        for k, (idx, row) in enumerate(todo.iterrows(), start=1):
            fname = row["recording_url"].rsplit("/", 1)[-1]
            dest = paths.radio_audio / row["race_id"] / fname
            if not _download(row["recording_url"], dest, http):
                continue
            try:
                res = transcribe_file(dest)
            except Exception as exc:
                log.warning("transcription failed for %s: %s", fname, exc)
                continue
            for key in ("transcript", "asr_avg_logprob", "asr_no_speech_prob"):
                radio.at[idx, key] = res[key]
            n_new += 1
            if k % 50 == 0:
                say(f"  transcribed {k}/{len(todo)}")
                _store(wh, radio)
    _store(wh, radio)
    meta.log_ingestion("radio", f"seasons:{seasons}", "real", "ok", rows=len(radio))
    return {"clips": len(radio), "transcribed_now": n_new,
            "transcribed_total": int(radio["transcript"].notna().sum())}


def _store(wh: Warehouse, radio: pd.DataFrame) -> None:
    laps = wh.read("laps")
    out = radio.copy()
    out["lap_number"] = align_to_laps(out, laps[laps["session_type"] == "R"] if not laps.empty else laps)
    wh.write("radio", out)
