# Installation & operations

## Requirements
* Windows 10/11, macOS or Linux; **Python 3.10-3.12** (developed on 3.11.9). Python 3.13/3.14 may lack wheels
  for some ML packages.
* ~4 GB disk for the virtual environment, ~1-2 GB for data and models. 8 GB RAM is sufficient.
* No GPU required (CPU PyTorch wheels are used).

## Install
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
# CPU-only PyTorch (avoids a 2+ GB CUDA download)
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dl,nlp,dev]"
```
Extras: `dl` = torch + stable-baselines3 (sequence models, RL); `nlp` = sentence-transformers, faiss-cpu,
faster-whisper (RAG embeddings, transcription); `dev` = pytest, ruff, mypy. The core platform runs without the
extras (RAG falls back to TF-IDF/LSA embeddings, sequence/RL models are skipped).
A pinned environment snapshot is in `requirements.lock.txt`.

## Data download
| Command | Content | Time (default config) |
|---|---|---|
| `python -m apex demo` | synthetic demo dataset | ~30 s |
| `python -m apex ingest jolpica` | results, qualifying, sprint, pit stops 2014-2026 | ~10-15 min (throttled) |
| `python -m apex ingest openf1` | laps, stints, race control, weather 2023-2026, telemetry of 4 sessions | ~25-35 min |
| `python -m apex ingest radio` | team-radio clips (2024-2025) + Whisper transcription (first 800 clips) | ~30-60 min CPU |
| `python -m apex ingest wiki` | Wikipedia circuit summaries for RAG (CC BY-SA) | ~1 min |

All downloads are cached in `data/raw` and resumable; re-running skips finished sessions. Ranges are set in
`configs/default.yaml` (`data.jolpica.seasons`, `data.openf1.seasons`, `data.openf1.telemetry_sessions`,
`data.radio.*`). Additional telemetry laps can be fetched on demand from the Telemetry Lab.

### FastF1 (optional)
The F1 live-timing archive now requires an F1 account sign-in (HTTP 401 without it). FastF1 >= 3.9 can sign in
with your own F1 account; then `python -m apex ingest fastf1` adds 2018+ timing. This is optional and requires
your credentials, so it is not configured automatically.

## Training
```powershell
.\.venv\Scripts\python.exe -m apex train all --dataset real       # ~30-45 min on a 4-core laptop
.\.venv\Scripts\python.exe -m apex train race --tune               # optional Optuna tuning
.\.venv\Scripts\python.exe -m apex rag build --dataset real
.\.venv\Scripts\python.exe scripts\export_model_report.py --dataset real
```
`train all` runs race -> laptime -> strategy -> risk -> radio -> rl; a failing target is logged and the others
continue.

## Dashboard
```powershell
.\.venv\Scripts\python.exe -m apex                 # http://127.0.0.1:8050
$env:APEX_APP__PORT = "8060"; .\.venv\Scripts\python.exe -m apex
```
Switch between real and synthetic data on the Settings page (or `APEX_DATA__MODE=demo`).

## AI Race Engineer with a local LLM (optional)
1. Install Ollama (free) from https://ollama.com.
2. `ollama pull qwen2.5:3b` (default; ~2 GB). Alternatives with tool calling: `llama3.2:3b`, `qwen2.5:7b`.
3. Restart the dashboard. Settings -> "Local LLM" shows the status. Change model with `APEX_LLM__MODEL`.
Without Ollama the engineer runs in deterministic mode (same tools, no LLM prose).

## Configuration
`configs/default.yaml` (shipped) < `configs/local.yaml` (yours, git-ignored) < `APEX_CONFIG=<file>` <
environment variables `APEX_<SECTION>__<KEY>` (e.g. `APEX_SIMULATION__N_SIMS=5000`). Copy `.env.example` for
reference. No secrets are required.

## Tests & quality
```powershell
.\.venv\Scripts\python.exe -m pytest -m "not slow"     # fast suite (~3-5 min, offline, synthetic data)
.\.venv\Scripts\python.exe -m pytest                   # includes slow tests
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy
```

## Docker (untested on the development machine)
```bash
docker build -t f1-apex .
docker run -p 8050:8050 -v ${PWD}/data:/app/data f1-apex
```

## Troubleshooting
| Symptom | Fix |
|---|---|
| Dashboard shows "No dataset" | `python -m apex demo` or ingest real data; check Settings -> Data mode |
| Model panels "unavailable" | train the corresponding target (`python -m apex train <target>`) |
| HTTP 429 during ingestion | the client backs off automatically; if it stops, re-run later (resumable) |
| FastF1 401 / "No data for this session" | expected without an F1 account; use OpenF1 (default) |
| RAG "index missing" | `python -m apex rag build` |
| Slow first page load | first callbacks import ML libraries; subsequent loads are faster |
| Whisper too slow | set `data.radio.transcription.model: tiny.en` or reduce `max_clips` |
| `torch` install pulls CUDA | install from the CPU index URL first (see above) |
