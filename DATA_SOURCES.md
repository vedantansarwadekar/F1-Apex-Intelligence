# Data sources registry

All sources are free. Nothing is scraped from pages whose terms forbid it; nothing is redistributed. Raw
responses are cached under `data/raw/` (git-ignored) so repeated runs do not re-download.

| Source | URL | License / terms | Coverage used | Download method | Rate limits | Used for |
|---|---|---|---|---|---|---|
| **Jolpica-F1** (Ergast-compatible) | https://api.jolpi.ca/ergast/f1 | Open API, community-run successor of Ergast; attribution requested | 2014-2026 (configurable `data.jolpica.seasons`) | `python -m apex ingest jolpica` | 4 req/s burst, 500 req/h (client throttles to 1 req / 1.2 s, retries 429 with backoff) | schedule, circuits, drivers, constructors, race results, sprint, qualifying, pit stops (2019+) |
| **OpenF1** | https://api.openf1.org/v1 | Free historical data without authentication (2023+); unofficial, not associated with Formula 1 | 2023-2026 Race sessions + configured telemetry sessions | `python -m apex ingest openf1` | community tier ~30 req/min (client throttles 1 req / 2.2 s) | laps, stints (compound, tyre age), pit, race control, weather, drivers, car_data + location telemetry, team-radio clip metadata |
| **MultiViewer circuit API** | https://api.multiviewer.app/api/v1/circuits/{key}/{year} | Public API used by FastF1 for circuit info | circuits present in OpenF1 sessions | automatic during OpenF1 ingest | modest (1 req/s throttle) | corner positions, marshal sectors/lights, track outline, rotation |
| **F1 live-timing archive (team-radio MP3)** | `livetiming.formula1.com/static/...` (URLs listed by OpenF1) | Content © Formula One. Processed locally for personal, non-commercial research; audio and transcripts are **not redistributed** | 2024-2025 races, first `max_clips` (default 800) | `python -m apex ingest radio` | n/a (one GET per clip, cached) | Whisper transcription -> radio NLP |
| **FastF1** (optional) | https://docs.fastf1.dev | MIT library; data from the F1 live-timing archive | 2018+ | `python -m apex ingest fastf1` | FastF1 internal limits | alternative lap/telemetry source |
| **Jolpica-F1 history** (optional) | same API | as above | results + qualifying 1950-2013, official final driver standings (1950+) and constructor standings (1958+), per-circuit first race / all-time race count | `python -m apex ingest history` (~30 min, resumable) | as above | Driver / Constructor / Circuit profiles, Championship Analytics. Models still train on 2014+ only (`models.race_prediction.first_feature_season`) |
| **Wikipedia REST API** (optional) | https://en.wikipedia.org/api/rest_v1 | Text CC BY-SA 4.0 (attribution stored in each document) | circuit lead summaries | `python -m apex ingest wiki` | polite 1 req/s | RAG background documents, Circuit Intelligence "About the venue" (with attribution) |
| **Wikimedia Commons portraits** (optional) | Wikipedia `page/summary` lead image → `upload.wikimedia.org/wikipedia/commons/...` | Free licences only (Commons accepts only freely licensed media; the licence and author of each file are on its Commons page, stored as `commons_page`). Files hosted locally on English Wikipedia (`/wikipedia/en/`, possibly non-free "fair use") are **rejected** | drivers racing 2005+ and every historical podium finisher | `python -m apex ingest media` | 1 req/s + backoff on 429 | Driver portraits (cached in `data/external/images/drivers`, never hot-linked; monogram fallback) |
| **Synthetic demo generator** | `src/apex/data/synthetic` | Project code | fictional seasons 2091-2094 | `python -m apex demo` | - | demo mode, tests |

## Availability findings (2026-11-05)

* **FastF1 / F1 live-timing archive returns HTTP 401** for timing streams without an F1 account sign-in
  (FastF1 3.9 added F1-account authentication; the FastF1 mirror returned 404 for the probed session). FastF1 is
  therefore *optional* and OpenF1 is the default lap/telemetry source. Supplying F1 credentials is a decision
  for the user (see INSTALLATION.md).
* **No public F1 team-radio transcript dataset** was found (searches of Hugging Face and the web). The radio
  module transcribes OpenF1-listed clips locally with faster-whisper.
* **Retirement causes**: Jolpica records most 2024+ retirements as plain `"Retired"`. Cause-specific DNF models
  are restricted to seasons where causes are recorded (detected automatically; see Model Evaluation).

## Unified data model

Defined in `src/apex/data/validation/schemas.py` and validated on every write.

| Table | Key | Source | Notes |
|---|---|---|---|
| `races` | race_id = `{season}_{round:02d}` | Jolpica | `has_results` marks completed races; next race = first without results |
| `circuits`, `drivers`, `constructors` | ids | Jolpica | |
| `results` | race_id, driver_id, position_order | Jolpica | `status_category` (finished/lapped/mechanical/accident/collision/disqualified/did_not_start/withdrawn/other), `is_dnf`; `position_order` is part of the key because 1950s shared drives give one driver two classified rows in a race |
| `driver_standings`, `constructor_standings` | season, driver_id / constructor_id | Jolpica | official final standings (pre-1991 dropped scores applied by the source) |
| `circuit_history` | circuit_id | Jolpica | `gp_count_all_time`, `first_season`, `first_race_name` |
| `driver_media` | driver_id | Wikipedia / Commons | file, source page, image URL, Commons page, retrieval date, status |
| `sprint_results`, `qualifying`, `pit_stops` | | Jolpica | pit-stop duration = pit-lane time as published |
| `laps` | race_id, session_type, driver_code, lap_number | OpenF1 (or FastF1) | derived: tyre_life, running position, per-lap track status, `is_accurate` proxy |
| `weather`, `race_control`, `track_status` | | OpenF1 | time_s relative to the first lap start |
| `race_events` | | derived | SC / VSC / RED periods (start/end lap) from race-control messages |
| `radio` | | OpenF1 + Whisper | transcript, ASR confidence, aligned lap number |
| `circuit_corners`, `circuit_layouts` | circuit_key | MultiViewer | corner distance computed per lap by projecting X/Y onto the trace |
| telemetry `telemetry/{race_id}_{session}.parquet` | | OpenF1 car_data + location | measured channels + integrated distance |

## Derived-field definitions (OpenF1 path)

* `tyre_life` = stint `tyre_age_at_start` + (lap - stint start) + 1 (FastF1 convention)
* `position` = rank of lap-completion time among cars completing that lap (running order)
* `track_status` per lap: "1" green, "4" SC, "6" VSC, "5" red; prefix "1" on the lap a period starts
* `is_accurate` = lap time present, not lap 1, not in/out lap, green lap (proxy for FastF1 `IsAccurate`)
* SC end lap = "SAFETY CAR IN THIS LAP" message lap; messages after the chequered flag are ignored
* telemetry `distance` = trapezoidal integral of speed over time within each lap

## Mixing policy

Real and synthetic data live in separate directories (`data/processed/real`, `data/processed/synthetic`),
separate model folders and separate RAG indexes. Every model card records its dataset. No training run reads
both.
