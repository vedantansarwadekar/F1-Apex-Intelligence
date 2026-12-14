"""Unified data model.

Every source (Jolpica, FastF1, OpenF1, synthetic generator) is normalised into these tables.
Keys:
* ``race_id`` = ``f"{season}_{round:02d}"`` (shared by all sources)
* ``driver_id`` = Ergast/Jolpica driver id (e.g. ``max_verstappen``); lap-level tables carry the
  3-letter ``driver_code`` and are joined through ``results`` (race_id, driver_code).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Column:
    name: str
    kind: str  # "int" | "float" | "str" | "bool" | "datetime"
    nullable: bool = True
    min: float | None = None
    max: float | None = None
    allowed: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = field(default_factory=tuple)
    description: str = ""

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


STATUS_CATEGORIES = ("finished", "lapped", "mechanical", "accident", "collision", "disqualified",
                     "did_not_start", "withdrawn", "other")
COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN", "TEST_UNKNOWN")

SCHEMAS: dict[str, TableSchema] = {
    "circuits": TableSchema(
        "circuits",
        (
            Column("circuit_id", "str", nullable=False),
            Column("circuit_name", "str", nullable=False),
            Column("locality", "str"),
            Column("country", "str"),
            Column("lat", "float", min=-90, max=90),
            Column("lon", "float", min=-180, max=180),
            Column("url", "str"),
        ),
        primary_key=("circuit_id",),
        description="Circuit reference data",
    ),
    "races": TableSchema(
        "races",
        (
            Column("race_id", "str", nullable=False),
            Column("season", "int", nullable=False, min=1950, max=2100),
            Column("round", "int", nullable=False, min=1, max=30),
            Column("race_name", "str", nullable=False),
            Column("circuit_id", "str", nullable=False),
            Column("date", "datetime", nullable=False),
            Column("has_results", "bool"),
        ),
        primary_key=("race_id",),
        description="Event schedule (one row per Grand Prix)",
    ),
    "drivers": TableSchema(
        "drivers",
        (
            Column("driver_id", "str", nullable=False),
            Column("code", "str"),
            Column("permanent_number", "float"),
            Column("given_name", "str"),
            Column("family_name", "str"),
            Column("full_name", "str", nullable=False),
            Column("nationality", "str"),
            Column("dob", "datetime"),
        ),
        primary_key=("driver_id",),
    ),
    "constructors": TableSchema(
        "constructors",
        (
            Column("constructor_id", "str", nullable=False),
            Column("name", "str", nullable=False),
            Column("nationality", "str"),
        ),
        primary_key=("constructor_id",),
    ),
    "results": TableSchema(
        "results",
        (
            Column("race_id", "str", nullable=False),
            Column("season", "int", nullable=False),
            Column("round", "int", nullable=False),
            Column("driver_id", "str", nullable=False),
            Column("driver_code", "str"),
            Column("constructor_id", "str", nullable=False),
            Column("number", "float"),
            Column("grid", "int", min=0, max=40),
            Column("position", "float", min=1, max=40),
            Column("position_text", "str"),
            Column("position_order", "int", nullable=False, min=1, max=40),
            Column("points", "float", min=0, max=60),
            Column("laps", "int", min=0, max=200),
            Column("status", "str"),
            Column("status_category", "str", allowed=STATUS_CATEGORIES),
            Column("is_dnf", "bool", nullable=False),
            Column("race_time_s", "float", min=0),
            Column("fastest_lap_rank", "float"),
            Column("fastest_lap_number", "float"),
            Column("fastest_lap_time_s", "float", min=30, max=300),
        ),
        # position_order is part of the key: in the 1950s a driver could share / race two cars in one Grand Prix
        primary_key=("race_id", "driver_id", "position_order"),
        description="Race classification (one row per classified entry; one per driver per race since 1960s)",
    ),
    "qualifying": TableSchema(
        "qualifying",
        (
            Column("race_id", "str", nullable=False),
            Column("season", "int", nullable=False),
            Column("round", "int", nullable=False),
            Column("driver_id", "str", nullable=False),
            Column("constructor_id", "str", nullable=False),
            Column("position", "int", min=1, max=40),
            Column("q1_s", "float", min=30, max=300),
            Column("q2_s", "float", min=30, max=300),
            Column("q3_s", "float", min=30, max=300),
            Column("best_s", "float", min=30, max=300),
        ),
        primary_key=("race_id", "driver_id"),
    ),
    "pit_stops": TableSchema(
        "pit_stops",
        (
            Column("race_id", "str", nullable=False),
            Column("driver_id", "str", nullable=False),
            Column("stop", "int", nullable=False, min=1, max=10),
            Column("lap", "int", nullable=False, min=0, max=200),
            Column("duration_s", "float", min=0),
        ),
        primary_key=("race_id", "driver_id", "stop"),
        description="Pit-lane durations as published (pit entry to exit, not stationary time)",
    ),
    "laps": TableSchema(
        "laps",
        (
            Column("race_id", "str", nullable=False),
            Column("session_type", "str", nullable=False),
            Column("driver_code", "str", nullable=False),
            Column("driver_number", "str"),
            Column("team", "str"),
            Column("lap_number", "int", nullable=False, min=1, max=200),
            Column("lap_time_s", "float", min=20, max=600),
            Column("sector1_s", "float"),
            Column("sector2_s", "float"),
            Column("sector3_s", "float"),
            Column("compound", "str", allowed=COMPOUNDS),
            Column("tyre_life", "float", min=0, max=120),
            Column("fresh_tyre", "bool"),
            Column("stint", "float"),
            Column("is_pit_in_lap", "bool"),
            Column("is_pit_out_lap", "bool"),
            Column("track_status", "str"),
            Column("is_accurate", "bool"),
            Column("position", "float", min=1, max=40),
            Column("lap_end_time_s", "float"),
            Column("lap_start_utc", "datetime"),
            Column("speed_trap", "float"),
        ),
        primary_key=("race_id", "session_type", "driver_code", "lap_number"),
        description="Lap-by-lap timing (FastF1)",
    ),
    "weather": TableSchema(
        "weather",
        (
            Column("race_id", "str", nullable=False),
            Column("session_type", "str", nullable=False),
            Column("time_s", "float", nullable=False),
            Column("air_temp", "float", min=-20, max=60),
            Column("track_temp", "float", min=-20, max=80),
            Column("humidity", "float", min=0, max=100),
            Column("pressure", "float"),
            Column("rainfall", "bool"),
            Column("wind_speed", "float", min=0),
            Column("wind_direction", "float"),
        ),
    ),
    "race_control": TableSchema(
        "race_control",
        (
            Column("race_id", "str", nullable=False),
            Column("session_type", "str", nullable=False),
            Column("time_utc", "datetime"),
            Column("lap", "float"),
            Column("category", "str"),
            Column("message", "str"),
            Column("flag", "str"),
            Column("scope", "str"),
            Column("sector", "float"),
            Column("racing_number", "str"),
        ),
    ),
    "track_status": TableSchema(
        "track_status",
        (
            Column("race_id", "str", nullable=False),
            Column("session_type", "str", nullable=False),
            Column("time_s", "float", nullable=False),
            Column("status", "str", nullable=False),
            Column("message", "str"),
        ),
    ),
    "race_events": TableSchema(
        "race_events",
        (
            Column("race_id", "str", nullable=False),
            Column("event_type", "str", nullable=False, allowed=("SC", "VSC", "RED")),
            Column("start_lap", "int", nullable=False, min=0, max=200),
            Column("end_lap", "int", min=0, max=200),
            Column("duration_laps", "float", min=0),
        ),
        description="Neutralisation periods derived from track status + lap timing",
    ),
    "radio": TableSchema(
        "radio",
        (
            Column("race_id", "str", nullable=False),
            Column("session_type", "str", nullable=False),
            Column("driver_number", "str", nullable=False),
            Column("driver_code", "str"),
            Column("date_utc", "datetime", nullable=False),
            Column("recording_url", "str"),
            Column("transcript", "str"),
            Column("asr_avg_logprob", "float"),
            Column("asr_no_speech_prob", "float"),
            Column("lap_number", "float"),
            Column("source", "str"),
        ),
        description="Team-radio clips with transcripts (ASR) aligned to laps",
    ),
    "circuit_corners": TableSchema(
        "circuit_corners",
        (
            Column("circuit_key", "str", nullable=False),
            Column("kind", "str", nullable=False, allowed=("corner", "marshal_sector", "marshal_light")),
            Column("number", "int", nullable=False),
            Column("letter", "str"),
            Column("x", "float"),
            Column("y", "float"),
            Column("distance", "float"),
            Column("angle", "float"),
        ),
    ),
}

TELEMETRY_COLUMNS = (
    "driver_code", "lap_number", "time_s", "distance", "speed", "throttle", "brake", "gear", "rpm", "drs",
    "x", "y",
)
MEASURED_CHANNELS = {"speed", "throttle", "brake", "gear", "rpm", "drs", "x", "y", "time_s"}
DERIVED_CHANNELS = {"distance", "delta_time", "acceleration", "braking_point", "apex_speed"}
