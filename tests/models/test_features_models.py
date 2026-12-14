"""Features (incl. leakage), race-prediction backtests, lap-time pairs, degradation recovery, radio NLP."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from apex.features.lap_features import (
    build_forecast_pairs,
    chronological_split,
    prepare_laps,
    sequence_windows,
)
from apex.features.race_features import POST_FEATURES, PRE_FEATURES, build_race_features
from apex.models.race_prediction.trainer import backtest_task
from apex.models.tire_degradation.degradation import pooled_race_model, stint_fits


def test_no_leakage_from_future_results(synthetic: dict[str, Any]) -> None:
    """Changing every result of the LAST season must not change any feature of earlier races."""
    cat = synthetic["catalog"]
    res, q, races = cat.results(), cat.qualifying(), cat.races()
    base = build_race_features(res, q, races)
    last = int(res["season"].max())
    tampered = res.copy()
    m = tampered["season"] == last
    tampered.loc[m, "position_order"] = tampered.loc[m, "position_order"].sample(frac=1, random_state=0).to_numpy()
    tampered.loc[m, "points"] = 0.0
    tampered.loc[m, "is_dnf"] = True
    alt = build_race_features(tampered, q, races)
    cols = PRE_FEATURES
    a = base[base["season"] < last].set_index(["race_id", "driver_id"])[cols].sort_index()
    b = alt[alt["season"] < last].set_index(["race_id", "driver_id"])[cols].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_target_race_result_not_in_its_features(synthetic: dict[str, Any]) -> None:
    """Changing ONE race's finishing order changes no feature of that race (only later races)."""
    cat = synthetic["catalog"]
    res, q, races = cat.results(), cat.qualifying(), cat.races()
    rid = sorted(res["race_id"].unique())[5]
    base = build_race_features(res, q, races)
    t = res.copy()
    t.loc[t["race_id"] == rid, "position_order"] = t.loc[t["race_id"] == rid, "position_order"][::-1].to_numpy()
    alt = build_race_features(t, q, races)
    a = base[base["race_id"] == rid].set_index("driver_id")[POST_FEATURES].sort_index()
    b = alt[alt["race_id"] == rid].set_index("driver_id")[POST_FEATURES].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_pending_race_features(synthetic: dict[str, Any]) -> None:
    cat = synthetic["catalog"]
    nxt = cat.next_race()
    lineup = cat.results()[cat.results()["race_id"] == cat.completed_races()["race_id"].iloc[-1]][["driver_id", "constructor_id"]]
    lineup = lineup.assign(race_id=nxt["race_id"])
    f = build_race_features(cat.results(), cat.qualifying(), cat.races(), include_pending=lineup)
    rows = f[f["race_id"] == nxt["race_id"]]
    assert len(rows) == len(lineup) and rows["win"].isna().all()
    assert rows["drv_starts"].min() > 0


def test_backtest_and_probability_normalisation(synthetic: dict[str, Any]) -> None:
    cat = synthetic["catalog"]
    df = build_race_features(cat.results(), cat.qualifying(), cat.races())
    seasons = sorted(df["season"].unique())
    res = backtest_task(df, "win", "post", [seasons[-1]], seed=1, candidates=["baseline", "logreg"], min_train_seasons=2)
    assert set(res["pooled"]["model"]) == {"baseline", "logreg"}
    oos = res["oos"]
    sums = oos[oos["model"] == "logreg"].groupby("race_id")["pred"].sum()
    assert np.allclose(sums, 1.0)
    assert (oos["season"] == seasons[-1]).all()  # strictly out-of-sample season


def test_lap_pairs_and_split(synthetic: dict[str, Any]) -> None:
    cat = synthetic["catalog"]
    df = prepare_laps(cat.laps(), cat.weather(), cat.races())
    pairs = build_forecast_pairs(df[df["race_id"].isin(cat.lap_race_ids()[:4])])
    assert not pairs.empty and set(pairs["horizon"]) <= {1, 2, 3, 4, 5}
    # target lap is in the same stint and strictly after the origin
    assert (pairs["lap_target"] > pairs["origin_lap"]).all()
    split = chronological_split(pairs)
    assert not set(split["train"]) & set(split["test"]) and not set(split["val"]) & set(split["test"])
    X, y, meta = sequence_windows(df[df["race_id"].isin(cat.lap_race_ids()[:3])], 5)
    assert X.shape[1:] == (5, 8) and len(X) == len(y) == len(meta)


def test_pooled_degradation_recovers_known_slope() -> None:
    """Simulate laps with known degradation and fuel effect; the pooled model must recover the tyre slope."""
    rng = np.random.default_rng(3)
    rows = []
    for d in range(10):
        pit = int(rng.integers(20, 30))
        for lap in range(2, 56):
            comp, age = ("MEDIUM", lap) if lap <= pit else ("HARD", lap - pit)
            deg = 0.06 if comp == "MEDIUM" else 0.03
            off = 0.0 if comp == "MEDIUM" else 0.4
            t = 90 + 0.1 * d + off + deg * age - 0.055 * lap + rng.normal(0, 0.2)
            rows.append({"race_id": "x", "driver_code": f"D{d}", "stint": 1 if lap <= pit else 2, "lap_number": lap,
                         "compound": comp, "tyre_life": float(age), "lap_time_s": t, "team": "T"})
    clean = pd.DataFrame(rows)
    m = pooled_race_model(clean, "x")
    assert m is not None
    assert m["degradation"]["MEDIUM"]["slope_s_per_lap"] == pytest.approx(0.06, abs=0.01)
    assert m["degradation"]["HARD"]["slope_s_per_lap"] == pytest.approx(0.03, abs=0.01)
    assert m["lap_trend_s_per_lap"] == pytest.approx(-0.055, abs=0.01)
    fits = stint_fits(clean)
    # raw per-stint slope is biased by the fuel effect (deg - fuel): documented confounding
    assert fits.loc[fits["compound"] == "MEDIUM", "raw_slope_s_per_lap"].median() == pytest.approx(0.06 - 0.055, abs=0.015)


@pytest.mark.slow
def test_radio_pipeline(synthetic: dict[str, Any]) -> None:
    from apex.models.radio_nlp.trainer import train_radio_models

    out = train_radio_models(synthetic["catalog"])
    assert out["best"] in ("tfidf_logreg", "tfidf_linear_svm")
    assert out["messages"] > 80
