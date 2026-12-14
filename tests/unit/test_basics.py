"""Unit tests: configuration, status mapping, time parsing, HTTP client, metrics, NLP heuristics."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest

from apex.config.settings import _deep_merge, load_settings
from apex.data.processing.status import categorise_status, dnf_cause, is_dnf
from apex.data.processing.timeparse import laptime_to_seconds
from apex.models.common import (
    calibration_table,
    classification_metrics,
    expected_calibration_error,
    race_normalise,
    race_top1_accuracy,
    regression_metrics,
)
from apex.nlp.labeling import apply_labeling_functions
from apex.nlp.tone import tone_scores
from apex.utils.http import CachedJsonClient


def test_deep_merge_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}
    monkeypatch.setenv("APEX_LLM__MODEL", "llama3.2:3b")
    monkeypatch.setenv("APEX_APP__PORT", "9000")
    s = load_settings()
    assert s.get("llm.model") == "llama3.2:3b"
    assert s.get("app.port") == 9000  # YAML-typed
    assert s.get("strategy.fuel_effect_s_per_lap") > 0


@pytest.mark.parametrize("status,cat,dnf", [
    ("Finished", "finished", False), ("+1 Lap", "lapped", False), ("+3 Laps", "lapped", False), ("Lapped", "lapped", False),
    ("Engine", "mechanical", True), ("Gearbox", "mechanical", True), ("Collision", "collision", True),
    ("Accident", "accident", True), ("Disqualified", "disqualified", False), ("Did not start", "did_not_start", False),
    ("Retired", "other", True),
])
def test_status_categorisation(status: str, cat: str, dnf: bool) -> None:
    c = categorise_status(status, "R" if dnf else "1")
    assert c == cat
    assert is_dnf(c, "R" if dnf else "1") is dnf


def test_dnf_cause() -> None:
    assert dnf_cause("mechanical") == "mechanical"
    assert dnf_cause("collision") == "incident"
    assert dnf_cause("finished") == "none"


def test_laptime_parse() -> None:
    assert laptime_to_seconds("1:29.708") == pytest.approx(89.708)
    assert laptime_to_seconds("89.5") == pytest.approx(89.5)
    assert laptime_to_seconds("1:02:03.5") == pytest.approx(3723.5)
    assert math.isnan(laptime_to_seconds(""))
    assert math.isnan(laptime_to_seconds("abc"))


class _Resp:
    def __init__(self, status: int, payload: Any) -> None:
        self.status_code, self._p, self.headers, self.text = status, payload, {}, json.dumps(payload)

    def json(self) -> Any:
        return self._p


class _Session:
    def __init__(self, responses: list[_Resp]) -> None:
        self.responses, self.calls, self.headers = responses, 0, {}

    def get(self, url: str, params: Any = None, timeout: float = 0) -> _Resp:
        self.calls += 1
        return self.responses.pop(0)


def test_http_cache_and_retry(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    sess = _Session([_Resp(429, {}), _Resp(200, {"ok": 1})])
    c = CachedJsonClient("https://example.invalid", tmp_path, min_interval_s=0, session=sess)  # type: ignore[arg-type]
    assert c.get_json("x", {"a": 1}) == {"ok": 1}
    assert sess.calls == 2  # retried after 429
    assert c.get_json("x", {"a": 1}) == {"ok": 1}
    assert sess.calls == 2  # served from disk cache
    assert c.cached("x", {"a": 1})


def test_classification_metrics_and_calibration() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 4000)
    y = (rng.uniform(0, 1, 4000) < p).astype(float)  # perfectly calibrated by construction
    m = classification_metrics(y, p)
    assert 0.7 < m["roc_auc"] < 0.9
    assert m["brier_skill"] > 0
    assert expected_calibration_error(y, p) < 0.05
    t = calibration_table(y, p, 10)
    assert t["count"].sum() == 4000
    # a constant "never" predictor has high accuracy-like Brier but no discrimination
    m0 = classification_metrics(y, np.full_like(p, 1e-6))
    assert m0["roc_auc"] == pytest.approx(0.5)


def test_race_normalisation_and_top1() -> None:
    p = np.array([0.5, 0.3, 0.2, 0.9, 0.05, 0.05])
    g = np.array(["a", "a", "a", "b", "b", "b"])
    n = race_normalise(p * 3, g)
    assert n[:3].sum() == pytest.approx(1) and n[3:].sum() == pytest.approx(1)
    y = np.array([1, 0, 0, 0, 1, 0])
    assert race_top1_accuracy(y, n, g) == 0.5
    r = regression_metrics(np.array([1, 2, 3.0]), np.array([1, 2, 4.0]))
    assert r["mae"] == pytest.approx(1 / 3)


def test_labeling_functions_and_tone() -> None:
    votes = apply_labeling_functions(__import__("pandas").Series([
        "box box, box box", "my rear tyres are gone", "i'm losing power", "blue flags please he's holding me up",
        "copy", "there's debris at turn 4"]))
    assert list(votes["weak_label"]) == ["pit_instruction", "tyre_degradation", "mechanical", "traffic", "other", "safety"]
    assert tone_scores("what are you doing, unbelievable!")["tone"] == "frustrated"
    assert tone_scores("box now, box now")["tone"] == "urgent"
    assert tone_scores("okay understood")["tone"] == "calm"
