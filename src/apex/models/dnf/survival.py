"""Retirement (DNF) survival analysis.

Time axis: fraction of race distance completed (laps completed / laps of the winner), so races of different
length can be pooled. Event: retirement. Finishers (incl. lapped cars) are right-censored at their distance.
Disqualified cars are censored at their distance; non-starters are excluded.

Cause-specific hazards (mechanical vs incident) are fitted only on seasons where the source records the
cause (Jolpica records most recent retirements as plain "Retired"; those rows are cause-unknown and
censored in cause-specific models, which therefore cover a restricted set of seasons - see the card).

Models: Kaplan-Meier (by constructor, by season) and a Cox proportional-hazards model with covariates known
before the start (grid, constructor/driver rolling DNF rates, circuit DNF prior). Evaluated with the
concordance index on the latest season (trained on earlier seasons).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.data.catalog import DataCatalog
from apex.features.race_features import build_race_features, feature_min_season
from apex.models.common import ModelCard, RunTracker, save_artifact, save_card, save_frame
from apex.utils.logging import get_logger

log = get_logger(__name__)
GROUP = "dnf"
COX_FEATURES = ["grid", "con_dnf_rate_l20", "drv_dnf_rate_l10", "circuit_dnf_prior", "drv_starts_log"]


def survival_frame(cat: DataCatalog) -> pd.DataFrame:
    res = cat.results()
    res = res[~res["status_category"].isin(["did_not_start", "withdrawn"]) & (res["season"] >= feature_min_season())].copy()
    race_laps = res.groupby("race_id")["laps"].transform("max").replace(0, np.nan)
    res["duration"] = (res["laps"] / race_laps).clip(0.001, 1.0)
    res["event"] = res["is_dnf"].astype(int)
    res["event_mechanical"] = (res["status_category"] == "mechanical").astype(int)
    res["event_incident"] = res["status_category"].isin(["accident", "collision"]).astype(int)
    # cause known if the season records causes for retirements
    known = res[res["is_dnf"]].groupby("season")["status_category"].apply(lambda s: (s != "other").mean())
    res["cause_recorded_season"] = res["season"].map(known).fillna(0) > 0.5
    feats = build_race_features(cat.results(), cat.qualifying(), cat.races(), cat.sprint_results(),
                                min_season=feature_min_season())
    keep = ["race_id", "driver_id", "con_dnf_rate_l20", "drv_dnf_rate_l10", "drv_starts"]
    res = res.merge(feats[keep], on=["race_id", "driver_id"], how="left")
    res["drv_starts_log"] = np.log1p(res["drv_starts"].fillna(0))
    res = res.sort_values("date")
    # circuit DNF prior from earlier races at the circuit (expanding mean, shifted per circuit-race)
    circ = res.groupby(["circuit_id", "race_id"], sort=False)["event"].mean().reset_index()
    circ["circuit_dnf_prior"] = circ.groupby("circuit_id")["event"].transform(lambda s: s.shift(1).expanding().mean())
    res = res.merge(circ[["race_id", "circuit_dnf_prior"]], on="race_id", how="left")
    res["grid"] = res["grid"].replace(0, 20)
    return res


def kaplan_meier(df: pd.DataFrame, by: str | None = None, event_col: str = "event",
                 groups: list[str] | None = None) -> pd.DataFrame:
    from lifelines import KaplanMeierFitter

    out = []
    sets = [("all", df)] if by is None else [(g, df[df[by] == g]) for g in (groups or df[by].dropna().unique())]
    grid = np.linspace(0, 1, 51)
    for name, d in sets:
        if len(d) < 15:
            continue
        km = KaplanMeierFitter().fit(d["duration"], d[event_col])
        sf = km.survival_function_at_times(grid).to_numpy()
        ci = km.confidence_interval_survival_function_
        lo = np.interp(grid, ci.index.to_numpy(), ci.iloc[:, 0].to_numpy())
        hi = np.interp(grid, ci.index.to_numpy(), ci.iloc[:, 1].to_numpy())
        out.append(pd.DataFrame({"group": str(name), "distance": grid, "survival": sf, "ci_low": lo, "ci_high": hi,
                                 "n": len(d), "events": int(d[event_col].sum())}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fit_cox(train: pd.DataFrame, event_col: str = "event") -> Any:
    from lifelines import CoxPHFitter

    d = train[COX_FEATURES + ["duration", event_col]].copy()
    d[COX_FEATURES] = d[COX_FEATURES].fillna(d[COX_FEATURES].median())
    return CoxPHFitter(penalizer=0.05).fit(d, duration_col="duration", event_col=event_col)


def concordance(model: Any, test: pd.DataFrame, event_col: str = "event", med: pd.Series | None = None) -> float:
    from lifelines.utils import concordance_index

    X = test[COX_FEATURES].fillna(med if med is not None else test[COX_FEATURES].median())
    risk = model.predict_partial_hazard(X)
    return float(concordance_index(test["duration"], -risk, test[event_col]))


def train_dnf_survival(cat: DataCatalog) -> dict[str, Any]:
    df = survival_frame(cat)
    seasons = sorted(df["season"].unique())
    if len(seasons) < 2:
        raise RuntimeError("need >= 2 seasons for survival evaluation")
    tracker = RunTracker(f"{GROUP}.cox", cat.dataset, {"features": COX_FEATURES})
    test_season = seasons[-1] if df[df["season"] == seasons[-1]]["event"].sum() >= 5 else seasons[-2]
    train, test = df[df["season"] < test_season], df[df["season"] == test_season]
    med = train[COX_FEATURES].median()
    results: dict[str, Any] = {"test_season": int(test_season)}
    cox = fit_cox(train)
    results["any_dnf"] = {"c_index_test": concordance(cox, test, "event", med),
                          "summary": cox.summary[["coef", "exp(coef)", "p"]].round(4).reset_index().to_dict(orient="records")}
    cause_df = df[df["cause_recorded_season"]]
    cause_seasons = sorted(cause_df["season"].unique())
    for cause in ("mechanical", "incident"):
        col = f"event_{cause}"
        if len(cause_seasons) >= 2 and cause_df[col].sum() >= 20:
            ts = cause_seasons[-1]
            tr, te = cause_df[cause_df["season"] < ts], cause_df[cause_df["season"] == ts]
            m = fit_cox(tr, col)
            results[cause] = {"seasons": [int(s) for s in cause_seasons], "test_season": int(ts),
                              "c_index_test": concordance(m, te, col, tr[COX_FEATURES].median()),
                              "summary": m.summary[["coef", "exp(coef)", "p"]].round(4).reset_index().to_dict(orient="records")}
        else:
            results[cause] = {"status": "unavailable", "reason": "cause not recorded in enough seasons",
                              "seasons_with_causes": [int(s) for s in cause_seasons]}
    final = fit_cox(df)
    save_artifact(cat.dataset, GROUP, "cox_any", {"model": final, "features": COX_FEATURES,
                                                  "medians": df[COX_FEATURES].median()})
    save_frame(cat.dataset, GROUP, "survival_frame",
               df[["race_id", "season", "driver_id", "constructor_id", "constructor_name", "full_name", "duration",
                   "event", "event_mechanical", "event_incident", "cause_recorded_season", "status_category",
                   *COX_FEATURES]])
    card = ModelCard(
        name="cox_any", group=GROUP, title="DNF survival model (Cox PH, race distance)",
        research_question="How does retirement risk evolve over race distance, and which pre-race factors shift it?",
        dataset=cat.dataset, target="Time (fraction of race distance) to retirement; finishers right-censored",
        features=COX_FEATURES, architecture="Kaplan-Meier + Cox proportional hazards (lifelines, L2 penalty 0.05)",
        baseline="Concordance 0.5 = random ordering of risk",
        training_procedure="Covariates known before the start; rolling rates from previous races only.",
        validation=f"Train seasons < {test_season}, test season {test_season} (concordance index).",
        metrics=results,
        limitations=["Proportional-hazards assumption is approximate (lap-1 incidents create an early spike).",
                     "Jolpica stores most 2024+ retirements as 'Retired' without a cause; cause-specific models are "
                     "restricted to seasons with recorded causes.",
                     "Mechanical failures depend on unobserved component usage (power-unit mileage, penalties)."]
        + (["Trained on SYNTHETIC demo data."] if cat.is_synthetic else []),
        data_summary={"rows": len(df), "events": int(df["event"].sum()), "seasons": [int(s) for s in seasons]},
    )
    save_card(card)
    tracker.finish({"c_index_test": results["any_dnf"]["c_index_test"]})
    log.info("DNF survival: c-index %.3f", results["any_dnf"]["c_index_test"])
    return {"c_index_any": results["any_dnf"]["c_index_test"],
            "mechanical": results["mechanical"].get("c_index_test", "unavailable"),
            "incident": results["incident"].get("c_index_test", "unavailable")}
