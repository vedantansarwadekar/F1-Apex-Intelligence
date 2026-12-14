"""Analytical tools for the Apex Race Engineer.

Every tool returns a :class:`ToolResult` whose ``summary`` contains numbers computed in Python from the
warehouse / models / simulators, plus ``sources`` (citations). The LLM (if any) only explains these results.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from apex.data.catalog import DataCatalog
from apex.models.common import to_jsonable


@dataclass
class ToolResult:
    tool: str
    ok: bool
    summary: str
    data: Any = None
    sources: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "ok": self.ok, "summary": self.summary, "data": to_jsonable(self.data),
                "sources": self.sources}


def _race_label(cat: DataCatalog, rid: str) -> str:
    return cat.race_label(rid)


def _src(cat: DataCatalog, what: str) -> str:
    return f"[{cat.dataset} warehouse: {what}]"


def _name(cat: DataCatalog, driver_id: str) -> str:
    d = cat.drivers()
    hit = d[d["driver_id"] == driver_id]
    return str(hit.iloc[0]["full_name"]) if not hit.empty else driver_id


def _code(cat: DataCatalog, driver_id: str) -> str:
    d = cat.drivers()
    hit = d[d["driver_id"] == driver_id]
    return str(hit.iloc[0]["code"]) if not hit.empty else driver_id


def _need(cond: bool, tool: str, msg: str) -> ToolResult | None:
    return None if cond else ToolResult(tool, False, msg)


# ------------------------------------------------------------------ results & stats
def race_results(cat: DataCatalog, race_id: str) -> ToolResult:
    res = cat.results()
    r = res[res["race_id"] == race_id].sort_values("position_order")
    if r.empty:
        return ToolResult("race_results", False, f"No results stored for {race_id}.")
    top = "; ".join(f"P{x.position_order} {x.full_name} ({x.constructor_name}, grid {x.grid})" for x in r.head(5).itertuples())
    dnf = r[r["is_dnf"]]
    s = f"{_race_label(cat, race_id)}: {top}. Retirements: {len(dnf)}" + (
        " (" + ", ".join(f"{x.full_name}: {x.status}" for x in dnf.itertuples()) + ")" if len(dnf) else "") + "."
    return ToolResult("race_results", True, s, r[["position_order", "full_name", "constructor_name", "grid", "points",
                                                  "status"]].head(20), [_src(cat, f"results {race_id}")])


def driver_stats(cat: DataCatalog, driver_id: str, season: int | None = None) -> ToolResult:
    from apex.analytics.historical import driver_season_summary

    res = cat.results()
    r = res[res["driver_id"] == driver_id]
    if r.empty:
        return ToolResult("driver_stats", False, f"No results for driver {driver_id}.")
    season = season or int(r["season"].max())
    s = driver_season_summary(r[r["season"] == season], cat.qualifying())
    if s.empty:
        return ToolResult("driver_stats", False, f"No {season} results for {_name(cat, driver_id)}.")
    x = s.iloc[0]
    txt = (f"{_name(cat, driver_id)} in {season}: {int(x['races'])} starts, {x['points']:g} points, {int(x['wins'])} wins, "
           f"{int(x['podiums'])} podiums, average finish {x['avg_finish']:.2f}, average grid {x['avg_grid']:.2f}, "
           f"{int(x['dnfs'])} DNFs.")
    return ToolResult("driver_stats", True, txt, s, [_src(cat, f"results {season}")])


def compare_drivers(cat: DataCatalog, a: str, b: str, season: int | None = None) -> ToolResult:
    from apex.analytics.historical import teammate_head_to_head

    res = cat.results()
    season = season or int(res["season"].max())
    rs = res[res["season"] == season]
    ra, rb = rs[rs["driver_id"] == a], rs[rs["driver_id"] == b]
    if ra.empty or rb.empty:
        return ToolResult("compare_drivers", False, f"Both drivers need results in {season}.")
    common = ra.merge(rb, on="race_id", suffixes=("_a", "_b"))
    both = common[~common["is_dnf_a"] & ~common["is_dnf_b"]]
    a_ahead = int((both["position_order_a"] < both["position_order_b"]).sum())
    q = cat.qualifying()
    qs = q[q["season"] == season]
    qa = qs[qs["driver_id"] == a][["race_id", "position"]].merge(qs[qs["driver_id"] == b][["race_id", "position"]],
                                                                   on="race_id", suffixes=("_a", "_b"))
    qa_ahead = int((qa["position_a"] < qa["position_b"]).sum())
    na, nb = _name(cat, a), _name(cat, b)
    txt = (f"{season}: {na} {ra['points'].sum():g} pts (avg finish {ra['position'].mean():.2f}) vs {nb} "
           f"{rb['points'].sum():g} pts (avg finish {rb['position'].mean():.2f}). In {len(both)} races both finished, "
           f"{na} finished ahead {a_ahead} times. Qualifying head-to-head: {na} ahead in {qa_ahead} of {len(qa)}.")
    h2h = teammate_head_to_head(res, q, a, season)
    if not h2h.empty and b in set(h2h["teammate_id"]):
        row = h2h[h2h["teammate_id"] == b].iloc[0]
        txt += f" As teammates: race sign-test p = {row['race_p_value']:.3f}, qualifying p = {row['quali_p_value']:.3f}."
    return ToolResult("compare_drivers", True, txt, {"race_a_ahead": a_ahead, "races_both_finished": len(both),
                                                     "quali_a_ahead": qa_ahead, "quali_compared": len(qa)},
                      [_src(cat, f"results & qualifying {season}")])


def circuit_info(cat: DataCatalog, circuit_id: str) -> ToolResult:
    from apex.analytics.historical import circuit_winners
    from apex.strategy.calibration import circuit_sc_rates

    c = cat.circuits()
    hit = c[c["circuit_id"] == circuit_id]
    if hit.empty:
        return ToolResult("circuit_info", False, f"Unknown circuit {circuit_id}.")
    x = hit.iloc[0]
    winners = circuit_winners(cat.results(), circuit_id).head(5)
    txt = f"{x['circuit_name']} ({x['locality']}, {x['country']})."
    if not winners.empty:
        txt += " Recent winners: " + "; ".join(f"{w.season} {w.full_name} ({w.constructor_name})" for w in winners.itertuples()) + "."
    rates = circuit_sc_rates(cat)
    r = rates[rates["circuit_id"] == circuit_id] if not rates.empty else rates
    if not r.empty:
        txt += (f" Safety Cars per race (shrunk estimate, {int(r['races'].iloc[0])} race(s) with lap data): "
                f"{r['sc_per_race'].iloc[0]:.2f}; VSC: {r['vsc_per_race'].iloc[0]:.2f}.")
    srcs = [_src(cat, "circuits, results, race events")]
    ret = search_documents(cat, f"{x['circuit_name']} {x['locality']}", k=2, source_types=["wikipedia"])
    if ret.ok:
        txt += " Background: " + ret.summary[:400]
        srcs += ret.sources
    return ToolResult("circuit_info", True, txt, {"winners": winners, "sc": r}, srcs)


def search_documents(cat: DataCatalog, query: str, k: int = 4, source_types: list[str] | None = None) -> ToolResult:
    from apex.rag.index import get_retriever

    ret = get_retriever(cat.dataset)
    if ret is None:
        return ToolResult("search_documents", False, "RAG index not built (run `python -m apex rag build`).")
    hits = ret.search(query, k=k, source_types=source_types)
    if hits.empty:
        return ToolResult("search_documents", False, "No relevant documents found.")
    parts = [f"{h.citation} {h.heading}: {h.text[:500].strip()}" for h in hits.itertuples()]
    return ToolResult("search_documents", True, "\n".join(parts), hits[["doc_id", "heading", "score", "citation"]],
                      list(dict.fromkeys(hits["citation"])))


# ------------------------------------------------------------------ laps, stints, tyres
def stint_analysis(cat: DataCatalog, race_id: str, driver_code: str) -> ToolResult:
    from apex.analytics.historical import representative_laps
    from apex.models.tire_degradation.degradation import stint_fits

    laps = cat.laps(race_id)
    if laps.empty:
        return ToolResult("stint_analysis", False, f"No lap timing for {race_id}.")
    d = laps[laps["driver_code"] == driver_code]
    if d.empty:
        return ToolResult("stint_analysis", False, f"No laps for {driver_code} in {race_id}.")
    clean = representative_laps(laps)
    field_med = clean.groupby("lap_number")["lap_time_s"].median()
    fits = stint_fits(clean[clean["driver_code"] == driver_code], min_laps=5)
    rows = []
    for st, g in d.groupby("stint"):
        cg = clean[(clean["driver_code"] == driver_code) & (clean["stint"] == st)]
        delta = (cg.set_index("lap_number")["lap_time_s"] - field_med.reindex(cg["lap_number"]).to_numpy()).median() if not cg.empty else np.nan
        traffic = int((g["position"].diff().fillna(0) > 0).sum())
        f = fits[fits["stint"] == st]
        rows.append({"stint": int(st), "compound": g["compound"].iloc[0], "laps": f"{int(g['lap_number'].min())}-{int(g['lap_number'].max())}",
                     "clean_laps": len(cg), "median_clean_lap_s": float(cg["lap_time_s"].median()) if not cg.empty else np.nan,
                     "median_delta_to_field_s": float(delta) if delta == delta else np.nan,
                     "raw_deg_s_per_lap": float(f["raw_slope_s_per_lap"].iloc[0]) if not f.empty else np.nan,
                     "positions_lost_on_track": traffic})
    t = pd.DataFrame(rows)
    parts = []
    for r in t.itertuples():
        seg = f"stint {r.stint} ({r.compound}, laps {r.laps}): median clean lap {r.median_clean_lap_s:.3f} s"
        if r.median_delta_to_field_s == r.median_delta_to_field_s:
            seg += f", {r.median_delta_to_field_s:+.3f} s vs field median"
        if r.raw_deg_s_per_lap == r.raw_deg_s_per_lap:
            seg += f", raw degradation slope {r.raw_deg_s_per_lap:+.3f} s/lap"
        seg += f", lost {r.positions_lost_on_track} position(s) on track"
        parts.append(seg)
    worst = t.sort_values("median_delta_to_field_s", ascending=False).iloc[0] if t["median_delta_to_field_s"].notna().any() else None
    txt = f"{driver_code} in {_race_label(cat, race_id)}: " + "; ".join(parts) + "."
    if worst is not None:
        txt += (f" Slowest relative pace in stint {int(worst['stint'])}. Raw slopes include the fuel-burn effect "
                "(true degradation is larger) and traffic is only approximated.")
    return ToolResult("stint_analysis", True, txt, t, [_src(cat, f"laps {race_id} (OpenF1 timing)")])


def tyre_degradation(cat: DataCatalog, race_id: str) -> ToolResult:
    from apex.models.common import load_frame

    pooled = load_frame(cat.dataset, "tire_degradation", "pooled_race_models")
    if pooled is None:
        return ToolResult("tyre_degradation", False, "Degradation models not trained (`python -m apex train laptime`).")
    p = pooled[pooled["race_id"] == race_id]
    if p.empty:
        return ToolResult("tyre_degradation", False, f"No pooled degradation model for {race_id} (too few clean laps).")
    parts = [f"{r.compound}: {r.slope_s_per_lap:+.3f} s/lap (95% CI {r.ci_low:+.3f} to {r.ci_high:+.3f}, {int(r.laps)} laps), "
             f"offset {r.offset_s:+.2f} s vs {r.reference_compound}" for r in p.itertuples()]
    t0 = p.iloc[0]
    txt = (f"Pooled degradation model for {_race_label(cat, race_id)} (R^2 {t0['r2']:.2f}): " + "; ".join(parts) +
           f". Race-lap trend (fuel burn + track evolution): {t0['lap_trend_s_per_lap']:+.3f} s/lap.")
    return ToolResult("tyre_degradation", True, txt, p, [_src(cat, f"laps {race_id}"), "[MODEL_DOCUMENTATION.md]"])


# ------------------------------------------------------------------ telemetry
def telemetry_comparison(cat: DataCatalog, race_id: str, session: str, code_a: str, code_b: str,
                         lap_a: int | None = None, lap_b: int | None = None) -> ToolResult:
    from apex.analytics import telemetry as T

    sessions = cat.telemetry_sessions()
    if (race_id, session) not in sessions:
        alt = [s for s in sessions if s[0] == race_id]
        if alt:
            session = alt[0][1]
        else:
            avail = ", ".join(f"{r}:{s}" for r, s in sessions) or "none"
            return ToolResult("telemetry_comparison", False,
                              f"No telemetry stored for {race_id}. Sessions with telemetry: {avail}.")
    laps = cat.laps(race_id, session)
    lap_a = lap_a or T.fastest_lap(laps, code_a)
    lap_b = lap_b or T.fastest_lap(laps, code_b)
    ta = cat.telemetry(race_id, session, [code_a], [lap_a] if lap_a else None)
    tb = cat.telemetry(race_id, session, [code_b], [lap_b] if lap_b else None)
    if ta.empty or tb.empty:
        return ToolResult("telemetry_comparison", False, f"Telemetry missing for {code_a} lap {lap_a} or {code_b} lap {lap_b}.")
    cmp = T.compare_laps(ta, tb)
    races = cat.races()
    cid = races.loc[races["race_id"] == race_id, "circuit_id"].iloc[0]
    corners = T.corners_on_lap(cat.circuit_corners(cid), ta)
    cc = T.corner_comparison(ta, tb, corners) if not corners.empty else pd.DataFrame()
    total = float(cmp["delta_time"].iloc[-1])
    txt = (f"{code_a} lap {lap_a} vs {code_b} lap {lap_b} ({_race_label(cat, race_id)} {session}): at the end of the "
           f"compared distance {code_b} is {total:+.3f} s relative to {code_a} (positive = {code_b} slower).")
    if not cc.empty:
        worst = cc.reindex(cc["time_delta_b_minus_a"].abs().sort_values(ascending=False).index).head(3)
        txt += " Largest corner-window differences: " + "; ".join(
            f"{r.corner}: {r.time_delta_b_minus_a:+.3f} s, apex {r.apex_speed_a:.0f} vs {r.apex_speed_b:.0f} km/h"
            + (f", braking point {r.braking_point_delta_m:+.0f} m" if r.braking_point_delta_m == r.braking_point_delta_m else "")
            for r in worst.itertuples()) + "."
    sa, sb = T.lap_summary(ta), T.lap_summary(tb)
    txt += (f" Top speed {sa['top_speed']:.0f} vs {sb['top_speed']:.0f} km/h; full throttle {sa['full_throttle_pct']:.0f}% "
            f"vs {sb['full_throttle_pct']:.0f}% of lap time. (Speed/throttle/brake/gear are measured channels; deltas, "
            "braking points and apex speeds are derived.)")
    return ToolResult("telemetry_comparison", True, txt, {"corners": cc, "total_delta_s": total},
                      [_src(cat, f"telemetry {race_id} {session} (OpenF1 car_data/location)"),
                       "[MultiViewer circuit corners]"])


# ------------------------------------------------------------------ models
def race_prediction(cat: DataCatalog, race_id: str, mode: str = "post") -> ToolResult:
    from apex.models.race_prediction.predict import race_predictions

    pred = race_predictions(cat, race_id, mode)
    t = pred["table"]
    if t.empty and mode == "post":
        pred = race_predictions(cat, race_id, "pre")
        t, mode = pred["table"], "pre"
    if t.empty:
        return ToolResult("race_prediction", False, pred["message"])
    top = t.head(5)
    parts = []
    for r in top.itertuples():
        seg = f"{r.full_name}"
        if hasattr(r, "p_win"):
            seg += f" win {r.p_win:.1%}"
        if hasattr(r, "p_podium"):
            seg += f", podium {r.p_podium:.1%}"
        if hasattr(r, "exp_position"):
            seg += f", expected P{r.exp_position:.1f}"
        parts.append(seg)
    txt = f"{mode}-qualifying prediction for {_race_label(cat, race_id)} ({pred['message']}): " + "; ".join(parts) + "."
    if pred["source"] == "backtest" and "position_order" in t:
        w = t.sort_values("position_order").iloc[0]
        txt += f" Actual winner: {w['full_name']} (model win probability {w.get('p_win', float('nan')):.1%})."
    return ToolResult("race_prediction", True, txt, t.head(20), [f"[race prediction models, {cat.dataset}]",
                                                                 "[MODEL_DOCUMENTATION.md#race-prediction]"])


def dnf_risk(cat: DataCatalog, race_id: str) -> ToolResult:
    from apex.simulation.builder import dnf_probabilities, entry_list

    ents = entry_list(cat, race_id)
    p, src = dnf_probabilities(cat, race_id, ents["driver_id"].tolist())
    ents["p_dnf"] = ents["driver_id"].map(p)
    ents = ents.sort_values("p_dnf", ascending=False)
    txt = (f"Retirement risk for {_race_label(cat, race_id)} ({src}): " +
           "; ".join(f"{r.code} {r.p_dnf:.1%}" for r in ents.head(6).itertuples()) +
           f". Expected retirements: {ents['p_dnf'].sum():.1f}. DNF models show little skill beyond base rates "
           "(see Model Evaluation).")
    return ToolResult("dnf_risk", True, txt, ents, [f"[{src}]"])


def safety_car_risk(cat: DataCatalog, race_id: str) -> ToolResult:
    from apex.models.safety_car.trainer import race_sc_timeline
    from apex.strategy.calibration import circuit_sc_rates

    races = cat.races()
    row = races[races["race_id"] == race_id]
    if row.empty:
        return ToolResult("safety_car_risk", False, "Unknown race.")
    cid, date = row.iloc[0]["circuit_id"], row.iloc[0]["date"]
    rates = circuit_sc_rates(cat, before_date=date)
    r = rates[rates["circuit_id"] == cid] if not rates.empty else rates
    glob = rates.attrs.get("global", {}) if not rates.empty else {}
    if not r.empty:
        sc = float(r["sc_per_race"].iloc[0])
        txt = (f"Before {_race_label(cat, race_id)}, this circuit averaged {sc:.2f} Safety Cars per race "
               f"(from {int(r['races'].iloc[0])} earlier race(s) with timing data, shrunk to the global "
               f"{glob.get('SC', float('nan')):.2f}); P(at least one SC) ≈ {1 - np.exp(-sc):.0%} under a Poisson assumption.")
    elif glob:
        sc = float(glob.get("SC", 0.6))
        txt = f"No earlier races at this circuit in the timing data; global rate {sc:.2f} SC per race (P≥1 ≈ {1 - np.exp(-sc):.0%})."
    else:
        return ToolResult("safety_car_risk", False, "No race-event history available.")
    tl = race_sc_timeline(cat, race_id)
    if not tl.empty:
        best = tl["best_model"].iloc[0]
        peak = tl.sort_values(best, ascending=False).iloc[0]
        txt += (f" Out-of-sample lap model ({best}): highest predicted P(SC/VSC in next 5 laps) {peak[best]:.1%} at lap "
                f"{int(peak['lap'])}.")
    ev = cat.race_events()
    actual = ev[ev["race_id"] == race_id] if not ev.empty else ev
    if race_id in set(cat.lap_race_ids()):
        txt += " Actual neutralisations: " + (", ".join(f"{e.event_type} laps {e.start_lap}-{e.end_lap}" for e in actual.itertuples()) or "none") + "."
    return ToolResult("safety_car_risk", True, txt, {"timeline": tl, "circuit": r},
                      [_src(cat, "race events (OpenF1 race control)"), "[Safety Car models]"])


def radio_analysis(cat: DataCatalog, race_id: str, driver_code: str | None = None) -> ToolResult:
    from apex.models.common import load_frame

    msgs = load_frame(cat.dataset, "radio_nlp", "messages")
    if msgs is None or msgs.empty:
        return ToolResult("radio_analysis", False, "Radio messages not processed (`python -m apex train radio`).")
    m = msgs[msgs["race_id"] == race_id]
    if driver_code:
        m = m[m["driver_code"] == driver_code]
    if m.empty:
        return ToolResult("radio_analysis", False, f"No transcribed radio for {race_id}" + (f" / {driver_code}" if driver_code else "") + ".")
    counts = m["predicted_label"].value_counts()
    ex = m.sort_values("lap_number").head(6)
    txt = (f"{len(m)} radio clips ({'driver ' + driver_code if driver_code else 'all drivers'}) in {_race_label(cat, race_id)}; "
           "categories: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + ". Examples: " +
           " | ".join(f"lap {int(r.lap_number) if r.lap_number == r.lap_number else '?'} {r.driver_code}: \"{str(r.transcript)[:80]}\" [{r.predicted_label}, tone {r.tone}]" for r in ex.itertuples()) +
           ". Transcripts are automatic (Whisper) and may contain errors.")
    return ToolResult("radio_analysis", True, txt, m.head(50), [f"[radio transcripts {cat.dataset}: OpenF1 clips, Whisper ASR]"])


# ------------------------------------------------------------------ strategy & simulation
def strategy_recommendation(cat: DataCatalog, race_id: str) -> ToolResult:
    from apex.strategy import engine as E
    from apex.strategy.calibration import get_params
    from apex.strategy.dp import solve

    if race_id not in set(cat.lap_race_ids()):
        return ToolResult("strategy_recommendation", False, f"Strategy calibration needs lap data for {race_id}.")
    p = get_params(cat, race_id)
    sol = solve(p)
    plan = sol.nominal_plan()
    tab = E.best_per_family(E.enumerate_plans(p, step=1))
    rule = E.rule_based_plan(p)
    det_best = float(tab["race_time_s"].iloc[0])
    txt = (f"Calibrated simulator for {_race_label(cat, race_id)} ({p.total_laps} laps, pit loss {p.pit_loss_s:.1f} s "
           f"[{p.provenance.get('pit_loss')}], SC hazard {p.sc_hazard_per_lap:.3f}/lap): DP optimal policy starts on "
           f"{sol.best_start}; green-flag plan {E.plan_label(plan)} (expected race time incl. SC risk "
           f"{sol.expected_time_s:.1f} s). Best deterministic plans: " +
           "; ".join(f"{r.label} ({r.delta_to_best_s:+.1f} s)" for r in tab.head(4).itertuples()) +
           f". Rule-based baseline {E.plan_label(rule)} is {E.plan_race_time(p, rule) - det_best:+.1f} s vs best. "
           "Optimal only within this simulator's assumptions (single car, no traffic).")
    return ToolResult("strategy_recommendation", True, txt, {"top_plans": tab.head(8), "plan": plan,
                                                            "provenance": p.provenance},
                      [_src(cat, f"calibrated strategy parameters {race_id}"), "[knowledge/strategy_concepts.md]"])


def pit_decision(cat: DataCatalog, race_id: str, lap: int, compound: str | None = None, tyre_age: int | None = None,
                 sc: bool = False, used: list[str] | None = None) -> ToolResult:
    from apex.strategy.calibration import get_params
    from apex.strategy.dp import solve

    if race_id not in set(cat.lap_race_ids()):
        return ToolResult("pit_decision", False, f"Pit decisions need a calibrated race with lap data ({race_id}).")
    p = get_params(cat, race_id)
    compound = compound or "MEDIUM"
    tyre_age = tyre_age if tyre_age is not None else min(lap, 20)
    used_set = frozenset(used or [compound])
    sol = solve(p)
    act_green = sol.action(lap, compound, tyre_age, used_set, False)
    act_sc = sol.action(lap, compound, tyre_age, used_set, True)
    ci = sol.compounds.index(compound)
    u = sum(1 << sol.compounds.index(x) for x in used_set)
    v_stay = float(sol.value[lap, ci, u, int(sc), min(tyre_age, sol.value.shape[-1] - 1)])
    txt = (f"At the end of lap {lap} of {p.total_laps} on {compound} tyres aged {tyre_age} laps "
           f"(compounds used: {', '.join(sorted(used_set))}): DP policy says '{act_green}' under green flag and "
           f"'{act_sc}' if the lap is neutralised (SC/VSC). Expected remaining race time with optimal play "
           f"{v_stay:.1f} s. Pit loss {p.pit_loss_s:.1f} s green vs {p.pit_loss_s * p.sc_pit_loss_factor:.1f} s under SC "
           f"(factor = ASSUMPTION {p.sc_pit_loss_factor}).")
    return ToolResult("pit_decision", True, txt, {"green": act_green, "sc": act_sc},
                      [_src(cat, f"strategy parameters {race_id}"), "[DP optimiser]"])


def undercut(cat: DataCatalog, race_id: str, lap: int, gap_s: float = 1.5, defender_age: int | None = None,
             compound_old: str = "MEDIUM", compound_new: str = "HARD") -> ToolResult:
    from apex.strategy.calibration import get_params
    from apex.strategy.engine import undercut_analysis

    if race_id not in set(cat.lap_race_ids()):
        return ToolResult("undercut", False, f"Undercut analysis needs calibration from lap data ({race_id}).")
    p = get_params(cat, race_id)
    t = undercut_analysis(p, lap, gap_s, defender_age if defender_age is not None else min(lap, 20), compound_old, compound_new)
    if t.empty:
        return ToolResult("undercut", False, "Too close to the end of the race.")
    ok = t[t["undercut_successful"]]
    txt = (f"Undercut model for {_race_label(cat, race_id)}, attacker {gap_s:.1f} s behind pitting on lap {lap} "
           f"({compound_old} -> {compound_new}): attacker gain if the defender stops 1 lap later "
           f"{t['attacker_gain_s'].iloc[0]:+.2f} s, 3 laps later {t['attacker_gain_s'].iloc[min(2, len(t) - 1)]:+.2f} s. ")
    txt += (f"The undercut succeeds if the defender waits >= {int(ok['defender_delay_laps'].min())} lap(s)." if not ok.empty
            else "The undercut does not overcome the gap within 6 laps (an overcut by the defender holds position).")
    txt += f" Uses estimated degradation ({p.provenance.get('tyres')}); traffic not modelled."
    return ToolResult("undercut", True, txt, t, [_src(cat, f"strategy parameters {race_id}"), "[knowledge/strategy_concepts.md]"])


def simulate_race_tool(cat: DataCatalog, race_id: str, sc_lap: int | None = None, rain_from: int | None = None,
                       rain_to: int | None = None, n_sims: int = 1000, seed: int = 42) -> ToolResult:
    from apex.simulation.builder import build_simulation
    from apex.strategy.model import WeatherScenario

    weather = WeatherScenario(rain_from, rain_to or rain_from + 10) if rain_from else None
    try:
        base = build_simulation(cat, race_id, "recent_form", n_sims=n_sims, seed=seed)
        alt = build_simulation(cat, race_id, "recent_form", n_sims=n_sims, seed=seed, forced_sc_lap=sc_lap,
                               weather=weather) if (sc_lap or weather) else None
    except Exception as exc:
        return ToolResult("simulate_race", False, f"Simulation failed: {exc}")
    t = base["table"]
    txt = (f"Monte Carlo ({n_sims} races, seed {seed}) for {_race_label(cat, race_id)}: " +
           "; ".join(f"{r.code} win {r.p_win:.1%}, podium {r.p_podium:.1%}" for r in t.head(4).itertuples()) +
           f". P(at least one SC) {base['p_safety_car']:.0%}.")
    data: dict[str, Any] = {"baseline": t}
    if alt is not None:
        ta = alt["table"].set_index("code")
        tb = t.set_index("code")
        delta = (ta["p_win"] - tb["p_win"]).sort_values(ascending=False)
        scen = (f"Safety Car on lap {sc_lap}" if sc_lap else "") + (f"{' and ' if sc_lap else ''}rain laps {rain_from}-{rain_to or rain_from + 10}" if weather else "")
        txt += (f" Scenario '{scen}': biggest win-probability gains " +
                ", ".join(f"{c} {v:+.1%}" for c, v in delta.head(3).items()) + "; biggest losses " +
                ", ".join(f"{c} {v:+.1%}" for c, v in delta.tail(2).items()) + ".")
        data["scenario"] = alt["table"]
    txt += f" Sources: pace {base['sources']['pace']}; DNF {base['sources']['dnf']}; grid {base['sources']['grid']}."
    return ToolResult("simulate_race", True, txt, data, [f"[Monte Carlo race simulator, {cat.dataset}]"])


def race_report(cat: DataCatalog, race_id: str) -> ToolResult:
    from apex.rag.documents import race_report_text

    t = race_report_text(cat, race_id)
    if not t:
        return ToolResult("race_report", False, f"No results for {race_id}.")
    return ToolResult("race_report", True, t, None, [f"[Race report {race_id}, generated from {cat.dataset} data]"])


# ------------------------------------------------------------------ registry (for LLM tool calling)
TOOL_SPECS: dict[str, dict[str, Any]] = {
    "race_results": {"fn": race_results, "desc": "Classification of a race.", "params": {"race_id": "string"}},
    "driver_stats": {"fn": driver_stats, "desc": "Season statistics for a driver.",
                     "params": {"driver_id": "string", "season": "integer"}},
    "compare_drivers": {"fn": compare_drivers, "desc": "Head-to-head comparison of two drivers in a season.",
                        "params": {"a": "string", "b": "string", "season": "integer"}},
    "circuit_info": {"fn": circuit_info, "desc": "Circuit facts, recent winners, Safety Car rates.",
                     "params": {"circuit_id": "string"}},
    "search_documents": {"fn": search_documents, "desc": "Retrieve documentation / knowledge / race reports.",
                         "params": {"query": "string"}},
    "stint_analysis": {"fn": stint_analysis, "desc": "Per-stint pace, degradation and positions for a driver.",
                       "params": {"race_id": "string", "driver_code": "string"}},
    "tyre_degradation": {"fn": tyre_degradation, "desc": "Pooled tyre degradation estimates for a race.",
                         "params": {"race_id": "string"}},
    "telemetry_comparison": {"fn": telemetry_comparison, "desc": "Compare two drivers' telemetry laps.",
                             "params": {"race_id": "string", "session": "string", "code_a": "string", "code_b": "string"}},
    "race_prediction": {"fn": race_prediction, "desc": "Win/podium/position probabilities for a race.",
                        "params": {"race_id": "string", "mode": "string"}},
    "dnf_risk": {"fn": dnf_risk, "desc": "Driver retirement probabilities for a race.", "params": {"race_id": "string"}},
    "safety_car_risk": {"fn": safety_car_risk, "desc": "Safety Car likelihood for a race.", "params": {"race_id": "string"}},
    "radio_analysis": {"fn": radio_analysis, "desc": "Team-radio messages by category for a race/driver.",
                       "params": {"race_id": "string", "driver_code": "string"}},
    "strategy_recommendation": {"fn": strategy_recommendation, "desc": "Optimal pit strategy for a race (simulator).",
                                "params": {"race_id": "string"}},
    "pit_decision": {"fn": pit_decision, "desc": "Should the car pit now? (DP policy).",
                     "params": {"race_id": "string", "lap": "integer", "compound": "string", "tyre_age": "integer",
                                "sc": "boolean"}},
    "undercut": {"fn": undercut, "desc": "Undercut / overcut analysis.",
                 "params": {"race_id": "string", "lap": "integer", "gap_s": "number"}},
    "simulate_race": {"fn": simulate_race_tool, "desc": "Monte Carlo race simulation with optional SC lap / rain.",
                      "params": {"race_id": "string", "sc_lap": "integer", "rain_from": "integer"}},
    "race_report": {"fn": race_report, "desc": "Generate a factual race report.", "params": {"race_id": "string"}},
}


def ollama_tool_schemas() -> list[dict[str, Any]]:
    out = []
    for name, spec in TOOL_SPECS.items():
        props = {k: {"type": v} for k, v in spec["params"].items()}
        out.append({"type": "function", "function": {"name": name, "description": spec["desc"],
                                                     "parameters": {"type": "object", "properties": props,
                                                                    "required": list(spec["params"])[:1]}}})
    return out


def call_tool(cat: DataCatalog, name: str, args: dict[str, Any]) -> ToolResult:
    spec = TOOL_SPECS.get(name)
    if spec is None:
        return ToolResult(name, False, f"Unknown tool {name}.")
    fn: Callable[..., ToolResult] = spec["fn"]
    try:
        clean = {k: v for k, v in args.items() if k in spec["params"] and v not in (None, "")}
        return fn(cat, **clean)
    except Exception as exc:
        return ToolResult(name, False, f"Tool error: {exc!r}")
