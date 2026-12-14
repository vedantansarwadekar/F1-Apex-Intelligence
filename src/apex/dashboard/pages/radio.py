"""RAD-11 Radio Intelligence - team-radio classification, tone, timeline alignment, message context and research.

Click a message on the timeline to open its context: lap times around the call, tyre and position at that lap, pit
stops, neutralisations and race-control messages nearby, and whether telemetry is stored for that lap.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Input, Output, State, callback, dcc, html, no_update

from apex.dashboard import components as C
from apex.dashboard import data as D
from apex.dashboard import theme
from apex.models.common import load_artifact, load_card, load_frame
from apex.nlp.labeling import CATEGORIES, CATEGORY_LABELS, normalise_text
from apex.nlp.tone import tone_scores

CAT_ORDER = [c for c in CATEGORIES if c != "other"]
CAT_COLOR = {**theme.color_map(CAT_ORDER), "other": theme.OTHER}
CAT_SYMBOL = dict(zip(CATEGORIES, ["circle", "square", "diamond", "triangle-up", "triangle-down", "cross", "x", "star",
                                   "circle-open"], strict=False))
TONES = ["calm", "confident", "concerned", "urgent", "frustrated"]


def layout(state: dict[str, Any] | None = None) -> Any:
    state = state or {}
    c = D.cat()
    msgs = load_frame(c.dataset, "radio_nlp", "messages")
    raw = c.radio()
    if msgs is None or msgs.empty:
        n_raw = len(raw)
        return html.Div([
            C.empty_state("Radio models not trained" if n_raw else "No team-radio data",
                          (f"{n_raw} radio clips are stored ({int(raw['transcript'].notna().sum()) if 'transcript' in raw else 0} "
                           "transcribed). Train the NLP pipeline to classify them.") if n_raw else
                          "Team-radio clips are listed by OpenF1 and transcribed locally with Whisper (CPU). No public "
                          "transcript dataset exists, so transcripts are generated on your machine for personal research.",
                          "python -m apex ingest radio\npython -m apex train radio"),
        ])
    races = [o for o in c.race_options() if o["value"] in set(msgs["race_id"])]
    vals = [o["value"] for o in races]
    rid = state.get("race_id") if state.get("race_id") in vals else (vals[0] if vals else None)
    want = state.get("race_id")
    return html.Div([
        C.note(f"{c.race_label(want)} has no transcribed team radio (by default the first 800 clips - the opening 2024 "
               "races - are transcribed; run `python -m apex ingest radio` with a larger max_clips for more).",
               kind="note warn") if want and want not in vals else None,
        dcc.Store(id="ra-ctx-driver"),
        C.filters(C.field("Race (race-session radio)", C.dropdown("ra-race", races, rid, searchable=True), "wide"),
                  C.field("Team", C.dropdown("ra-team", [], None, clearable=True, placeholder="All teams"), "narrow"),
                  C.field("Driver", C.dropdown("ra-driver", [], None, clearable=True, placeholder="All drivers"), "narrow"),
                  C.field("Categories", C.dropdown("ra-cats", [{"label": CATEGORY_LABELS[k], "value": k} for k in CATEGORIES],
                                                   [], multi=True, placeholder="All"), "wide")),
        C.note(html.B("Interpretation: "), "only clips chosen for broadcast are published; transcripts are automatic "
               "(Whisper) and contain errors; tone labels are lexical cues, not psychological measurements.", kind="warn"),
        html.Div(id="ra-kpis", className="kpi-strip"),
        html.Div([C.panel("Radio timeline aligned to laps · click a message", C.graph("ra-timeline"), code="TLN",
                          meta="Colour + symbol = predicted category · ◇ = pit stop (in-lap) · shaded = SC/VSC/red flag"),
                  C.panel("Message context", C.loading(html.Div(id="ra-context", children=C.note("Click a message on the timeline."))),
                          code="CTX")], className="grid g-3-2"),
        C.panel("Lap times and radio · selected driver", C.graph("ra-laps"), code="LAP",
                meta="Event correlation: when were calls made relative to pace, stops and neutralisations?"),
        html.Div([C.card("Messages by category", C.graph("ra-cats-fig")),
                  C.card("Communication tone by category", C.graph("ra-tone"), meta="Lexical heuristics")], className="grid g2"),
        C.card("Messages", C.loading(html.Div(id="ra-table"))),
        html.Div([C.card("Classifier evaluation", C.loading(html.Div(id="ra-eval"))),
                  C.card("Research: does radio reveal strategy?", C.loading(html.Div(id="ra-research")))], className="grid g2"),
        C.card("Try the classifier", html.Div([
            dcc.Textarea(id="ra-text", value="The rears are gone, I have no grip at all", style={"width": "100%", "height": "60px"}),
            html.Div([html.Button("Classify", id="ra-classify", className="btn primary")], className="row",
                     style={"marginTop": "8px"}),
            html.Div(id="ra-classify-out", style={"marginTop": "8px"})])),
    ])


def _teams(c: Any, rid: str) -> dict[str, str]:
    """driver_code -> team name for a race (classification, falling back to lap data)."""
    res = c.results()
    r = res[res["race_id"] == rid]
    out = {str(x.driver_code): str(x.constructor_name) for x in r.itertuples() if isinstance(x.driver_code, str)}
    if not out:
        laps = c.laps(rid)
        if not laps.empty and "team" in laps:
            out = laps.dropna(subset=["team"]).drop_duplicates("driver_code").set_index("driver_code")["team"].to_dict()
    return out


@callback(Output("ra-race", "value", allow_duplicate=True), Input("g-race", "value"), State("ra-race", "options"),
          State("ra-race", "value"), prevent_initial_call=True)
def sync_race(race_id: str | None, opts: list[dict[str, Any]] | None, cur: str | None) -> Any:
    vals = [o["value"] for o in (opts or [])]
    return race_id if race_id in vals and race_id != cur else no_update


@callback(Output("ra-team", "options"), Output("ra-team", "value"), Input("ra-race", "value"))
def teams(rid: str | None) -> Any:
    msgs = load_frame(D.cat().dataset, "radio_nlp", "messages")
    if msgs is None or not rid:
        return [], None
    tm = _teams(D.cat(), rid)
    names = sorted({tm.get(d) for d in msgs.loc[msgs["race_id"] == rid, "driver_code"].dropna()} - {None})
    return [{"label": n, "value": n} for n in names], None


@callback(Output("ra-driver", "options"), Output("ra-driver", "value"), Input("ra-race", "value"), Input("ra-team", "value"),
          State("ra-driver", "value"))
def drivers(rid: str | None, team: str | None = None, cur: str | None = None) -> Any:
    msgs = load_frame(D.cat().dataset, "radio_nlp", "messages")
    if msgs is None or not rid:
        return [], None
    codes = sorted(msgs.loc[msgs["race_id"] == rid, "driver_code"].dropna().unique())
    if team:
        tm = _teams(D.cat(), rid)
        codes = [d for d in codes if tm.get(d) == team]
    return [{"label": d, "value": d} for d in codes], cur if cur in codes else None


def _filtered(c: Any, rid: str, team: str | None, driver: str | None, cats: list[str] | None) -> pd.DataFrame:
    msgs = load_frame(c.dataset, "radio_nlp", "messages")
    m = msgs[msgs["race_id"] == rid]
    if team:
        tm = _teams(c, rid)
        m = m[m["driver_code"].map(tm) == team]
    if driver:
        m = m[m["driver_code"] == driver]
    if cats:
        m = m[m["predicted_label"].isin(cats)]
    return m


@callback(Output("ra-kpis", "children"), Output("ra-timeline", "figure"), Output("ra-cats-fig", "figure"),
          Output("ra-tone", "figure"), Output("ra-table", "children"), Input("ra-race", "value"), Input("ra-driver", "value"),
          Input("ra-cats", "value"), Input("ra-team", "value"))
def render(rid: str | None, driver: str | None, cats: list[str] | None, team: str | None = None) -> Any:
    c = D.cat()
    msgs = load_frame(c.dataset, "radio_nlp", "messages")
    e = theme.empty_figure("Select a race")
    if msgs is None or not rid:
        return [], e, e, e, None
    m = _filtered(c, rid, team, driver, cats)
    kpis = [C.kpi("Messages", f"{len(m)}", f"{m['driver_code'].nunique()} drivers"),
            C.kpi("Aligned to a lap", f"{m['lap_number'].notna().mean():.0%}", "via lap start times"),
            C.kpi("Most common", CATEGORY_LABELS.get(m["predicted_label"].mode().iloc[0], "—") if not m.empty else "—",
                  "predicted category"),
            C.kpi("Gold-labelled", f"{int(m['gold_label'].notna().sum()) if 'gold_label' in m else 0}", "hand-annotated rows")]
    # timeline
    fig = go.Figure()
    laps = c.laps(rid)
    pits = laps[laps["is_pit_in_lap"].astype(bool)] if not laps.empty else laps
    order = sorted(m["driver_code"].dropna().unique())
    if not pits.empty:
        p = pits[pits["driver_code"].isin(order)]
        fig.add_trace(go.Scatter(x=p["lap_number"], y=p["driver_code"], mode="markers", name="Pit stop",
                                 marker=dict(symbol="diamond-open", size=12, color=theme.TEXT_2, line=dict(width=1.5)),
                                 hovertemplate="%{y}: pit in-lap %{x}<extra></extra>"))
    for cat_ in CATEGORIES:
        g = m[m["predicted_label"] == cat_].dropna(subset=["lap_number"])
        if g.empty:
            continue
        fig.add_trace(go.Scatter(x=g["lap_number"], y=g["driver_code"], mode="markers", name=CATEGORY_LABELS[cat_],
                                 marker=dict(color=CAT_COLOR[cat_], symbol=CAT_SYMBOL[cat_], size=10, line=dict(width=1, color=theme.SURFACE)),
                                 customdata=np.column_stack([g.index.to_numpy(), g["transcript"], g["tone"]]),
                                 hovertemplate="%{y} L%{x}: \"%{customdata[1]}\"<br>tone: %{customdata[2]}<br><i>click for context</i><extra>" +
                                               CATEGORY_LABELS[cat_] + "</extra>"))
    ev = c.race_events()
    ev = ev[ev["race_id"] == rid] if not ev.empty else ev
    for x in ev.itertuples():
        fig.add_vrect(x0=x.start_lap - 0.5, x1=(x.end_lap if pd.notna(x.end_lap) else x.start_lap) + 0.5,
                      fillcolor=theme.RED if x.event_type == "RED" else theme.AMBER, opacity=0.08, line_width=0)
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(categoryorder="array", categoryarray=order, showgrid=False)
    theme.style(fig, height=max(320, 60 + 22 * len(order)), margin=dict(l=56, r=16, t=48, b=44))
    # categories
    vc = m["predicted_label"].value_counts().reindex(CATEGORIES).dropna()
    f2 = go.Figure(go.Bar(x=vc.values, y=[CATEGORY_LABELS[k] for k in vc.index], orientation="h",
                          marker=dict(color=theme.SERIES[0]), hovertemplate="%{y}: %{x}<extra></extra>"))
    f2.update_yaxes(autorange="reversed", showgrid=False)
    theme.style(f2, height=320, margin=dict(l=150, r=16, t=16, b=40))
    # tone
    tone = pd.crosstab(m["predicted_label"], m["tone"]).reindex(columns=TONES, fill_value=0)
    f3 = go.Figure()
    for i, t in enumerate(TONES):
        if t in tone and tone[t].sum():
            f3.add_trace(go.Bar(y=[CATEGORY_LABELS.get(k, k) for k in tone.index], x=tone[t], name=t, orientation="h",
                                marker=dict(color=theme.series_color(i)), hovertemplate=f"{t}: %{{x}}<extra></extra>"))
    f3.update_yaxes(showgrid=False)
    theme.style(f3, height=320, barmode="stack", margin=dict(l=150, r=16, t=36, b=40))
    tbl = C.table(m.sort_values("lap_number"), columns=[x for x in ("lap_number", "driver_code", "transcript", "predicted_label",
                                                                    "weak_label", "gold_label", "tone") if x in m],
                  formats={"lap_number": ".0f"}, page_size=12)
    return kpis, fig, f2, f3, tbl


@callback(Output("ra-context", "children"), Output("ra-ctx-driver", "data"), Input("ra-timeline", "clickData"),
          State("ra-race", "value"), prevent_initial_call=True)
def context(click: Any, rid: str | None) -> Any:
    pts = (click or {}).get("points") or []
    cd = pts[0].get("customdata") if pts else None
    if not isinstance(cd, list) or not rid:
        return no_update, no_update
    c = D.cat()
    msgs = load_frame(c.dataset, "radio_nlp", "messages")
    try:
        msg = msgs.loc[int(cd[0])]
    except (KeyError, ValueError, TypeError):
        return no_update, no_update
    code, lap = msg["driver_code"], msg["lap_number"]
    laps = c.laps(rid)
    me = laps[laps["driver_code"] == code].sort_values("lap_number") if not laps.empty else laps
    rows: list[tuple[Any, ...]] = [("Driver", f"{code} · {_teams(c, rid).get(code, '')}"),
                                   ("Lap", C.fmt(lap, ".0f")), ("Time (UTC)", str(msg["date_utc"])[11:19]),
                                   ("Category (NLP)", CATEGORY_LABELS.get(msg["predicted_label"], msg["predicted_label"])),
                                   ("Tone (lexical)", msg["tone"]), ("ASR confidence", C.fmt(np.exp(msg["asr_avg_logprob"]), ".0%")
                                                                      if pd.notna(msg.get("asr_avg_logprob")) else "—")]
    near: list[Any] = []
    if pd.notna(lap) and not me.empty:
        cur = me[me["lap_number"] == int(lap)]
        if not cur.empty:
            r = cur.iloc[0]
            rows += [("Position", C.fmt(r["position"], ".0f")), ("Tyre", f"{str(r['compound']).title()} · age {C.fmt(r['tyre_life'], '.0f')}"),
                     ("Lap time", C.laptime(r["lap_time_s"]))]
        nxt = me[(me["lap_number"] >= lap) & me["is_pit_in_lap"].fillna(False).astype(bool)]
        prv = me[(me["lap_number"] < lap) & me["is_pit_in_lap"].fillna(False).astype(bool)]
        rows.append(("Next pit stop", f"lap {int(nxt['lap_number'].iloc[0])} (+{int(nxt['lap_number'].iloc[0] - lap)})" if not nxt.empty else "none"))
        rows.append(("Previous pit stop", f"lap {int(prv['lap_number'].iloc[-1])}" if not prv.empty else "none"))
        ev = c.race_events()
        ev = ev[(ev["race_id"] == rid) & (ev["start_lap"] <= lap + 3) & (ev["end_lap"].fillna(ev["start_lap"]) >= lap - 3)] if not ev.empty else ev
        rows.append(("Neutralisation within ±3 laps", ", ".join(f"{e.event_type} L{e.start_lap}-{e.end_lap}" for e in ev.itertuples()) or "none"))
        rc = c.race_control(rid)
        rc = rc[rc["lap"].between(lap - 1, lap + 1) & ~rc["flag"].str.upper().eq("BLUE")] if not rc.empty else rc
        if not rc.empty:
            near = [html.Div("Race control, laps ±1:", className="kpi-label", style={"marginTop": "8px"}),
                    html.Ul([html.Li(f"L{int(x.lap)} · {x.message}", className="small") for x in rc.head(6).itertuples()])]
        tel = [s for r_, s in c.telemetry_sessions() if r_ == rid]
        has_tel = "R" in tel and not c.telemetry(rid, "R", [code], [int(lap)]).empty
        rows.append(("Telemetry for this lap", "stored · open Telemetry Lab" if has_tel else "not stored"))
    url = msg.get("recording_url")
    link = html.A("Original clip (F1 live-timing static file, via OpenF1)", href=url, target="_blank", rel="noopener",
                  className="small") if isinstance(url, str) and url.startswith("https://") else None
    return html.Div([html.Blockquote(f"“{msg['transcript']}”", className="quote"),
                     C.mini_table(rows), *near, link,
                     html.Div("Transcript: local Whisper ASR (may contain errors).", className="credit")]), code


@callback(Output("ra-laps", "figure"), Input("ra-race", "value"), Input("ra-driver", "value"), Input("ra-cats", "value"),
          Input("ra-ctx-driver", "data"))
def laps_and_radio(rid: str | None, driver: str | None, cats: list[str] | None, clicked_driver: str | None = None) -> Any:
    c = D.cat()
    if not rid:
        return theme.empty_figure("Select a race")
    driver = driver or clicked_driver
    if not driver:
        return theme.empty_figure("Select a driver (or click a message) to correlate radio with pace", 300)
    laps = c.laps(rid)
    me = laps[(laps["driver_code"] == driver) & laps["lap_time_s"].notna()].sort_values("lap_number") if not laps.empty else laps
    if me.empty:
        return theme.empty_figure("No lap timing for this driver", 300)
    med = me["lap_time_s"].median()
    me = me[me["lap_time_s"] < med * 1.25]
    fig = go.Figure(go.Scatter(x=me["lap_number"], y=me["lap_time_s"], mode="lines+markers", name="Lap time",
                               line=dict(color=theme.CYAN_2, width=1.5),
                               marker=dict(size=6, color=[theme.COMPOUND_SERIES.get(str(x), theme.MUTED) for x in me["compound"]],
                                           symbol=[theme.COMPOUND_SYMBOL.get(str(x), "circle") for x in me["compound"]]),
                               customdata=me[["compound", "tyre_life"]].to_numpy(),
                               hovertemplate="L%{x}: %{y:.3f} s · %{customdata[0]} age %{customdata[1]:.0f}<extra></extra>"))
    for lp in me.loc[me["is_pit_in_lap"].fillna(False).astype(bool), "lap_number"]:
        fig.add_vline(x=lp, line=dict(color=theme.TEXT_2, width=1, dash="dot"))
    m = _filtered(c, rid, None, driver, cats).dropna(subset=["lap_number"])
    if not m.empty:
        y = m["lap_number"].map(me.set_index("lap_number")["lap_time_s"]).fillna(med)
        fig.add_trace(go.Scatter(x=m["lap_number"], y=y, mode="markers", name="Radio",
                                 marker=dict(size=13, symbol=[CAT_SYMBOL.get(k, "circle") for k in m["predicted_label"]],
                                             color=[CAT_COLOR.get(k, theme.OTHER) for k in m["predicted_label"]],
                                             line=dict(width=1.5, color=theme.TEXT)),
                                 customdata=np.column_stack([m["transcript"], m["predicted_label"].map(lambda k: CATEGORY_LABELS.get(k, k))]),
                                 hovertemplate="L%{x} · %{customdata[1]}: \"%{customdata[0]}\"<extra></extra>"))
    fig.update_xaxes(title="Lap")
    fig.update_yaxes(title="Lap time (s)")
    return theme.style(fig, height=300, showlegend=False, margin=dict(l=56, r=16, t=10, b=34))


@callback(Output("ra-eval", "children"), Output("ra-research", "children"), Input("ra-race", "value"))
def evaluation(_: Any) -> Any:
    c = D.cat()
    card = load_card(c.dataset, "radio_nlp", "classifier")
    if not card:
        return C.empty_state("Not trained", "python -m apex train radio"), None
    m = card["metrics"]
    rows = []
    for name in ("tfidf_logreg", "tfidf_linear_svm", "distilbert"):
        r = m.get(name, {})
        tv = r.get("test_vs_labels")
        if tv:
            rows.append((name, f"{tv['macro_f1']:.3f}", f"{tv['accuracy']:.3f}", str(tv["n"])))
        elif r.get("status"):
            rows.append((name, r["status"], "", ""))
    dep = m.get("deployed", {})
    blocks: list[Any] = [html.Div(f"Labels: {m.get('label_source')}", className="small"),
                         html.Div(f"Deployed predictor: {dep.get('selected', '—')} (mode '{dep.get('mode', 'model')}')",
                                  className="small") if dep else None,
                         C.mini_table(rows, ("Model", "Macro-F1 vs labels", "Accuracy", "n (test races)"), (1, 2, 3))]
    if "gold_set" in m:
        g = m["gold_set"]
        grow = [(k, f"{v['macro_f1']:.3f}", f"{v['accuracy']:.3f}") for k, v in g.items() if isinstance(v, dict)]
        blocks += [html.H4(f"Hand-annotated gold set (n = {g['n']})"),
                   C.mini_table(grow, ("Model", "Macro-F1", "Accuracy"), (1, 2)),
                   html.Div("Gold labels: single annotator; small sample - treat as indicative.", className="muted small")]
    elif "weak" in str(m.get("label_source", "")):
        blocks.append(C.note("Scores against weak labels measure agreement with the keyword rules, not true accuracy. "
                             "Add a gold set to data/external/radio_gold_labels.csv for an independent estimate.", kind="warn"))
    ta = pd.DataFrame(m.get("temporal_alignment", []))
    pe = m.get("pit_prediction_experiment", {})
    res: list[Any] = []
    if not ta.empty:
        ta["label"] = ta["label"].map(lambda k: CATEGORY_LABELS.get(k, k))
        res += [html.Div("Tyre age and time to the next pit stop when each category is spoken:", className="small"),
                C.table(ta, columns=["label", "messages", "median_tyre_life", "median_laps_to_pit", "pit_within_3",
                                     "pit_within_3_all_messages"],
                        formats={"median_tyre_life": ".1f", "median_laps_to_pit": ".1f", "pit_within_3": ".0%",
                                 "pit_within_3_all_messages": ".0%"}, sort=False)]
    if pe.get("status") == "unavailable":
        res.append(C.note(f"Pit-prediction experiment unavailable: {pe.get('reason')}", kind="warn"))
    elif pe:
        ci = pe.get("pr_auc_gain_ci95")
        res += [html.H4("Does radio improve 'pit within 3 laps' prediction?"),
                C.mini_table([("Without radio", f"{pe['without_radio']['pr_auc']:.3f}", f"{pe['without_radio']['roc_auc']:.3f}"),
                              ("With radio", f"{pe['with_radio']['pr_auc']:.3f}", f"{pe['with_radio']['roc_auc']:.3f}")],
                             ("LightGBM", "PR-AUC", "ROC-AUC"), (1, 2)),
                html.Div(f"PR-AUC gain {pe['pr_auc_gain']:+.3f}" + (f" (95% bootstrap CI over test races {ci[0]:+.3f} to {ci[1]:+.3f})"
                                                                   if ci else "") +
                         f"; radio present on {pe.get('radio_coverage', 0):.1%} of laps; {pe.get('test_races')} test races.",
                         className="small")]
    return html.Div(blocks), html.Div(res)


@callback(Output("ra-classify-out", "children"), Input("ra-classify", "n_clicks"), State("ra-text", "value"),
          prevent_initial_call=True)
def classify(_: int, text: str | None) -> Any:
    c = D.cat()
    art = load_artifact(c.dataset, "radio_nlp", "classifier")
    t = normalise_text(text)
    tone = tone_scores(t)
    out: list[Any] = []
    if art is None:
        out.append(C.note("Classifier not trained - showing tone only.", kind="warn"))
    else:
        from apex.nlp.labeling import apply_labeling_functions

        rule = apply_labeling_functions(pd.Series([t]))["weak_label"].iloc[0]
        mode = art.get("mode", "model")
        X = art["featuriser"].transform(pd.Series([t]))
        model_label = art["model"].predict(X)[0]
        if mode == "rules" or (mode == "hybrid" and rule):
            label, how = (rule or "other"), "keyword rule"
        else:
            label, how = model_label, art["name"]
        extra = ""
        if hasattr(art["model"], "predict_proba"):
            proba = pd.Series(art["model"].predict_proba(X)[0], index=art["model"].classes_).sort_values(ascending=False)
            extra = " · classifier: " + ", ".join(f"{CATEGORY_LABELS.get(k, k)} {v:.0%}" for k, v in proba.head(3).items())
        out.append(html.Div([html.B(CATEGORY_LABELS.get(label, label)),
                             html.Span(f" (via {how}; deployed mode '{mode}'){extra}", className="muted small")]))
    out.append(html.Div(f"Tone: {tone['tone']} · cues: {', '.join(tone['cues']) or 'none'}", className="small"))
    return out
