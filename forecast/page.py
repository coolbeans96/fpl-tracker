"""
forecast/page.py: draws the Forecasts tab.

Plain-English summary:
- Reads the forecasts saved by the daily job (data/forecasts.csv).
- Shows each player's expected points (xPts) for the next 5 gameweeks,
  with a likely range for the next one.
- Shows how accurate the model has been this season, compared with simple
  yardsticks, so you can judge how much to trust it.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import ui

DATA = Path(__file__).resolve().parent.parent / "data"


def _accuracy_box(report: dict) -> None:
    ml, base = report["ml_model"], report["recent_average"]
    with st.expander("How accurate is this? (tested on matches the model never saw)", expanded=False):
        st.markdown(
            f"The model learned from **{', '.join(report['trained_on'])}** and was then asked to forecast "
            f"**{report['tested_on']}** ({report['test_matches']:,} player-matches) without seeing the results."
        )
        rows = [
            {"Method": "This model", "Avg error (pts) ↓": ml["average_error"],
             "Ranking accuracy ↑": ml["ranking_accuracy"], "Top-20 picks avg pts ↑": ml["top20_avg_points"]},
            {"Method": "Recent 6-match average", "Avg error (pts) ↓": base["average_error"],
             "Ranking accuracy ↑": base["ranking_accuracy"], "Top-20 picks avg pts ↑": base["top20_avg_points"]},
        ]
        if "fpl_xp_comparison" in report:
            c = report["fpl_xp_comparison"]
            rows.append({"Method": f"FPL's official xP (GW {c['gameweeks']})",
                         "Avg error (pts) ↓": c["fpl_official_xp"]["average_error"],
                         "Ranking accuracy ↑": c["fpl_official_xp"]["ranking_accuracy"],
                         "Top-20 picks avg pts ↑": c["fpl_official_xp"]["top20_avg_points"]})
            rows.append({"Method": f"This model, same GWs {c['gameweeks']}",
                         "Avg error (pts) ↓": c["ml_model"]["average_error"],
                         "Ranking accuracy ↑": c["ml_model"]["ranking_accuracy"],
                         "Top-20 picks avg pts ↑": c["ml_model"]["top20_avg_points"]})
            if "blend" in c:
                rows.append({"Method": f"Model + FPL xP blend, GWs {c['gameweeks']} (used for next GW)",
                             "Avg error (pts) ↓": c["blend"]["average_error"],
                             "Ranking accuracy ↑": c["blend"]["ranking_accuracy"],
                             "Top-20 picks avg pts ↑": c["blend"]["top20_avg_points"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            f"Likely range: the actual score landed inside the shown range {report['range_coverage']:.0%} of the time. "
            "FPL's own xP is updated close to kick-off with team news, which helps its ranking. "
            "The two disagree in useful ways, so next gameweek's forecast mixes them: 55% this model, "
            "45% FPL's xP. Later gameweeks are this model only (FPL only publishes next week's xP)."
        )


def render(squad_ids: set) -> None:
    st.subheader("Points forecasts")
    path = DATA / "forecasts.csv"
    if not path.exists():
        st.info("No forecasts yet. The daily job creates them.")
        return
    f = pd.read_csv(path)
    report = json.loads((DATA / "model_report.json").read_text())
    st.caption(f"Machine-learning forecast · updated {ui.fmt_time(pd.Timestamp(report['generated_at']))} · "
               "adjusted for FPL's official injury flags")
    _accuracy_box(report)

    f["match"] = f["opponent"] + f["was_home"].astype(bool).map({True: " (H)", False: " (A)"})
    gws = sorted(f["gw"].unique())
    next_gw = gws[0]

    # One row per player, one column per gameweek (double gameweeks are added together).
    per_gw = f.groupby(["player_id", "gw"]).agg(xpts=("xpts", "sum"), match=("match", " + ".join)).reset_index()
    wide = per_gw.pivot(index="player_id", columns="gw", values="xpts").fillna(0).round(1)
    wide.columns = [f"GW{g}" for g in wide.columns]
    opp = per_gw.pivot(index="player_id", columns="gw", values="match").fillna("blank")
    opp.columns = [f"GW{g} opp" for g in opp.columns]
    info = (f[f["gw"] == next_gw].groupby("player_id")
            .agg(name=("name", "first"), team=("team", "first"), position=("position", "first"),
                 price=("value", "first"), low=("low", "sum"), high=("high", "sum"), chance=("chance", "first")))
    table = info.join(wide).join(opp).reset_index()
    table["price"] = table["price"] / 10
    table[f"Next {len(gws)} GWs"] = table[[f"GW{g}" for g in gws]].sum(axis=1).round(1)
    table[f"GW{next_gw} range"] = table["low"].round(0).astype(int).astype(str) + "–" + table["high"].round(0).astype(int).astype(str)
    table.insert(0, "mine", table["player_id"].isin(squad_ids).map({True: "⭐", False: ""}))

    c1, c2, c3, c4 = st.columns([2, 2, 2, 1.4])
    positions = c1.multiselect("Position", ["GK", "DEF", "MID", "FWD"], default=["GK", "DEF", "MID", "FWD"], key="fc_pos")
    top_price = float(table["price"].max())
    max_price = c2.slider("Max price (£m)", 3.5, top_price, top_price, 0.1, key="fc_price")
    sort_by = c3.selectbox("Sort by", [f"Next {len(gws)} GWs", f"GW{next_gw}"], key="fc_sort")
    mine = c4.checkbox("Only my squad", key="fc_mine")

    shown = table[table["position"].isin(positions) & (table["price"] <= max_price)]
    if mine:
        shown = shown[shown["mine"] == "⭐"]
    cols = (["mine", "name", "team", "position", "price", f"Next {len(gws)} GWs"]
            + [c for g in gws for c in (f"GW{g}", f"GW{g} opp")] + [f"GW{next_gw} range"])
    labels = {"mine": st.column_config.TextColumn("", width="small"), "name": "Player", "team": "Team",
              "position": "Pos", "price": st.column_config.NumberColumn("Price", format="£%.1fm"),
              f"Next {len(gws)} GWs": st.column_config.NumberColumn(f"Next {len(gws)} GWs xPts", format="%.1f")}
    for g in gws:
        labels[f"GW{g}"] = st.column_config.NumberColumn(f"GW{g} xPts", format="%.1f")
        labels[f"GW{g} opp"] = f"GW{g} vs"
    labels[f"GW{next_gw} range"] = f"GW{next_gw} likely range"
    st.dataframe(shown.sort_values(sort_by, ascending=False)[cols], hide_index=True, width="stretch",
                 column_config=labels)
    st.caption(f"xPts = expected FPL points. GW{next_gw} range = where 80% of outcomes should land. "
               "Most ranges start at 0 because any player can be benched or injured on the day.")
