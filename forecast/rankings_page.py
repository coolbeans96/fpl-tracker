"""
forecast/rankings_page.py: draws the Power rankings tab.

Plain-English summary:
- Every Premier League team, ordered by its chance of winning the league
  (from 10,000 simulated seasons), with projected points and a 5-95% range.
- "X out" = players currently flagged injured, doubtful or suspended.
- "Best five (model)" = the team's five highest-forecast players over the next 5 gameweeks.
- Below that: each upcoming fixture's expected goals and clean-sheet chances,
  which is handy for picking defenders and goalkeepers.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "data"


def render(players: pd.DataFrame) -> None:
    st.subheader("Power rankings")
    sim_path = DATA / "season_sim.csv"
    if not sim_path.exists():
        st.info("No simulation yet. The daily job creates it.")
        return
    sim = pd.read_csv(sim_path)
    st.caption("Every team by title odds from 10,000 simulated seasons, built on expected goals (xG). "
               "Attack above 1 / defence below 1 = better than league average.")

    out = (players[players["availability"].isin(["Injured", "Doubtful", "Suspended"])]
           .groupby("team").size())
    sim["out"] = sim["team"].map(out).fillna(0).astype(int).map(lambda n: f"{n} out" if n else "")

    fc_path = DATA / "forecasts.csv"
    if fc_path.exists():
        fc = pd.read_csv(fc_path)
        five = (fc.groupby(["team", "name"])["xpts"].sum().reset_index()
                .sort_values("xpts", ascending=False).groupby("team").head(5))
        best = five.groupby("team").agg(names=("name", ", ".join), total=("xpts", "sum"))
        sim["best five (model)"] = sim["team"].map(best["names"])
        sim["best five xPts"] = sim["team"].map(best["total"].round(1))

    sim["now"] = sim["points_now"].astype(str) + " pts (" + sim["played"].astype(str) + " pl)"
    sim["range 5–95"] = sim["points_p5"].astype(str) + "–" + sim["points_p95"].astype(str)
    sim.insert(0, "#", range(1, len(sim) + 1))
    pct = lambda label: st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.1f%%")
    st.dataframe(
        sim[["#", "team", "out", "now", "proj_points", "range 5–95", "title_pct", "top4_pct",
             "relegation_pct", "attack", "defence"]],
        hide_index=True, width="stretch",
        column_config={"team": "Team", "out": "Injuries", "now": "Now",
                       "proj_points": st.column_config.NumberColumn("Projected pts", format="%.1f"),
                       "range 5–95": "Likely range (90%)",
                       "title_pct": pct("Title"), "top4_pct": pct("Top 4"), "relegation_pct": pct("Relegated"),
                       "attack": "Attack", "defence": "Defence"},
    )
    if "best five (model)" in sim:
        st.markdown("#### Best five players per team (model, next 5 GWs)")
        st.dataframe(sim[["team", "best five (model)", "best five xPts"]], hide_index=True, width="stretch",
                     column_config={"team": "Team",
                                    "best five (model)": st.column_config.TextColumn("Players", width="large"),
                                    "best five xPts": st.column_config.NumberColumn("Combined xPts", format="%.1f")})

    odds_path = DATA / "fixture_odds.csv"
    if odds_path.exists():
        st.markdown("#### Upcoming fixtures: expected goals and clean-sheet chances")
        odds = pd.read_csv(odds_path)
        gw = st.selectbox("Gameweek", sorted(odds["gameweek"].unique()), key="odds_gw")
        o = odds[odds["gameweek"] == gw].copy()
        o["match"] = o["home"] + " v " + o["away"]
        o["expected score"] = o["xg_home"].round(1).astype(str) + " – " + o["xg_away"].round(1).astype(str)
        o["Home clean sheet"] = (o["cs_home"] * 100).round(0)
        o["Away clean sheet"] = (o["cs_away"] * 100).round(0)
        st.dataframe(o[["match", "expected score", "Home clean sheet", "Away clean sheet"]], hide_index=True,
                     width="stretch", column_config={
                         "match": "Match", "expected score": "Expected score (xG)",
                         "Home clean sheet": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
                         "Away clean sheet": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%")})
