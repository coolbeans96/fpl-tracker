"""
forecast/differentials_page.py: the Differentials tab.

Plain-English summary:
A "differential" is a player few managers own. If he scores big, you gain on
almost everyone. This tab lists players under an ownership limit you choose,
ranked by the model's expected points over the next 5 gameweeks, with their
best-case (ceiling) score next gameweek so you can spot haul potential.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "data"


def render(players: pd.DataFrame, squad_ids: set) -> None:
    st.subheader("Differentials: high forecast, low ownership")
    st.caption("Players few managers own, ranked by expected points (xPts). Ceiling = a good-day score "
               "(the top 10% of outcomes). Injury flags are already included in the forecasts.")
    path = DATA / "forecasts.csv"
    if not path.exists():
        st.info("No forecasts yet. The daily job creates them.")
        return
    fc = pd.read_csv(path)
    gws = sorted(fc["gw"].unique())
    nxt = fc[fc["gw"] == gws[0]].groupby("player_id").agg(next_xpts=("xpts", "sum"), ceiling=("high", "sum"))
    total = fc.groupby("player_id")["xpts"].sum().rename("xpts_5")
    df = players.set_index("id").join(total, how="inner").join(nxt).reset_index()
    df = df[df["availability"].isin(["Available", "Doubtful"])]

    c1, c2, c3, c4 = st.columns([1.6, 2, 1.6, 1.4])
    max_own = c1.slider("Max ownership (%)", 1.0, 20.0, 10.0, 0.5, key="diff_own")
    positions = c2.multiselect("Position", ["GK", "DEF", "MID", "FWD"], default=["DEF", "MID", "FWD"], key="diff_pos")
    max_price = c3.slider("Max price (£m)", 4.0, float(df["price"].max()), float(df["price"].max()), 0.1, key="diff_price")
    sort = c4.selectbox("Rank by", ["Next 5 GWs", "Next GW ceiling"], key="diff_sort")

    shown = df[(df["owned_%"] <= max_own) & df["position"].isin(positions) & (df["price"] <= max_price)].copy()
    shown = shown.sort_values("xpts_5" if sort == "Next 5 GWs" else "ceiling", ascending=False).head(30)
    shown.insert(0, "mine", shown["id"].isin(squad_ids).map({True: "⭐", False: ""}))
    st.dataframe(
        shown[["mine", "name", "team", "position", "price", "owned_%", "xpts_5", "next_xpts", "ceiling",
               "form", "xGI", "availability"]],
        hide_index=True, width="stretch",
        column_config={
            "mine": st.column_config.TextColumn("", width="small"), "name": "Player", "team": "Team",
            "position": "Pos", "price": st.column_config.NumberColumn("Price", format="£%.1fm"),
            "owned_%": st.column_config.NumberColumn("Owned", format="%.1f%%"),
            "xpts_5": st.column_config.NumberColumn(f"xPts GW{gws[0]}–{gws[-1]}", format="%.1f"),
            "next_xpts": st.column_config.NumberColumn(f"xPts GW{gws[0]}", format="%.1f"),
            "ceiling": st.column_config.NumberColumn(f"Ceiling GW{gws[0]}", format="%.0f"),
            "form": "Form", "xGI": st.column_config.NumberColumn("Season xGI", format="%.1f"),
            "availability": "Status",
        },
    )
    st.caption("Tip: switch the Strategy on My team to Chase, and differentials your league rivals don't own "
               "get extra weight in the transfer suggestions.")
