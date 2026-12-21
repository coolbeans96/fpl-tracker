"""
forecast/scorecard_page.py: the Scorecard tab: how did the model do each gameweek?

Plain-English summary:
- For each finished gameweek, compares the model's forecast with the points
  players actually scored.
- From GW17 on, it uses the forecast saved just before each deadline (data/archive/).
  For earlier gameweeks it uses a "backtest": what the model, trained only on past
  seasons, would have predicted. That's still a fair test, because it never saw those results.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "data"


def predictions_for(gw: int) -> tuple[pd.DataFrame | None, str]:
    archived = DATA / "archive" / f"gw{gw}_forecast.csv"
    if archived.exists():
        return pd.read_csv(archived), "forecast saved before the deadline"
    bt = DATA / "backtest_predictions.csv.gz"
    if bt.exists():
        df = pd.read_csv(bt)
        df = df[df["gw"] == gw]
        if not df.empty:
            return df.drop(columns=["actual", "gw"]), "backtest (model trained only on past seasons)"
    return None, ""


def render(finished_gws: list, live_points, squad_picks) -> None:
    st.subheader("Scorecard: forecasts vs what actually happened")
    if not finished_gws:
        st.info("No finished gameweeks yet.")
        return
    gw = st.selectbox("Gameweek", sorted(finished_gws, reverse=True), key="score_gw")
    pred, source = predictions_for(gw)
    if pred is None:
        st.info("No forecast is available for this gameweek yet.")
        return
    actual = live_points(gw)
    df = pred.assign(actual=pred["player_id"].map(actual).fillna(0))
    st.caption(f"GW{gw} · source: {source}")

    played = df[df["xpts"] >= 0.5]  # ignore players the model expected not to feature
    top20 = df.nlargest(20, "xpts")
    best_cap = df.loc[df["actual"].idxmax()]
    model_cap = df.loc[df["xpts"].idxmax()]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average miss", f"{(played['xpts'] - played['actual']).abs().mean():.1f} pts",
              help="How far off a forecast was on average, for players expected to feature.")
    c2.metric("Model's top-20 picks scored", f"{top20['actual'].mean():.1f} pts each",
              f"{top20['actual'].mean() - played['actual'].mean():+.1f} vs average player")
    c3.metric("Model's captain pick", f"{model_cap['name']}: {int(model_cap['actual'])} pts",
              f"forecast {model_cap['xpts']:.1f}", delta_color="off")
    c4.metric("Best possible captain", f"{best_cap['name']}: {int(best_cap['actual'])} pts")

    picks = squad_picks(gw)
    if picks:
        mine = df[df["player_id"].isin(picks)].sort_values("xpts", ascending=False)
        st.markdown("#### Your squad")
        st.dataframe(mine[["name", "team", "xpts", "actual"]], hide_index=True, width="stretch",
                     column_config={"name": "Player", "team": "Team",
                                    "xpts": st.column_config.NumberColumn("Forecast", format="%.1f"),
                                    "actual": "Actual"})

    l, r = st.columns(2)
    with l:
        st.markdown("#### Model's top 10 picks")
        st.dataframe(df.nlargest(10, "xpts")[["name", "team", "xpts", "actual"]], hide_index=True, width="stretch",
                     column_config={"name": "Player", "team": "Team",
                                    "xpts": st.column_config.NumberColumn("Forecast", format="%.1f"), "actual": "Actual"})
    with r:
        st.markdown("#### Biggest surprises (hauls the model didn't see)")
        df["surprise"] = df["actual"] - df["xpts"]
        st.dataframe(df.nlargest(10, "surprise")[["name", "team", "xpts", "actual"]], hide_index=True, width="stretch",
                     column_config={"name": "Player", "team": "Team",
                                    "xpts": st.column_config.NumberColumn("Forecast", format="%.1f"), "actual": "Actual"})
