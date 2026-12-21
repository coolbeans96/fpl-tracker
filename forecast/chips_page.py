"""forecast/chips_page.py: draws the Chips tab (see forecast/chips.py for how it works)."""

from pathlib import Path

import pandas as pd
import streamlit as st

from forecast import chips

DATA = Path(__file__).resolve().parent.parent / "data"


def render(squad: pd.DataFrame, chip_table: pd.DataFrame, fixtures: pd.DataFrame, next_gw: int) -> None:
    st.subheader("Chip planner")
    path = DATA / "forecasts_season.csv.gz"
    if not path.exists():
        st.info("The rest-of-season forecast is created by the next daily run.")
        return
    season = pd.read_csv(path)
    table = chips.plan(squad, season, fixtures, next_gw)

    st.markdown("#### Chips")
    show = chip_table.assign(status=chip_table["used_in"].map(lambda g: f"Used in GW{int(g)}" if pd.notna(g) else "✅ Available"),
                             window="GW" + chip_table["from_gw"].astype(str) + "–" + chip_table["to_gw"].astype(str))
    st.dataframe(show[["chip", "window", "status"]], hide_index=True, width="stretch",
                 column_config={"chip": "Chip", "window": "Can be played", "status": "Status"})

    st.markdown("#### Suggestions")
    for tip in chips.advice(table, chip_table):
        st.markdown("- " + tip)

    st.markdown("#### Gameweek by gameweek (for your current squad)")
    st.caption("Doubles = teams playing twice; blanks = teams not playing. Values are expected points "
               "and get rougher the further ahead they are. They refresh every morning.")
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "gameweek": "GW", "doubles": "Double GW teams", "blanks": "Blank GW teams",
            "your_doubles": "Your players playing twice", "your_blanks": "Your players not playing",
            "xi_xpts": st.column_config.NumberColumn("Your best XI xPts", format="%.1f"),
            "bench_boost": st.column_config.NumberColumn("Bench Boost value", format="%.1f"),
            "triple_captain": st.column_config.NumberColumn("Triple Captain value", format="%.1f"),
        },
    )
