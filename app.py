"""
app.py: the web page itself, built with Streamlit.

Plain-English summary:
- Streamlit turns this Python file into a web page.
- Each `st.something(...)` line puts one thing on the page:
  a title, a table, a number, a tab.
- Data is fetched from the FPL feed and remembered ("cached") for
  30 minutes, so the page is fast and we don't hammer the FPL site.

Step 2: show the raw data. Step 3: the injury monitor tab (monitor/page.py).
Step 4: the Forecasts tab (forecast/page.py). Recommendations come later.
"""

import pandas as pd
import streamlit as st

import fpl_data
from forecast import league_odds
from forecast import page as forecast_page
from forecast import rankings_page
from monitor import page as monitor_page

# Your settings. Change these numbers if you ever want to track another team.
MY_TEAM_ID = 5112857
MY_LEAGUE_ID = 1097798

st.set_page_config(page_title="FPL Tracker", page_icon="⚽", layout="wide")


@st.cache_data(ttl=30 * 60)
def load():
    bootstrap = fpl_data.get_bootstrap()
    players = fpl_data.players_table(bootstrap)
    fixtures = fpl_data.fixtures_table(bootstrap)
    gw = fpl_data.current_gameweek(bootstrap)
    return players, fixtures, gw


@st.cache_data(ttl=30 * 60)
def load_my_stuff(gw, players):
    info = fpl_data.team_info(MY_TEAM_ID)
    squad = fpl_data.my_team(MY_TEAM_ID, gw, players)
    league = fpl_data.league_standings(MY_LEAGUE_ID)
    return info, squad, league


@st.cache_data(ttl=30 * 60)
def load_league_odds(league, gw):
    return league_odds.league_odds(league, gw)


players, fixtures, gw = load()
info, squad, league = load_my_stuff(gw, players)

st.title("⚽ FPL Tracker")
st.caption(f"Data from the official FPL feed · Gameweek {gw}")

col1, col2, col3 = st.columns(3)
col1.metric("Team", info["name"])
col2.metric("Overall points", info["summary_overall_points"])
col3.metric("Overall rank", f"{info['summary_overall_rank']:,}")

tab_team, tab_forecast, tab_rankings, tab_monitor, tab_league, tab_players, tab_fixtures = st.tabs(
    ["My team", "Forecasts", "Power rankings", "Injury monitor", "My league", "All players", "Fixtures"]
)

with tab_team:
    st.subheader(f"Your squad for gameweek {gw}")
    st.dataframe(
        squad[["role", "name", "team", "position", "price", "points",
               "form", "xG", "xA", "availability", "news"]],
        hide_index=True, width="stretch",
    )

with tab_forecast:
    forecast_page.render(set(squad["id"]))

with tab_rankings:
    rankings_page.render(players)

with tab_monitor:
    monitor_page.render(players, fixtures, set(squad["id"]))

with tab_league:
    st.subheader("Mini-league standings")
    st.dataframe(league.drop(columns="team_id"), hide_index=True, width="stretch")

    st.subheader("Who's going to win it? (10,000 simulated finishes)")
    st.caption("Each manager's future weekly score = half their season average, half the model's forecast "
               "for their current squad. It can't know future transfers or chips.")
    odds = load_league_odds(league, gw)
    pct = lambda label: st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.1f%%")
    st.dataframe(
        odds[["team", "manager", "total", "season_avg", "squad_forecast", "proj_final", "win_pct", "top3_pct", "last_pct"]],
        hide_index=True, width="stretch",
        column_config={"season_avg": st.column_config.NumberColumn("avg / GW", format="%.1f"),
                       "squad_forecast": st.column_config.NumberColumn("squad xPts / GW", format="%.1f"),
                       "proj_final": "projected final", "win_pct": pct("win"),
                       "top3_pct": pct("top 3"), "last_pct": pct("last")},
    )

with tab_players:
    st.subheader("Every player")
    position = st.multiselect("Position", ["GK", "DEF", "MID", "FWD"],
                              default=["GK", "DEF", "MID", "FWD"])
    top_price = float(players["price"].max())
    max_price = st.slider("Max price (£m)", 3.5, top_price, top_price, 0.1)
    shown = players[players["position"].isin(position) & (players["price"] <= max_price)]
    st.dataframe(shown.sort_values("points", ascending=False).drop(columns="id"),
                 hide_index=True, width="stretch")

with tab_fixtures:
    st.subheader("Upcoming fixtures (difficulty 1 = easy, 5 = hard)")
    kickoff = pd.to_datetime(fixtures["kickoff_time"], utc=True)
    upcoming = fixtures[kickoff > pd.Timestamp.now(tz="UTC")].head(40)
    st.dataframe(upcoming.drop(columns=["finished", "team_h_score", "team_a_score"]),
                 hide_index=True, width="stretch")
