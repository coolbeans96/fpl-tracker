"""
monitor/page.py: draws the Injury Monitor tab.

Plain-English summary:
- "Changes" lists every availability change the monitor job has spotted,
  newest first, with your own players starred.
- "Current report" lists everyone who is flagged right now, grouped by
  their team's next match, so you can see who is missing from each game.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

import fpl_data
import ui

CHANGES = Path(__file__).resolve().parent.parent / "data" / "availability_changes.csv"

# Colours for each status, like the badges on the NBA monitor.
BADGE = {
    "Available": "🟢 Available", "Doubtful": "🟡 Doubtful", "Injured": "🔴 Injured",
    "Suspended": "🟥 Suspended", "Unavailable": "⚫ Unavailable", "Not in squad": "⚫ Not in squad",
}


def _next_fixture_by_team(fixtures: pd.DataFrame) -> dict:
    """For each team, its next match as text, e.g. 'LIV v ARS · Sat 27 Dec 17:30'."""
    upcoming = fixtures.copy()
    upcoming["kickoff"] = pd.to_datetime(upcoming["kickoff_time"], utc=True)
    upcoming = upcoming[upcoming["kickoff"] > pd.Timestamp.now(tz="UTC")].sort_values("kickoff")
    nxt = {}
    for _, f in upcoming.iterrows():
        label = f"{f['home']} v {f['away']} · {ui.fmt_time(f['kickoff'])}"
        for team in (f["home"], f["away"]):
            nxt.setdefault(team, (f["kickoff"], label))
    return nxt


def render(players: pd.DataFrame, fixtures: pd.DataFrame, my_ids: set) -> None:
    st.subheader("Injury & availability monitor")
    st.caption(f"Source: official FPL availability flags, checked daily, and every 3 hours in the last 24 hours before a deadline. ⭐ = in your squad. "
               f"Times in your time zone ({ui.local_tz()}).")

    c0, c1, c2, c3, c4 = st.columns([1.4, 1.6, 1.6, 1.2, 1.6])
    team_pick = c0.selectbox("Team", ["All teams"] + sorted(players["team"].dropna().unique()), key="mon_team")
    search = c1.text_input("Search player")
    window = c2.selectbox("Show changes from the last", ["24 hours", "3 days", "7 days", "30 days"], index=1)
    only_mine = c3.checkbox("Only my players")
    hide_left = c4.checkbox("Hide players who left the league", value=True)

    hours = {"24 hours": 24, "3 days": 72, "7 days": 168, "30 days": 720}[window]
    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)

    def keep(df: pd.DataFrame) -> pd.DataFrame:
        if team_pick != "All teams":
            df = df[df["team"] == team_pick]
        if search:
            s = search.lower()
            df = df[df["name"].str.lower().str.contains(s) | df["team"].str.lower().str.contains(s)]
        if only_mine:
            df = df[df["id"].isin(my_ids)]
        return df

    left, right = st.columns(2, gap="large")

    # ---- Changes feed ---------------------------------------------------
    with left:
        st.markdown("#### Changes")
        if CHANGES.exists():
            changes = pd.read_csv(CHANGES, keep_default_na=False)
            changes["when"] = pd.to_datetime(changes["detected_at"], utc=True)
            changes = keep(changes[changes["when"] >= since]).sort_values("when", ascending=False)
        else:
            changes = pd.DataFrame()

        if changes.empty:
            st.info("No changes spotted in this period yet. The monitor job builds this history "
                    "over time; meanwhile, the latest news below comes from FPL's own timestamps.")
            news = players[players["news"].fillna("") != ""].copy()
            news["when"] = pd.to_datetime(news["news_updated"], utc=True)
            news = keep(news[news["when"] >= since]).sort_values("when", ascending=False)
            for _, p in news.iterrows():
                star = "⭐ " if p["id"] in my_ids else ""
                st.markdown(f"{star}**{p['name']}** ({p['team']}) · {BADGE.get(p['availability'], '')} "
                            f"· {p['news']}  \n<small>{ui.fmt_time(p['when'])}</small>",
                            unsafe_allow_html=True)
        else:
            st.caption(f"{len(changes)} changes")
            for _, c in changes.iterrows():
                star = "⭐ " if c["id"] in my_ids else ""
                move = (f"{c['old_status']} {c['old_chance']}% → " if c["old_status"] else "")
                move += f"{c['new_status']} {c['new_chance']}%"
                st.markdown(
                    f"{star}**{c['name']}** ({c['team']}) · `{c['change']}` · {move}  \n"
                    f"{c['new_news'] or '_no news line_'}  \n"
                    f"<small>{ui.fmt_time(c['when'])}"
                    + (f" · was: {c['old_news']}" if c['old_news'] and c['old_news'] != c['new_news'] else "")
                    + "</small>",
                    unsafe_allow_html=True,
                )

    # ---- Current report, grouped by next fixture ------------------------
    with right:
        flagged = players[players["availability"] != "Available"]
        if hide_left:
            flagged = flagged[flagged["availability"] != "Unavailable"]
        flagged = keep(flagged)
        st.markdown(f"#### Current report · {len(flagged)} players")

        nxt = _next_fixture_by_team(fixtures)
        flagged = flagged.assign(
            fixture=flagged["team"].map(lambda t: nxt.get(t, (pd.Timestamp.max.tz_localize("UTC"), "No fixture scheduled"))[1]),
            kickoff=flagged["team"].map(lambda t: nxt.get(t, (pd.Timestamp.max.tz_localize("UTC"), ""))[0]),
        ).sort_values(["kickoff", "team", "name"])

        for fixture, group in flagged.groupby("fixture", sort=False):
            with st.container(border=True):
                st.markdown(f"**{fixture}**")
                for _, p in group.iterrows():
                    star = "⭐ " if p["id"] in my_ids else ""
                    chance = p["chance_next_gw_%"]
                    chance_txt = f" · {int(chance)}% chance" if pd.notna(chance) else ""
                    st.markdown(f"{star}**{p['name']}** ({p['team']}) · {BADGE.get(p['availability'], '')}"
                                f"{chance_txt}  \n<small>{p['news'] or ''}</small>", unsafe_allow_html=True)
