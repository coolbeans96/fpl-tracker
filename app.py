"""
app.py: the web page itself, built with Streamlit.

Plain-English summary:
- Streamlit turns this Python file into a web page.
- Each `st.something(...)` line puts one thing on the page:
  a title, a table, a number, a tab.
- Data is fetched from the FPL feed and remembered ("cached") for
  30 minutes, so the page is fast and we don't hammer the FPL site.

Tabs: My team (pitch view), Forecasts (forecast/page.py), Power rankings
(forecast/rankings_page.py), Injury monitor (monitor/page.py), My league,
All players and Fixtures. Display helpers live in ui.py.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

import fpl_data
import ui
from forecast import (chips, chips_page, differentials_page, league_odds, planner, planner_page, recap,
                      rivals, scorecard_page)
from forecast import page as forecast_page
from forecast import rankings_page
from forecast import recommend, recommend_page
from monitor import page as monitor_page

# Your settings. Change these numbers if you ever want to track another team.
MY_TEAM_ID = 5112857
MY_LEAGUE_ID = 1097798

FORECASTS = Path(__file__).resolve().parent / "data" / "forecasts.csv"

st.set_page_config(page_title="FPL Tracker", page_icon="⚽", layout="wide")


@st.cache_data(ttl=30 * 60)
def load():
    bootstrap = fpl_data.get_bootstrap()
    players = fpl_data.players_table(bootstrap)
    fixtures = fpl_data.fixtures_table(bootstrap)
    gw = fpl_data.current_gameweek(bootstrap)
    upcoming = [e for e in bootstrap["events"] if e["is_next"]]
    deadline = (upcoming[0]["name"], upcoming[0]["deadline_time"]) if upcoming else None
    next_gw = upcoming[0]["id"] if upcoming else gw
    chip_table = chips.chips_left(bootstrap, MY_TEAM_ID, next_gw)
    return players, fixtures, gw, deadline, next_gw, chip_table, bootstrap["events"]


@st.cache_data(ttl=30 * 60)
def load_my_stuff(gw, players):
    info = fpl_data.team_info(MY_TEAM_ID)
    squad = fpl_data.my_team(MY_TEAM_ID, gw, players)
    league = fpl_data.league_standings(MY_LEAGUE_ID)
    live = fpl_data.live_points(gw)
    squad["gw_points"] = squad["id"].map(live).fillna(0).astype(int)
    return info, squad, league


def next_fixture_labels(fixtures: pd.DataFrame) -> dict:
    """Each team's next opponent, e.g. {'LIV': 'HUL (A)'}."""
    up = fixtures[pd.to_datetime(fixtures["kickoff_time"], utc=True) > pd.Timestamp.now(tz="UTC")]
    labels = {}
    for _, f in up.sort_values("kickoff_time").iterrows():
        labels.setdefault(f["home"], f"{f['away']} (H)")
        labels.setdefault(f["away"], f"{f['home']} (A)")
    return labels


def next_gw_forecast() -> dict:
    """Each player's forecast points for the next gameweek: {player id: xPts}."""
    try:
        fc = pd.read_csv(FORECASTS)
    except FileNotFoundError:
        return {}
    nxt = fc[fc["gw"] == fc["gw"].min()]
    return nxt.groupby("player_id")["xpts"].sum().round(1).to_dict()


@st.cache_data(ttl=30 * 60)
def load_transfer_facts(gw):
    return recommend.bank(MY_TEAM_ID, gw), recommend.free_transfers(MY_TEAM_ID)


@st.cache_data(ttl=30 * 60, show_spinner="Checking which players your rivals own…")
def load_rival_ownership(league, gw):
    return recommend.rival_ownership(league, MY_TEAM_ID, gw)


@st.cache_data(ttl=30 * 60, show_spinner="Working out the best moves…")
def load_recommendations(squad, players, money, free, ownership=None):
    forecasts = pd.read_csv(FORECASTS)
    if ownership is None:
        return recommend.recommend(squad, players, forecasts, money, free)
    return recommend.recommend(squad, players, recommend.chase_forecasts(forecasts, ownership),
                               money, free, real_forecasts=forecasts)


def planned_squad_ui(squad, players, rec, money, free, next_gw):
    """Let the user choose which transfers the recommended line-up should assume.

    FPL doesn't show transfers you've made for the next gameweek until its deadline passes,
    so the app can't see them; you choose them here instead.
    """
    st.markdown(f"#### Transfers to plan the GW{next_gw} line-up around")
    best = next(o for o in rec["options"] if o["label"] == rec["best"])
    choice = st.segmented_control(
        "Line-up based on", ["No transfers", "Recommended transfers", "My own transfers"],
        default="Recommended transfers" if best["moves"] else "No transfers", key="plan_choice",
        help="FPL doesn't show your pending transfers until the deadline, so tell the app here.")
    moves = []
    if choice == "Recommended transfers":
        moves = [(m["out"], m["in"]) for m in best["moves"]]
        if moves:
            st.caption("Using: " + ", ".join(f"{m['out_info']['name']} ➜ {m['in_info']['name']}" for m in best["moves"]))
        else:
            st.caption("The recommendation this week is to save your transfer.")
    elif choice == "My own transfers":
        fc = pd.read_csv(FORECASTS)
        five = fc.groupby("player_id")["xpts"].sum()
        names = dict(zip(squad["id"], squad["name"] + " (" + squad["team"] + ")"))
        outs = st.multiselect("Players out", list(names), format_func=names.get, max_selections=5, key="plan_out")
        taken = set(squad["id"])
        for out_id in outs:
            pos = squad.loc[squad["id"] == out_id, "position"].iloc[0]
            pool = players[(players["position"] == pos) & ~players["id"].isin(taken)].copy()
            pool["xp5"] = pool["id"].map(five).fillna(0)
            pool = pool.sort_values("xp5", ascending=False)
            label = {r["id"]: f"{r['name']} ({r['team']}, £{r['price']:.1f}m, {r['xp5']:.1f} xPts next 5)"
                     for _, r in pool.iterrows()}
            in_id = st.selectbox(f"Replace {names[out_id]} with", list(label), format_func=label.get,
                                 index=None, placeholder="Type a name…", key=f"plan_in_{out_id}")
            if in_id is not None:
                moves.append((out_id, in_id)); taken.add(in_id)

    ids = list(squad["id"])
    for out_id, in_id in moves:
        ids = [in_id if i == out_id else i for i in ids]
    info = players.set_index("id")
    spend = sum(info.at[i, "price"] - info.at[o, "price"] for o, i in moves)
    clubs = info.loc[ids, "team"].value_counts()
    if moves:
        hit = 4 * max(0, len(moves) - free)
        msg = f"Bank after transfers: £{money - spend:.1f}m" + (f" · −{hit} pt hit" if hit else "")
        if money - spend < -1e-9:
            st.error(msg + " · over budget (based on current prices).")
        elif clubs.max() > 3:
            st.error(f"{msg} · more than 3 players from {clubs.idxmax()}.")
        else:
            st.caption(msg)
    return ids, moves


@st.cache_data(ttl=30 * 60, show_spinner="Planning the next 3 gameweeks…")
def load_plan(squad_ids, players, money, free):
    return planner.plan(list(squad_ids), players, pd.read_csv(FORECASTS), money, free)


@st.cache_data(ttl=30 * 60)
def live_points(gw):
    return fpl_data.live_points(gw)


@st.cache_data(ttl=6 * 3600)
def my_picks(gw):
    try:
        return [p["element"] for p in fpl_data._get(f"entry/{MY_TEAM_ID}/event/{gw}/picks/")["picks"]]
    except Exception:
        return []


@st.cache_data(ttl=30 * 60, show_spinner="Loading what everyone did…")
def load_rivals(league, gw, names):
    return rivals.gameweek_report(league, gw, names, live_points(gw))


@st.cache_data(ttl=30 * 60)
def load_league_odds(league, gw):
    return league_odds.league_odds(league, gw)


players, fixtures, gw, deadline, next_gw, chip_table, events = load()
info, squad, league = load_my_stuff(gw, players)

ui.apply_style()
st.title("⚽ FPL Tracker")
st.caption(f"Data from the official FPL feed · Gameweek {gw}")
if deadline:
    ui.deadline_banner(*deadline)
    st.download_button(
        "📅 Add all deadlines to my phone calendar (alert 24h before)",
        ui.deadlines_calendar(events, next_gw), file_name="fpl-deadlines.ics", mime="text/calendar",
        help="Open the downloaded file on your phone and tap Add. Re-download if FPL ever moves a deadline.")


(tab_home, tab_team, tab_plan, tab_forecast, tab_diff, tab_chips, tab_rankings, tab_monitor, tab_league, tab_score,
 tab_players, tab_fixtures) = st.tabs(["Home", "My team", "Transfer planner", "Forecasts", "Differentials", "Chips",
                                       "Power rankings", "Injury monitor", "My league", "Scorecard",
                                       "All players", "Fixtures"])

@st.cache_data(ttl=30 * 60)
def load_rank_history():
    return pd.DataFrame(fpl_data._get(f"entry/{MY_TEAM_ID}/history/")["current"])


def fixture_strip(fixtures: pd.DataFrame) -> dict:
    """{(team, gw): [('NEW (A)', difficulty), ...]} for colour-coded fixture chips."""
    strip = {}
    for _, f in fixtures.iterrows():
        if pd.isna(f["gameweek"]):
            continue
        gwk = int(f["gameweek"])
        strip.setdefault((f["home"], gwk), []).append((f"{f['away']} (H)", f["team_h_difficulty"]))
        strip.setdefault((f["away"], gwk), []).append((f"{f['home']} (A)", f["team_a_difficulty"]))
    return strip


with tab_home:
    money_h, free_h = load_transfer_facts(gw)
    rec_h = load_recommendations(squad[["id", "team", "position"]], players, money_h, free_h, None)
    odds_h = load_league_odds(league, gw)
    ranks = load_rank_history()
    me = league[league["team_id"] == MY_TEAM_ID].iloc[0]
    my_odds = odds_h[odds_h["team"] == me["team"]].iloc[0]

    t1, t2, t3, t4 = st.columns(4)
    change = (int(ranks["overall_rank"].iloc[-2] - ranks["overall_rank"].iloc[-1]) if len(ranks) > 1 else 0)
    t1.metric("Overall rank", f"{info['summary_overall_rank']:,}", f"{change:+,} this GW" if change else None)
    league_avg = league["this_gw"].mean()
    t2.metric(f"GW{gw} points", int(me["this_gw"]), f"{me['this_gw'] - league_avg:+.0f} vs league avg")
    gap = int(league["total"].max() - me["total"])
    t3.metric("League position", f"{int(me['rank'])} of {len(league)}",
              f"{gap} pts behind 1st" if gap else "top of the league", delta_color="off", delta_arrow="off")
    t4.metric("Title odds", f"{my_odds['win_pct']:.0f}%", f"Top 3: {my_odds['top3_pct']:.0f}%", delta_color="off", delta_arrow="off")

    best = next(o for o in rec_h["options"] if o["label"] == rec_h["best"])
    moves = [(m["out"], m["in"]) for m in best["moves"]]
    planned = list(squad["id"])
    for o, i in moves:
        planned = [i if x == o else x for x in planned]
    fc_h = pd.read_csv(FORECASTS)
    nxt_scores = fc_h[fc_h["gw"] == fc_h["gw"].min()].groupby("player_id")["xpts"].sum().to_dict()
    info_p = players.set_index("id")
    st_h, bench_h = recommend.lineup(planned, info_p["position"].to_dict(), nxt_scores, nxt_scores, info_p)
    cap, vice = st_h.iloc[0], st_h.iloc[1]
    nxt_lbl = next_fixture_labels(fixtures)
    call = {
        "captain": cap["name"],
        "captain_note": f"{cap['xpts']:.1f} xPts · {nxt_lbl.get(cap['team'], '')} · next best {vice['name']} {vice['xpts']:.1f}",
        "moves": [(info_p.at[o, "name"], info_p.at[i, "name"]) for o, i in moves],
        "bench": ", ".join(bench_h["name"]),
    }
    strip = fixture_strip(fixtures)
    gws5 = sorted(fc_h["gw"].unique())
    five = fc_h.groupby("player_id")["xpts"].sum()
    key = []
    for pid in sorted(planned, key=lambda i: -five.get(i, 0))[:6]:
        tm = info_p.at[pid, "team"]
        fx = [(" + ".join(o.split(" ")[0] for o, _ in strip.get((tm, g), [])) or "—",
               max([d for _, d in strip.get((tm, g), [])], default=3)) for g in gws5]
        key.append({"name": info_p.at[pid, "name"], "team": tm, "fixtures": fx, "xpts": five.get(pid, 0),
                    "gws": [f"GW{g}" for g in gws5]})
    injuries = [(r["name"], r["team"], r["availability"], r["chance_next_gw_%"], r["news"] or "")
                for _, r in players[players["id"].isin(planned) & (players["availability"] != "Available")].iterrows()]
    odds_list = list(zip(odds_h["manager"].head(4), odds_h["win_pct"].head(4)))
    st.html(ui.home_html(call, key, injuries, odds_list))
    st.caption("Captain and transfer are the Safe-mode suggestions. See My team for Chase mode and your own transfers.")

with tab_team:
    st.subheader(f"Your squad · gameweek {gw}")

    # Recommendations first, so the pitch can also show the recommended line-up.
    money, estimated_free = load_transfer_facts(gw)
    c1, c2 = st.columns([1, 1])
    mode = c1.segmented_control(
        "Strategy", ["Safe", "Chase"], default="Safe", key="strategy",
        help="Safe = most expected points. Chase = also rewards big-upside players that the managers "
             "above you in your league don't own, to help you climb.")
    free = c2.number_input("Free transfers available (estimated, correct it if needed)",
                           min_value=0, max_value=5, value=estimated_free, step=1, key="free_transfers")
    ownership, n_rivals = (load_rival_ownership(league, gw) if mode == "Chase" else (None, 0))
    rec = load_recommendations(squad[["id", "team", "position"]], players, money, int(free), ownership)

    planned_ids, planned_moves = planned_squad_ui(squad, players, rec, money, int(free), next_gw)

    # Best XI, captain and bench for the planned squad (current players plus any planned
    # transfers). The pitch AND the recommendations below both use this, so they always agree.
    fc = pd.read_csv(FORECASTS)
    real_next = fc[fc["gw"] == fc["gw"].min()].groupby("player_id")["xpts"].sum().to_dict()
    scored = recommend.chase_forecasts(fc, ownership) if ownership is not None else fc
    scores = scored[scored["gw"] == scored["gw"].min()].groupby("player_id")["xpts"].sum().to_dict()
    info = players.set_index("id")
    starters, bench = recommend.lineup(planned_ids, info["position"].to_dict(), scores, real_next, info)
    rec = {**rec, "starters": starters, "bench": bench,
           "captain": starters.iloc[0].to_dict(), "vice": starters.iloc[1].to_dict()}

    c1, c2 = st.columns([1, 2])
    view = c1.segmented_control("View", ["Current", f"Recommended GW{next_gw}", "List"],
                                default="Current", key="team_view")
    show = c2.segmented_control("Show under each player",
                                ["GW points", "Next fixture", "Forecast next GW", "Ownership", "Price"],
                                default="GW points", key="team_show")
    nxt = next_fixture_labels(fixtures)
    xp = next_gw_forecast()
    # Captain's points count double (triple with the Triple Captain chip), as on the FPL site.
    squad["GW points"] = (squad["gw_points"] * squad["multiplier"].clip(lower=1)).astype(str)
    squad["Next fixture"] = squad["team"].map(nxt).fillna("No fixture")
    squad["Forecast next GW"] = squad["id"].map(xp).map(lambda v: f"{v:.1f} xPts" if pd.notna(v) else "–")
    squad["Ownership"] = squad["owned_%"].map(lambda v: f"{v:.1f}% owned")
    squad["Price"] = squad["price"].map(lambda v: f"£{v:.1f}m")

    if view == "List":
        st.dataframe(
            squad[["role", "name", "team", "position", "Price", "GW points", "Next fixture",
                   "Forecast next GW", "owned_%", "points", "form", "xG", "xA", "availability", "news"]]
            .rename(columns={"role": "Role", "name": "Player", "team": "Team", "position": "Pos",
                             "owned_%": "Owned %", "points": "Season pts", "form": "Form",
                             "availability": "Status", "news": "News"}),
            hide_index=True, width="stretch",
        )
    elif view == "Current":
        st.html(ui.pitch(squad, show or "GW points"))
    else:
        order = starters["id"].tolist() + bench["id"].tolist()
        recommended = players.set_index("id").loc[order].reset_index()
        recommended["GW points"] = recommended["id"].map(dict(zip(squad["id"], squad["GW points"]))).fillna("new")
        recommended["Next fixture"] = recommended["team"].map(nxt).fillna("No fixture")
        recommended["Forecast next GW"] = recommended["id"].map(xp).map(lambda v: f"{v:.1f} xPts" if pd.notna(v) else "–")
        recommended["Ownership"] = recommended["owned_%"].map(lambda v: f"{v:.1f}% owned")
        recommended["Price"] = recommended["price"].map(lambda v: f"£{v:.1f}m")
        rec_captain, rec_vice = starters["id"].iloc[0], starters["id"].iloc[1]
        recommended["slot"] = range(1, 16)
        recommended["role"] = ["Starting"] * 11 + ["Bench"] * 4
        recommended.loc[recommended["id"] == rec_captain, "role"] = "Captain"
        recommended.loc[recommended["id"] == rec_vice, "role"] = "Vice-captain"
        st.html(ui.pitch(recommended, show or "Forecast next GW"))
        st.caption(f"The model's best line-up for GW{next_gw}"
                   + (f", including your {len(planned_moves)} planned transfer(s)" if planned_moves else
                      " with your current 15 players") + ". Bench is in substitution order.")
    if view != "List":
        st.caption("C = captain, V = vice-captain. A yellow or red tag means FPL has flagged the player "
                   "(the number is the chance of playing). Hover over a player to read the news.")

    st.divider()
    if mode == "Chase":
        st.info(f"Chase mode: scores below are **chase scores**, which are expected points plus a bonus for "
                f"upside that the {n_rivals} managers above you don't share. Rival ownership is shown for each move.")
    current_captain = squad.loc[squad["role"] == "Captain", "name"].iloc[0]
    if planned_moves:
        st.caption("Captain and best XI below include your planned transfers: "
                   + ", ".join(f"{info.at[o, 'name']} ➜ {info.at[i, 'name']}" for o, i in planned_moves) + ".")
    recommend_page.render(rec, set(squad.loc[squad["slot"] <= 11, "id"]), current_captain, money, int(free),
                          ownership)

with tab_plan:
    planner_page.render(load_plan(tuple(squad["id"]), players, money, int(free)), int(free), money)

with tab_forecast:
    forecast_page.render(set(squad["id"]))

with tab_diff:
    differentials_page.render(players, set(squad["id"]))

with tab_chips:
    chips_page.render(squad[["id", "team", "position"]], chip_table, fixtures, next_gw)

with tab_rankings:
    rankings_page.render(players)

with tab_monitor:
    monitor_page.render(players, fixtures, set(squad["id"]))

with tab_league:
    st.subheader("Mini-league standings")
    st.dataframe(
        league.drop(columns=["team_id", "last_rank"]).rename(columns={
            "rank": "Rank", "team": "Team", "manager": "Manager", "this_gw": f"GW{gw} pts", "total": "Total"}),
        hide_index=True, width="stretch",
    )

    st.subheader("Rival tracker")
    started = [e["id"] for e in events if e["finished"] or e["is_current"]]
    rgw = st.selectbox("Gameweek", sorted(started, reverse=True), key="rival_gw")
    names = dict(zip(players["id"], players["name"]))
    report = load_rivals(league, rgw, names)
    st.dataframe(report, hide_index=True, width="stretch", column_config={
        "manager": "Manager", "team": "Team", "gw_points": f"GW{rgw} pts (after hits)",
        "captain": "Captain (pts)", "chip": "Chip", "transfers": st.column_config.TextColumn("Transfers", width="large"),
        "hits": "Hits", "bench_points": "Bench pts", "total": "Total"})

    st.subheader("Weekly recap image for the group chat")
    latest = max(started)
    if st.toggle(f"Make the GW{latest} recap image", key="make_recap"):
        is_live = not next(e for e in events if e["id"] == latest)["finished"]
        img = recap.make_recap(league.attrs.get("league_name", "Mini-league"), latest,
                               load_rivals(league, latest, names), league, load_league_odds(league, gw), is_live)
        st.image(img, width=420)
        st.download_button("⬇️ Download image", img, file_name=f"gw{latest}-recap.png", mime="image/png")
        if is_live:
            st.caption("This gameweek isn't finished yet, so the image says 'live'. Make it again once the last match ends.")

    st.subheader("Who's going to win it? (10,000 simulated finishes)")
    st.caption("Each manager's future weekly score = half their season average, half the model's forecast "
               "for their current squad. It can't know future transfers or chips.")
    odds = load_league_odds(league, gw)
    pct = lambda label: st.column_config.ProgressColumn(label, min_value=0, max_value=100, format="%.1f%%")
    st.dataframe(
        odds[["team", "manager", "total", "season_avg", "squad_forecast", "proj_final", "win_pct", "top3_pct", "last_pct"]],
        hide_index=True, width="stretch",
        column_config={"team": "Team", "manager": "Manager", "total": "Points now",
                       "season_avg": st.column_config.NumberColumn("Avg per GW", format="%.1f"),
                       "squad_forecast": st.column_config.NumberColumn("Squad forecast per GW", format="%.1f"),
                       "proj_final": "Projected final", "win_pct": pct("Win"),
                       "top3_pct": pct("Top 3"), "last_pct": pct("Last")},
    )

with tab_score:
    scorecard_page.render([e["id"] for e in events if e["finished"]], live_points, my_picks)

with tab_players:
    st.subheader("Every player")
    position = st.multiselect("Position", ["GK", "DEF", "MID", "FWD"],
                              default=["GK", "DEF", "MID", "FWD"])
    top_price = float(players["price"].max())
    max_price = st.slider("Max price (£m)", 3.5, top_price, top_price, 0.1)
    shown = players[players["position"].isin(position) & (players["price"] <= max_price)]
    shown = shown.assign(news=shown["news"].fillna(""),
                         news_updated=ui.to_local(shown["news_updated"]).dt.strftime("%d %b %H:%M").fillna(""))
    st.dataframe(
        shown.sort_values("points", ascending=False)[
            ["name", "team", "position", "price", "points", "minutes", "xG", "xA", "xGI", "form",
             "owned_%", "availability", "chance_next_gw_%", "news", "news_updated"]],
        hide_index=True, width="stretch",
        column_config={
            "name": "Player", "team": "Team", "position": "Pos",
            "price": st.column_config.NumberColumn("Price", format="£%.1fm"),
            "points": "Points", "minutes": "Minutes", "form": "Form",
            "owned_%": st.column_config.NumberColumn("Owned", format="%.1f%%"),
            "availability": "Status",
            "chance_next_gw_%": st.column_config.NumberColumn("Chance next GW", format="%d%%"),
            "news": st.column_config.TextColumn("News", width="large"),
            "news_updated": "News updated",
        },
    )

with tab_fixtures:
    st.subheader("Upcoming fixtures (difficulty 1 = easy, 5 = hard)")
    kickoff = pd.to_datetime(fixtures["kickoff_time"], utc=True)
    upcoming = fixtures[kickoff > pd.Timestamp.now(tz="UTC")].head(40).copy()
    upcoming["kickoff"] = ui.to_local(upcoming["kickoff_time"]).dt.strftime("%a %d %b, %H:%M")
    st.caption(f"Kick-off times in your time zone ({ui.local_tz()}).")
    fdr_style = lambda v: f"background-color: {ui.FDR_COLOURS.get(int(v), '#6b7a72')}; color: white; font-weight: 700"
    st.dataframe(
        upcoming[["gameweek", "kickoff", "home", "away", "team_h_difficulty", "team_a_difficulty"]]
        .style.map(fdr_style, subset=["team_h_difficulty", "team_a_difficulty"]),
        hide_index=True, width="stretch",
        column_config={"gameweek": "GW", "kickoff": "Kick-off", "home": "Home", "away": "Away",
                       "team_h_difficulty": "Home team's difficulty", "team_a_difficulty": "Away team's difficulty"},
    )
