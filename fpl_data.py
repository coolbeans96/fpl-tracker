"""
fpl_data.py: fetches data from the official Fantasy Premier League feed.

Plain-English summary:
- The FPL website publishes its data at fantasy.premierleague.com/api/...
- This file asks that feed for: all players, all fixtures, your team,
  and your mini-league standings.
- It turns the raw answers into tidy tables (pandas "DataFrames"),
  which are like spreadsheets that the rest of the app can work with.
"""

import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import pandas as pd

BASE_URL = "https://fantasy.premierleague.com/api"

# The FPL site sometimes rejects requests that don't look like a browser,
# so we say who we are politely.
HEADERS = {"User-Agent": "Mozilla/5.0 (fpl-tracker personal app)"}

POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}

# What the one-letter availability codes in the feed mean.
STATUS = {
    "a": "Available",
    "d": "Doubtful",
    "i": "Injured",
    "s": "Suspended",
    "u": "Unavailable",
    "n": "Not in squad",
}


# A short memory of recent answers, so several tabs asking for the same page
# (e.g. a rival's picks) within a couple of minutes only cost one request.
_CACHE: dict[str, tuple[float, object]] = {}
_CACHE_SECONDS = 120
_LOCK = threading.Lock()


def _get(path: str) -> dict | list:
    """Ask the FPL feed for one page of data and return it."""
    with _LOCK:
        hit = _CACHE.get(path)
    if hit and time.time() - hit[0] < _CACHE_SECONDS:
        return copy.deepcopy(hit[1])
    response = requests.get(f"{BASE_URL}/{path}", headers=HEADERS, timeout=30)
    response.raise_for_status()  # stop with a clear error if the site said no
    data = response.json()
    with _LOCK:
        _CACHE[path] = (time.time(), data)
    return copy.deepcopy(data)


def prefetch(paths: list[str]) -> None:
    """Fetch several pages at once (in parallel) so the loops that follow are instant."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_get, paths))


def get_bootstrap() -> dict:
    """The main data dump: every player, team and gameweek this season."""
    return _get("bootstrap-static/")


def players_table(bootstrap: dict) -> pd.DataFrame:
    """One row per player, with the columns we care about."""
    players = pd.DataFrame(bootstrap["elements"])
    teams = {t["id"]: t["short_name"] for t in bootstrap["teams"]}

    players["team"] = players["team"].map(teams)
    players["position"] = players["element_type"].map(POSITIONS)
    players["price"] = players["now_cost"] / 10  # feed stores £5.5m as 55
    players["availability"] = players["status"].map(STATUS)

    # The feed sends some numbers as text, so convert them to numbers.
    for col in ["expected_goals", "expected_assists",
                "expected_goal_involvements", "form",
                "selected_by_percent", "points_per_game"]:
        players[col] = pd.to_numeric(players[col], errors="coerce")

    columns = {
        "id": "id",
        "web_name": "name",
        "team": "team",
        "position": "position",
        "price": "price",
        "total_points": "points",
        "minutes": "minutes",
        "expected_goals": "xG",
        "expected_assists": "xA",
        "expected_goal_involvements": "xGI",
        "form": "form",
        "selected_by_percent": "owned_%",
        "availability": "availability",
        "status": "status",
        "chance_of_playing_next_round": "chance_next_gw_%",
        "news": "news",
        "news_added": "news_updated",
    }
    return players[list(columns)].rename(columns=columns)


def fixtures_table(bootstrap: dict) -> pd.DataFrame:
    """Every match this season, with FPL's own difficulty rating (1 easy to 5 hard)."""
    fixtures = pd.DataFrame(_get("fixtures/"))
    teams = {t["id"]: t["short_name"] for t in bootstrap["teams"]}
    fixtures["home"] = fixtures["team_h"].map(teams)
    fixtures["away"] = fixtures["team_a"].map(teams)
    return fixtures[[
        "event", "kickoff_time", "home", "away",
        "team_h_difficulty", "team_a_difficulty",
        "finished", "team_h_score", "team_a_score",
    ]].rename(columns={"event": "gameweek"})


def current_gameweek(bootstrap: dict) -> int:
    """The gameweek that is happening now (or the last finished one)."""
    for gw in bootstrap["events"]:
        if gw["is_current"]:
            return gw["id"]
    finished = [gw["id"] for gw in bootstrap["events"] if gw["finished"]]
    return max(finished) if finished else 1


def my_team(team_id: int, gameweek: int, players: pd.DataFrame) -> pd.DataFrame:
    """The 15 players in your squad for a gameweek, joined with their stats."""
    picks = pd.DataFrame(_get(f"entry/{team_id}/event/{gameweek}/picks/")["picks"])
    picks = picks.rename(columns={"element": "id", "position": "slot"})
    squad = picks.merge(players, on="id", how="left")
    # Slots 1-11 are the starting XI, 12-15 are the bench.
    squad["role"] = squad["slot"].map(lambda slot: "Starting" if slot <= 11 else "Bench")
    squad.loc[squad["is_captain"], "role"] = "Captain"
    squad.loc[squad["is_vice_captain"], "role"] = "Vice-captain"
    return squad


def team_info(team_id: int) -> dict:
    """Your team's name, overall rank, bank balance and so on."""
    return _get(f"entry/{team_id}/")


def league_standings(league_id: int) -> pd.DataFrame:
    """The table for a classic mini-league (first page, up to 50 teams)."""
    data = _get(f"leagues-classic/{league_id}/standings/")
    table = pd.DataFrame(data["standings"]["results"])
    table = table[["rank", "last_rank", "entry_name", "player_name", "event_total", "total", "entry"]].rename(
        columns={"entry_name": "team", "player_name": "manager",
                 "event_total": "this_gw", "entry": "team_id"}
    )
    table.attrs["league_name"] = data["league"]["name"]
    return table


def availability_table(bootstrap: dict) -> pd.DataFrame:
    """Every player's availability right now: status, chance of playing, and news.

    This is what the injury monitor saves every hour, so it can spot changes.
    """
    players = pd.DataFrame(bootstrap["elements"])
    teams = {t["id"]: t["short_name"] for t in bootstrap["teams"]}
    table = pd.DataFrame({
        "id": players["id"],
        "name": players["web_name"],
        "team": players["team"].map(teams),
        "position": players["element_type"].map(POSITIONS),
        "status": players["status"],
        "chance_next_gw": players["chance_of_playing_next_round"],
        "news": players["news"].fillna(""),
        "news_added": players["news_added"],
    })
    # The feed leaves "chance" empty when a player is fully fit. Call that 100%.
    table["chance_next_gw"] = table["chance_next_gw"].fillna(100).astype(int)
    return table


def live_points(gameweek: int) -> dict:
    """Points each player has scored so far in a gameweek: {player id: points}."""
    data = _get(f"event/{gameweek}/live/")
    return {e["id"]: e["stats"]["total_points"] for e in data["elements"]}
