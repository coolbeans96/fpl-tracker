"""
forecast/history.py: builds the match-by-match history the model learns from.

Plain-English summary:
- Past seasons (2022-23 onwards, when FPL started publishing xG) come from a
  well-known public archive of official FPL data on GitHub (vaastav's
  "Fantasy-Premier-League" project).
- This season comes straight from the official FPL feed, one request per player.
- Both are turned into the same shape: one row per player per match, with
  minutes, points, goals, xG, xA and so on.
"""

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import fpl_data

ARCHIVE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
PAST_SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
CURRENT_SEASON = "2026-27"

COLUMNS = [
    "season", "gw", "kickoff_time", "fixture", "player_id", "name", "position",
    "team", "opponent", "was_home", "minutes", "starts", "total_points",
    "goals_scored", "assists", "expected_goals", "expected_assists",
    "expected_goals_conceded", "goals_conceded", "clean_sheets", "bonus", "bps",
    "saves", "defensive_contribution", "value",
]


def _past_season(season: str) -> pd.DataFrame:
    gws = pd.read_csv(f"{ARCHIVE}/{season}/gws/merged_gw.csv")
    teams = pd.read_csv(f"{ARCHIVE}/{season}/teams.csv")
    name_to_short = dict(zip(teams["name"], teams["short_name"]))
    id_to_short = dict(zip(teams["id"], teams["short_name"]))
    gws["team"] = gws["team"].map(name_to_short)
    gws["opponent"] = gws["opponent_team"].map(id_to_short)
    gws["position"] = gws["position"].replace({"GKP": "GK"})
    gws["season"] = season
    gws = gws.rename(columns={"GW": "gw", "element": "player_id"})
    if "defensive_contribution" not in gws:
        gws["defensive_contribution"] = float("nan")  # only recorded since 2025-26
    return gws[COLUMNS]


def _current_season() -> pd.DataFrame:
    bootstrap = fpl_data.get_bootstrap()
    players = pd.DataFrame(bootstrap["elements"])
    id_to_short = {t["id"]: t["short_name"] for t in bootstrap["teams"]}
    info = players.set_index("id")

    def fetch(pid: int) -> list[dict]:
        r = requests.get(f"{fpl_data.BASE_URL}/element-summary/{pid}/",
                         headers=fpl_data.HEADERS, timeout=30)
        r.raise_for_status()
        return r.json()["history"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = [row for hist in pool.map(fetch, players["id"]) for row in hist]

    df = pd.DataFrame(rows)
    df = df.rename(columns={"round": "gw", "element": "player_id"})
    df["season"] = CURRENT_SEASON
    df["name"] = df["player_id"].map(info["web_name"])
    df["position"] = df["player_id"].map(info["element_type"]).map(fpl_data.POSITIONS)
    df["team"] = df["player_id"].map(info["team"]).map(id_to_short)
    df["opponent"] = df["opponent_team"].map(id_to_short)
    return df[COLUMNS]


def build_history() -> pd.DataFrame:
    """All seasons stacked together, numbers as numbers, oldest match first."""
    frames = [_past_season(s) for s in PAST_SEASONS] + [_current_season()]
    hist = pd.concat(frames, ignore_index=True)
    numeric = [c for c in COLUMNS if c not in
               ("season", "kickoff_time", "name", "position", "team", "opponent", "was_home")]
    hist[numeric] = hist[numeric].apply(pd.to_numeric, errors="coerce")
    hist["was_home"] = hist["was_home"].astype(str).str.lower().eq("true")
    hist["kickoff_time"] = pd.to_datetime(hist["kickoff_time"], utc=True)
    return hist.sort_values(["kickoff_time", "player_id"]).reset_index(drop=True)
