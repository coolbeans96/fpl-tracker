"""
forecast/setpieces.py: who takes penalties, direct free kicks and corners.

Plain-English summary:
- FPL publishes each team's set-piece order (1st choice, 2nd choice...).
- Being first choice on penalties is worth a lot of points that xG from open
  play doesn't show until the penalty actually happens, so the model gets
  three yes/no flags: first-choice penalty taker, free-kick taker, corner taker.
- Past seasons use the archive's end-of-season order. This season uses the
  order FPL shows today.
- For the honest test, this season instead uses LAST season's order (only for
  players still at the same club), so the test never peeks at who turned out
  to be taking penalties this season.
"""

import pandas as pd

from forecast.history import ARCHIVE, CURRENT_SEASON, PAST_SEASONS

FLAGS = ["pen_taker", "fk_taker", "corner_taker"]
_SOURCE = {"pen_taker": "penalties_order", "fk_taker": "direct_freekicks_order",
           "corner_taker": "corners_and_indirect_freekicks_order"}


def _flags(players: pd.DataFrame, team_short: dict) -> pd.DataFrame:
    out = pd.DataFrame({"player_id": players["id"], "code": players["code"],
                        "team": players["team"].map(team_short)})
    for flag, col in _SOURCE.items():
        out[flag] = (pd.to_numeric(players[col], errors="coerce") == 1).astype(int)
    return out


def _archive(season: str) -> pd.DataFrame:
    players = pd.read_csv(f"{ARCHIVE}/{season}/players_raw.csv")
    teams = pd.read_csv(f"{ARCHIVE}/{season}/teams.csv")
    return _flags(players, dict(zip(teams["id"], teams["short_name"]))).assign(season=season)


def _current(bootstrap: dict) -> pd.DataFrame:
    players = pd.DataFrame(bootstrap["elements"])
    team_short = {t["id"]: t["short_name"] for t in bootstrap["teams"]}
    return _flags(players, team_short).assign(season=CURRENT_SEASON)


def takers(bootstrap: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(table for training and live forecasts, table for the honest test)."""
    past = [_archive(s) for s in PAST_SEASONS]
    now = _current(bootstrap)
    # Honest-test version of this season: last season's order, same player at the same club.
    last = past[-1][["code", "team"] + FLAGS]
    lagged = now[["season", "player_id", "code", "team"]].merge(last, on=["code", "team"], how="left")
    lagged[FLAGS] = lagged[FLAGS].fillna(0).astype(int)
    cols = ["season", "player_id"] + FLAGS
    live = pd.concat(past + [now], ignore_index=True)[cols]
    honest = pd.concat(past + [lagged], ignore_index=True)[cols]
    return live, honest


def attach(rows: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Add the three flags to model rows (players not listed get 0)."""
    rows = rows.drop(columns=[c for c in FLAGS if c in rows]).merge(table, on=["season", "player_id"], how="left")
    rows[FLAGS] = rows[FLAGS].fillna(0).astype(int)
    return rows
