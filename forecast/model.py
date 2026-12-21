"""
forecast/model.py: the machine-learning points forecast.

Plain-English summary:
1. For every past match, we describe each player *as he was before kick-off*:
   recent minutes, recent points, recent xG and xA, his team's attacking form,
   the opponent's defensive form, home or away, position and price.
   ("Before kick-off" matters: the model must never peek at the result.)
2. A gradient-boosting model (lots of small decision trees added together)
   learns how those inputs relate to the FPL points actually scored.
3. Two extra models learn a "likely range": a low end (10th percentile) and
   a high end (90th percentile). So a forecast reads like
   "5.8 points, usually between 1 and 12".
4. For upcoming fixtures we describe every player as he is today, plug in
   each future opponent, and ask the models for a forecast.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

POSITION_CODE = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}

# Player stats averaged over his recent matches.
ROLLING_STATS = ["minutes", "starts", "total_points", "expected_goals", "expected_assists",
                 "bonus", "bps", "saves", "defensive_contribution", "expected_goals_conceded"]
WINDOWS = [3, 6]

FEATURES = (
    ["position_code", "was_home", "value", "matches_so_far",
     "season_xg_per90", "season_xa_per90", "season_points_per_match", "season_minutes_per_match"]
    + [f"{s}_last{w}" for s in ROLLING_STATS for w in WINDOWS]
    + ["team_xg_for_last6", "team_xg_against_last6", "team_goals_for_last6", "team_goals_against_last6",
       "opp_xg_for_last6", "opp_xg_against_last6", "opp_goals_for_last6", "opp_goals_against_last6"]
)


# ---------------------------------------------------------------- features
def _team_form(hist: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Each team's attacking and defensive form over its previous 6 matches."""
    per_team = (hist.groupby(["season", "fixture", "kickoff_time", "team", "opponent"], as_index=False)
                .agg(xg_for=("expected_goals", "sum"), goals_for=("goals_scored", "sum")))
    against = per_team.rename(columns={"team": "opponent", "opponent": "team",
                                       "xg_for": "xg_against", "goals_for": "goals_against"})
    per_team = per_team.merge(against[["season", "fixture", "team", "xg_against", "goals_against"]],
                              on=["season", "fixture", "team"], how="left")

    fut = future[["season", "fixture", "kickoff_time", "team", "opponent"]].drop_duplicates()
    fut = pd.concat([fut, fut.rename(columns={"team": "opponent", "opponent": "team"})])
    teams = pd.concat([per_team, fut.assign(is_future=True)], ignore_index=True)
    teams["is_future"] = teams["is_future"].fillna(False).astype(bool)
    teams = teams.sort_values("kickoff_time")

    stats = ["xg_for", "xg_against", "goals_for", "goals_against"]
    rolled = (teams.groupby("team")[stats]
              .transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean()))
    teams[[f"{c}_last6" for c in stats]] = rolled
    # Future matches all use the team's form as it is today.
    for c in stats:
        col = f"{c}_last6"
        first_future = teams[teams["is_future"]].groupby("team")[col].first()
        teams.loc[teams["is_future"], col] = teams.loc[teams["is_future"], "team"].map(first_future)
    return teams.drop_duplicates(["season", "fixture", "team"])[
        ["season", "fixture", "team"] + [f"{c}_last6" for c in stats]]


def build_features(hist: pd.DataFrame, future: pd.DataFrame | None = None) -> pd.DataFrame:
    """Describe each player before each match (past matches and, optionally, future ones)."""
    if future is None:
        future = hist.iloc[0:0]
    rows = pd.concat([hist.assign(is_future=False), future.assign(is_future=True)], ignore_index=True)
    rows = rows.sort_values(["kickoff_time", "player_id"]).reset_index(drop=True)
    g = rows.groupby(["season", "player_id"], sort=False)

    for s in ROLLING_STATS:
        for w in WINDOWS:
            rows[f"{s}_last{w}"] = g[s].transform(lambda x, w=w: x.shift(1).rolling(w, min_periods=1).mean())

    rows["matches_so_far"] = g.cumcount()
    cum = lambda col: g[col].transform(lambda x: x.shift(1).fillna(0).cumsum())
    mins = cum("minutes")
    rows["season_xg_per90"] = cum("expected_goals") / mins.where(mins > 0) * 90
    rows["season_xa_per90"] = cum("expected_assists") / mins.where(mins > 0) * 90
    rows["season_points_per_match"] = cum("total_points") / rows["matches_so_far"].where(rows["matches_so_far"] > 0)
    rows["season_minutes_per_match"] = mins / rows["matches_so_far"].where(rows["matches_so_far"] > 0)

    # Future rows: every upcoming match uses the player's form as it is today
    # (the state just after his most recent match).
    player_cols = [c for c in FEATURES if c not in ("was_home", "position_code", "value")
                   and not c.startswith(("team_", "opp_"))]
    fut = rows["is_future"]
    if fut.any():
        first = rows[fut].groupby("player_id")[player_cols].transform("first")
        rows.loc[fut, player_cols] = first

    team = _team_form(hist, future)
    rows = rows.merge(team.rename(columns=lambda c: c if c in ("season", "fixture", "team") else f"team_{c}"),
                      on=["season", "fixture", "team"], how="left")
    rows = rows.merge(team.rename(columns=lambda c: {"team": "opponent"}.get(c, c if c in ("season", "fixture") else f"opp_{c}")),
                      on=["season", "fixture", "opponent"], how="left")
    rows["position_code"] = rows["position"].map(POSITION_CODE)
    rows["was_home"] = rows["was_home"].astype(int)
    return rows


# ---------------------------------------------------------------- models
def train(rows: pd.DataFrame) -> dict:
    """Fit the main forecast plus the low-end and high-end range models."""
    X, y = rows[FEATURES], rows["total_points"]
    common = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                  categorical_features=[FEATURES.index("position_code")], random_state=0)
    return {
        "mean": HistGradientBoostingRegressor(loss="squared_error", **common).fit(X, y),
        "low": HistGradientBoostingRegressor(loss="quantile", quantile=0.1, **common).fit(X, y),
        "high": HistGradientBoostingRegressor(loss="quantile", quantile=0.9, **common).fit(X, y),
    }


def predict(models: dict, rows: pd.DataFrame) -> pd.DataFrame:
    X = rows[FEATURES]
    out = rows.copy()
    out["xpts"] = np.clip(models["mean"].predict(X), 0, None)
    out["low"] = np.clip(models["low"].predict(X), 0, None)
    out["high"] = np.clip(models["high"].predict(X), 0, None)
    return out
