"""
forecast/league_odds.py: your mini-league's chances, by simulation.

Plain-English summary:
- For each manager in your league we estimate how many points a gameweek they
  are likely to score from now on. Half of that comes from their season average
  so far, and half from the model's forecast for the squad they hold now
  (best 11 players plus a doubled captain).
- We also measure how up-and-down their weekly scores are.
- Then we play out the remaining gameweeks 10,000 times with random weekly
  scores of that size, and count how often each manager finishes 1st, top 3 and so on.
- It can't know future transfers or chips, so treat it as a rough guide.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import fpl_data

DATA = Path(__file__).resolve().parent.parent / "data"
SIMULATIONS = 10_000
LAST_GW = 38


def squad_forecast(team_id: int, gw: int, forecasts: pd.DataFrame) -> float:
    """Average expected points per gameweek for a squad: best 11 plus a doubled captain."""
    picks = [p["element"] for p in fpl_data._get(f"entry/{team_id}/event/{gw}/picks/")["picks"]]
    f = forecasts[forecasts["player_id"].isin(picks)]
    per_gw = []
    for _, g in f.groupby("gw"):
        pts = g.groupby("player_id")["xpts"].sum().sort_values(ascending=False)
        per_gw.append(pts.head(11).sum() + pts.iloc[0] if len(pts) else 0)
    return float(np.mean(per_gw)) if per_gw else 0.0


def league_odds(league: pd.DataFrame, gw: int, seed: int = 0) -> pd.DataFrame:
    forecasts = pd.read_csv(DATA / "forecasts.csv")
    remaining = LAST_GW - gw
    rows = []
    fpl_data.prefetch([f"entry/{t}/history/" for t in league["team_id"]]
                      + [f"entry/{t}/event/{gw}/picks/" for t in league["team_id"]])
    for _, m in league.iterrows():
        hist = pd.DataFrame(fpl_data._get(f"entry/{m['team_id']}/history/")["current"])
        weekly = hist["points"] - hist["event_transfers_cost"]
        season_avg = weekly.mean()
        model = squad_forecast(m["team_id"], gw, forecasts)
        rows.append({"team": m["team"], "manager": m["manager"], "total": m["total"],
                     "season_avg": season_avg, "squad_forecast": model,
                     "rate": 0.5 * season_avg + 0.5 * model, "spread": max(weekly.std(), 8.0)})
    t = pd.DataFrame(rows)

    rng = np.random.default_rng(seed)
    finals = t["total"].to_numpy(float) + rng.normal(
        t["rate"].to_numpy() * remaining, t["spread"].to_numpy() * np.sqrt(remaining),
        size=(SIMULATIONS, len(t)))
    position = (-finals).argsort(axis=1).argsort(axis=1) + 1
    t["proj_final"] = finals.mean(axis=0).round(0).astype(int)
    t["win_pct"] = ((position == 1).mean(axis=0) * 100).round(1)
    t["top3_pct"] = ((position <= 3).mean(axis=0) * 100).round(1)
    t["last_pct"] = ((position == len(t)).mean(axis=0) * 100).round(1)
    return t.sort_values(["win_pct", "proj_final"], ascending=False).reset_index(drop=True)
