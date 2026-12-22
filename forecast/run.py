"""
forecast/run.py: the daily forecasting job.

Plain-English summary:
GitHub runs this once a day (see .github/workflows/forecast.yml). It:
1. rebuilds the match history (past seasons + this season so far),
2. tests the model on this season, which it hasn't trained on, and saves the scores,
3. retrains on everything, including this season,
4. forecasts every player's points for each of the next 5 gameweeks,
5. adjusts for FPL's official injury flags (the model itself can't know about
   an injury that happened yesterday), and saves the results to data/,
6. rates every team's attack and defence and simulates the rest of the
   Premier League season 10,000 times (see forecast/teams.py).

Run it yourself with:  python -m forecast.run
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import fpl_data
from forecast import evaluate, model, setpieces, teams
from forecast.history import CURRENT_SEASON, build_history

DATA = Path(__file__).resolve().parent.parent / "data"
HORIZON = 5  # gameweeks ahead for the main forecasts
LAST_GW = 38  # the chip planner looks all the way to the end of the season


def upcoming_rows(bootstrap: dict, horizon: int = HORIZON) -> pd.DataFrame:
    """One row per player per upcoming match in the next few gameweeks."""
    players = pd.DataFrame(bootstrap["elements"])
    players = players[players["status"] != "u"]  # left the league
    short = {t["id"]: t["short_name"] for t in bootstrap["teams"]}
    next_gw = next(gw["id"] for gw in bootstrap["events"] if gw["is_next"])

    fixtures = pd.DataFrame(fpl_data._get("fixtures/?future=1"))
    fixtures = fixtures[fixtures["event"].between(next_gw, next_gw + horizon - 1)]
    sides = pd.concat([
        fixtures.assign(team_id=fixtures["team_h"], opp_id=fixtures["team_a"], was_home=True),
        fixtures.assign(team_id=fixtures["team_a"], opp_id=fixtures["team_h"], was_home=False),
    ])
    rows = players.merge(sides, left_on="team", right_on="team_id", suffixes=("_p", ""))
    return pd.DataFrame({
        "season": CURRENT_SEASON,
        "gw": rows["event"],
        "kickoff_time": pd.to_datetime(rows["kickoff_time"], utc=True),
        "fixture": rows["id"],
        "player_id": rows["id_p"],
        "name": rows["web_name"],
        "position": rows["element_type"].map(fpl_data.POSITIONS),
        "team": rows["team_id"].map(short),
        "opponent": rows["opp_id"].map(short),
        "was_home": rows["was_home"],
        "value": rows["now_cost"],
        "status": rows["status"],
        "chance": rows["chance_of_playing_next_round"],
    })


def availability_factor(df: pd.DataFrame, next_gw: int) -> pd.Series:
    """Scale forecasts by FPL's injury flags.

    Next gameweek: multiply by the official chance of playing (e.g. 75% -> x0.75).
    Later gameweeks: a player ruled out now (0%) gets half weight, since many return within a few weeks.
    """
    chance = df["chance"].fillna(100) / 100
    later = chance.where(chance > 0, 0.5).clip(upper=1)
    return chance.where(df["gw"] == next_gw, later)


def blend_fpl_xp(fut: pd.DataFrame, bootstrap: dict, next_gw: int) -> pd.DataFrame:
    """Next gameweek only: mix the model with FPL's own expected points (ep_next).

    FPL only publishes xP for the next gameweek, so later weeks stay model-only.
    For a double gameweek, the player's matches are scaled together.
    """
    ep = {e["id"]: float(e["ep_next"]) for e in bootstrap["elements"] if e.get("ep_next") not in (None, "")}
    nxt = fut["gw"] == next_gw
    model_gw = fut[nxt].groupby("player_id")["xpts"].transform("sum")
    n_matches = fut[nxt].groupby("player_id")["xpts"].transform("size")
    fpl = fut.loc[nxt, "player_id"].map(ep)
    has = fpl.notna()
    target = evaluate.blend(model_gw, fpl)
    # Each match keeps its share of the player's week; if the model said 0, split evenly.
    share = (fut.loc[nxt, "xpts"] / model_gw).where(model_gw > 0, 1 / n_matches)
    new = (target * share).where(has, fut.loc[nxt, "xpts"])
    ratio = (new / fut.loc[nxt, "xpts"]).where(fut.loc[nxt, "xpts"] > 0, 1.0)
    fut.loc[nxt, "low"] = fut.loc[nxt, "low"] * ratio
    fut.loc[nxt, "high"] = (fut.loc[nxt, "high"] * ratio).clip(lower=new)
    fut.loc[nxt, "xpts"] = new
    fut.loc[nxt, "fpl_xp"] = fpl
    return fut


def main() -> None:
    bootstrap = fpl_data.get_bootstrap()
    hist = build_history()
    next_gw = next(gw["id"] for gw in bootstrap["events"] if gw["is_next"])
    future = upcoming_rows(bootstrap, horizon=LAST_GW - next_gw + 1)

    rows = model.build_features(hist, future.drop(columns=["status", "chance"]))
    live_takers, honest_takers = setpieces.takers(bootstrap)
    # The honest test uses last season's set-piece takers; training and forecasts use today's.
    report, backtest = evaluate.evaluate(setpieces.attach(rows[~rows["is_future"]], honest_takers),
                                         return_predictions=True)
    rows = setpieces.attach(rows, live_takers)
    past = rows[~rows["is_future"]]
    # What the model (trained only on past seasons) would have predicted for each gameweek
    # this season; the Scorecard tab uses it for gameweeks before archiving started.
    backtest.round(2).to_csv(DATA / "backtest_predictions.csv.gz", index=False)
    models = model.train(past)

    fut = rows[rows["is_future"]].merge(future[["player_id", "fixture", "status", "chance"]],
                                        on=["player_id", "fixture"], how="left")
    fut = model.predict(models, fut)
    factor = availability_factor(fut, next_gw)
    for col in ("xpts", "low", "high"):
        fut[col] = fut[col] * factor
    fut = blend_fpl_xp(fut, bootstrap, next_gw)
    fut[["xpts", "low", "high"]] = fut[["xpts", "low", "high"]].round(2)

    out = fut[["gw", "kickoff_time", "player_id", "name", "position", "team", "opponent",
               "was_home", "value", "xpts", "low", "high", "chance"]]
    DATA.mkdir(exist_ok=True)
    out = out.sort_values(["gw", "xpts"], ascending=[True, False])
    out[out["gw"] < next_gw + HORIZON].to_csv(DATA / "forecasts.csv", index=False)
    # Archive the forecast for the next gameweek. It's overwritten every day until the
    # deadline passes, so what stays is the last forecast made before the deadline.
    archive = DATA / "archive"
    archive.mkdir(exist_ok=True)
    (out[out["gw"] == next_gw].groupby("player_id", as_index=False)
     .agg(name=("name", "first"), team=("team", "first"), xpts=("xpts", "sum"))
     .round(2).to_csv(archive / f"gw{next_gw}_forecast.csv", index=False))
    # Rest-of-season forecasts for the chip planner (less precise the further out they go).
    out[["gw", "player_id", "team", "opponent", "xpts", "high"]].round(2).to_csv(
        DATA / "forecasts_season.csv.gz", index=False)

    # Team ratings, fixture-by-fixture expected goals and the season simulation.
    fixtures = fpl_data.fixtures_table(bootstrap)
    fixtures["finished"] = fixtures["finished"].astype(bool)
    rat = teams.ratings(hist)
    home_rate, away_rate = teams.league_goal_rates(hist)
    teams.simulate_season(fixtures, rat, home_rate, away_rate).to_csv(DATA / "season_sim.csv", index=False)
    upcoming = fixtures[~fixtures["finished"] & fixtures["gameweek"].between(next_gw, next_gw + HORIZON - 1)]
    (teams.expected_goals(upcoming, rat, home_rate, away_rate)
     [["gameweek", "kickoff_time", "home", "away", "xg_home", "xg_away", "cs_home", "cs_away"]]
     .round(3).to_csv(DATA / "fixture_odds.csv", index=False))

    report["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report["forecast_gameweeks"] = [next_gw, next_gw + HORIZON - 1]
    (DATA / "model_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
