"""
forecast/evaluate.py: tests the model honestly.

Plain-English summary:
- Train the model using ONLY past seasons (2022-23 to 2025-26).
- Ask it to forecast every match of this season so far, which it has never seen.
- Compare with two simple yardsticks:
    * "Recent average": each player's average points over his last 6 matches.
    * "FPL's own xP": the expected-points number the official FPL site shows
      (archived for the gameweeks where it's available).
- Scores:
    * Average error: how many points off a forecast is, on average (lower is better).
    * Ranking accuracy: how well it orders players from best to worst each
      gameweek (1.0 = perfect order, 0 = random).
    * Top-20 picks: if you'd picked the 20 players it rated highest each
      gameweek, how many points they actually scored on average (higher is better).
"""

import json

import pandas as pd

from forecast import model
from forecast.history import ARCHIVE, CURRENT_SEASON

# Share of the model in the next-gameweek blend with FPL's own xP (the rest is FPL's).
# Chosen on this season's GW2-10 by tuning on odd gameweeks and testing on even ones
# and vice versa: both halves picked 0.55-0.6.
MODEL_WEIGHT = 0.55


def blend(model_xpts, fpl_xp):
    return MODEL_WEIGHT * model_xpts + (1 - MODEL_WEIGHT) * fpl_xp


def _scores(df: pd.DataFrame, col: str) -> dict:
    err = (df[col] - df["total_points"]).abs().mean()
    per_gw = df.groupby("gw")
    rank = per_gw.apply(lambda g: g[col].corr(g["total_points"], method="spearman")).mean()
    top20 = per_gw.apply(lambda g: g.nlargest(20, col)["total_points"].mean()).mean()
    return {"average_error": round(err, 3), "ranking_accuracy": round(rank, 3), "top20_avg_points": round(top20, 2)}


def evaluate(rows: pd.DataFrame, return_predictions: bool = False):
    train_rows = rows[rows["season"] != CURRENT_SEASON]
    test_rows = rows[(rows["season"] == CURRENT_SEASON) & rows["total_points"].notna()].copy()
    models = model.train(train_rows)
    test = model.predict(models, test_rows)
    all_test = test
    # Players who had left the league or never featured add nothing but easy zeros.
    test = test[test["minutes_last6"].fillna(0) > 0]

    report = {
        "trained_on": sorted(train_rows["season"].unique().tolist()),
        "tested_on": f"{CURRENT_SEASON} gameweeks 1-{int(test['gw'].max())}",
        "test_matches": int(len(test)),
        "ml_model": _scores(test, "xpts"),
        "recent_average": _scores(test.assign(avg=test["total_points_last6"]).dropna(subset=["avg"]), "avg"),
        "range_coverage": round(((test["total_points"] >= test["low"]) & (test["total_points"] <= test["high"])).mean(), 3),
    }

    # FPL's own expected points, where the archive has them.
    xp = pd.read_csv(f"{ARCHIVE}/{CURRENT_SEASON}/gws/merged_gw.csv",
                     usecols=["element", "fixture", "xP"]).rename(columns={"element": "player_id"})
    both = test.merge(xp, on=["player_id", "fixture"], how="inner")
    if not both.empty:
        report["fpl_xp_comparison"] = {
            "gameweeks": f"1-{int(both['gw'].max())}",
            "ml_model": _scores(both, "xpts"),
            "fpl_official_xp": _scores(both, "xP"),
            # What the app shows for the next gameweek: model and FPL xP blended.
            "blend": _scores(both.assign(blend=blend(both["xpts"], both["xP"])), "blend"),
        }
    if return_predictions:
        preds = (all_test.groupby(["gw", "player_id"], as_index=False)
                 .agg(name=("name", "first"), team=("team", "first"), xpts=("xpts", "sum"),
                      actual=("total_points", "sum")))
        return report, preds
    return report


if __name__ == "__main__":
    import pandas as pd
    import fpl_data
    from forecast import setpieces
    from forecast.history import build_history
    _, honest = setpieces.takers(fpl_data.get_bootstrap())
    print(json.dumps(evaluate(setpieces.attach(model.build_features(build_history()), honest)), indent=2))
