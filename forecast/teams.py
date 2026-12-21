"""
forecast/teams.py: Premier League team ratings and a season simulator.

Plain-English summary:
1. Rate every team's attack and defence from expected goals (xG):
   how much xG they create and allow per match, compared with the league average.
   Early in the season there are few matches, so each rating is blended with last
   season's (promoted teams start slightly below average).
2. For each remaining fixture, turn those ratings into expected goals for each side,
   e.g. "LIV 1.9 - 0.8 HUL", which also gives clean-sheet chances.
3. Play out the rest of the season 10,000 times with random scorelines drawn from
   those expected goals. Counting the outcomes gives each team's chance of winning
   the league, finishing top 4, or being relegated.
"""

import numpy as np
import pandas as pd

from forecast.history import CURRENT_SEASON

SIMULATIONS = 10_000
PRIOR_MATCHES = 8          # how many matches' worth of weight last season's rating gets
PROMOTED_ATTACK, PROMOTED_DEFENCE = 0.85, 1.15


def _team_matches(hist: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match: xG created and allowed."""
    per = (hist.groupby(["season", "fixture", "team", "opponent", "was_home"], as_index=False)
           .agg(xg_for=("expected_goals", "sum")))
    opp = per[["season", "fixture", "team", "xg_for"]].rename(columns={"team": "opponent", "xg_for": "xg_against"})
    return per.merge(opp, on=["season", "fixture", "opponent"])


def ratings(hist: pd.DataFrame) -> pd.DataFrame:
    """Attack and defence ratings (1.0 = league average; higher attack / lower defence is better)."""
    m = _team_matches(hist)
    seasons = sorted(m["season"].unique())
    last = seasons[seasons.index(CURRENT_SEASON) - 1]

    def rate(df):
        avg = df["xg_for"].mean()
        g = df.groupby("team")
        return pd.DataFrame({"attack": g["xg_for"].mean() / avg, "defence": g["xg_against"].mean() / avg,
                             "matches": g.size()})

    now, prev = rate(m[m["season"] == CURRENT_SEASON]), rate(m[m["season"] == last])
    out = now.copy()
    prior_att = prev["attack"].reindex(now.index).fillna(PROMOTED_ATTACK)
    prior_def = prev["defence"].reindex(now.index).fillna(PROMOTED_DEFENCE)
    w = now["matches"] / (now["matches"] + PRIOR_MATCHES)
    out["attack"] = w * now["attack"] + (1 - w) * prior_att
    out["defence"] = w * now["defence"] + (1 - w) * prior_def
    return out


def league_goal_rates(hist: pd.DataFrame) -> tuple[float, float]:
    """Average goals per match for home and away sides (recent seasons)."""
    m = _team_matches(hist)
    goals = hist.groupby(["season", "fixture", "team", "was_home"], as_index=False)["goals_scored"].sum()
    home = goals[goals["was_home"]]["goals_scored"].mean()
    away = goals[~goals["was_home"]]["goals_scored"].mean()
    return home, away


def expected_goals(fixtures: pd.DataFrame, rat: pd.DataFrame, home_rate: float, away_rate: float) -> pd.DataFrame:
    f = fixtures.copy()
    f["xg_home"] = home_rate * f["home"].map(rat["attack"]) * f["away"].map(rat["defence"])
    f["xg_away"] = away_rate * f["away"].map(rat["attack"]) * f["home"].map(rat["defence"])
    f["cs_home"] = np.exp(-f["xg_away"])  # chance the home side keeps a clean sheet
    f["cs_away"] = np.exp(-f["xg_home"])
    return f


def current_table(fixtures: pd.DataFrame) -> pd.DataFrame:
    done = fixtures[fixtures["finished"]]
    rows = []
    for _, f in done.iterrows():
        h, a = int(f["team_h_score"]), int(f["team_a_score"])
        rows.append((f["home"], h, a)); rows.append((f["away"], a, h))
    t = pd.DataFrame(rows, columns=["team", "gf", "ga"])
    t["pts"] = np.select([t["gf"] > t["ga"], t["gf"] == t["ga"]], [3, 1], 0)
    return t.groupby("team").agg(played=("pts", "size"), pts=("pts", "sum"), gf=("gf", "sum"), ga=("ga", "sum"))


def simulate_season(fixtures: pd.DataFrame, rat: pd.DataFrame, home_rate: float, away_rate: float,
                    sims: int = SIMULATIONS, seed: int = 0) -> pd.DataFrame:
    table = current_table(fixtures)
    teams = sorted(set(fixtures["home"]) | set(fixtures["away"]))
    table = table.reindex(teams).fillna(0)
    rest = expected_goals(fixtures[~fixtures["finished"]], rat, home_rate, away_rate)

    rng = np.random.default_rng(seed)
    idx = {t: i for i, t in enumerate(teams)}
    hi, ai = rest["home"].map(idx).to_numpy(), rest["away"].map(idx).to_numpy()
    hg = rng.poisson(rest["xg_home"].to_numpy(), size=(sims, len(rest)))
    ag = rng.poisson(rest["xg_away"].to_numpy(), size=(sims, len(rest)))

    pts = np.tile(table["pts"].to_numpy(float), (sims, 1))
    gd = np.tile((table["gf"] - table["ga"]).to_numpy(float), (sims, 1))
    hp = np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
    ap = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
    for j in range(len(rest)):
        pts[:, hi[j]] += hp[:, j]; pts[:, ai[j]] += ap[:, j]
        gd[:, hi[j]] += hg[:, j] - ag[:, j]; gd[:, ai[j]] += ag[:, j] - hg[:, j]

    # Rank by points, then goal difference (tiny random tie-break for the rest).
    score = pts * 1e4 + gd * 10 + rng.random(pts.shape)
    position = (-score).argsort(axis=1).argsort(axis=1) + 1

    out = pd.DataFrame({
        "team": teams,
        "played": table["played"].astype(int).to_numpy(),
        "points_now": table["pts"].astype(int).to_numpy(),
        "gd_now": (table["gf"] - table["ga"]).astype(int).to_numpy(),
        "proj_points": pts.mean(axis=0).round(1),
        "points_p5": np.percentile(pts, 5, axis=0).round(0).astype(int),
        "points_p95": np.percentile(pts, 95, axis=0).round(0).astype(int),
        "title_pct": ((position == 1).mean(axis=0) * 100).round(1),
        "top4_pct": ((position <= 4).mean(axis=0) * 100).round(1),
        "relegation_pct": ((position >= 18).mean(axis=0) * 100).round(1),
    })
    out["attack"] = out["team"].map(rat["attack"]).round(2)
    out["defence"] = out["team"].map(rat["defence"]).round(2)
    return out.sort_values(["title_pct", "proj_points"], ascending=False).reset_index(drop=True)
