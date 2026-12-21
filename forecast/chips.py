"""
forecast/chips.py: the chip planner.

Plain-English summary:
- Works out which chips you still have (FPL gives a full new set for GW20-38).
- Finds double gameweeks (a team plays twice) and blank gameweeks (a team doesn't
  play) from the official fixture list. These appear as the season goes on, when
  cup matches force the Premier League to move games.
- For every remaining gameweek, estimates what each chip would add for YOUR squad:
    * Bench Boost  = expected points of your 4 bench players that week
    * Triple Captain = expected points of your best starter that week (the extra 1x)
    * Free Hit     = how many of your players have no match that week (blank cover)
    * Wildcard     = best used just before a run of doubles, to set up Bench Boost
- The best week for each chip is highlighted. Forecasts far ahead are rough, and
  double gameweeks change the picture a lot, so the planner refreshes daily.
"""

import pandas as pd

import fpl_data
from forecast.recommend import best_xi

CHIP_NAMES = {"wildcard": "Wildcard", "freehit": "Free Hit", "bboost": "Bench Boost", "3xc": "Triple Captain"}


def chips_left(bootstrap: dict, team_id: int, next_gw: int) -> pd.DataFrame:
    """Each chip, the gameweeks it can be played in, and whether you've used it."""
    used = fpl_data._get(f"entry/{team_id}/history/")["chips"]
    rows = []
    for c in bootstrap["chips"]:
        if c["stop_event"] < next_gw:
            continue
        played = [u for u in used if u["name"] == c["name"] and c["start_event"] <= u["event"] <= c["stop_event"]]
        rows.append({"chip": CHIP_NAMES.get(c["name"], c["name"]), "key": c["name"],
                     "from_gw": c["start_event"], "to_gw": c["stop_event"],
                     "used_in": played[0]["event"] if played else None})
    return pd.DataFrame(rows)


def fixture_counts(fixtures: pd.DataFrame, next_gw: int) -> pd.DataFrame:
    """How many matches each team plays in each remaining gameweek (0 = blank, 2 = double)."""
    f = fixtures[fixtures["gameweek"].notna() & (fixtures["gameweek"] >= next_gw)]
    sides = pd.concat([f[["gameweek", "home"]].rename(columns={"home": "team"}),
                       f[["gameweek", "away"]].rename(columns={"away": "team"})])
    teams = sorted(sides["team"].unique())
    counts = sides.groupby(["gameweek", "team"]).size().unstack(fill_value=0).reindex(columns=teams, fill_value=0)
    return counts.astype(int)


def plan(squad: pd.DataFrame, season: pd.DataFrame, fixtures: pd.DataFrame, next_gw: int) -> pd.DataFrame:
    """One row per remaining gameweek with the estimated value of each chip for your squad."""
    counts = fixture_counts(fixtures, next_gw)
    ids = squad["id"].tolist()
    pos = dict(zip(squad["id"], squad["position"]))
    team = dict(zip(squad["id"], squad["team"]))
    per_gw = season.groupby(["gw", "player_id"])["xpts"].sum()

    rows = []
    for gw in counts.index:
        c = counts.loc[gw]
        g = per_gw.loc[gw].to_dict() if gw in per_gw.index.get_level_values(0) else {}
        df = pd.DataFrame({"id": ids, "position": [pos[i] for i in ids], "xpts": [g.get(i, 0.0) for i in ids]})
        xi = best_xi(df)
        starters, bench = xi[xi["starting"]], xi[~xi["starting"]]
        playing = [team[i] for i in ids]
        rows.append({
            "gameweek": int(gw),
            "doubles": ", ".join(c[c >= 2].index),
            "blanks": ", ".join(c[c == 0].index),
            "your_doubles": sum(c.get(t, 1) >= 2 for t in playing),
            "your_blanks": sum(c.get(t, 1) == 0 for t in playing),
            "xi_xpts": round(starters["xpts"].sum(), 1),
            "bench_boost": round(bench["xpts"].sum(), 1),
            "triple_captain": round(starters["xpts"].max(), 1),
        })
    return pd.DataFrame(rows)


def advice(table: pd.DataFrame, chips: pd.DataFrame) -> list[str]:
    """Plain-English suggestions based on the plan."""
    tips = []
    left = chips[chips["used_in"].isna()]
    any_doubles = (table["doubles"] != "").any()
    any_blanks = (table["blanks"] != "").any()

    def window(key):
        r = left[left["key"] == key]
        if r.empty:
            return None
        r = r.iloc[0]
        return table[(table["gameweek"] >= r["from_gw"]) & (table["gameweek"] <= r["to_gw"])]

    for key, col, label in [("bboost", "bench_boost", "Bench Boost"), ("3xc", "triple_captain", "Triple Captain")]:
        w = window(key)
        if w is None or w.empty:
            continue
        best = w.loc[w[col].idxmax()]
        dgw = w[w["doubles"] != ""]
        if not dgw.empty:
            d = dgw.loc[dgw[col].idxmax()]
            tips.append(f"**{label}:** best in GW{d['gameweek']} (a double gameweek), worth about {d[col]:.1f} pts for your current squad.")
        else:
            tips.append(f"**{label}:** no double gameweeks announced yet, so hold it. On current fixtures the best week "
                        f"would be GW{best['gameweek']} (~{best[col]:.1f} pts), but a double gameweek is usually worth far more.")
    w = window("freehit")
    if w is not None and not w.empty:
        if any_blanks and w["your_blanks"].max() > 0:
            b = w.loc[w["your_blanks"].idxmax()]
            tips.append(f"**Free Hit:** GW{b['gameweek']}, when {int(b['your_blanks'])} of your players have no match.")
        else:
            tips.append("**Free Hit:** keep it for a big blank gameweek (several teams not playing). None announced yet.")
    w = window("wildcard")
    if w is not None and not w.empty:
        tips.append("**Wildcard:** best played the week *before* a double gameweek, so you can load up on "
                    "teams that play twice and then Bench Boost." if any_doubles else
                    "**Wildcard:** hold it until doubles and blanks are announced, then use it to set up for them.")
    if not left.empty:
        tips.append("You still have: " + ", ".join(f"{r['chip']} (GW{r['from_gw']}–{r['to_gw']})" for _, r in left.iterrows()) + ".")
    return tips
