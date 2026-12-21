"""
forecast/recommend.py: captain, best XI and transfer suggestions.

Plain-English summary:
- Everything is judged on the model's expected points (xPts) for the next
  5 gameweeks, already adjusted for FPL's injury flags.
- Best XI: the 11 players with the most expected points next gameweek that
  fit FPL's formation rules (1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD). The rest go on the
  bench, best first.
- Captain: the starter with the most expected points next gameweek.
- Transfers: try swapping each of your players for every affordable player in
  the same position (max 3 per club), and score each new squad over 5 gameweeks
  (best XI + captain every week). Pairs of swaps are tried too. A swap beyond
  your free transfers costs 4 points, so it's only suggested if, after the hit,
  it still beats the best free option by at least 2 more points.
"""

from itertools import combinations

import pandas as pd

import fpl_data

HIT_COST = 4
HIT_MARGIN = 2        # a hit must gain at least 4 + 2 points to be suggested
CAPTAIN_TOLERANCE = 1.0  # chase mode: captain may give up at most 1 real expected point
CANDIDATES_PER_POSITION = 40
FORMATION_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
FORMATION_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}


def free_transfers(team_id: int) -> int:
    """Estimate free transfers available now from the public transfer history.

    Rules: +1 each gameweek, up to 5 banked; Wildcard and Free Hit weeks don't use them.
    FPL doesn't publish this number, so the app lets you correct it.
    """
    data = fpl_data._get(f"entry/{team_id}/history/")
    chip_weeks = {c["event"] for c in data["chips"] if c["name"] in ("wildcard", "freehit")}
    ft = 0
    for gw in data["current"]:
        ft = min(ft + 1, 5) if gw["event"] > 1 else 1
        if gw["event"] not in chip_weeks:
            ft = max(ft - gw["event_transfers"], 0)
    return min(ft + 1, 5)


def bank(team_id: int, gw: int) -> float:
    return fpl_data._get(f"entry/{team_id}/event/{gw}/picks/")["entry_history"]["bank"] / 10


def _pick_xi(items: list[tuple]) -> set:
    """The 11 ids to start, from (id, position, xpts) tuples, under formation rules.

    Plain Python (no tables) because the transfer search calls this thousands of times.
    """
    ranked = sorted(items, key=lambda x: -x[2] if x[2] == x[2] else float("inf"))  # stable; blanks last
    chosen = []
    for pos, n in FORMATION_MIN.items():
        chosen += [i for i, p, _ in ranked if p == pos][:n]
    counts = dict(FORMATION_MIN)
    taken = set(chosen)
    for i, p, _ in ranked:
        if len(chosen) == 11:
            break
        if i not in taken and counts[p] < FORMATION_MAX[p]:
            chosen.append(i); taken.add(i); counts[p] += 1
    return taken


def best_xi(xpts: pd.DataFrame) -> pd.DataFrame:
    """Pick 11 from 15 players (columns: id, position, xpts) under formation rules."""
    chosen = _pick_xi(list(zip(xpts["id"], xpts["position"], xpts["xpts"])))
    out = xpts.copy()
    out["starting"] = out["id"].isin(chosen)
    return out


def lineup(ids: list, positions: dict, scores: dict, real_scores: dict, info: pd.DataFrame):
    """Best XI (sorted so the captain is first, vice second) and bench in substitution order.

    `scores` are what we optimise (xPts, or chase scores); `real_scores` are plain xPts,
    used for the captain guardrail.
    """
    df = pd.DataFrame({"id": ids, "position": [positions[i] for i in ids],
                       "xpts": [scores.get(i, 0.0) for i in ids]})
    xi = best_xi(df).merge(info[["name", "team"]], left_on="id", right_index=True)
    starters = xi[xi["starting"]].copy()
    starters["real_xpts"] = starters["id"].map(real_scores).fillna(0)
    # Captain guardrail: only consider starters within 1 real expected point of the best one.
    best_real = starters["real_xpts"].max()
    starters["captain_ok"] = starters["real_xpts"] >= best_real - CAPTAIN_TOLERANCE
    starters = starters.sort_values(["captain_ok", "xpts"], ascending=False)
    # Bench: the spare goalkeeper first (FPL rule), then outfield players, best first.
    bench = xi[~xi["starting"]]
    bench = pd.concat([bench[bench["position"] == "GK"],
                       bench[bench["position"] != "GK"].sort_values("xpts", ascending=False)])
    return starters, bench


def squad_value(ids: list, per_gw: pd.DataFrame, positions: dict) -> float:
    """Expected points over the horizon: each week's best XI plus the captain's double."""
    total = 0.0
    for gw, g in per_gw.items():
        items = [(i, positions[i], g.get(i, 0.0)) for i in ids]
        items = [(i, p, x if x == x else 0.0) for i, p, x in items]  # blank = 0, as before
        chosen = _pick_xi(items)
        starters = [x for i, _, x in items if i in chosen]
        total += sum(starters) + max(starters)
    return total


def recommend(squad: pd.DataFrame, players: pd.DataFrame, forecasts: pd.DataFrame,
              money: float, free: int, real_forecasts: pd.DataFrame | None = None) -> dict:
    """`forecasts` are the scores to optimise (plain xPts, or chase scores).
    `real_forecasts` (chase mode only) are the plain xPts, used as guardrails so that
    upside never costs too many real expected points."""
    gws = sorted(forecasts["gw"].unique())
    real = real_forecasts if real_forecasts is not None else forecasts
    real_per_gw = {gw: g.groupby("player_id")["xpts"].sum().to_dict() for gw, g in real.groupby("gw")}
    per_player_gw = forecasts.groupby(["gw", "player_id"])["xpts"].sum()
    per_gw = {gw: per_player_gw.loc[gw].to_dict() for gw in gws}
    horizon = per_player_gw.groupby("player_id").sum()
    next_gw = per_gw[gws[0]]

    info = players.set_index("id")
    positions = info["position"].to_dict()
    ids = squad["id"].tolist()

    # ---- best XI and captain for next gameweek
    starters, bench = lineup(ids, positions, next_gw, real_per_gw[gws[0]], info)

    # ---- transfers
    base = squad_value(ids, per_gw, positions)
    club_count = squad["team"].value_counts().to_dict()
    candidates = {}
    for pos in FORMATION_MAX:
        pool = info[(info["position"] == pos) & ~info.index.isin(ids)].copy()
        pool["h"] = pool.index.map(horizon).fillna(0)
        candidates[pos] = pool.sort_values("h", ascending=False).head(CANDIDATES_PER_POSITION)

    singles = []
    for out_id in ids:
        out_pos, out_team, out_price = positions[out_id], info.at[out_id, "team"], info.at[out_id, "price"]
        for in_id, p in candidates[out_pos].iterrows():
            if p["price"] > money + out_price + 1e-9:
                continue
            if p["team"] != out_team and club_count.get(p["team"], 0) >= 3:
                continue
            new_ids = [in_id if i == out_id else i for i in ids]
            gain = squad_value(new_ids, per_gw, positions) - base
            singles.append({"out": out_id, "in": in_id, "gain": gain,
                            "cost": p["price"] - out_price})
    singles = sorted(singles, key=lambda m: m["gain"], reverse=True)

    pairs = []
    for a, b in combinations(singles[:25], 2):
        if a["out"] == b["out"] or a["in"] == b["in"] or a["cost"] + b["cost"] > money + 1e-9:
            continue
        clubs = dict(club_count)
        for m in (a, b):
            clubs[info.at[m["out"], "team"]] -= 1
            clubs[info.at[m["in"], "team"]] = clubs.get(info.at[m["in"], "team"], 0) + 1
        if max(clubs.values()) > 3:
            continue
        new_ids = [a["in"] if i == a["out"] else b["in"] if i == b["out"] else i for i in ids]
        pairs.append({"moves": [a, b], "gain": squad_value(new_ids, per_gw, positions) - base})
    pairs = sorted(pairs, key=lambda p: p["gain"], reverse=True)

    options = [{"label": "Save the transfer", "moves": [], "gain": 0.0, "hit": 0}]
    if singles:
        options.append({"label": "Best single transfer", "moves": [singles[0]], "gain": singles[0]["gain"],
                        "hit": HIT_COST * max(0, 1 - free)})
    if pairs:
        options.append({"label": "Best double transfer", "moves": pairs[0]["moves"], "gain": pairs[0]["gain"],
                        "hit": HIT_COST * max(0, 2 - free)})
    # A points hit is only worth it if it beats the best free option by a clear margin,
    # because forecasts are uncertain and the 4 points are certain.
    # In chase mode, hits are judged on REAL expected points (a -4 is real points), so
    # chasing never makes a hit look cheaper than it is.
    real_base = squad_value(ids, real_per_gw, positions)
    for o in options:
        new_ids = list(ids)
        for m in o["moves"]:
            new_ids = [m["in"] if i == m["out"] else i for i in new_ids]
        o["real_gain"] = squad_value(new_ids, real_per_gw, positions) - real_base
        o["net"] = o["gain"] - o["hit"]
        o["real_net"] = o["real_gain"] - o["hit"]
    best_free = max(o["real_net"] for o in options if o["hit"] == 0)
    for o in options:
        o["ok"] = o["hit"] == 0 or o["real_net"] > best_free + HIT_MARGIN
    best = max([o for o in options if o["ok"]], key=lambda o: o["net"])

    def describe(pid):
        fx = forecasts[forecasts["player_id"] == pid].sort_values("gw")
        opps = ", ".join(fx["opponent"] + fx["was_home"].astype(bool).map({True: " (H)", False: " (A)"}))
        return {"name": info.at[pid, "name"], "team": info.at[pid, "team"], "price": info.at[pid, "price"],
                "xpts": round(horizon.get(pid, 0.0), 1), "fixtures": opps,
                "status": info.at[pid, "availability"], "news": info.at[pid, "news"] or ""}

    return {
        "gameweeks": [int(gws[0]), int(gws[-1])],
        "captain": starters.iloc[0].to_dict(), "vice": starters.iloc[1].to_dict(),
        "starters": starters, "bench": bench,
        "options": [{**o, "moves": [{**m, "out_info": describe(m["out"]), "in_info": describe(m["in"])}
                                    for m in o["moves"]]} for o in options],
        "best": best["label"],
        "top_singles": [{**m, "out_info": describe(m["out"]), "in_info": describe(m["in"])} for m in singles[:8]],
    }


# ---------------------------------------------------------------- chase mode
UPSIDE_WEIGHT = 0.3


def rival_ownership(league: pd.DataFrame, my_team_id: int, gw: int) -> tuple[dict, int]:
    """Share of the managers above you in your league who own each player: {player id: 0..1}.

    If you're top, it uses everyone else in the league instead.
    """
    me = league.loc[league["team_id"] == my_team_id, "rank"]
    my_rank = int(me.iloc[0]) if len(me) else len(league) + 1
    rivals = league[(league["rank"] < my_rank) & (league["team_id"] != my_team_id)]
    if rivals.empty:
        rivals = league[league["team_id"] != my_team_id]
    counts: dict = {}
    fpl_data.prefetch([f"entry/{tid}/event/{gw}/picks/" for tid in rivals["team_id"]])
    for tid in rivals["team_id"]:
        for p in fpl_data._get(f"entry/{tid}/event/{gw}/picks/")["picks"]:
            counts[p["element"]] = counts.get(p["element"], 0) + 1
    return {pid: n / len(rivals) for pid, n in counts.items()}, len(rivals)


def chase_forecasts(forecasts: pd.DataFrame, ownership: dict) -> pd.DataFrame:
    """Re-score every player for chasing: expected points plus a bonus for upside
    that your rivals don't share.

    chase score = xPts + 0.3 x (best-case score - xPts) x (share of rivals who DON'T own him)

    Why: when you're behind, you need weeks where you gain a lot on the people above you.
    A big haul from a player they also own doesn't change the gap; a big haul from a
    player they don't own does. Expected points still count in full, so this never
    recommends a clearly worse player just because he's unowned.
    """
    f = forecasts.copy()
    not_owned = 1 - f["player_id"].map(ownership).fillna(0)
    f["xpts"] = f["xpts"] + UPSIDE_WEIGHT * (f["high"] - f["xpts"]).clip(lower=0) * not_owned
    return f
