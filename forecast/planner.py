"""
forecast/planner.py: plans transfers over the next 3 gameweeks.

Plain-English summary:
- Each week you can: save your transfer (it carries over, up to 5), make 1 move,
  or make 2 moves (a -4 hit for each move beyond your free transfers).
- The planner tries the sensible combinations for the next 3 gameweeks, e.g.
  "save this week, then make 2 moves next week", and scores each plan by the
  expected points your team would score over the whole 5-gameweek forecast window
  (best XI + captain every week), minus any hits. When ranking plans, each -4 hit
  is treated as -6, because forecasts are uncertain but hits are certain.
- To keep it quick it only keeps the 6 most promising plans after each week ("beam search").
"""

from collections import Counter
from itertools import combinations

import pandas as pd

HIT = 4
HIT_CAUTION = 1.5  # when ranking plans, treat each -4 as -6: forecasts are uncertain, hits are certain
PLAN_WEEKS = 3
BEAM = 6
CANDIDATES = 30
MIN_DEF, MIN_MID, MIN_FWD = 3, 2, 1


class Evaluator:
    """Scores a 15-man squad quickly: sum over weeks of best XI + captain."""

    def __init__(self, forecasts: pd.DataFrame, positions: dict):
        self.gws = sorted(forecasts["gw"].unique())
        per = forecasts.groupby(["player_id", "gw"])["xpts"].sum()
        self.xp = {pid: {gw: 0.0 for gw in self.gws} for pid in per.index.get_level_values(0).unique()}
        for (pid, gw), v in per.items():
            self.xp[pid][gw] = v
        self.pos = positions

    def week(self, ids, gw) -> float:
        by = {"GK": [], "DEF": [], "MID": [], "FWD": []}
        for i in ids:
            by[self.pos[i]].append(self.xp.get(i, {}).get(gw, 0.0))
        for v in by.values():
            v.sort(reverse=True)
        xi = by["GK"][:1] + by["DEF"][:MIN_DEF] + by["MID"][:MIN_MID] + by["FWD"][:MIN_FWD]
        rest = sorted(by["DEF"][MIN_DEF:] + by["MID"][MIN_MID:] + by["FWD"][MIN_FWD:], reverse=True)
        xi += rest[: 11 - len(xi)]
        return sum(xi) + max(xi)  # captain counts double

    def value(self, ids, from_gw) -> float:
        return sum(self.week(ids, gw) for gw in self.gws if gw >= from_gw)


def _moves(ev, ids, bank, gw, info, pool_by_pos):
    """Best single and double transfers for a squad, judged from gameweek `gw` onwards."""
    base = ev.value(ids, gw)
    # Plain dictionaries instead of table lookups: this loop runs thousands of times.
    team, price, position = info["team"].to_dict(), info["price"].to_dict(), info["position"].to_dict()
    clubs = Counter(team[i] for i in ids)
    singles = []
    for out_id in ids:
        pos, out_team, out_price = position[out_id], team[out_id], price[out_id]
        for in_id in pool_by_pos[pos]:
            if in_id in ids:
                continue
            if price[in_id] > bank + out_price + 1e-9:
                continue
            if team[in_id] != out_team and clubs.get(team[in_id], 0) >= 3:
                continue
            new = [in_id if i == out_id else i for i in ids]
            singles.append((ev.value(new, gw) - base, [(out_id, in_id)], price[in_id] - out_price))
    singles.sort(key=lambda m: m[0], reverse=True)
    doubles = []
    for a, b in combinations(singles[:20], 2):
        (o1, i1), (o2, i2) = a[1][0], b[1][0]
        if o1 == o2 or i1 == i2 or a[2] + b[2] > bank + 1e-9:
            continue
        new = [i1 if i == o1 else i2 if i == o2 else i for i in ids]
        if max(Counter(team[i] for i in new).values()) > 3:
            continue
        doubles.append((ev.value(new, gw) - base, [(o1, i1), (o2, i2)], a[2] + b[2]))
    doubles.sort(key=lambda m: m[0], reverse=True)
    return singles[:3], doubles[:2]


def plan(squad_ids: list, players: pd.DataFrame, forecasts: pd.DataFrame, bank: float, free: int) -> list[dict]:
    info = players.set_index("id")
    ev = Evaluator(forecasts, info["position"].to_dict())
    gws = ev.gws[:PLAN_WEEKS]
    horizon = forecasts.groupby("player_id")["xpts"].sum()
    pool_by_pos = {}
    for pos in ("GK", "DEF", "MID", "FWD"):
        ids = info[info["position"] == pos].index
        pool_by_pos[pos] = list(horizon.reindex(ids).fillna(0).sort_values(ascending=False).index[:CANDIDATES])

    # A plan: squad now, bank, free transfers, hits so far, and the moves per week.
    beam = [{"ids": list(squad_ids), "bank": bank, "free": free, "hits": 0, "weeks": []}]
    for gw in gws:
        nxt = []
        for st in beam:
            singles, doubles = _moves(ev, st["ids"], st["bank"], gw, info, pool_by_pos)
            options = [(0.0, [], 0.0)] + singles + doubles
            for gain, moves, cost in options:
                if moves and gain <= 0:
                    continue
                ids = list(st["ids"])
                for o, i in moves:
                    ids = [i if x == o else x for x in ids]
                hit = HIT * max(0, len(moves) - st["free"])
                free_next = min(5, max(0, st["free"] - len(moves)) + 1)
                nxt.append({"ids": ids, "bank": st["bank"] - cost, "free": free_next,
                            "hits": st["hits"] + hit, "weeks": st["weeks"] + [(gw, moves, hit)]})
        for p in nxt:
            p["points"] = _plan_points(ev, squad_ids, p) - p["hits"]
            p["score"] = p["points"] - p["hits"] * (HIT_CAUTION - 1)
        nxt.sort(key=lambda p: p["score"], reverse=True)
        # Keep distinct plans only.
        seen, beam = set(), []
        for p in nxt:
            key = tuple((gw, tuple(sorted(m))) for gw, m, _ in p["weeks"])
            if key not in seen:
                seen.add(key); beam.append(p)
            if len(beam) == BEAM:
                break

    baseline = _plan_points(ev, squad_ids, {"weeks": [(gw, [], 0) for gw in gws]})
    names = info["name"].to_dict()
    picks = beam[:3]
    no_hit = [p for p in beam if p["hits"] == 0]
    if no_hit and all(p["hits"] for p in picks):
        picks = picks[:2] + no_hit[:1]
    out = []
    for p in picks:
        out.append({
            "gain": round(p["points"] - baseline, 1),
            "hits": p["hits"],
            "bank_left": round(p["bank"], 1),
            "weeks": [{"gw": int(gw), "hit": hit,
                       "moves": [f"{names[o]} ➜ {names[i]}" for o, i in moves]} for gw, moves, hit in p["weeks"]],
        })
    return out


def _plan_points(ev, start_ids, p) -> float:
    """Expected points over the whole forecast window if the plan's moves are made week by week."""
    ids, total = list(start_ids), 0.0
    moves_by_gw = {gw: moves for gw, moves, _ in p["weeks"]}
    for gw in ev.gws:
        for o, i in moves_by_gw.get(gw, []):
            ids = [i if x == o else x for x in ids]
        total += ev.week(ids, gw)
    return total
