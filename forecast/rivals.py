"""
forecast/rivals.py: what every manager in your league did in a gameweek.

Plain-English summary: for each manager, their points, captain, chip,
transfers (in and out), hits taken and points left on the bench.
All of this is public on the FPL site once a gameweek's deadline has passed.
"""

import pandas as pd

import fpl_data

CHIPS = {"wildcard": "Wildcard", "freehit": "Free Hit", "bboost": "Bench Boost", "3xc": "Triple Captain"}


def gameweek_report(league: pd.DataFrame, gw: int, names: dict, live: dict) -> pd.DataFrame:
    rows = []
    fpl_data.prefetch([f"entry/{t}/event/{gw}/picks/" for t in league["team_id"]]
                      + [f"entry/{t}/transfers/" for t in league["team_id"]])
    for _, m in league.iterrows():
        tid = m["team_id"]
        picks = fpl_data._get(f"entry/{tid}/event/{gw}/picks/")
        eh = picks["entry_history"]
        cap = next(p for p in picks["picks"] if p["is_captain"])
        transfers = [t for t in fpl_data._get(f"entry/{tid}/transfers/") if t["event"] == gw]
        rows.append({
            "manager": m["manager"], "team": m["team"],
            "gw_points": eh["points"] - eh["event_transfers_cost"],
            "captain": f"{names.get(cap['element'], '?')} ({live.get(cap['element'], 0) * cap['multiplier']})",
            "chip": CHIPS.get(picks["active_chip"], "") if picks["active_chip"] else "",
            "transfers": "; ".join(f"{names.get(t['element_out'], '?')} ➜ {names.get(t['element_in'], '?')}"
                                   for t in transfers),
            "hits": -eh["event_transfers_cost"] if eh["event_transfers_cost"] else 0,
            "bench_points": eh["points_on_bench"],
            "total": eh["total_points"],
        })
    df = pd.DataFrame(rows).sort_values("gw_points", ascending=False).reset_index(drop=True)
    df.insert(0, "#", range(1, len(df) + 1))
    return df
