"""
monitor/changes.py: spots changes in player availability.

Plain-English summary:
- Each time the monitor runs we save a "snapshot": each player's status, chance of playing
  and news line.
- This file compares the new snapshot with the previous one and writes down
  anything that changed, e.g. "Saka: Injured 0% -> Doubtful 75%".
- The list of changes is kept in data/availability_changes.csv, which
  is the history the app's Injury Monitor tab reads.
"""

import pandas as pd

from fpl_data import STATUS

CHANGE_COLUMNS = [
    "detected_at", "id", "name", "team", "position", "change",
    "old_status", "new_status", "old_chance", "new_chance", "old_news", "new_news",
]


def describe(old: pd.Series | None, new: pd.Series) -> str | None:
    """Label one player's change in plain words, or None if nothing changed."""
    if old is None:
        return "New player" if new["status"] != "a" else None
    if (old["status"], old["chance_next_gw"], old["news"]) == (
        new["status"], new["chance_next_gw"], new["news"]
    ):
        return None
    if old["status"] == "a" and new["status"] != "a":
        return "New flag"
    if old["status"] != "a" and new["status"] == "a":
        return "Back to fit"
    if new["chance_next_gw"] > old["chance_next_gw"]:
        return "Improving"
    if new["chance_next_gw"] < old["chance_next_gw"]:
        return "Worsening"
    if old["status"] != new["status"]:
        return "Status changed"
    return "News updated"


def find_changes(previous: pd.DataFrame, current: pd.DataFrame, detected_at: str) -> pd.DataFrame:
    """Compare two snapshots and return one row per player whose availability changed."""
    old_by_id = previous.set_index("id")
    rows = []
    for _, new in current.iterrows():
        old = old_by_id.loc[new["id"]] if new["id"] in old_by_id.index else None
        label = describe(old, new)
        if label is None:
            continue
        rows.append({
            "detected_at": detected_at,
            "id": new["id"],
            "name": new["name"],
            "team": new["team"],
            "position": new["position"],
            "change": label,
            "old_status": STATUS.get(old["status"], "") if old is not None else "",
            "new_status": STATUS.get(new["status"], ""),
            "old_chance": old["chance_next_gw"] if old is not None else None,
            "new_chance": new["chance_next_gw"],
            "old_news": old["news"] if old is not None else "",
            "new_news": new["news"],
        })
    return pd.DataFrame(rows, columns=CHANGE_COLUMNS)
