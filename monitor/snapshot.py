"""
monitor/snapshot.py: the injury monitor job.

Plain-English summary:
GitHub runs this script daily, and every 3 hours before a deadline (see .github/workflows/snapshot.yml).
It downloads the latest FPL availability, compares it with the last saved
copy, adds any changes to the history file, then saves the new copy.

Run it yourself with:  python -m monitor.snapshot
"""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import fpl_data
from monitor.changes import find_changes

DATA = Path(__file__).resolve().parent.parent / "data"
LATEST = DATA / "availability_latest.csv"
CHANGES = DATA / "availability_changes.csv"


def main() -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    current = fpl_data.availability_table(fpl_data.get_bootstrap())

    if LATEST.exists():
        previous = pd.read_csv(LATEST, keep_default_na=False)
        changes = find_changes(previous, current, now)
        if not changes.empty:
            changes.to_csv(CHANGES, mode="a", header=not CHANGES.exists(), index=False)
        print(f"{len(changes)} availability changes found")
    else:
        print("First run: saved a starting snapshot, nothing to compare yet")

    DATA.mkdir(exist_ok=True)
    current.to_csv(LATEST, index=False)


if __name__ == "__main__":
    main()
