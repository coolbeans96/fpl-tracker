"""
monitor/should_run.py: decides whether the injury check runs this time.

Plain-English summary:
- GitHub wakes the job every 3 hours.
- Normally it only does the check once a day (the 22:00 UTC wake-up,
  which is 6 AM in Brunei), so you have fresh news each morning.
- In the 24 hours before a gameweek deadline it does the check on every
  wake-up, i.e. every 3 hours, when late injury news matters most.
- Prints "run=true" or "run=false" for the workflow to read.
"""

import os
from datetime import datetime, timezone

import pandas as pd

import fpl_data

DAILY_HOUR_UTC = 22


def should_run(now: datetime, deadlines: list[datetime]) -> bool:
    if now.hour in (DAILY_HOUR_UTC, DAILY_HOUR_UTC + 1):  # GitHub can start scheduled jobs late
        return True
    return any(pd.Timedelta(0) <= d - now <= pd.Timedelta(hours=24) for d in deadlines)


def main() -> None:
    now = datetime.now(timezone.utc)
    manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    deadlines = [pd.Timestamp(e["deadline_time"]).to_pydatetime()
                 for e in fpl_data.get_bootstrap()["events"] if not e["finished"]]
    print(f"run={'true' if manual or should_run(now, deadlines) else 'false'}")


if __name__ == "__main__":
    main()
