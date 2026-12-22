"""
forecast/recap.py: makes the weekly league recap image for your group chat.

Plain-English summary: takes this gameweek's league data (points, captains,
chips, hits, bench points, rank changes and title odds) and draws a
phone-shaped picture (1080 x 1350 pixels) that you can download and post.
"""

import io

import matplotlib

matplotlib.use("Agg")  # draw to an image, not a window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BG, CARD, INK, MUTED, ACCENT, GOOD, BAD = "#14142b", "#22223f", "#ffffff", "#a9a9c8", "#00e0b0", "#4cd97b", "#ff5c7a"


def awards(report: pd.DataFrame, standings: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(emoji-free title, winner, detail) for each award."""
    r = report.copy()
    r["cap_pts"] = r["captain"].str.extract(r"\((\d+)\)").astype(float)
    s = standings.assign(move=standings["last_rank"] - standings["rank"])
    out = [
        ("Manager of the week", r.iloc[0]["manager"], f"{r.iloc[0]['gw_points']} pts"),
        ("Wooden spoon", r.iloc[-1]["manager"], f"{r.iloc[-1]['gw_points']} pts"),
    ]
    best_cap = r.loc[r["cap_pts"].idxmax()]
    out.append(("Best captain", best_cap["manager"], best_cap["captain"].replace("(", "· ").replace(")", " pts")))
    worst_cap = r.loc[r["cap_pts"].idxmin()]
    out.append(("Captain fail", worst_cap["manager"], worst_cap["captain"].replace("(", "· ").replace(")", " pts")))
    if s["move"].max() > 0:
        up = s.loc[s["move"].idxmax()]
        out.append(("Biggest climber", up["manager"], f"up {int(up['move'])} to #{int(up['rank'])}"))
    if s["move"].min() < 0:
        down = s.loc[s["move"].idxmin()]
        out.append(("Biggest faller", down["manager"], f"down {int(-down['move'])} to #{int(down['rank'])}"))
    bench = r.loc[r["bench_points"].idxmax()]
    out.append(("Bench disaster", bench["manager"], f"{bench['bench_points']} pts left on the bench"))
    hits = r[r["hits"] < 0]
    if not hits.empty:
        h = hits.loc[hits["hits"].idxmin()]
        out.append(("Hit taker", h["manager"], f"{h['hits']} pts in hits"))
    chips = r[r["chip"] != ""]
    if not chips.empty:
        out.append(("Chips played", ", ".join(chips["manager"]), ", ".join(chips["chip"])))
    return out


def make_recap(league_name: str, gw: int, report: pd.DataFrame, standings: pd.DataFrame,
               odds: pd.DataFrame | None, live: bool) -> bytes:
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_xlim(0, 1080); ax.set_ylim(1350, 0)
    t = lambda x, y, s, **k: ax.text(x, y, s, color=k.pop("color", INK), va="center", **k)

    t(60, 70, league_name, fontsize=34, fontweight="bold")
    t(60, 120, f"Gameweek {gw} recap" + (" (live, not final)" if live else ""), fontsize=20, color=ACCENT)

    # Awards
    y = 175
    for title, who, detail in awards(report, standings):
        ax.add_patch(plt.Rectangle((50, y), 980, 54, color=CARD, zorder=0))
        t(70, y + 27, title.upper(), fontsize=12, color=MUTED, fontweight="bold")
        t(330, y + 27, who, fontsize=17, fontweight="bold")
        t(1010, y + 27, detail, fontsize=14, color=ACCENT, ha="right")
        y += 62

    # Standings with movement and title odds
    y += 25
    t(60, y, "TABLE", fontsize=14, color=MUTED, fontweight="bold")
    if odds is not None:
        t(1010, y, "TITLE ODDS", fontsize=14, color=MUTED, fontweight="bold", ha="right")
    t(760, y, f"GW{gw}", fontsize=14, color=MUTED, fontweight="bold", ha="right")
    t(880, y, "TOTAL", fontsize=14, color=MUTED, fontweight="bold", ha="right")
    y += 40
    win = dict(zip(odds["manager"], odds["win_pct"])) if odds is not None else {}
    for _, m in standings.sort_values("rank").head(12).iterrows():
        move = int(m["last_rank"] - m["rank"]) if pd.notna(m["last_rank"]) else 0
        arrow, col = ("▲", GOOD) if move > 0 else ("▼", BAD) if move < 0 else ("•", MUTED)
        t(60, y, f"{int(m['rank'])}", fontsize=17, fontweight="bold")
        t(105, y, arrow, fontsize=13, color=col)
        t(140, y, m["manager"], fontsize=17)
        t(140, y + 24, m["team"], fontsize=11, color=MUTED)
        t(760, y, f"{int(m['this_gw'])}", fontsize=17, ha="right")
        t(880, y, f"{int(m['total'])}", fontsize=17, fontweight="bold", ha="right")
        if win:
            t(1010, y, f"{win.get(m['manager'], 0):.0f}%", fontsize=17, color=ACCENT, ha="right")
        y += 58
        if y > 1290:
            break

    t(540, 1325, "Built with Claude Code · data from the official FPL feed · title odds from 10,000 simulations",
      fontsize=10, color=MUTED, ha="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()
