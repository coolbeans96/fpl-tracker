"""
ui.py: small display helpers shared by every tab.

Plain-English summary:
- Shows dates and kick-off times in YOUR time zone (read from your browser),
  e.g. "Fri 26 Dec, 23:00" instead of "2026-12-26T15:00:00Z".
- Draws your squad on a football pitch, like the FPL app's team view.
"""

import html

import pandas as pd
import streamlit as st


def local_tz() -> str:
    """The time zone of the browser viewing the page (falls back to UTC)."""
    try:
        return st.context.timezone or "UTC"
    except Exception:
        return "UTC"


def to_local(times: pd.Series) -> pd.Series:
    return pd.to_datetime(times, utc=True).dt.tz_convert(local_tz())


def fmt_time(ts) -> str:
    """'Fri 26 Dec, 23:00' in the viewer's time zone."""
    if ts is None or pd.isna(ts):
        return ""
    return pd.Timestamp(ts).tz_convert(local_tz()).strftime("%a %d %b, %H:%M")


# ---------------------------------------------------------------- pitch view
PITCH_CSS = """
<style>
.pitch {background: repeating-linear-gradient(180deg,#1f8a4c 0 56px,#23964f 56px 112px);
        border-radius:14px; padding:18px 8px 10px; position:relative; overflow:hidden;
        font-family: "Source Sans Pro", sans-serif;}
.pitch:before {content:""; position:absolute; inset:10px; border:2px solid rgba(255,255,255,.35);
               border-radius:6px; pointer-events:none;}
.pitch .halfway {position:absolute; left:10px; right:10px; top:62%; border-top:2px solid rgba(255,255,255,.35);}
.pitch .circle {position:absolute; left:50%; top:62%; width:130px; height:130px; margin:-65px 0 0 -65px;
                border:2px solid rgba(255,255,255,.35); border-radius:50%;}
.pitch .box {position:absolute; left:30%; right:30%; top:10px; height:70px; border:2px solid rgba(255,255,255,.35); border-top:none;}
.row {display:flex; justify-content:space-evenly; margin:6px 0 16px; position:relative; z-index:1;}
.card {width:96px; text-align:center; position:relative;}
.shirt {width:46px; height:42px; margin:0 auto 2px; display:flex; align-items:center; justify-content:center;
        font-weight:700; font-size:12px; color:#1b1b1b; filter: drop-shadow(0 1px 1px rgba(0,0,0,.35));
        clip-path: polygon(25% 0,40% 6%,60% 6%,75% 0,100% 18%,88% 40%,80% 34%,80% 100%,20% 100%,20% 34%,12% 40%,0 18%);}
.shirt.GK {background:#f5d742;} .shirt.out {opacity:.55;}
.shirt.DEF,.shirt.MID,.shirt.FWD {background:#f4f4f4;}
.name {background:#fff; color:#111; font-size:13px; font-weight:600; padding:2px 4px;
       border-radius:4px 4px 0 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.value {background:#37003c0d; background:#2b2d42; color:#fff; font-size:12px; padding:2px 4px; border-radius:0 0 4px 4px;}
.badge {position:absolute; top:-2px; left:4px; z-index:2; width:20px; height:20px; border-radius:50%;
        background:#111; color:#fff; font-size:11px; font-weight:700; line-height:20px;}
.flag {position:absolute; top:-2px; right:2px; z-index:2; min-width:20px; height:20px; border-radius:10px; padding:0 4px;
       font-size:11px; font-weight:700; line-height:20px; color:#111;}
.flag.d {background:#ffc107;} .flag.i,.flag.s,.flag.u,.flag.n {background:#ff5252; color:#fff;}
.bench {font-family: "Source Sans Pro", sans-serif; background:#cfe6d8; border-radius:12px; padding:10px 8px 4px; margin-top:10px;}
.bench .label {font-size:11px; color:#2b2d42; font-weight:700; margin-bottom:2px;}
.bench-title {text-align:center; font-weight:700; color:#2b2d42; margin:4px 0 0;}
</style>
"""


def _card(p: pd.Series, value: str, bench_label: str = "") -> str:
    status = p.get("status", "a")
    out = status != "a"
    badge = "C" if p["role"] == "Captain" else "V" if p["role"] == "Vice-captain" else ""
    chance = p.get("chance_next_gw_%")
    flag_txt = f"{int(chance)}%" if out and pd.notna(chance) else ("!" if out else "")
    tip = html.escape(p["news"] or "")
    return (
        f'<div class="card" title="{tip}">'
        + (f'<div class="label">{bench_label}</div>' if bench_label else "")
        + (f'<div class="badge">{badge}</div>' if badge else "")
        + (f'<div class="flag {status}">{flag_txt}</div>' if out else "")
        + f'<div class="shirt {p["position"]}{" out" if out else ""}">{html.escape(p["team"])}</div>'
        + f'<div class="name">{html.escape(p["name"])}</div>'
        + f'<div class="value">{html.escape(value)}</div></div>'
    )


def pitch(squad: pd.DataFrame, value_col: str) -> str:
    """HTML for the starting XI on a pitch (GK, DEF, MID, FWD rows) plus the bench."""
    starters = squad[squad["slot"] <= 11]
    bench = squad[squad["slot"] > 11].sort_values("slot")
    rows = "".join(
        '<div class="row">'
        + "".join(_card(p, str(p[value_col])) for _, p in starters[starters["position"] == pos].sort_values("slot").iterrows())
        + "</div>"
        for pos in ["GK", "DEF", "MID", "FWD"]
    )
    labels = ["GK"] + [f"{i}. {p}" for i, p in enumerate(bench["position"].iloc[1:], start=1)]
    bench_html = ('<div class="bench"><div class="row">'
                  + "".join(_card(p, str(p[value_col]), lbl) for (_, p), lbl in zip(bench.iterrows(), labels))
                  + '</div><div class="bench-title">Substitutes</div></div>')
    return (PITCH_CSS + '<div class="pitch"><div class="box"></div><div class="halfway"></div>'
            '<div class="circle"></div>' + rows + "</div>" + bench_html)


def deadline_banner(gw_name: str, deadline_iso: str) -> None:
    """A live countdown (days, hours, minutes) to the next FPL deadline, shown in the viewer's time zone."""
    st.html(f"""
<div id="cd" style="font-family:'Source Sans Pro',sans-serif;background:linear-gradient(90deg,#184029,#2f6b3f);
     color:#fff;border-radius:12px;padding:12px 18px;display:flex;align-items:center;justify-content:space-between;
     flex-wrap:wrap;gap:8px">
  <div><div style="font-size:13px;opacity:.75">{html.escape(gw_name)} deadline</div>
       <div id="fplcd-when" style="font-size:15px;font-weight:600"></div></div>
  <div id="fplcd-left" style="font-size:26px;font-weight:700;letter-spacing:.5px"></div>
</div>
<script>
const deadline = new Date("{deadline_iso}");
function tick() {{
  const el = document.getElementById("fplcd-left"), when = document.getElementById("fplcd-when");
  if (!el || !when) {{ setTimeout(tick, 200); return; }}
  when.textContent = deadline.toLocaleString(undefined,
    {{weekday:"short", day:"numeric", month:"short", hour:"2-digit", minute:"2-digit"}});
  let s = Math.max(0, Math.floor((deadline - new Date()) / 1000));
  const d = Math.floor(s / 86400); s -= d * 86400;
  const h = Math.floor(s / 3600); s -= h * 3600;
  const m = Math.floor(s / 60);
  el.textContent = (deadline - new Date()) <= 0 ? "Deadline passed"
                 : `${{d}}d ${{String(h).padStart(2,"0")}}h ${{String(m).padStart(2,"0")}}m`;
  el.style.color = (deadline - new Date()) < 24*3600*1000 ? "#ff8a5b" : "#f2c14e";
}}
tick(); setInterval(tick, 15000);
</script>""", unsafe_allow_javascript=True)


def deadlines_calendar(events: list[dict], from_gw: int) -> str:
    """An .ics calendar file with every remaining FPL deadline and an alert 24 hours before each."""
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//fpl-tracker//deadlines//EN", "CALSCALE:GREGORIAN",
             "X-WR-CALNAME:FPL deadlines"]
    for e in events:
        if e["id"] < from_gw:
            continue
        start = pd.Timestamp(e["deadline_time"]).tz_convert("UTC")
        lines += [
            "BEGIN:VEVENT",
            f"UID:fpl-deadline-gw{e['id']}@fpl-tracker",
            f"DTSTAMP:{stamp}",
            f"DTSTART:{start:%Y%m%dT%H%M%SZ}",
            f"DTEND:{start + pd.Timedelta(minutes=30):%Y%m%dT%H%M%SZ}",
            f"SUMMARY:FPL {e['name']} deadline",
            "DESCRIPTION:Transfers, captain and chips must be set before this time.",
            "BEGIN:VALARM", "ACTION:DISPLAY", f"DESCRIPTION:FPL {e['name']} deadline in 24 hours",
            "TRIGGER:-PT24H", "END:VALARM",
            "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


# ---------------------------------------------------------------- Matchday green theme
THEME = dict(bg="#0b1f17", card="#12301f", card2="#184029", ink="#f2f7f3", muted="#9fbfab",
             accent="#f2c14e", accent2="#4ade80", good="#4ade80", bad="#f87171", warn="#fbbf24")
FDR_COLOURS = {1: "#1f8f4e", 2: "#57c27d", 3: "#6b7a72", 4: "#e8735a", 5: "#b8243c"}


def apply_style() -> None:
    """Extra styling on top of .streamlit/config.toml: card-like tiles and pill tabs."""
    t = THEME
    st.html(f"""<style>
    [data-testid="stMetric"] {{background:{t['card']}; border-radius:16px; padding:14px 18px;}}
    [data-testid="stMetricLabel"] p {{color:{t['muted']}; text-transform:uppercase; letter-spacing:.6px; font-size:13px;}}
    [data-testid="stMetricValue"] {{font-weight:800;}}
    .stTabs [role="tablist"] {{gap:6px; flex-wrap:wrap; border-bottom:none;}}
    .stTabs [role="tab"] {{background:{t['card']}; border-radius:999px; padding:6px 14px; height:auto;}}
    .stTabs [role="tab"][aria-selected="true"] {{background:{t['accent']}; color:#111 !important;}}
    .stTabs [role="tab"][aria-selected="true"] p {{color:#111 !important; font-weight:700;}}
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
    .stTabs [data-testid="stTabIndicator"] {{display:none;}}
    [data-testid="stVerticalBlockBorderWrapper"] {{border-radius:16px;}}
    h1 {{font-weight:800; letter-spacing:.3px;}}
    </style>""")


def fdr_chip(label: str, difficulty: int) -> str:
    return (f'<span style="display:inline-block;min-width:52px;text-align:center;border-radius:6px;padding:3px 4px;'
            f'background:{FDR_COLOURS.get(int(difficulty), "#6b7a72")};color:#fff;font-weight:700;font-size:12px">'
            f'{html.escape(label)}</span>')


def status_pill(status: str, chance) -> str:
    t = THEME
    colour = {"Injured": t["bad"], "Suspended": t["bad"], "Unavailable": t["bad"], "Doubtful": t["warn"],
              "Available": t["good"], "Back to fit": t["good"]}.get(status, t["muted"])
    txt = status + (f" {int(chance)}%" if chance is not None and pd.notna(chance) else "")
    return (f'<span style="display:inline-block;border-radius:999px;padding:2px 10px;font-size:12px;font-weight:700;'
            f'margin-right:8px;background:{colour};color:#111">{html.escape(txt)}</span>')


def home_html(call: dict, key_players: list, injuries: list, odds: list) -> str:
    """The Home dashboard's two columns (the tiles above are Streamlit metrics)."""
    t = THEME
    card = f"background:{t['card']};border-radius:16px;padding:16px 18px;margin-bottom:14px"
    h3 = f"margin:0 0 10px;font-size:14px;color:{t['muted']};text-transform:uppercase;letter-spacing:.6px"
    move = f"margin-top:10px;background:{t['card2']};border-radius:12px;padding:10px 12px;font-size:15px"
    moves = "".join(
        f'<div style="{move}">Transfer: <b style="color:{t["bad"]}">{html.escape(o)}</b> ➜ '
        f'<b style="color:{t["good"]}">{html.escape(i)}</b></div>' for o, i in call["moves"]
    ) or f'<div style="{move}">Transfers: <b>save your free transfer</b></div>'
    odds_html = "".join(
        f'<div style="display:flex;justify-content:space-between;font-size:14px"><span>{html.escape(n)}</span><span>{p:.0f}%</span></div>'
        f'<div style="height:9px;border-radius:5px;background:{t["card2"]};margin:4px 0 10px;overflow:hidden">'
        f'<i style="display:block;height:100%;width:{max(p, 1):.0f}%;background:{t["accent"]}"></i></div>'
        for n, p in odds)
    left = (
        f'<div style="{card}"><div style="{h3}">This week\'s call</div>'
        f'<div style="display:flex;align-items:center;gap:14px"><div style="width:52px;height:52px;border-radius:50%;'
        f'background:{t["accent"]};color:#111;display:flex;align-items:center;justify-content:center;font-weight:900;font-size:22px">C</div>'
        f'<div><div style="font-size:24px;font-weight:800">{html.escape(call["captain"])}</div>'
        f'<div style="color:{t["muted"]};font-size:13px">{html.escape(call["captain_note"])}</div></div></div>'
        f'{moves}<div style="{move}">Bench: {html.escape(call["bench"])}</div>'
        f'<div style="{h3};margin-top:18px">League title odds</div>{odds_html}</div>'
    )
    head = "".join(f'<th style="color:{t["muted"]};font-weight:600;text-align:left;font-size:12px;padding:0 4px 6px">{g}</th>'
                   for g in key_players[0]["gws"]) if key_players else ""
    rows = "".join(
        f'<tr><td style="padding:6px 4px"><b>{html.escape(p["name"])}</b> <span style="color:{t["muted"]};font-size:13px">{p["team"]}</span></td>'
        + "".join(f'<td style="padding:6px 4px">{fdr_chip(o, d)}</td>' for o, d in p["fixtures"])
        + f'<td style="padding:6px 4px;text-align:right;font-weight:800;color:{t["accent"]}">{p["xpts"]:.1f}</td></tr>'
        for p in key_players)
    table = (f'<table style="width:100%;border-collapse:collapse;font-size:14px"><tr><th style="color:{t["muted"]};'
             f'font-weight:600;text-align:left;font-size:12px;padding:0 4px 6px">Player</th>{head}'
             f'<th style="color:{t["muted"]};font-size:12px;text-align:right">xPts</th></tr>{rows}</table>')
    inj = "".join(
        f'<div style="padding:8px 0;border-bottom:1px solid {t["card2"]};font-size:15px">{status_pill(s, c)}'
        f'<b>{html.escape(n)}</b> <span style="color:{t["muted"]};font-size:13px">{html.escape(tm)} · {html.escape(nw)}</span></div>'
        for n, tm, s, c, nw in injuries) or f'<div style="color:{t["muted"]}">All your players are fit. 🎉</div>'
    right = (f'<div style="{card}"><div style="{h3}">Your key players · next 5 fixtures</div>{table}</div>'
             f'<div style="{card}"><div style="{h3}">Your squad\'s injury flags</div>{inj}</div>')
    return (f'<div style="display:flex;gap:14px;flex-wrap:wrap;font-family:inherit;color:{t["ink"]}">'
            f'<div style="flex:1 1 340px;min-width:300px">{left}</div><div style="flex:1.5 1 480px;min-width:300px">{right}</div></div>')
