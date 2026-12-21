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
<div id="cd" style="font-family:'Source Sans Pro',sans-serif;background:linear-gradient(90deg,#2b2d42,#3d405b);
     color:#fff;border-radius:12px;padding:12px 18px;display:flex;align-items:center;justify-content:space-between;
     flex-wrap:wrap;gap:8px">
  <div><div style="font-size:13px;opacity:.75">{html.escape(gw_name)} deadline</div>
       <div id="when" style="font-size:15px;font-weight:600"></div></div>
  <div id="left" style="font-size:26px;font-weight:700;letter-spacing:.5px"></div>
</div>
<script>
const deadline = new Date("{deadline_iso}");
document.getElementById("when").textContent = deadline.toLocaleString(undefined,
  {{weekday:"short", day:"numeric", month:"short", hour:"2-digit", minute:"2-digit"}});
function tick() {{
  let s = Math.max(0, Math.floor((deadline - new Date()) / 1000));
  const d = Math.floor(s / 86400); s -= d * 86400;
  const h = Math.floor(s / 3600); s -= h * 3600;
  const m = Math.floor(s / 60);
  const el = document.getElementById("left");
  el.textContent = (deadline - new Date()) <= 0 ? "Deadline passed"
                 : `${{d}}d ${{String(h).padStart(2,"0")}}h ${{String(m).padStart(2,"0")}}m`;
  el.style.color = (deadline - new Date()) < 24*3600*1000 ? "#ffb703" : "#fff";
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
