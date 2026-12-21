"""
forecast/recommend_page.py: draws the recommendations under your pitch.

Plain-English summary: shows the suggested captain, the suggested starting XI
and bench order, and transfer options with the reasons behind each one.
These are suggestions; you make the final call.
"""

import pandas as pd
import streamlit as st


def _move_text(m: dict, ownership: dict | None = None) -> str:
    o, i = m["out_info"], m["in_info"]
    why = []
    if o["status"] != "Available":
        why.append(f"{o['name']} is flagged ({o['status']}{': ' + o['news'] if o['news'] else ''})")
    unit = "chase score" if ownership is not None else "xPts"
    why.append(f"{i['name']} {i['xpts']} vs {o['name']} {o['xpts']} {unit} over 5 GWs")
    if ownership is not None:
        own = lambda pid: f"{ownership.get(pid, 0):.0%}"
        why.append(f"owned by {own(m['in'])} of rivals above you (vs {own(m['out'])} for {o['name']})")
    return (f"**{o['name']}** ({o['team']}, £{o['price']:.1f}m) ➜ **{i['name']}** ({i['team']}, £{i['price']:.1f}m)  \n"
            f"<small>{'; '.join(why)}.<br>{i['name']}'s fixtures: {i['fixtures']}<br>"
            f"{o['name']}'s fixtures: {o['fixtures']}</small>")


def render(rec: dict, current_starters: set, current_captain: str, money: float, free: int,
           ownership: dict | None = None) -> None:
    g1, g2 = rec["gameweeks"]
    st.subheader(f"Recommendations · looking at GW{g1}–{g2}")
    st.caption(f"Bank £{money:.1f}m · {free} free transfer(s) · based on the model's expected points (xPts), "
               "already adjusted for injury flags. Prices use current value; your selling price may be a little lower.")

    c1, c2 = st.columns(2)
    cap, vice = rec["captain"], rec["vice"]
    c1.metric("Captain", cap["name"], f"{cap['xpts']:.1f} xPts in GW{g1}", delta_color="off")
    c2.metric("Vice-captain", vice["name"], f"{vice['xpts']:.1f} xPts", delta_color="off")
    if cap["name"] != current_captain:
        everyone = pd.concat([rec["starters"], rec["bench"]])
        cur = everyone.loc[everyone["name"] == current_captain, "xpts"]
        cur_x = float(cur.iloc[0]) if len(cur) else 0.0
        st.info(f"Your current captain is {current_captain} ({cur_x:.1f} xPts). Switching to {cap['name']} "
                f"is worth about {cap['xpts'] - cur_x:.1f} extra points, since the captain's score counts double.")

    st.markdown(f"#### Best XI for GW{g1}")
    starters, bench = rec["starters"], rec["bench"]
    ins = [n for i, n in zip(starters["id"], starters["name"]) if i not in current_starters]
    outs = [n for i, n in zip(bench["id"], bench["name"]) if i in current_starters]
    if ins:
        st.warning(f"Lineup change: start {', '.join(ins)} instead of {', '.join(outs)}.")
    else:
        st.success("Your current starting XI is already the model's best XI.")
    st.markdown("Bench order: " + " · ".join(f"{n} ({x:.1f})" for n, x in zip(bench["name"], bench["xpts"])))

    st.markdown(f"#### Transfers (judged over GW{g1}–{g2})")
    for opt in rec["options"]:
        tag = "✅ **Recommended**" if opt["label"] == rec["best"] else ("⚠️ Not worth the hit" if not opt["ok"] else "")
        hit = f", −{opt['hit']} pt hit" if opt["hit"] else ""
        with st.container(border=True):
            real = (f" (real xPts {opt['real_gain']:+.1f}{hit})" if ownership is not None else "")
            unit = "chase score" if ownership is not None else "xPts"
            st.markdown(f"**{opt['label']}** · +{opt['gain']:.1f} {unit}{hit} → net **{opt['net']:+.1f}**{real} {tag}")
            if not opt["moves"]:
                st.markdown("<small>Keep the squad and carry the free transfer into next week (up to 5 can be banked).</small>",
                            unsafe_allow_html=True)
            for m in opt["moves"]:
                st.markdown(_move_text(m, ownership), unsafe_allow_html=True)

    with st.expander("Other good single transfers"):
        for m in rec["top_singles"]:
            st.markdown(f"+{m['gain']:.1f} · " + _move_text(m, ownership), unsafe_allow_html=True)
