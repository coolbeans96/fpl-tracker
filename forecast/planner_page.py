"""forecast/planner_page.py: draws the Transfer planner tab (see forecast/planner.py)."""

import streamlit as st


def render(plans: list, free: int, money: float) -> None:
    st.subheader("Transfer planner · next 3 gameweeks")
    st.caption(f"Starting from your current squad, £{money:.1f}m in the bank and {free} free transfer(s) "
               "(change the number on My team). Gains are extra expected points over the 5-gameweek "
               "forecast window compared with making no transfers, after hits.")
    if not plans:
        st.info("No plan beats keeping your current squad.")
        return
    for n, p in enumerate(plans, 1):
        title = f"Plan {n}: +{p['gain']:.1f} xPts" + (f" (includes −{p['hits']} in hits)" if p["hits"] else " (no hits)")
        with st.container(border=True):
            st.markdown(f"**{title}**" + ("  ✅ best" if n == 1 else ""))
            for w in p["weeks"]:
                moves = " · ".join(w["moves"]) if w["moves"] else "_Save the transfer_"
                hit = f" (−{w['hit']})" if w["hit"] else ""
                st.markdown(f"**GW{w['gw']}:** {moves}{hit}")
            st.caption(f"Money left at the end: £{p['bank_left']:.1f}m")
    st.caption("Plans are re-worked every day as forecasts and injury news change, so treat weeks 2 and 3 "
               "as a direction rather than a commitment.")
