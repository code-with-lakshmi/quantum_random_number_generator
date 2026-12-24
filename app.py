"""Quantum Randomness Lab — Streamlit Dashboard Entry Point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from components.session import (
    get_available_sources,
    init_session_state,
    reset_session_state,
)
from components.styles import inject_theme, render_brand_sidebar, render_footer

st.set_page_config(
    page_title="Quantum Randomness Lab",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
init_session_state(st.session_state)

pages = [
    st.Page("pages/01_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/02_Quantum_Generator.py", title="Quantum Generator", icon=":material/memory:"),
    st.Page("pages/03_Statistical_Analysis.py", title="Statistical Analysis", icon=":material/analytics:"),
    st.Page("pages/04_Noise_Simulation.py", title="Noise Simulation", icon=":material/blur_on:"),
    st.Page("pages/05_Von_Neumann_Extractor.py", title="Von Neumann Extraction", icon=":material/filter_alt:"),
    st.Page("pages/06_Random_Utility.py", title="Random Number Utility", icon=":material/casino:"),
]

with st.sidebar:
    render_brand_sidebar()

nav = st.navigation(pages)

# Render session summary & Reset button BEFORE nav.run() so pages that call
# st.stop() (e.g. empty states) still show the complete persistent sidebar.
with st.sidebar:
    st.divider()
    available = get_available_sources(st.session_state)
    total_bits = sum(
        len(st.session_state[k]["bitstream"])
        for k in ("ideal_result", "noisy_result", "prng_result", "extracted_result")
        if st.session_state.get(k) is not None
    )
    active_key = st.session_state.get("active_source")
    active_map = dict(available)
    active_label = active_map.get(active_key, "None")

    st.markdown(
        f"""
        <div class="qlab-sidebar-status">
            <div style="font-weight:700; color:#e2e8f0; margin-bottom:4px;">Session Entropy Pool</div>
            <div class="qlab-sidebar-row"><span>Active Source</span><span style="color:#00d4ff; font-weight:600;">{active_label}</span></div>
            <div class="qlab-sidebar-row"><span>Sources Loaded</span><span>{len(available)} / 4</span></div>
            <div class="qlab-sidebar-row"><span>Total Stored Bits</span><span>{total_bits:,}</span></div>
            <div class="qlab-sidebar-row"><span>Significance α</span><span>{st.session_state.get('alpha', 0.05):g}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    def _handle_reset() -> None:
        reset_session_state(st.session_state)

    st.button("Reset Session", icon=":material/restart_alt:", width="stretch", on_click=_handle_reset)

nav.run()
render_footer()
