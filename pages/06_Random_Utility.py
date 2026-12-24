"""Page 6: Random Number Utility — Rejection-sampled integers & hex key generator."""

from __future__ import annotations

import streamlit as st

from components.session import init_session_state, pop_flash, set_flash
from components.styles import render_empty_state, render_hero, render_metric_card
from post_processor import QRNGUtility

init_session_state(st.session_state)

render_hero(
    title="Random Number Utility",
    subtitle="Generate unbiased bounded integers via rejection sampling and hexadecimal keys strictly from the extracted bitstream.",
    eyebrow="Unbiased Formatting & Key Derivation",
)

flash = pop_flash(st.session_state)
if flash:
    level, msg = flash
    getattr(st, level, st.success)(msg)

ext_rec = st.session_state.get("extracted_result")
if ext_rec is None or not ext_rec.get("bitstream"):
    render_empty_state(
        title="No Extracted Bitstream Available",
        message=(
            "Run Noise Simulation and apply Von Neumann Extraction first to populate the extracted entropy pool. "
            "This utility never substitutes Python's classical random module."
        ),
    )
else:
    ext_bits = ext_rec["bitstream"]
    cursor = int(st.session_state.get("extracted_cursor", 0))
    if cursor > len(ext_bits):
        cursor = 0
        st.session_state["extracted_cursor"] = 0
    remaining_bits = len(ext_bits) - cursor
    rng_out = st.session_state["rng_output"]

    # Pool status strip
    m1, m2, m3, m4 = st.columns([1.2, 1.2, 1.0, 0.9], vertical_alignment="center")
    with m1:
        render_metric_card("Input Source", "Extracted Output", f"{len(ext_bits):,} total bits", variant="purple")
    with m2:
        render_metric_card(
            "Remaining Bits",
            f"{remaining_bits:,}",
            f"Consumed cursor: {cursor:,}",
            variant="success" if remaining_bits > 0 else "warning",
        )
    with m3:
        render_metric_card(
            "Last Rejections",
            f"{rng_out.get('last_int_rejected', 0):,}",
            "Avoided modulo bias",
            variant="warning",
        )
    with m4:
        if st.button("Reset Pool Cursor", icon=":material/replay:", width="stretch"):
            st.session_state["extracted_cursor"] = 0
            set_flash(st.session_state, "success", "Extracted pool cursor reset to 0.")
            st.rerun()

    st.write("")
    col_int, col_hex = st.columns(2)

    # Integer Generator
    with col_int:
        with st.container(border=True):
            st.subheader("Integer Generator")
            st.caption("Uses rejection sampling on extracted bits to eliminate modulo bias.")
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                min_int = int(st.number_input("Minimum Integer", value=1, step=1, key="util_min_int"))
            with ic2:
                max_int = int(st.number_input("Maximum Integer", value=100, step=1, key="util_max_int"))
            with ic3:
                int_count = int(
                    st.number_input(
                        "Count",
                        min_value=1,
                        max_value=500,
                        value=10,
                        step=1,
                        key="util_int_count",
                    )
                )

            if st.button("Generate Integers", type="primary", icon=":material/pin:", width="stretch"):
                if min_int > max_int:
                    st.error(f"Invalid range: minimum ({min_int}) must be ≤ maximum ({max_int}).")
                elif int_count < 1:
                    st.error("Number of integers must be at least 1.")
                else:
                    pool_slice = ext_bits[cursor:]
                    util = QRNGUtility(pool_slice, refill_fn=None)
                    try:
                        values = [util.get_bounded_int(min_int, max_int) for _ in range(int_count)]
                        st.session_state["extracted_cursor"] = cursor + util.total_consumed_bits
                        rng_out["last_int"] = values
                        rng_out["last_int_range"] = f"[{min_int}, {max_int}]"
                        rng_out["last_int_bits"] = util.total_consumed_bits
                        rng_out["last_int_rejected"] = util.total_rejections
                        set_flash(
                            st.session_state,
                            "success",
                            f"Generated {len(values)} integer(s) in [{min_int}, {max_int}] consuming "
                            f"{util.total_consumed_bits} extracted bits ({util.total_rejections} rejected candidates).",
                        )
                        st.rerun()
                    except BufferError as exc:
                        st.error(
                            f"Insufficient extracted bits: {exc} "
                            "Run Noise Simulation with more shots and re-apply Von Neumann Extraction, or reset the pool cursor."
                        )

            last_vals = rng_out.get("last_int")
            if last_vals is not None:
                display_str = ", ".join(str(v) for v in last_vals) if isinstance(last_vals, list) else str(last_vals)
                st.caption(
                    f"Range {rng_out.get('last_int_range', '')} • Bits consumed: **{rng_out.get('last_int_bits', 0):,}** "
                    f"• Rejected: **{rng_out.get('last_int_rejected', 0):,}**"
                )
                st.code(display_str, language="text")

    # Hex Key Generator
    with col_hex:
        with st.container(border=True):
            st.subheader("Hex Key Generator")
            st.caption("Converts extracted bits directly into hexadecimal format (use icon to copy).")
            key_bits = int(
                st.selectbox(
                    "Key Length (bits)",
                    options=[64, 128, 192, 256],
                    index=1,
                    format_func=lambda b: f"{b} bits ({b // 4} hex chars / {b // 8} bytes)",
                    key="util_hex_key_bits",
                )
            )

            if st.button("Generate Hex Key", type="primary", icon=":material/key:", width="stretch"):
                if remaining_bits < key_bits:
                    st.error(
                        f"Insufficient extracted bits: need {key_bits} bits, only {remaining_bits:,} remaining. "
                        "Generate more noisy bits and apply Von Neumann Extraction, or reset the pool cursor."
                    )
                else:
                    pool_slice = ext_bits[cursor:]
                    util = QRNGUtility(pool_slice, refill_fn=None)
                    try:
                        hex_key = util.get_hex_token(key_bits // 8)
                        st.session_state["extracted_cursor"] = cursor + util.total_consumed_bits
                        rng_out["last_hex"] = hex_key
                        rng_out["last_hex_bytes"] = key_bits // 8
                        rng_out["last_hex_bits"] = util.total_consumed_bits
                        set_flash(
                            st.session_state,
                            "success",
                            f"Generated {key_bits}-bit hexadecimal key consuming {util.total_consumed_bits} extracted bits.",
                        )
                        st.rerun()
                    except BufferError as exc:
                        st.error(f"Insufficient extracted bits: {exc}")

            last_hex = rng_out.get("last_hex")
            if last_hex is not None:
                st.caption(
                    f"Length: **{rng_out.get('last_hex_bits', 0)} bits** "
                    f"({rng_out.get('last_hex_bytes', 0) * 2} hex chars) • Bits consumed: **{rng_out.get('last_hex_bits', 0)}**"
                )
                st.code(last_hex, language="text")
