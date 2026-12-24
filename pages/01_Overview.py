"""Page 1: Overview — Quantum Randomness Lab landing dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import make_bit_balance_chart, make_entropy_gauge
from components.session import (
    evaluate_statistical_tests,
    get_available_sources,
    get_source_record,
    init_session_state,
    pop_flash,
    record_history_event,
    run_ideal_generation,
    set_flash,
)
from components.styles import (
    format_p_value,
    render_badge,
    render_empty_state,
    render_hero,
    render_metric_card,
)

init_session_state(st.session_state)

render_hero(
    title="Quantum Randomness Lab",
    subtitle="Quantum Random Number Generation & Statistical Validation",
)

flash = pop_flash(st.session_state)
if flash:
    level, msg = flash
    getattr(st, level, st.success)(msg)

available = get_available_sources(st.session_state)

# Top action row
col_btn, col_info = st.columns([1.75, 2.25], vertical_alignment="center")
with col_btn:
    if st.button("Generate Quantum Random Bits", type="primary", icon=":material/bolt:", width="stretch"):
        cfg = st.session_state["config"]
        with st.spinner(f"Running {cfg['num_qubits']}-qubit Hadamard circuit ({cfg['shots']:,} shots)..."):
            rec = run_ideal_generation(
                num_qubits=cfg["num_qubits"],
                shots=cfg["shots"],
                seed=cfg["seed"],
            )
            st.session_state["ideal_result"] = rec
            st.session_state["active_source"] = "ideal"
            record_history_event(
                st.session_state,
                rec["source_label"],
                len(rec["bitstream"]),
                f"{cfg['num_qubits']} qubits × {cfg['shots']:,} shots ({rec['elapsed_s']:.2f}s)",
            )
            set_flash(
                st.session_state,
                "success",
                f"Generated {len(rec['bitstream']):,} bits from {rec['source_label']} in {rec['elapsed_s']:.3f}s.",
            )
        st.rerun()

with col_info:
    if available:
        options = [k for k, _ in available]
        labels = dict(available)
        current = st.session_state.get("active_source")
        default_idx = options.index(current) if current in options else 0
        chosen = st.selectbox(
            "Current Data Source",
            options=options,
            index=default_idx,
            format_func=lambda k: labels[k],
            label_visibility="collapsed",
        )
        if chosen != current:
            st.session_state["active_source"] = chosen
            st.rerun()

# Empty state before any data is generated
if not available:
    render_empty_state(
        title="No Quantum or Classical Bitstreams Generated Yet",
        message=(
            "Click 'Generate Quantum Random Bits' above to execute an 8-qubit Hadamard superposition "
            "circuit on Qiskit's StatevectorSampler, or visit Quantum Generator or Noise Simulation "
            "in the sidebar. All metrics and charts populate dynamically from real runs."
        ),
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Default Register", "8 Qubits", "1 random byte per shot")
    with c2:
        render_metric_card("Default Shots", "2,048", "16,384 bits per ideal run", variant="purple")
    with c3:
        render_metric_card("Audit Threshold", f"α = {st.session_state['alpha']:g}", "Chi-Square & Runs Test")
else:
    active_key = st.session_state.get("active_source") or available[0][0]
    record = get_source_record(st.session_state, active_key)
    assert record is not None

    source_label = record["source_label"]
    bitstream = record["bitstream"]
    bitstrings = record.get("bitstrings")
    num_qubits = record.get("config", {}).get("num_qubits")

    st.markdown(
        f"Active Data Source: {render_badge(source_label, 'source')} "
        f"{render_badge(f'{len(bitstream):,} bits', 'purple')}",
        unsafe_allow_html=True,
    )
    st.write("")

    eval_res = evaluate_statistical_tests(
        source_name=source_label,
        bitstream=bitstream,
        alpha=st.session_state["alpha"],
        bitstrings=bitstrings,
        num_qubits=num_qubits,
    )

    ext_rec = st.session_state.get("extracted_result")
    if ext_rec and ext_rec.get("stats"):
        ext_eff = f"{ext_rec['stats']['empirical_retention_pct']:.2f}%"
        ext_delta = f"Theory: {ext_rec['stats']['theoretical_retention_pct']:.2f}%"
    else:
        ext_eff = "Not Run"
        ext_delta = "Apply Von Neumann Extraction"

    verdict = eval_res["overall_verdict"]
    verdict_variant = {"PASS": "success", "FAIL": "danger", "INCONCLUSIVE": "warning"}.get(verdict, "default")

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card("Total Generated Bits", f"{eval_res['length']:,}", source_label)
    with m2:
        render_metric_card(
            "Shannon Entropy",
            f"{eval_res['entropy']:.5f}",
            f"{eval_res['entropy_assessment']} • Max 1.00000",
            variant="purple",
        )
    with m3:
        render_metric_card("Audit Status", verdict, f"α = {st.session_state['alpha']:g}", variant=verdict_variant)

    st.write("")
    m4, m5, m6 = st.columns(3)
    with m4:
        render_metric_card("Zero Percentage", f"{eval_res['pct_0']:.2f}%", f"{eval_res['count_0']:,} zeros")
    with m5:
        render_metric_card("One Percentage", f"{eval_res['pct_1']:.2f}%", f"{eval_res['count_1']:,} ones")
    with m6:
        render_metric_card("Extraction Efficiency", ext_eff, ext_delta, variant="purple")

    st.write("")

    c_left, c_right = st.columns([1.25, 1.0])
    with c_left:
        fig_bal = make_bit_balance_chart(
            eval_res["count_0"],
            eval_res["count_1"],
            title=f"0 / 1 Distribution — {source_label}",
        )
        st.plotly_chart(fig_bal, width="stretch")
    with c_right:
        fig_ent = make_entropy_gauge(
            eval_res["entropy"],
            title="Shannon Entropy Density",
            assessment=eval_res["entropy_assessment"],
        )
        st.plotly_chart(fig_ent, width="stretch")

    s_col, h_col = st.columns([1.35, 1.0])
    with s_col:
        st.subheader("Statistical Test Summary")
        summary_rows = []
        for t in eval_res["tests"]:
            stat_val = (
                "N/A"
                if (t["statistic"] is None or (isinstance(t["statistic"], float) and pd.isna(t["statistic"])))
                else f"{t['statistic']:.5f}" if t["name"] == "Shannon Entropy" else f"{t['statistic']:.4f}"
            )
            summary_rows.append(
                {
                    "Test": t["name"],
                    "Statistic": stat_val,
                    "p-value": format_p_value(t["p_value"]),
                    "Status": t["status"],
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    with h_col:
        st.subheader("Recent Generation Results")
        history = st.session_state.get("history", [])
        if history:
            hist_df = pd.DataFrame(list(reversed(history[-8:])))
            hist_df["timestamp"] = hist_df["timestamp"].str.slice(11, 19) + " UTC"
            hist_df.columns = ["Time", "Source", "Bits", "Details"]
            st.dataframe(hist_df, hide_index=True, width="stretch")
        else:
            st.info("Generation events will appear here after you run a simulator or extractor.")
