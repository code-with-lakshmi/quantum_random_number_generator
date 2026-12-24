"""Page 3: Statistical Analysis — Formal randomness hypothesis testing."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    make_bit_balance_chart,
    make_entropy_gauge,
    make_observed_vs_expected_chart,
    make_pvalue_chart,
)
from components.session import (
    evaluate_statistical_tests,
    get_available_sources,
    get_source_record,
    init_session_state,
)
from components.styles import (
    format_p_value,
    render_badge,
    render_empty_state,
    render_hero,
    render_metric_card,
    render_mono_box,
)

init_session_state(st.session_state)

render_hero(
    title="Statistical Analysis",
    subtitle="Audit generated bitstreams with Shannon Entropy, Pearson Chi-Square, Wald–Wolfowitz Runs, and Byte Uniformity tests.",
    eyebrow="Quantitative Randomness Verification",
)

st.warning(
    "**Interpretation Guideline:** Passing these statistical tests does **NOT** prove true physical randomness "
    "or cryptographic security—it only indicates that no statistically significant deviation was detected "
    "by these specific tests on this finite sample."
)

available = get_available_sources(st.session_state)

ctrl1, ctrl2 = st.columns([1.6, 1.0])
with ctrl2:
    alpha = st.slider(
        "Significance Level (α)",
        min_value=0.001,
        max_value=0.20,
        value=float(st.session_state["alpha"]),
        step=0.001,
        format="%.3f",
        help="Null hypothesis (uniformity/independence) is rejected when p-value ≤ α.",
    )
    st.session_state["alpha"] = alpha

with ctrl1:
    if not available:
        st.selectbox("Select Bitstream", options=["No generated bitstreams available"], disabled=True)
    else:
        labels = dict(available)
        keys = [k for k, _ in available]
        display_map = {
            k: f"{labels[k]} ({len(get_source_record(st.session_state, k)['bitstream']):,} bits)"
            for k in keys
        }
        default_idx = keys.index(st.session_state["active_source"]) if st.session_state.get("active_source") in keys else 0
        selected_key = st.selectbox(
            "Select Generated Bitstream to Audit",
            options=keys,
            index=default_idx,
            format_func=display_map.get,
        )

if not available:
    render_empty_state(
        title="No Bitstreams Available to Audit",
        message="Generate bits on the Overview, Quantum Generator, or Noise Simulation page first. You can still inspect the alternating sequence trap demonstration below.",
    )
else:
    record = get_source_record(st.session_state, selected_key)
    assert record is not None
    res = evaluate_statistical_tests(
        source_name=record["source_label"],
        bitstream=record["bitstream"],
        alpha=alpha,
        bitstrings=record.get("bitstrings"),
        num_qubits=record.get("config", {}).get("num_qubits"),
    )

    if not res["valid"]:
        st.error(res["error"])
    else:
        bits_badge = f"{res['length']:,} bits"
        st.markdown(
            f"Auditing: {render_badge(res['source_name'], 'source')} "
            f"{render_badge(bits_badge, 'purple')} "
            f"Overall Verdict: {render_badge(res['overall_verdict'], res['overall_verdict'])}",
            unsafe_allow_html=True,
        )
        st.write("")

        # Test cards (4 tests)
        t_cols = st.columns(4)
        for col, t in zip(t_cols, res["tests"]):
            variant = {"PASS": "success", "FAIL": "danger", "INCONCLUSIVE": "warning"}.get(t["status"], "default")
            stat_text = (
                "N/A"
                if (t["statistic"] is None or (isinstance(t["statistic"], float) and pd.isna(t["statistic"])))
                else f"{t['statistic']:.5f}" if t["name"] == "Shannon Entropy" else f"{t['statistic']:.3f}"
            )
            p_text = f"p = {format_p_value(t['p_value'])}" if t["p_value"] is not None else "No p-value"
            with col:
                render_metric_card(
                    label=f"{t['name']} • {t['status']}",
                    value=f"{t['statistic_label']} = {stat_text}",
                    delta=p_text,
                    variant=variant,
                )

        st.write("")

        # Charts row 1
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                make_bit_balance_chart(res["count_0"], res["count_1"], title="Bit Frequency Balance (%)"),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                make_observed_vs_expected_chart(res["count_0"], res["count_1"]),
                width="stretch",
            )

        # Charts row 2
        c3, c4 = st.columns([1.0, 1.35])
        with c3:
            st.plotly_chart(make_entropy_gauge(res["entropy"]), width="stretch")
        with c4:
            p_names = [t["name"] for t in res["tests"] if t["p_value"] is not None]
            p_vals = [t["p_value"] for t in res["tests"] if t["p_value"] is not None]
            st.plotly_chart(
                make_pvalue_chart(p_names, p_vals, alpha=alpha),
                width="stretch",
            )

        # Detailed audit table
        st.subheader("Detailed Audit Table")
        table_rows = []
        for t in res["tests"]:
            stat_val = (
                "N/A"
                if (t["statistic"] is None or (isinstance(t["statistic"], float) and pd.isna(t["statistic"])))
                else f"{t['statistic']:.6f}" if t["name"] == "Shannon Entropy" else f"{t['statistic']:.4f}"
            )
            table_rows.append(
                {
                    "Test Name": t["name"],
                    "Statistic": f"{t['statistic_label']} = {stat_val}",
                    "p-value": format_p_value(t["p_value"]),
                    "Status": t["status"],
                    "Explanation": t["explanation"],
                }
            )
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

st.divider()

# Alternating sequence 010101... demonstration
st.subheader("Why Frequency Balance Alone Fails: Alternating Sequence Demonstration")
st.write(
    "A completely deterministic sequence `01010101...` achieves an exact **50% / 50%** bit split, "
    "Shannon entropy of **1.00000**, and a perfect Chi-Square p-value of **1.0000**—yet it is 100% predictable. "
    "The **Wald–Wolfowitz Runs Test** immediately catches it because every single bit starts a new run."
)

alt_len = st.slider("Alternating sequence length (bits)", min_value=20, max_value=4000, value=1000, step=20)
alt_stream = ("01" * ((alt_len + 1) // 2))[:alt_len]
alt_res = evaluate_statistical_tests("Alternating 0101... (Deterministic)", alt_stream, alpha=alpha)

ac1, ac2 = st.columns([1.2, 1.0])
with ac1:
    render_mono_box(alt_stream[:80] + ("..." if len(alt_stream) > 80 else ""))
    alt_rows = [
        {
            "Test": t["name"],
            "Statistic": "N/A"
            if (t["statistic"] is None or (isinstance(t["statistic"], float) and pd.isna(t["statistic"])))
            else f"{t['statistic']:.5f}",
            "p-value": format_p_value(t["p_value"]),
            "Status": t["status"],
        }
        for t in alt_res["tests"][:3]
    ]
    st.dataframe(pd.DataFrame(alt_rows), hide_index=True, width="stretch")
with ac2:
    st.plotly_chart(
        make_pvalue_chart(
            ["Chi-Square Test", "Runs Test"],
            [alt_res["chi2_p_value"], alt_res["runs_p_value"]],
            alpha=alpha,
            title="Alternating 0101... p-values",
        ),
        width="stretch",
    )
