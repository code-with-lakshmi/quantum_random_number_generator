"""Page 5: Von Neumann Extraction — Classical debiasing & before/after audit."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    make_bit_balance_chart,
    make_extraction_efficiency_chart,
    make_pair_counts_chart,
)
from components.session import (
    compute_theoretical_bias_overhead,
    evaluate_statistical_tests,
    get_available_sources,
    get_source_record,
    init_session_state,
    pop_flash,
    record_history_event,
    run_von_neumann,
    set_flash,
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
    title="Von Neumann Extraction",
    subtitle="Remove stationary bit bias from noisy bitstreams using non-overlapping pair extraction.",
    eyebrow="Classical Randomness Extraction",
)

flash = pop_flash(st.session_state)
if flash:
    level, msg = flash
    getattr(st, level, st.success)(msg)

# Extraction rules cards
st.subheader("Extraction Rules (Non-Overlapping Consecutive Pairs)")
rc1, rc2, rc3, rc4 = st.columns(4)
with rc1:
    render_metric_card("Pair 01", "Emit 0", "P(01) = p(1 - p)", variant="default")
with rc2:
    render_metric_card("Pair 10", "Emit 1", "P(10) = (1 - p)p", variant="purple")
with rc3:
    render_metric_card("Pair 00", "Discard", "P(00) = p²", variant="warning")
with rc4:
    render_metric_card("Pair 11", "Discard", "P(11) = (1 - p)²", variant="warning")

st.write("")

raw_candidates = [(k, lbl) for k, lbl in get_available_sources(st.session_state) if k != "extracted"]

if not raw_candidates:
    render_empty_state(
        title="No Input Bitstream Available",
        message="Run a Noisy Simulator experiment on the Noise Simulation page (or generate bits on Quantum Generator) first, then apply Von Neumann extraction here.",
    )
else:
    keys = [k for k, _ in raw_candidates]
    labels = dict(raw_candidates)
    display_map = {
        k: f"{labels[k]} ({len(get_source_record(st.session_state, k)['bitstream']):,} bits)"
        for k in keys
    }
    default_idx = keys.index("noisy") if "noisy" in keys else 0

    sel_col, btn_col = st.columns([2.2, 1.0], vertical_alignment="bottom")
    with sel_col:
        selected_raw_key = st.selectbox(
            "Select Input Bitstream (Noisy Recommended)",
            options=keys,
            index=default_idx,
            format_func=display_map.get,
        )
    with btn_col:
        apply_clicked = st.button("Apply Von Neumann Extraction", type="primary", icon=":material/filter_alt:", width="stretch")

    if apply_clicked:
        raw_rec = get_source_record(st.session_state, selected_raw_key)
        assert raw_rec is not None
        ext_rec = run_von_neumann(raw_rec, selected_raw_key)
        st.session_state["extracted_result"] = ext_rec
        st.session_state["extracted_cursor"] = 0
        st.session_state["active_source"] = "extracted"
        record_history_event(
            st.session_state,
            ext_rec["source_label"],
            len(ext_rec["bitstream"]),
            f"From {raw_rec['source_label']}: {ext_rec['stats']['empirical_retention_pct']:.2f}% kept",
        )
        set_flash(
            st.session_state,
            "success",
            f"Extracted {len(ext_rec['bitstream']):,} bits from {len(raw_rec['bitstream']):,} raw bits "
            f"({ext_rec['stats']['empirical_retention_pct']:.2f}% retention).",
        )
        st.rerun()

    ext_rec = st.session_state.get("extracted_result")
    if ext_rec is not None:
        stats = ext_rec["stats"]
        pairs = ext_rec["pair_counts"]
        raw_bits = ext_rec["raw_bitstream"]
        ext_bits = ext_rec["bitstream"]

        # Theoretical extraction efficiency & overhead calculated strictly from configured bias
        raw_src_rec = get_source_record(st.session_state, ext_rec.get("raw_source_key", "noisy"))
        theo = compute_theoretical_bias_overhead(raw_src_rec.get("config") if raw_src_rec else None)

        overhead = (stats["raw_bits"] / stats["extracted_bits"]) if stats["extracted_bits"] > 0 else float("inf")
        overhead_str = f"{overhead:.2f}×" if overhead != float("inf") else "∞"
        theo_overhead = theo["expected_overhead"]
        theo_overhead_str = f"{theo_overhead:.2f}×" if theo_overhead != float("inf") else "∞"
        bias_label = (
            f"Theoretical (configured bias): {theo_overhead_str}"
            if theo["has_readout_bias"]
            else f"Theoretical (unbiased p=0.50): {theo_overhead_str}"
        )

        st.write("")
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_metric_card("Original Bits", f"{int(stats['raw_bits']):,}", ext_rec["raw_source_label"])
        with m2:
            render_metric_card("Extracted Bits", f"{int(stats['extracted_bits']):,}", "Clean output", variant="success")
        with m3:
            trailing_note = f"+ {pairs['trailing_bit']} trailing bit" if pairs["trailing_bit"] else "Even length"
            render_metric_card("Discarded Pairs", f"{pairs['discarded_pairs']:,}", trailing_note, variant="warning")
        with m4:
            render_metric_card(
                "Retention %",
                f"{stats['empirical_retention_pct']:.2f}%",
                f"Theory: {theo['retention_pct']:.2f}% (p₀={theo['p0_theoretical']:.3f})",
                variant="purple",
            )
        with m5:
            render_metric_card("Raw Overhead", overhead_str, bias_label)

        st.write("")

        chart_stats = {
            **stats,
            "theoretical_retention_pct": theo["retention_pct"],
        }
        ec1, ec2 = st.columns(2)
        with ec1:
            st.plotly_chart(make_pair_counts_chart(pairs), width="stretch")
        with ec2:
            st.plotly_chart(make_extraction_efficiency_chart(chart_stats), width="stretch")

        st.subheader("Before vs. After Statistical Comparison")
        if not ext_bits:
            st.error("All pairs were identical (`00`/`11`); zero bits could be extracted.")
        else:
            alpha = float(st.session_state["alpha"])
            before_eval = evaluate_statistical_tests(f"Before ({ext_rec['raw_source_label']})", raw_bits, alpha=alpha)
            after_eval = evaluate_statistical_tests("After (Von Neumann Extracted)", ext_bits, alpha=alpha)

            comp_df = pd.DataFrame(
                [
                    {
                        "Metric": "Bit Count",
                        "Before Extraction": f"{before_eval['length']:,}",
                        "After Extraction": f"{after_eval['length']:,}",
                    },
                    {
                        "Metric": "0 / 1 Balance",
                        "Before Extraction": f"{before_eval['pct_0']:.2f}% / {before_eval['pct_1']:.2f}%",
                        "After Extraction": f"{after_eval['pct_0']:.2f}% / {after_eval['pct_1']:.2f}%",
                    },
                    {
                        "Metric": "Shannon Entropy",
                        "Before Extraction": f"{before_eval['entropy']:.5f} ({before_eval['entropy_assessment']})",
                        "After Extraction": f"{after_eval['entropy']:.5f} ({after_eval['entropy_assessment']})",
                    },
                    {
                        "Metric": "Chi-Square p-value",
                        "Before Extraction": format_p_value(before_eval["chi2_p_value"]),
                        "After Extraction": format_p_value(after_eval["chi2_p_value"]),
                    },
                    {
                        "Metric": "Runs Test p-value",
                        "Before Extraction": format_p_value(before_eval["runs_p_value"]),
                        "After Extraction": format_p_value(after_eval["runs_p_value"]),
                    },
                    {
                        "Metric": f"Verdict (α={alpha:g})",
                        "Before Extraction": before_eval["overall_verdict"],
                        "After Extraction": after_eval["overall_verdict"],
                    },
                ]
            )
            st.dataframe(comp_df, hide_index=True, width="stretch")

            bc1, bc2 = st.columns(2)
            with bc1:
                st.plotly_chart(
                    make_bit_balance_chart(before_eval["count_0"], before_eval["count_1"], title="Before: Raw Input Balance"),
                    width="stretch",
                )
            with bc2:
                st.plotly_chart(
                    make_bit_balance_chart(after_eval["count_0"], after_eval["count_1"], title="After: Von Neumann Extracted Balance"),
                    width="stretch",
                )

            st.markdown(
                f"Extracted Stream Preview (first 100 bits) {render_badge(after_eval['overall_verdict'], after_eval['overall_verdict'])}",
                unsafe_allow_html=True,
            )
            render_mono_box(ext_bits[:100])
