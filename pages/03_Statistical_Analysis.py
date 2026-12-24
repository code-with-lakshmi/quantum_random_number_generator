"""Page 3: Statistical Analysis — Formal randomness hypothesis testing & comparisons."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    make_benchmark_balance_chart,
    make_benchmark_entropy_chart,
    make_benchmark_pvalue_chart,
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
    pop_flash,
    record_history_event,
    run_prng_generation,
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
    title="Statistical Analysis",
    subtitle="Audit generated bitstreams with Shannon Entropy, Pearson Chi-Square, Wald–Wolfowitz Runs, and Byte Uniformity tests.",
    eyebrow="Quantitative Randomness Verification",
)

flash = pop_flash(st.session_state)
if flash:
    level, msg = flash
    getattr(st, level, st.success)(msg)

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
        help="Applied consistently across Overview, Statistical Analysis, Noise Simulation, and Von Neumann Extraction.",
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
        message="Generate bits on Overview, Quantum Generator, or Noise Simulation first. You can still inspect the alternating sequence demonstration below.",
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

        t_cols = st.columns(4)
        for col, t in zip(t_cols, res["tests"]):
            variant = {"PASS": "success", "FAIL": "danger", "INCONCLUSIVE": "warning"}.get(t["status"], "default")
            stat_text = (
                "N/A"
                if (t["statistic"] is None or (isinstance(t["statistic"], float) and pd.isna(t["statistic"])))
                else f"{t['statistic']:.5f}" if t["name"] == "Shannon Entropy" else f"{t['statistic']:.3f}"
            )
            p_text = f"p = {format_p_value(t['p_value'])}" if t["p_value"] is not None else "Separate assessment"
            with col:
                render_metric_card(
                    label=f"{t['name']} • {t['status']}",
                    value=f"{t['statistic_label']} = {stat_text}",
                    delta=p_text,
                    variant=variant,
                )

        st.write("")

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

        c3, c4 = st.columns([1.0, 1.35])
        with c3:
            st.plotly_chart(
                make_entropy_gauge(res["entropy"], assessment=res["entropy_assessment"]),
                width="stretch",
            )
            st.caption(
                f"Entropy assessment: **{res['entropy_assessment']}** (separate from hypothesis test PASS/FAIL). "
                "Criterion: ≥0.999 Very High • 0.995–0.999 High • 0.950–0.995 Moderate • <0.950 Low • <20 bits Inconclusive."
            )
        with c4:
            p_names = [t["name"] for t in res["tests"] if t["p_value"] is not None]
            p_vals = [t["p_value"] for t in res["tests"] if t["p_value"] is not None]
            st.plotly_chart(
                make_pvalue_chart(p_names, p_vals, alpha=alpha),
                width="stretch",
            )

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

# Classical vs Quantum Randomness Comparison (4 sources, equal sample size, fixed seed button)
st.subheader("Classical vs Quantum Randomness Comparison")
st.caption(
    "Side-by-side comparison using equal sample sizes, identical statistical tests, and a reproducible seed for Python's `random` PRNG."
)

source_order = [
    ("prng", "Classical PRNG"),
    ("ideal", "Ideal Simulator"),
    ("noisy", "Noisy Simulator"),
    ("extracted", "Extracted Output"),
]
stored_streams = {k: get_source_record(st.session_state, k) for k, _ in source_order}
non_empty_quantum = [len(rec["bitstream"]) for k, rec in stored_streams.items() if k != "prng" and rec is not None and rec.get("bitstream")]

default_cmp_bits = min(non_empty_quantum) if non_empty_quantum else (
    int(st.session_state["config"]["num_qubits"]) * int(st.session_state["config"]["shots"])
)

pc1, pc2 = st.columns([1.2, 1.4], vertical_alignment="bottom")
with pc1:
    prng_seed = int(
        st.number_input(
            "Classical PRNG Seed (Fixed for Reproducibility)",
            min_value=0,
            max_value=2_147_483_647,
            value=int(st.session_state["config"].get("seed") if st.session_state["config"].get("seed") is not None else 42),
            step=1,
            key="cmp_prng_seed",
        )
    )
with pc2:
    gen_prng_clicked = st.button(
        f"Generate Classical PRNG Baseline ({default_cmp_bits:,} bits)",
        type="primary",
        icon=":material/compare:",
        width="stretch",
    )

if gen_prng_clicked:
    prng_rec = run_prng_generation(num_bits=default_cmp_bits, seed=prng_seed)
    st.session_state["prng_result"] = prng_rec
    record_history_event(
        st.session_state,
        prng_rec["source_label"],
        len(prng_rec["bitstream"]),
        f"Equal-size baseline (seed={prng_seed})",
    )
    set_flash(
        st.session_state,
        "success",
        f"Generated {len(prng_rec['bitstream']):,}-bit Classical PRNG baseline (seed={prng_seed}) in {prng_rec['elapsed_s']:.4f}s.",
    )
    st.rerun()

# Build equal-size comparison across all currently available sources
available_cmp = {k: rec for k, rec in stored_streams.items() if rec is not None and rec.get("bitstream")}
if not available_cmp:
    st.info("Generate bitstreams (or click the button above) to populate the side-by-side comparison table.")
else:
    common_len = min(len(rec["bitstream"]) for rec in available_cmp.values())
    raw_lengths = {label: len(stored_streams[k]["bitstream"]) for k, label in source_order if k in available_cmp}
    if len(set(raw_lengths.values())) > 1:
        st.caption(
            f"Equalized comparison: using the first **{common_len:,} bits** from each available stream "
            f"(stored lengths: {', '.join(f'{lbl}: {ln:,}' for lbl, ln in raw_lengths.items())})."
        )
    else:
        st.caption(f"Equal sample size: **{common_len:,} bits** per source (α = {alpha:g}).")

    evals_by_key = {}
    audit_list = []
    for k, label in source_order:
        rec = stored_streams[k]
        if rec is not None and rec.get("bitstream"):
            ev = evaluate_statistical_tests(label, rec["bitstream"][:common_len], alpha=alpha)
            evals_by_key[k] = ev
            audit_list.append(ev["audit_result"])

    def _cell(k: str, fn) -> str:
        ev = evals_by_key.get(k)
        return fn(ev) if ev is not None else "Not generated"

    def _fmt_runs(ev: dict) -> str:
        if ev["runs_z_stat"] is None or ev["runs_p_value"] is None:
            return "Inconclusive"
        return f"Z={ev['runs_z_stat']:.3f} (p={format_p_value(ev['runs_p_value'])})"

    metrics_rows = [
        ("Total bits", lambda ev: f"{ev['length']:,}"),
        ("Zero percentage", lambda ev: f"{ev['pct_0']:.2f}%"),
        ("One percentage", lambda ev: f"{ev['pct_1']:.2f}%"),
        ("Shannon entropy", lambda ev: f"{ev['entropy']:.5f} ({ev['entropy_assessment']})"),
        ("Chi-square statistic", lambda ev: f"{ev['chi2_stat']:.4f}"),
        ("Chi-square p-value", lambda ev: format_p_value(ev["chi2_p_value"])),
        ("Runs test", _fmt_runs),
        ("Overall status", lambda ev: ev["overall_verdict"]),
    ]
    matrix = []
    for metric_name, formatter in metrics_rows:
        row = {"Metric": metric_name}
        for k, label in source_order:
            row[label] = _cell(k, formatter)
        matrix.append(row)

    st.dataframe(pd.DataFrame(matrix), hide_index=True, width="stretch")

    if audit_list:
        cc1, cc2 = st.columns(2)
        with cc1:
            st.plotly_chart(make_benchmark_balance_chart(audit_list), width="stretch")
        with cc2:
            st.plotly_chart(make_benchmark_entropy_chart(audit_list), width="stretch")
        st.plotly_chart(make_benchmark_pvalue_chart(audit_list, alpha=alpha), width="stretch")

st.divider()

# Alternating sequence 010101... demonstration
st.subheader("Why Frequency Balance Alone Fails: Alternating Sequence Demonstration")
st.write(
    "A deterministic sequence `01010101...` achieves an exact **50% / 50%** bit split, "
    "Shannon entropy of **1.00000**, and a Chi-Square p-value of **1.0000**, yet it is completely predictable. "
    "The **Wald–Wolfowitz Runs Test** immediately detects this periodicity."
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
