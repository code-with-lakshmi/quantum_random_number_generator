"""Page 4: Noise Simulation — Hardware readout bias & optional thermal relaxation."""

from __future__ import annotations

import streamlit as st

from components.charts import (
    make_bit_balance_chart,
    make_byte_histogram,
    make_ideal_vs_noisy_comparison_chart,
)
from components.session import (
    compute_equal_sample_histograms,
    evaluate_statistical_tests,
    init_session_state,
    pop_flash,
    record_history_event,
    run_ideal_generation,
    run_noisy_generation,
    set_flash,
)
from components.styles import (
    format_p_value,
    render_empty_state,
    render_hero,
    render_metric_card,
    render_mono_box,
)

init_session_state(st.session_state)

render_hero(
    title="Noise Simulation",
    subtitle="Model asymmetric readout errors and T₁/T₂ thermal relaxation via Qiskit Aer NoiseModel.",
    eyebrow="Physical Hardware Imperfections",
)

flash = pop_flash(st.session_state)
if flash:
    level, msg = flash
    getattr(st, level, st.success)(msg)

with st.expander("Readout Error vs. Thermal Relaxation (T₁ / T₂) — Key Distinction", expanded=False):
    st.markdown(
        """
        - **Readout Error (`ReadoutError`):** A classical measurement-assignment confusion matrix applied
          *at measurement time*. It models the probability that detector electronics misclassify a qubit in
          `|1⟩` as `0` (`P(0|1)`) or `|0⟩` as `1` (`P(1|0)`). **It is not physical T₁ decay.**
        - **Thermal Relaxation (`thermal_relaxation_error`):** A quantum channel modeling *physical energy decay*
          during gate execution: `T₁` governs excited-state `|1⟩ → |0⟩` relaxation time, while `T₂` (with `T₂ ≤ 2·T₁`)
          governs phase coherence loss.
        """
    )

with st.container(border=True):
    st.subheader("Noise Model & Circuit Parameters")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        p_1_to_0 = st.slider(
            "P(measure 0 | state 1) [%]",
            min_value=0.0,
            max_value=40.0,
            value=float(st.session_state["config"]["p_1_to_0"]) * 100.0,
            step=0.5,
            help="Asymmetric readout misclassification probability of |1⟩ read as 0.",
        ) / 100.0
    with c2:
        p_0_to_1 = st.slider(
            "P(measure 1 | state 0) [%]",
            min_value=0.0,
            max_value=40.0,
            value=float(st.session_state["config"]["p_0_to_1"]) * 100.0,
            step=0.5,
            help="Readout misclassification probability of |0⟩ read as 1.",
        ) / 100.0
    with c3:
        num_qubits = st.slider("Number of Qubits", min_value=1, max_value=10, value=int(st.session_state["config"]["num_qubits"]))
    with c4:
        shots = st.number_input(
            "Number of Shots",
            min_value=64,
            max_value=32768,
            value=int(st.session_state["config"]["shots"]),
            step=256,
            help="Defaults to match the Ideal Simulator shot count for fair comparison.",
        )

    sc1, sc2 = st.columns([1.0, 2.0], vertical_alignment="center")
    with sc1:
        use_seed = st.checkbox("Use Reproducibility Seed", value=st.session_state["config"]["seed"] is not None, key="ns_use_seed")
    with sc2:
        seed_val: int | None = None
        if use_seed:
            seed_val = int(
                st.number_input(
                    "Seed",
                    min_value=0,
                    max_value=2_147_483_647,
                    value=int(st.session_state["config"]["seed"] or 42),
                    step=1,
                    key="ns_seed",
                )
            )

    use_thermal = st.checkbox(
        "Enable T₁ / T₂ Thermal Relaxation Channel (on H / ID gates)",
        value=bool(st.session_state["config"].get("use_thermal", True)),
    )
    t1_us = float(st.session_state["config"].get("t1_us", 50.0))
    t2_us = float(st.session_state["config"].get("t2_us", 70.0))
    gate_time_ns = float(st.session_state["config"].get("gate_time_ns", 50.0))
    thermal_valid = True

    if use_thermal:
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            t1_us = st.number_input("T₁ (µs)", min_value=0.1, max_value=1000.0, value=t1_us, step=5.0)
        with tc2:
            t2_us = st.number_input("T₂ (µs, must be ≤ 2·T₁)", min_value=0.1, max_value=2000.0, value=min(t2_us, 2 * t1_us), step=5.0)
        with tc3:
            gate_time_ns = st.number_input("Gate Duration (ns)", min_value=1.0, max_value=5000.0, value=gate_time_ns, step=10.0)
        if t2_us > 2.0 * t1_us:
            st.error(f"Physical constraint violated: T₂ ({t2_us} µs) must be ≤ 2·T₁ ({2 * t1_us} µs).")
            thermal_valid = False

    run_clicked = st.button("Run Noise Simulation", type="primary", icon=":material/science:", disabled=not thermal_valid)

if run_clicked:
    st.session_state["config"].update(
        {
            "num_qubits": int(num_qubits),
            "shots": int(shots),
            "seed": seed_val,
            "p_1_to_0": p_1_to_0,
            "p_0_to_1": p_0_to_1,
            "use_thermal": use_thermal,
            "t1_us": t1_us,
            "t2_us": t2_us,
            "gate_time_ns": gate_time_ns,
        }
    )
    seed = seed_val
    with st.spinner("Running Qiskit Aer noisy simulation..."):
        noisy_rec = run_noisy_generation(
            num_qubits=int(num_qubits),
            shots=int(shots),
            p_1_to_0=p_1_to_0,
            p_0_to_1=p_0_to_1,
            use_thermal=use_thermal,
            t1_us=t1_us,
            t2_us=t2_us,
            gate_time_ns=gate_time_ns,
            seed=seed,
        )
        st.session_state["noisy_result"] = noisy_rec
        st.session_state["active_source"] = "noisy"
        record_history_event(
            st.session_state,
            noisy_rec["source_label"],
            len(noisy_rec["bitstream"]),
            f"RO(1→0={p_1_to_0*100:.1f}%, 0→1={p_0_to_1*100:.1f}%)" + (" + T1/T2" if use_thermal else ""),
        )
        # Also prepare an ideal comparison baseline with matching qubits & shots if none exists yet
        if st.session_state.get("ideal_result") is None:
            ideal_rec = run_ideal_generation(num_qubits=int(num_qubits), shots=int(shots), seed=seed)
            st.session_state["ideal_result"] = ideal_rec
            record_history_event(
                st.session_state,
                ideal_rec["source_label"],
                len(ideal_rec["bitstream"]),
                f"Comparison baseline ({int(num_qubits)}q × {int(shots):,} shots)",
            )
        set_flash(
            st.session_state,
            "success",
            f"Noisy simulation finished: {len(noisy_rec['bitstream']):,} raw bits in {noisy_rec['elapsed_s']:.3f}s"
            + (f" (T₁={t1_us:g} µs, T₂={t2_us:g} µs, gate={gate_time_ns:g} ns)." if use_thermal else " (readout error only)."),
        )
    st.rerun()

noisy_rec = st.session_state.get("noisy_result")
if noisy_rec is None:
    render_empty_state(
        title="No Noisy Simulation Data Yet",
        message="Configure readout error probabilities (and T₁/T₂ thermal relaxation) above, then click 'Run Noise Simulation'.",
    )
else:
    noisy_eval = evaluate_statistical_tests(
        source_name=noisy_rec["source_label"],
        bitstream=noisy_rec["bitstream"],
        alpha=st.session_state["alpha"],
        bitstrings=noisy_rec.get("bitstrings"),
        num_qubits=noisy_rec["config"].get("num_qubits"),
    )

    verdict_variant = {"PASS": "success", "FAIL": "danger", "INCONCLUSIVE": "warning"}.get(noisy_eval["overall_verdict"], "default")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Statistical Verdict", noisy_eval["overall_verdict"], f"{noisy_eval['length']:,} raw bits", variant=verdict_variant)
    with m2:
        render_metric_card("Shannon Entropy", f"{noisy_eval['entropy']:.5f}", f"0s: {noisy_eval['pct_0']:.2f}% / 1s: {noisy_eval['pct_1']:.2f}%", variant="purple")
    with m3:
        render_metric_card("Chi-Square p-value", format_p_value(noisy_eval["chi2_p_value"]), f"α = {st.session_state['alpha']:g}")
    with m4:
        render_metric_card("Runs Test p-value", format_p_value(noisy_eval["runs_p_value"]), "Sequential independence")

    st.write("")
    ncfg = noisy_rec.get("config", {})
    if ncfg.get("thermal_relaxation_enabled"):
        st.caption(
            f"**Active Noise Parameters:** Readout P(0|1) = {ncfg.get('p_readout_1_to_0', 0)*100:.1f}%, "
            f"P(1|0) = {ncfg.get('p_readout_0_to_1', 0)*100:.1f}% • "
            f"Thermal Relaxation **Enabled**: T₁ = {ncfg.get('t1_us'):g} µs, "
            f"T₂ = {ncfg.get('t2_us'):g} µs, Gate Duration = {ncfg.get('gate_time_ns'):g} ns."
        )
    else:
        st.caption(
            f"**Active Noise Parameters:** Readout P(0|1) = {ncfg.get('p_readout_1_to_0', 0)*100:.1f}%, "
            f"P(1|0) = {ncfg.get('p_readout_0_to_1', 0)*100:.1f}% • Thermal Relaxation **Disabled**."
        )

    st.subheader("Raw Noisy Bitstream Preview (First 120 bits)")
    render_mono_box(noisy_rec["bitstream"][:120])

    ideal_rec = st.session_state.get("ideal_result")
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(
            make_bit_balance_chart(noisy_eval["count_0"], noisy_eval["count_1"], title="Raw Noisy Simulator 0/1 Balance"),
            width="stretch",
        )
    with col_r:
        if ideal_rec is not None:
            ideal_eval = evaluate_statistical_tests(
                source_name=ideal_rec["source_label"],
                bitstream=ideal_rec["bitstream"],
                alpha=st.session_state["alpha"],
            )
            st.plotly_chart(
                make_ideal_vs_noisy_comparison_chart(
                    (ideal_eval["pct_0"], ideal_eval["pct_1"]),
                    (noisy_eval["pct_0"], noisy_eval["pct_1"]),
                ),
                width="stretch",
            )
        else:
            st.info("Generate an Ideal Simulator run on Quantum Generator or Overview to compare side-by-side.")

    st.subheader("Fair Histogram Comparison: Ideal vs. Raw Noisy Simulator")
    if ideal_rec is not None:
        fair = compute_equal_sample_histograms(ideal_rec, noisy_rec)
        if fair["sample_size"] > 0:
            if fair["was_trimmed"]:
                st.caption(
                    f"Stored runs had different sizes/widths — displaying an **equal-sized subset of the first "
                    f"{fair['sample_size']:,} {fair['width']}-bit outcomes** ({fair['total_bits']:,} bits each) "
                    f"with identical {fair['num_bins']} bins, % normalization, and y-axis range."
                )
            else:
                st.caption(
                    f"Equal sample sizes: **{fair['sample_size']:,} {fair['width']}-bit outcomes** "
                    f"({fair['total_bits']:,} bits each) with identical {fair['num_bins']} bins, % normalization, and y-axis range."
                )
            bc1, bc2 = st.columns(2)
            with bc1:
                st.plotly_chart(
                    make_byte_histogram(
                        fair["ideal_counts"],
                        num_qubits=fair["width"],
                        title=f"Ideal Simulator ({fair['sample_size']:,} outcomes)",
                        color="#10b981",
                        normalize_pct=True,
                        y_max=fair["y_max"],
                    ),
                    width="stretch",
                )
            with bc2:
                st.plotly_chart(
                    make_byte_histogram(
                        fair["noisy_counts"],
                        num_qubits=fair["width"],
                        title=f"Raw Noisy Simulator ({fair['sample_size']:,} outcomes)",
                        color="#ef4444",
                        normalize_pct=True,
                        y_max=fair["y_max"],
                    ),
                    width="stretch",
                )
    else:
        st.info("Generate an Ideal Simulator run to enable equal-sample histogram comparison.")
