"""Page 2: Quantum Generator — Interactive Qiskit circuit execution."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import streamlit as st

from components.charts import make_byte_histogram
from components.session import (
    init_session_state,
    make_chunks_for_byte_hist,
    pop_flash,
    record_history_event,
    run_ideal_generation,
    run_noisy_generation,
    run_prng_generation,
    set_flash,
)
from components.styles import render_empty_state, render_hero, render_metric_card, render_mono_box

init_session_state(st.session_state)

render_hero(
    title="Quantum Generator",
    subtitle="Build and execute parameterized n-qubit Hadamard circuits with chronological shot memory.",
    eyebrow="Circuit Construction & Sampling",
)

flash = pop_flash(st.session_state)
if flash:
    level, msg = flash
    getattr(st, level, st.success)(msg)

# Interactive controls
with st.container(border=True):
    st.subheader("Circuit & Execution Controls")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        num_qubits = st.slider(
            "Number of Qubits",
            min_value=1,
            max_value=12,
            value=int(st.session_state["config"]["num_qubits"]),
            help="Each shot measures all qubits in parallel (8 qubits = 1 byte per shot).",
        )
    with c2:
        shots = st.number_input(
            "Number of Shots",
            min_value=16,
            max_value=32768,
            value=int(st.session_state["config"]["shots"]),
            step=256,
            help="Repeated circuit executions. Chronological order is preserved via get_bitstrings()/get_memory().",
        )
    with c3:
        sim_mode = st.selectbox(
            "Simulation Mode",
            options=["Ideal Simulator (StatevectorSampler)", "Noisy Simulator (AerSimulator)", "Classical PRNG Baseline"],
            index=0,
        )
    with c4:
        use_seed = st.checkbox("Use Reproducibility Seed", value=st.session_state["config"]["seed"] is not None)
        seed_val: int | None = None
        if use_seed:
            seed_val = int(
                st.number_input(
                    "Seed",
                    min_value=0,
                    max_value=2_147_483_647,
                    value=int(st.session_state["config"]["seed"] or 42),
                    step=1,
                )
            )

    noisy_readout_10 = float(st.session_state["config"]["p_1_to_0"])
    if sim_mode == "Noisy Simulator (AerSimulator)":
        noisy_readout_10 = st.slider(
            "Readout Error P(measure 0 | state 1)",
            min_value=0.0,
            max_value=0.40,
            value=noisy_readout_10,
            step=0.01,
            help="For advanced T1/T2 thermal relaxation controls, see the Noise Simulation page.",
        )

    st.caption(f"Planned output: **{num_qubits * shots:,} total bits** ({shots:,} chronological shots × {num_qubits} bits/shot).")
    generate_clicked = st.button("Generate Bitstream", type="primary", icon=":material/play_arrow:")

if generate_clicked:
    st.session_state["config"].update(
        {"num_qubits": int(num_qubits), "shots": int(shots), "seed": seed_val, "p_1_to_0": noisy_readout_10}
    )
    with st.spinner(f"Executing {sim_mode}..."):
        if sim_mode.startswith("Ideal"):
            rec = run_ideal_generation(num_qubits=int(num_qubits), shots=int(shots), seed=seed_val)
            st.session_state["ideal_result"] = rec
            st.session_state["active_source"] = "ideal"
        elif sim_mode.startswith("Noisy"):
            cfg_now = st.session_state["config"]
            rec = run_noisy_generation(
                num_qubits=int(num_qubits),
                shots=int(shots),
                p_1_to_0=noisy_readout_10,
                p_0_to_1=float(cfg_now.get("p_0_to_1", 0.0)),
                use_thermal=bool(cfg_now.get("use_thermal", True)),
                t1_us=float(cfg_now.get("t1_us", 50.0)),
                t2_us=float(cfg_now.get("t2_us", 70.0)),
                gate_time_ns=float(cfg_now.get("gate_time_ns", 50.0)),
                seed=seed_val,
            )
            st.session_state["noisy_result"] = rec
            st.session_state["active_source"] = "noisy"
        else:
            rec = run_prng_generation(num_bits=int(num_qubits) * int(shots), seed=seed_val)
            st.session_state["prng_result"] = rec
            st.session_state["active_source"] = "prng"

        record_history_event(
            st.session_state,
            rec["source_label"],
            len(rec["bitstream"]),
            f"{int(num_qubits)}q × {int(shots):,} shots ({rec['elapsed_s']:.2f}s)",
        )
        st.session_state["last_generated_key"] = rec["source_key"]
        set_flash(
            st.session_state,
            "success",
            f"Generation complete: {len(rec['bitstream']):,} bits from {rec['source_label']} in {rec['elapsed_s']:.3f}s.",
        )
    st.rerun()

# Show most recently generated result from this page (or fallback to ideal/noisy/prng)
display_rec = None
for k in (st.session_state.get("last_generated_key"), "ideal", "noisy", "prng"):
    if k == "ideal" and st.session_state.get("ideal_result"):
        display_rec = st.session_state["ideal_result"]
        break
    if k == "noisy" and st.session_state.get("noisy_result"):
        display_rec = st.session_state["noisy_result"]
        break
    if k == "prng" and st.session_state.get("prng_result"):
        display_rec = st.session_state["prng_result"]
        break

if display_rec is None:
    render_empty_state(
        title="Ready to Execute Quantum Circuit",
        message="Choose your qubit register width, shot count, and simulation mode above, then click 'Generate Bitstream'.",
    )
else:
    bitstream = display_rec["bitstream"]
    bitstrings = display_rec.get("bitstrings")
    cfg = display_rec["config"]
    gen_qubits = int(cfg.get("num_qubits", 8))

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Generation Status", "Complete", display_rec["source_label"], variant="success")
    with m2:
        render_metric_card("Total Bits Generated", f"{len(bitstream):,}", "Chronological order preserved")
    with m3:
        render_metric_card("Execution Time", f"{display_rec['elapsed_s']:.3f} s", cfg["mode"].split(" (")[0], variant="purple")
    with m4:
        seed_label = str(cfg.get("seed")) if cfg.get("seed") is not None else "Random"
        render_metric_card("Reproducibility Seed", seed_label, f"{gen_qubits} bits/shot" if bitstrings else "Classical PRNG")

    st.write("")

    col_qc, col_out = st.columns([1.15, 1.0])
    with col_qc:
        st.subheader("Quantum Circuit Diagram")
        if display_rec.get("circuit_text"):
            st.code(display_rec["circuit_text"], language="text")
        else:
            st.info("No quantum circuit for Classical PRNG baseline (uses Python `random.random()`).")

    with col_out:
        st.subheader("First 100 Generated Bits")
        render_mono_box(bitstream[:100])
        if bitstrings:
            st.subheader("Sample Measurement Outcomes (Chronological)")
            sample_shots = bitstrings[:12]
            shot_preview = "  ".join(f"#{i+1}:{s}" for i, s in enumerate(sample_shots))
            render_mono_box(shot_preview)

    hist_width = gen_qubits if (bitstrings and gen_qubits <= 8) else 8
    if len(bitstream) >= hist_width:
        counts = make_chunks_for_byte_hist(bitstrings, bitstream, width=hist_width)
        hist_title = (
            f"{hist_width}-Bit Outcome Distribution ({1 << hist_width} bins, chronological shots)"
            if bitstrings and gen_qubits <= 8
            else "8-Bit Byte Distribution (256 bins)"
        )
        st.plotly_chart(
            make_byte_histogram(counts, num_qubits=hist_width, title=hist_title),
            width="stretch",
        )

    download_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": display_rec["source_label"],
        "config": cfg,
        "chronological_order": True,
        "bitstrings": bitstrings if bitstrings is not None else [],
        "bitstream": bitstream,
    }
    st.download_button(
        label="Download Generated Bits (JSON)",
        data=json.dumps(download_payload, indent=2),
        file_name=f"qrng_{display_rec['source_key']}_{len(bitstream)}bits.json",
        mime="application/json",
        icon=":material/download:",
    )
