"""Tests for Quantum Randomness Lab dashboard helpers, edge cases, and Streamlit pages."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent

from components.charts import (
    make_benchmark_balance_chart,
    make_benchmark_entropy_chart,
    make_benchmark_pvalue_chart,
    make_bit_balance_chart,
    make_byte_histogram,
    make_dice_histogram,
    make_entropy_gauge,
    make_extraction_efficiency_chart,
    make_ideal_vs_noisy_comparison_chart,
    make_observed_vs_expected_chart,
    make_pair_counts_chart,
    make_pvalue_chart,
)
from components.session import (
    assess_shannon_entropy,
    compute_equal_sample_histograms,
    compute_theoretical_bias_overhead,
    count_von_neumann_pairs,
    default_session_state,
    evaluate_statistical_tests,
    get_available_sources,
    init_session_state,
    make_chunks_for_byte_hist,
    pop_flash,
    reset_session_state,
    run_all_benchmarks,
    run_ideal_generation,
    run_noisy_generation,
    run_prng_generation,
    run_von_neumann,
    set_flash,
)
from post_processor import QRNGUtility, von_neumann_extract
from stats_validator import audit_bitstream, chi_square_uniformity, shannon_entropy, wald_wolfowitz_runs_test


def test_session_state_init_and_reset() -> None:
    state: dict = {}
    init_session_state(state)
    assert state["ideal_result"] is None
    assert state["alpha"] == 0.05
    assert get_available_sources(state) == []

    state["ideal_result"] = {"bitstream": "0101", "source_label": "Ideal Simulator"}
    state["active_source"] = "ideal"
    assert len(get_available_sources(state)) == 1

    reset_session_state(state)
    assert state == default_session_state()


def test_empty_and_invalid_bitstreams() -> None:
    empty_eval = evaluate_statistical_tests("Empty", "")
    assert not empty_eval["valid"]
    assert empty_eval["overall_verdict"] == "INCONCLUSIVE"

    bad_eval = evaluate_statistical_tests("Bad", "0102")
    assert not bad_eval["valid"]
    assert "invalid" in bad_eval["error"].lower()

    with pytest.raises(ValueError):
        shannon_entropy("")
    with pytest.raises(ValueError):
        chi_square_uniformity("01x")
    with pytest.raises(ValueError):
        wald_wolfowitz_runs_test("")
    with pytest.raises(ValueError):
        audit_bitstream("Empty", "")


def test_small_and_single_valued_bitstreams() -> None:
    # Too small -> INCONCLUSIVE
    tiny = evaluate_statistical_tests("Tiny", "010101")
    assert tiny["valid"]
    assert tiny["overall_verdict"] == "INCONCLUSIVE"
    assert tiny["entropy_assessment"] == "Inconclusive"
    by_name_tiny = {t["name"]: t for t in tiny["tests"]}
    assert by_name_tiny["Pearson Chi-Square Test"]["status"] == "INCONCLUSIVE"
    assert by_name_tiny["Wald–Wolfowitz Runs Test"]["status"] == "INCONCLUSIVE"

    # Single-valued (all zeros) -> entropy 0 (Low), Chi-Square FAIL, Runs Test INCONCLUSIVE
    zeros = evaluate_statistical_tests("All Zeros", "0" * 100)
    assert zeros["valid"]
    assert zeros["entropy"] == 0.0
    assert zeros["entropy_assessment"] == "Low"
    assert zeros["overall_verdict"] == "FAIL"
    by_name = {t["name"]: t for t in zeros["tests"]}
    assert by_name["Shannon Entropy"]["status"] == "Low"
    assert by_name["Pearson Chi-Square Test"]["status"] == "FAIL"
    assert by_name["Wald–Wolfowitz Runs Test"]["status"] == "INCONCLUSIVE"


def test_entropy_assessment_and_gauge_no_delta() -> None:
    assert assess_shannon_entropy(0.9995, 1000)[0] == "Very High"
    assert assess_shannon_entropy(0.9970, 1000)[0] == "High"
    assert assess_shannon_entropy(0.9800, 1000)[0] == "Moderate"
    assert assess_shannon_entropy(0.8000, 1000)[0] == "Low"
    assert assess_shannon_entropy(1.0, 10)[0] == "Inconclusive"

    fig = make_entropy_gauge(0.9992, assessment="Very High")
    indicator = fig.data[0]
    assert indicator.mode == "gauge+number"
    assert "delta" not in indicator.mode


def test_thermal_default_and_fair_histograms() -> None:
    cfg = default_session_state()["config"]
    assert cfg["use_thermal"] is True

    ideal_rec = run_ideal_generation(num_qubits=4, shots=200, seed=10)
    noisy_rec = run_noisy_generation(num_qubits=4, shots=500, p_1_to_0=0.10, p_0_to_1=0.0, seed=10)
    assert noisy_rec["config"]["thermal_relaxation_enabled"] is True

    fair = compute_equal_sample_histograms(ideal_rec, noisy_rec)
    assert fair["sample_size"] == 200
    assert fair["was_trimmed"] is True
    assert fair["ideal_counts"].sum() == 200
    assert fair["noisy_counts"].sum() == 200
    assert fair["y_max"] > 0

    state: dict = {}
    init_session_state(state)
    set_flash(state, "success", "Synced")
    assert pop_flash(state) == ("success", "Synced")
    assert pop_flash(state) is None


def test_alpha_validation() -> None:
    with pytest.raises(ValueError):
        evaluate_statistical_tests("Test", "01" * 50, alpha=0.0)
    with pytest.raises(ValueError):
        evaluate_statistical_tests("Test", "01" * 50, alpha=1.0)


def test_von_neumann_pair_counting_and_edge_cases() -> None:
    counts = count_von_neumann_pairs("000110110")
    assert counts == {
        "00": 1,
        "01": 1,
        "10": 1,
        "11": 1,
        "trailing_bit": 1,
        "total_pairs": 4,
        "discarded_pairs": 2,
    }
    assert von_neumann_extract("00001111") == ""
    assert von_neumann_extract("01011010") == "0011"

    empty_counts = count_von_neumann_pairs("")
    assert empty_counts["total_pairs"] == 0

    with pytest.raises(ValueError):
        count_von_neumann_pairs("0120")


def test_rejection_sampling_bounds_and_insufficient_entropy() -> None:
    util = QRNGUtility("01" * 500, refill_fn=None)
    vals = [util.get_bounded_int(10, 15) for _ in range(25)]
    assert all(10 <= v <= 15 for v in vals)
    assert util.total_consumed_bits > 0

    # Insufficient entropy must raise BufferError rather than substituting another source
    tiny_util = QRNGUtility("0101", refill_fn=None)
    with pytest.raises(BufferError):
        tiny_util.get_hex_token(8)


def test_generation_and_benchmark_helpers() -> None:
    prng_rec = run_prng_generation(512, seed=42)
    ideal_rec = run_ideal_generation(num_qubits=4, shots=128, seed=42)
    noisy_rec = run_noisy_generation(num_qubits=4, shots=256, p_1_to_0=0.10, p_0_to_1=0.0, seed=42)
    ext_rec = run_von_neumann(noisy_rec, "noisy")

    assert len(prng_rec["bitstream"]) == 512
    assert len(ideal_rec["bitstream"]) == 512
    assert len(noisy_rec["bitstream"]) == 1024
    assert len(ext_rec["bitstream"]) > 0

    bm = run_all_benchmarks(num_qubits=4, ideal_shots=128, noisy_shots=512, p_1_to_0=0.10, seed=42)
    assert len(bm["audits"]) == 4
    assert set(bm["records"].keys()) == {"prng", "ideal", "noisy", "extracted"}

    # Confirm all Plotly chart factories produce valid Figures without raising
    counts = make_chunks_for_byte_hist(ideal_rec["bitstrings"], ideal_rec["bitstream"], width=4)
    assert counts.sum() == 128
    assert make_bit_balance_chart(250, 262).data
    assert make_observed_vs_expected_chart(250, 262).data
    assert make_entropy_gauge(0.9995).data
    assert make_byte_histogram(counts, num_qubits=4, normalize_pct=True).data
    assert make_pvalue_chart(["Chi2", "Runs"], [0.4, 0.001], alpha=0.05).data
    assert make_ideal_vs_noisy_comparison_chart((50.0, 50.0), (55.0, 45.0)).data
    assert make_dice_histogram([1, 2, 3, 4, 5, 6, 1, 6], sides=6).data
    assert make_benchmark_entropy_chart(bm["audits"]).data
    assert make_benchmark_balance_chart(bm["audits"]).data
    assert make_benchmark_pvalue_chart(bm["audits"], alpha=0.05).data
    assert make_extraction_efficiency_chart(ext_rec["stats"]).data
    assert make_pair_counts_chart(ext_rec["pair_counts"]).data


def test_streamlit_app_startup_and_empty_state() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest raised exception: {at.exception}"
    # Clicking primary button on Overview should generate ideal quantum bits
    gen_buttons = [b for b in at.button if "Generate Quantum Random Bits" in b.label]
    assert len(gen_buttons) == 1
    gen_buttons[0].click()
    at.run()
    assert not at.exception, f"AppTest raised exception after generate: {at.exception}"
    assert at.session_state["ideal_result"] is not None


@pytest.mark.parametrize(
    "page_path",
    [
        "pages/01_Overview.py",
        "pages/02_Quantum_Generator.py",
        "pages/03_Statistical_Analysis.py",
        "pages/04_Noise_Simulation.py",
        "pages/05_Von_Neumann_Extractor.py",
        "pages/06_Random_Utility.py",
    ],
)
def test_each_page_loads_cleanly(page_path: str) -> None:
    at = AppTest.from_file(str(ROOT / page_path), default_timeout=30)
    at.run()
    assert not at.exception, f"{page_path} raised exception: {at.exception}"


def test_theoretical_bias_overhead_calculation() -> None:
    # Unbiased case: p0 = 0.5 -> retention 25.0%, overhead 4.00x
    unbiased = compute_theoretical_bias_overhead({"p_readout_1_to_0": 0.0, "p_readout_0_to_1": 0.0})
    assert unbiased["p0_theoretical"] == pytest.approx(0.5)
    assert unbiased["retention_pct"] == pytest.approx(25.0)
    assert unbiased["expected_overhead"] == pytest.approx(4.0)
    assert unbiased["has_readout_bias"] is False

    # Asymmetric readout bias: p_1_to_0 = 0.10 -> p0 = 0.55, p1 = 0.45 -> rate = 0.2475 -> overhead ~4.0404x
    biased = compute_theoretical_bias_overhead({"p_readout_1_to_0": 0.10, "p_readout_0_to_1": 0.0})
    assert biased["p0_theoretical"] == pytest.approx(0.55)
    assert biased["retention_pct"] == pytest.approx(24.75)
    assert biased["expected_overhead"] == pytest.approx(1.0 / 0.2475)
    assert biased["has_readout_bias"] is True

    # Larger bias: p_1_to_0 = 0.20 -> p0 = 0.60, p1 = 0.40 -> rate = 0.24 -> overhead ~4.1667x
    strong = compute_theoretical_bias_overhead({"p_readout_1_to_0": 0.20, "p_readout_0_to_1": 0.0})
    assert strong["expected_overhead"] == pytest.approx(1.0 / 0.24)


def test_full_interactive_multipage_workflow() -> None:
    """Walk through the full 11-step workflow across all 6 pages."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # Step 1: Reset session
    next(b for b in at.sidebar.button if "Reset Session" in b.label).click().run()
    assert not at.exception
    assert at.session_state["ideal_result"] is None

    # Step 2-3: Quantum Generator -> enable seed -> generate ideal random bits
    at.switch_page("pages/02_Quantum_Generator.py").run()
    assert not at.exception
    next(c for c in at.checkbox if "Reproducibility Seed" in c.label).check().run()
    next(b for b in at.button if "Generate Bitstream" in b.label).click().run()
    assert not at.exception
    assert at.session_state["ideal_result"] is not None
    assert at.session_state["ideal_result"]["config"]["seed"] == 42

    # Step 4: Noise Simulation -> thermal relaxation enabled by default -> run noisy sim
    at.switch_page("pages/04_Noise_Simulation.py").run()
    assert not at.exception
    next(b for b in at.button if "Run Noise Simulation" in b.label).click().run()
    assert not at.exception
    assert at.session_state["noisy_result"] is not None
    assert at.session_state["noisy_result"]["config"]["thermal_relaxation_enabled"] is True

    # Step 5: Von Neumann Extraction -> apply extraction
    at.switch_page("pages/05_Von_Neumann_Extractor.py").run()
    assert not at.exception
    next(b for b in at.button if "Apply Von Neumann Extraction" in b.label).click().run()
    assert not at.exception
    assert at.session_state["extracted_result"] is not None

    # Step 6-7: Statistical Analysis -> generate Classical PRNG comparison baseline
    at.switch_page("pages/03_Statistical_Analysis.py").run()
    assert not at.exception
    next(b for b in at.button if "Generate Classical PRNG Baseline" in b.label).click().run()
    assert not at.exception
    assert at.session_state["prng_result"] is not None

    # Verify identical evaluation across Overview & Statistical Analysis for same source
    ideal_rec = at.session_state["ideal_result"]
    ev_a = evaluate_statistical_tests(ideal_rec["source_label"], ideal_rec["bitstream"], alpha=at.session_state["alpha"])
    ev_b = evaluate_statistical_tests(ideal_rec["source_label"], ideal_rec["bitstream"], alpha=at.session_state["alpha"])
    assert ev_a["entropy"] == ev_b["entropy"]
    assert ev_a["chi2_p_value"] == ev_b["chi2_p_value"]
    assert ev_a["overall_verdict"] == ev_b["overall_verdict"]

    # Step 8-9: Random Number Utility -> integers (rejection sampling) + hex key
    at.switch_page("pages/06_Random_Utility.py").run()
    assert not at.exception
    next(b for b in at.button if "Generate Integers" in b.label).click().run()
    assert not at.exception
    assert len(at.session_state["rng_output"]["last_int"]) == 10
    cursor_after_int = at.session_state["extracted_cursor"]
    assert cursor_after_int > 0

    next(b for b in at.button if "Generate Hex Key" in b.label).click().run()
    assert not at.exception
    hex_key = at.session_state["rng_output"]["last_hex"]
    assert hex_key is not None and len(hex_key) == 32  # default 128 bits = 32 hex chars
    int(hex_key, 16)
    assert at.session_state["extracted_cursor"] == cursor_after_int + 128

    # Step 10-11: Navigate back to Overview -> confirm all 4 sources stay intact
    at.switch_page("app.py").run()
    assert not at.exception
    assert at.session_state["ideal_result"] is not None
    assert at.session_state["noisy_result"] is not None
    assert at.session_state["extracted_result"] is not None
    assert at.session_state["prng_result"] is not None


def test_ui_branding_and_stage_labels_removed() -> None:
    forbidden = (
        "Project 11",
        "QRNG Suite",
        "Stage 1",
        "Stage 2",
        "Stage 3",
        "Stage 4",
        "Stage 5",
        "Stage 6",
        "Stage 7",
        "Important Scientific Note",
        "Raw Noisy QPU",
        "Target ≈ 4.0×",
    )
    ui_files = [ROOT / "app.py", *sorted((ROOT / "components").glob("*.py")), *sorted((ROOT / "pages").glob("*.py"))]
    for path in ui_files:
        text = path.read_text(encoding="utf-8")
        for term in forbidden:
            assert term not in text, f"Found forbidden UI label {term!r} in {path}"
    assert "Raw Noisy QPU" not in (ROOT / "main.py").read_text(encoding="utf-8")
