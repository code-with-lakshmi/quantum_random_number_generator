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
    count_von_neumann_pairs,
    default_session_state,
    evaluate_statistical_tests,
    get_available_sources,
    init_session_state,
    make_chunks_for_byte_hist,
    reset_session_state,
    run_all_benchmarks,
    run_ideal_generation,
    run_noisy_generation,
    run_prng_generation,
    run_von_neumann,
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
    assert all(t["status"] == "INCONCLUSIVE" for t in tiny["tests"])

    # Single-valued (all zeros) -> entropy 0, Chi-Square FAIL, Runs Test INCONCLUSIVE
    zeros = evaluate_statistical_tests("All Zeros", "0" * 100)
    assert zeros["valid"]
    assert zeros["entropy"] == 0.0
    assert zeros["overall_verdict"] == "FAIL"
    by_name = {t["name"]: t for t in zeros["tests"]}
    assert by_name["Shannon Entropy"]["status"] == "FAIL"
    assert by_name["Pearson Chi-Square Test"]["status"] == "FAIL"
    assert by_name["Wald–Wolfowitz Runs Test"]["status"] == "INCONCLUSIVE"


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
    ],
)
def test_each_page_loads_cleanly(page_path: str) -> None:
    at = AppTest.from_file(str(ROOT / page_path), default_timeout=30)
    at.run()
    assert not at.exception, f"{page_path} raised exception: {at.exception}"


def test_full_interactive_multipage_workflow() -> None:
    """Walk through all 5 pages via switch_page with real generated session data."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # Page 2: Quantum Generator -> generate ideal bits
    at.switch_page("pages/02_Quantum_Generator.py").run()
    assert not at.exception
    next(b for b in at.button if "Generate Bitstream" in b.label).click().run()
    assert not at.exception
    assert at.session_state["ideal_result"] is not None

    # Page 3: Statistical Analysis (populated)
    at.switch_page("pages/03_Statistical_Analysis.py").run()
    assert not at.exception

    # Page 4: Noise Simulation -> run noisy sim
    at.switch_page("pages/04_Noise_Simulation.py").run()
    assert not at.exception
    next(b for b in at.button if "Run Noise Simulation" in b.label).click().run()
    assert not at.exception
    assert at.session_state["noisy_result"] is not None

    # Page 5: Von Neumann Extraction -> apply extraction
    at.switch_page("pages/05_Von_Neumann_Extractor.py").run()
    assert not at.exception
    next(b for b in at.button if "Apply Von Neumann Extraction" in b.label).click().run()
    assert not at.exception
    assert at.session_state["extracted_result"] is not None

    # Verify Reset Session on the app entrypoint clears all generated data
    at.switch_page("app.py").run()
    assert not at.exception
    next(b for b in at.sidebar.button if "Reset Session" in b.label).click().run()
    assert not at.exception
    assert at.session_state["ideal_result"] is None
    assert at.session_state["noisy_result"] is None
    assert at.session_state["extracted_result"] is None


def test_ui_branding_and_stage_labels_removed() -> None:
    forbidden = ("Project 11", "QRNG Suite", "Stage 1", "Stage 2", "Stage 3", "Stage 4", "Stage 5", "Stage 6", "Stage 7", "Important Scientific Note")
    ui_files = [ROOT / "app.py", *sorted((ROOT / "components").glob("*.py")), *sorted((ROOT / "pages").glob("*.py"))]
    for path in ui_files:
        text = path.read_text(encoding="utf-8")
        for term in forbidden:
            assert term not in text, f"Found forbidden UI label {term!r} in {path}"
