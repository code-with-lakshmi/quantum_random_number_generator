"""Unit tests for Quantum Randomness Lab core QRNG & statistical tester modules."""

from __future__ import annotations

import pytest

from post_processor import QRNGUtility, compute_extraction_stats, von_neumann_extract
from qrng_circuit import (
    build_n_qubit_qrng,
    build_noisy_model,
    build_single_qubit_qrng,
    load_shot_log,
    sample_ideal,
    sample_noisy,
    save_shot_log,
)
from stats_validator import (
    audit_bitstream,
    byte_uniformity_test,
    chi_square_uniformity,
    generate_classical_prng_bitstream,
    shannon_entropy,
    wald_wolfowitz_runs_test,
)


def test_circuit_dimensions() -> None:
    qc1 = build_single_qubit_qrng()
    assert qc1.num_qubits == 1
    assert qc1.num_clbits == 1

    qc8 = build_n_qubit_qrng(8)
    assert qc8.num_qubits == 8
    assert qc8.num_clbits == 8

    with pytest.raises(ValueError):
        build_n_qubit_qrng(0)


def test_ideal_sampling_preserves_chronology() -> None:
    qc = build_n_qubit_qrng(4)
    bitstrings, stream = sample_ideal(qc, shots=1024, seed=123)
    assert len(bitstrings) == 1024
    assert all(len(b) == 4 for b in bitstrings)
    assert len(stream) == 4096
    res = audit_bitstream("Ideal Test", stream)
    assert res.passed, f"Expected ideal stream to pass, got {res}"


def test_noisy_sampling_detects_bias_and_von_neumann_fixes_it() -> None:
    qc = build_n_qubit_qrng(8)
    noise = build_noisy_model(p_readout_1_to_0=0.10, p_readout_0_to_1=0.0)
    _, raw_stream = sample_noisy(qc, shots=4096, noise_model=noise, seed=7)

    raw_audit = audit_bitstream("Raw Noisy", raw_stream)
    assert raw_audit.pct_0 > 52.0
    assert not raw_audit.passed

    debiased = von_neumann_extract(raw_stream)
    ext_stats = compute_extraction_stats(raw_stream, debiased)
    assert 20.0 < ext_stats["empirical_retention_pct"] < 28.0

    debiased_audit = audit_bitstream("Debiased", debiased)
    assert debiased_audit.passed, f"Expected debiased stream to pass, got {debiased_audit}"


def test_shot_log_roundtrip(tmp_path) -> None:
    original = ["0101", "1100", "0011"]
    path = save_shot_log(original, tmp_path / "log.json", metadata={"device": "sim"})
    loaded, stream, meta = load_shot_log(path)
    assert loaded == original
    assert stream == "010111000011"
    assert meta["device"] == "sim"


def test_alternating_string_fails_runs_test_but_passes_chi2() -> None:
    alt = "01" * 1000
    assert shannon_entropy(alt) == pytest.approx(1.0)
    _, chi2_p = chi_square_uniformity(alt)
    assert chi2_p == pytest.approx(1.0)
    _, _, _, runs_p = wald_wolfowitz_runs_test(alt)
    assert runs_p < 1e-10
    res = audit_bitstream("Alt Trap", alt)
    assert not res.passed
    assert "Non-Independent" in res.verdict


def test_von_neumann_exact_mapping() -> None:
    assert von_neumann_extract("00110110") == "01"
    assert von_neumann_extract("01100") == "01"  # odd trailing bit ignored
    assert von_neumann_extract("") == ""


def test_qrng_utility_rejection_sampling_and_hex() -> None:
    # Deterministic bit pattern testing rejection of 6 (110) and 7 (111) for span=6
    bits = "110" + "111" + "010"  # rejects 6, rejects 7, accepts 2 -> die face 3
    util = QRNGUtility(bits)
    assert util.roll_die(6) == 3
    assert util.total_rejections == 2
    assert util.available_bits == 0

    prng_bits = generate_classical_prng_bitstream(1024, seed=99)
    util2 = QRNGUtility(prng_bits)
    token = util2.get_hex_token(16)
    assert len(token) == 32
    int(token, 16)  # valid hex

    with pytest.raises(BufferError):
        QRNGUtility("01").get_bytes(1)


def test_byte_uniformity_test() -> None:
    qc = build_n_qubit_qrng(4)
    bitstrings, _ = sample_ideal(qc, shots=2048, seed=11)
    stats = byte_uniformity_test(bitstrings, num_qubits=4)
    assert stats["num_bins"] == 16
    assert sum(stats["counts"]) == 2048
    assert stats["passed"]
