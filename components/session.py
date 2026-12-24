"""Session-state management and reusable analytics helpers for Quantum Randomness Lab.

Reuses existing modules directly:
- qrng_circuit.py
- stats_validator.py
- post_processor.py
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np

from post_processor import compute_extraction_stats, von_neumann_extract
from qrng_circuit import (
    build_n_qubit_qrng,
    build_noisy_model,
    build_single_qubit_qrng,
    sample_ideal,
    sample_noisy,
)
from stats_validator import (
    audit_bitstream,
    byte_uniformity_test,
    chi_square_uniformity,
    generate_classical_prng_bitstream,
    shannon_entropy,
    wald_wolfowitz_runs_test,
)

# Minimum sample thresholds for asymptotic validity of hypothesis tests
MIN_SAMPLE_BITS = 20
MIN_EXPECTED_BIN_COUNT = 5.0

SOURCE_IDEAL = "Ideal Simulator"
SOURCE_NOISY = "Noisy Simulator"
SOURCE_PRNG = "Classical PRNG"
SOURCE_EXTRACTED = "Extracted Output"

ALL_SOURCE_KEYS = [
    ("ideal", SOURCE_IDEAL),
    ("noisy", SOURCE_NOISY),
    ("prng", SOURCE_PRNG),
    ("extracted", SOURCE_EXTRACTED),
]


def default_session_state() -> dict[str, Any]:
    """Return a clean initial state dictionary for Quantum Randomness Lab."""
    return {
        "ideal_result": None,       # dict with bitstream, bitstrings, config, timestamp, elapsed_s, circuit_text
        "noisy_result": None,       # dict with bitstream, bitstrings, config, timestamp, elapsed_s, circuit_text
        "prng_result": None,        # dict with bitstream, config, timestamp, elapsed_s
        "extracted_result": None,   # dict with bitstream, raw_source_key, stats, pair_counts, timestamp
        "active_source": None,      # "ideal" | "noisy" | "prng" | "extracted" | None
        "alpha": 0.05,
        "config": {
            "num_qubits": 8,
            "shots": 2048,
            "seed": None,
            "p_1_to_0": 0.10,
            "p_0_to_1": 0.00,
            "use_thermal": True,
            "t1_us": 50.0,
            "t2_us": 70.0,
            "gate_time_ns": 50.0,
        },
        "history": [],              # Recent generation events (most recent last)
        "benchmark_data": None,     # dict populated by Run All Benchmarks
        "flash_message": None,      # (level, message) preserved across st.rerun()
        "extracted_cursor": 0,      # Read cursor into extracted bitstream for Integer & Hex generator
        "rng_output": {
            "last_int": None,
            "last_int_range": None,
            "last_int_bits": 0,
            "last_int_rejected": 0,
            "last_hex": None,
            "last_hex_bytes": 0,
            "last_hex_bits": 0,
        },
        "prng_comparison_cache": None,
        "utility_log": {
            "integers": [],
            "tokens": [],           # Excluded from general exports unless explicitly opted in
            "dice_rolls": [],
            "dice_sides": 6,
            "last_source": None,
            "last_consumed_bits": 0,
            "last_rejected": 0,
            "last_remaining_bits": 0,
        },
        "stats_cache": {},          # Optional cache keyed by (source_key, len, alpha)
    }


def init_session_state(state: Any) -> None:
    """Populate missing keys in ``st.session_state`` (or a dict-like test state)."""
    defaults = default_session_state()
    for key, value in defaults.items():
        if key not in state:
            state[key] = value


def reset_session_state(state: Any) -> None:
    """Reset all generated data and benchmark results back to defaults."""
    defaults = default_session_state()
    for key, value in defaults.items():
        state[key] = value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_source_record(state: Any, source_key: str) -> dict[str, Any] | None:
    """Return the stored record dict for a logical source key."""
    mapping = {
        "ideal": "ideal_result",
        "noisy": "noisy_result",
        "prng": "prng_result",
        "extracted": "extracted_result",
    }
    state_key = mapping.get(source_key)
    if state_key is None:
        return None
    return state.get(state_key)


def get_available_sources(state: Any) -> list[tuple[str, str]]:
    """Return ``[(source_key, label), ...]`` for all currently populated bitstreams."""
    return [(k, label) for k, label in ALL_SOURCE_KEYS if get_source_record(state, k) is not None]


def record_history_event(state: Any, source_label: str, num_bits: int, details: str) -> None:
    """Append a generation event to recent history (capped at 15 entries)."""
    history = list(state.get("history", []))
    history.append(
        {
            "timestamp": _utc_now(),
            "source": source_label,
            "bits": num_bits,
            "details": details,
        }
    )
    state["history"] = history[-15:]


def run_ideal_generation(
    num_qubits: int = 8,
    shots: int = 2048,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build and execute an ideal QRNG circuit via existing ``qrng_circuit`` functions."""
    qc = build_single_qubit_qrng() if num_qubits == 1 else build_n_qubit_qrng(num_qubits)
    t0 = time.perf_counter()
    bitstrings, bitstream = sample_ideal(qc, shots=shots, seed=seed)
    elapsed_s = time.perf_counter() - t0
    return {
        "source_key": "ideal",
        "source_label": SOURCE_IDEAL,
        "bitstrings": bitstrings,
        "bitstream": bitstream,
        "circuit_text": str(qc.draw(output="text")),
        "elapsed_s": elapsed_s,
        "timestamp": _utc_now(),
        "config": {
            "mode": "Ideal Simulator (StatevectorSampler)",
            "num_qubits": num_qubits,
            "shots": shots,
            "total_bits": len(bitstream),
            "seed": seed,
            "chronological_memory": True,
        },
    }


def run_noisy_generation(
    num_qubits: int = 8,
    shots: int = 8192,
    p_1_to_0: float = 0.10,
    p_0_to_1: float = 0.00,
    use_thermal: bool = True,
    t1_us: float = 50.0,
    t2_us: float = 70.0,
    gate_time_ns: float = 50.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build and execute a noisy AerSimulator QRNG circuit with ReadoutError (+ optional T1/T2)."""
    qc = build_single_qubit_qrng() if num_qubits == 1 else build_n_qubit_qrng(num_qubits)
    noise_model = build_noisy_model(
        p_readout_1_to_0=p_1_to_0,
        p_readout_0_to_1=p_0_to_1,
        t1_us=t1_us if use_thermal else None,
        t2_us=t2_us if use_thermal else None,
        gate_time_ns=gate_time_ns,
    )
    t0 = time.perf_counter()
    bitstrings, bitstream = sample_noisy(qc, shots=shots, noise_model=noise_model, seed=seed)
    elapsed_s = time.perf_counter() - t0
    return {
        "source_key": "noisy",
        "source_label": SOURCE_NOISY,
        "bitstrings": bitstrings,
        "bitstream": bitstream,
        "circuit_text": str(qc.draw(output="text")),
        "elapsed_s": elapsed_s,
        "timestamp": _utc_now(),
        "config": {
            "mode": "Noisy Simulator (AerSimulator)",
            "num_qubits": num_qubits,
            "shots": shots,
            "total_bits": len(bitstream),
            "p_readout_1_to_0": p_1_to_0,
            "p_readout_0_to_1": p_0_to_1,
            "thermal_relaxation_enabled": use_thermal,
            "t1_us": t1_us if use_thermal else None,
            "t2_us": t2_us if use_thermal else None,
            "gate_time_ns": gate_time_ns if use_thermal else None,
            "seed": seed,
            "chronological_memory": True,
        },
    }


def run_prng_generation(num_bits: int, seed: int | None = None) -> dict[str, Any]:
    """Generate a classical PRNG baseline bitstream using ``stats_validator``."""
    t0 = time.perf_counter()
    bitstream = generate_classical_prng_bitstream(num_bits, seed=seed)
    elapsed_s = time.perf_counter() - t0
    return {
        "source_key": "prng",
        "source_label": SOURCE_PRNG,
        "bitstrings": None,
        "bitstream": bitstream,
        "elapsed_s": elapsed_s,
        "timestamp": _utc_now(),
        "config": {
            "mode": "Classical PRNG (Python random / Mersenne Twister)",
            "total_bits": len(bitstream),
            "seed": seed,
        },
    }


def count_von_neumann_pairs(raw_bitstream: str) -> dict[str, int]:
    """Count exact non-overlapping pair outcomes for Von Neumann extraction."""
    if not raw_bitstream:
        return {"00": 0, "01": 0, "10": 0, "11": 0, "trailing_bit": 0, "discarded_pairs": 0, "total_pairs": 0}
    invalid = set(raw_bitstream) - {"0", "1"}
    if invalid:
        raise ValueError(f"raw_bitstream contains invalid characters: {sorted(invalid)}")

    limit = len(raw_bitstream) - (len(raw_bitstream) % 2)
    counts = {"00": 0, "01": 0, "10": 0, "11": 0}
    for i in range(0, limit, 2):
        pair = raw_bitstream[i : i + 2]
        counts[pair] += 1
    total_pairs = limit // 2
    discarded_pairs = counts["00"] + counts["11"]
    return {
        **counts,
        "trailing_bit": len(raw_bitstream) % 2,
        "total_pairs": total_pairs,
        "discarded_pairs": discarded_pairs,
    }


def run_von_neumann(raw_record: dict[str, Any], raw_source_key: str) -> dict[str, Any]:
    """Apply Von Neumann extraction via ``post_processor`` and return structured stats."""
    raw_bits = raw_record["bitstream"]
    t0 = time.perf_counter()
    extracted_bits = von_neumann_extract(raw_bits)
    elapsed_s = time.perf_counter() - t0
    pair_counts = count_von_neumann_pairs(raw_bits)
    stats = compute_extraction_stats(raw_bits, extracted_bits) if raw_bits else {}
    return {
        "source_key": "extracted",
        "source_label": SOURCE_EXTRACTED,
        "raw_source_key": raw_source_key,
        "raw_source_label": raw_record.get("source_label", raw_source_key),
        "raw_bitstream": raw_bits,
        "bitstream": extracted_bits,
        "bitstrings": None,
        "pair_counts": pair_counts,
        "stats": stats,
        "elapsed_s": elapsed_s,
        "timestamp": _utc_now(),
        "config": {
            "mode": "Von Neumann Extracted Output",
            "raw_source": raw_record.get("source_label", raw_source_key),
            "raw_bits": len(raw_bits),
            "extracted_bits": len(extracted_bits),
        },
    }


def set_flash(state: Any, level: str, message: str) -> None:
    """Queue a one-shot status banner to display after ``st.rerun()``."""
    state["flash_message"] = (level, message)


def pop_flash(state: Any) -> tuple[str, str] | None:
    """Consume and return any queued flash message."""
    msg = state.get("flash_message")
    if msg is not None:
        state["flash_message"] = None
    return msg


def assess_shannon_entropy(entropy: float, n_bits: int) -> tuple[str, str]:
    """Return a qualitative entropy assessment kept separate from hypothesis test verdicts."""
    if n_bits < MIN_SAMPLE_BITS:
        return "Inconclusive", f"Sample size ({n_bits} bits) is below {MIN_SAMPLE_BITS} bits."
    if entropy >= 0.999:
        return "Very High", "H ≥ 0.999 bits/bit (near-maximal binary balance density)."
    if entropy >= 0.995:
        return "High", "0.995 ≤ H < 0.999 bits/bit (minor finite-sample or slight bias deviation)."
    if entropy >= 0.950:
        return "Moderate", "0.950 ≤ H < 0.995 bits/bit (noticeable 0/1 frequency imbalance)."
    return "Low", "H < 0.950 bits/bit (strong bias or single-valued sequence)."


def compute_equal_sample_histograms(
    ideal_rec: dict[str, Any],
    noisy_rec: dict[str, Any],
) -> dict[str, Any]:
    """Build equal-sample-size histograms with identical bins and normalization."""
    ideal_bs = ideal_rec.get("bitstrings")
    noisy_bs = noisy_rec.get("bitstrings")
    ideal_nq = int(ideal_rec.get("config", {}).get("num_qubits", 8))
    noisy_nq = int(noisy_rec.get("config", {}).get("num_qubits", 8))

    if ideal_bs and noisy_bs and ideal_nq == noisy_nq and ideal_nq <= 8:
        width = ideal_nq
        n_common = min(len(ideal_bs), len(noisy_bs))
        ideal_sub = ideal_bs[:n_common]
        noisy_sub = noisy_bs[:n_common]
        ideal_counts = make_chunks_for_byte_hist(ideal_sub, "".join(ideal_sub), width=width)
        noisy_counts = make_chunks_for_byte_hist(noisy_sub, "".join(noisy_sub), width=width)
        was_trimmed = len(ideal_bs) != len(noisy_bs)
    else:
        width = min(ideal_nq, noisy_nq, 8)
        n_ideal_chunks = len(ideal_rec["bitstream"]) // width
        n_noisy_chunks = len(noisy_rec["bitstream"]) // width
        n_common = min(n_ideal_chunks, n_noisy_chunks)
        n_bits = n_common * width
        ideal_counts = make_chunks_for_byte_hist(None, ideal_rec["bitstream"][:n_bits], width=width)
        noisy_counts = make_chunks_for_byte_hist(None, noisy_rec["bitstream"][:n_bits], width=width)
        was_trimmed = (n_ideal_chunks != n_noisy_chunks) or (ideal_nq != noisy_nq)

    num_bins = 1 << width
    if n_common > 0:
        ideal_max = float(100.0 * ideal_counts.max() / n_common)
        noisy_max = float(100.0 * noisy_counts.max() / n_common)
    else:
        ideal_max = noisy_max = 0.0
    expected_pct = 100.0 / num_bins
    y_max = max(ideal_max, noisy_max, expected_pct) * 1.24

    return {
        "width": width,
        "num_bins": num_bins,
        "sample_size": n_common,
        "total_bits": n_common * width,
        "was_trimmed": was_trimmed,
        "ideal_counts": ideal_counts,
        "noisy_counts": noisy_counts,
        "y_max": y_max,
    }


def evaluate_statistical_tests(
    source_name: str,
    bitstream: str,
    alpha: float = 0.05,
    bitstrings: list[str] | None = None,
    num_qubits: int | None = None,
) -> dict[str, Any]:
    """Run all statistical checks with careful handling of edge & INCONCLUSIVE cases.

    Wraps ``stats_validator.py`` directly without duplicating its math.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")

    if not bitstream:
        return {
            "source_name": source_name,
            "valid": False,
            "error": "Bitstream is empty. Generate or select a non-empty binary sequence.",
            "overall_verdict": "INCONCLUSIVE",
            "tests": [],
        }

    invalid = set(bitstream) - {"0", "1"}
    if invalid:
        return {
            "source_name": source_name,
            "valid": False,
            "error": f"Bitstream contains invalid characters: {sorted(invalid)}",
            "overall_verdict": "INCONCLUSIVE",
            "tests": [],
        }

    n = len(bitstream)
    c0 = bitstream.count("0")
    c1 = n - c0
    pct_0 = 100.0 * c0 / n
    pct_1 = 100.0 * c1 / n
    entropy = shannon_entropy(bitstream)
    chi2_stat, chi2_p = chi_square_uniformity(bitstream)
    runs_count, runs_expected, runs_z, runs_p = wald_wolfowitz_runs_test(bitstream)

    tests: list[dict[str, Any]] = []

    # 1. Shannon Entropy (kept strictly separate from hypothesis test PASS/FAIL verdict)
    ent_assessment, ent_note = assess_shannon_entropy(entropy, n)
    tests.append(
        {
            "name": "Shannon Entropy",
            "statistic_label": "H (bits/bit)",
            "statistic": entropy,
            "p_value": None,
            "status": ent_assessment,
            "explanation": ent_note,
        }
    )

    # 2. Pearson Chi-Square Test
    if n < MIN_SAMPLE_BITS or (n / 2.0) < MIN_EXPECTED_BIN_COUNT:
        chi_status = "INCONCLUSIVE"
        chi_note = f"Expected count ({n / 2.0:.1f}) or sample size ({n}) is too small for reliable χ² inference."
    else:
        chi_status = "PASS" if chi2_p > alpha else "FAIL"
        chi_note = (
            f"Consistent with a 50/50 split at α={alpha:g}."
            if chi_status == "PASS"
            else f"Significant deviation from 50/50 frequency uniformity (p ≤ {alpha:g})."
        )
    tests.append(
        {
            "name": "Pearson Chi-Square Test",
            "statistic_label": "χ²",
            "statistic": chi2_stat,
            "p_value": chi2_p,
            "status": chi_status,
            "explanation": chi_note,
        }
    )

    # 3. Wald-Wolfowitz Runs Test
    if n < MIN_SAMPLE_BITS:
        runs_status = "INCONCLUSIVE"
        runs_note = f"Normal approximation for Runs Test requires at least {MIN_SAMPLE_BITS} bits (got {n})."
        runs_p_out: float | None = None
        runs_z_out: float | None = None
    elif c0 == 0 or c1 == 0:
        runs_status = "INCONCLUSIVE"
        runs_note = "Single-valued bitstream: runs test variance is zero/degenerate (no transitions exist)."
        runs_p_out = None
        runs_z_out = None
    else:
        runs_status = "PASS" if runs_p > alpha else "FAIL"
        runs_p_out = runs_p
        runs_z_out = runs_z
        runs_note = (
            f"Observed {runs_count:,} runs vs. {runs_expected:,.1f} expected; consistent with independence at α={alpha:g}."
            if runs_status == "PASS"
            else f"Observed {runs_count:,} runs vs. {runs_expected:,.1f} expected; sequential correlation/periodicity detected."
        )
    tests.append(
        {
            "name": "Wald–Wolfowitz Runs Test",
            "statistic_label": "Z",
            "statistic": runs_z_out if runs_z_out is not None else float("nan"),
            "p_value": runs_p_out,
            "status": runs_status,
            "explanation": runs_note,
        }
    )

    # 4. Byte / Multi-Bit Uniformity Test (when shot bitstrings or multiples of 8 bits exist)
    byte_stats: dict[str, Any] | None = None
    if bitstrings and num_qubits and num_qubits >= 1:
        byte_stats = byte_uniformity_test(bitstrings, num_qubits=num_qubits, alpha=alpha)
        exp_bin = byte_stats["expected_per_bin"]
        if exp_bin < MIN_EXPECTED_BIN_COUNT:
            byte_status = "INCONCLUSIVE"
            byte_note = (
                f"Expected {exp_bin:.2f} shots/bin across {byte_stats['num_bins']} bins (< {MIN_EXPECTED_BIN_COUNT:.0f}); "
                "increase shots for asymptotic χ² validity."
            )
        else:
            byte_status = "PASS" if byte_stats["passed"] else "FAIL"
            byte_note = (
                f"Uniform across {byte_stats['num_bins']} {num_qubits}-bit outcomes at α={alpha:g}."
                if byte_status == "PASS"
                else f"Non-uniform distribution across {byte_stats['num_bins']} {num_qubits}-bit outcomes."
            )
        tests.append(
            {
                "name": f"{num_qubits}-Bit Bin Uniformity Test",
                "statistic_label": "χ²",
                "statistic": byte_stats["chi2_stat"],
                "p_value": byte_stats["chi2_p_value"],
                "status": byte_status,
                "explanation": byte_note,
            }
        )
    elif n >= 8:
        # Chunk non-shot streams (PRNG / extracted) into 8-bit bytes
        n_bytes = n // 8
        chunked = [bitstream[i * 8 : (i + 1) * 8] for i in range(n_bytes)]
        byte_stats = byte_uniformity_test(chunked, num_qubits=8, alpha=alpha)
        exp_bin = byte_stats["expected_per_bin"]
        if exp_bin < MIN_EXPECTED_BIN_COUNT:
            byte_status = "INCONCLUSIVE"
            byte_note = (
                f"Only {n_bytes:,} bytes ({exp_bin:.2f} expected/bin < {MIN_EXPECTED_BIN_COUNT:.0f}); "
                "need ≥ 1,280 bytes (10,240 bits) for reliable 256-bin χ² test."
            )
        else:
            byte_status = "PASS" if byte_stats["passed"] else "FAIL"
            byte_note = (
                f"Uniform across 256 byte values ({n_bytes:,} bytes) at α={alpha:g}."
                if byte_status == "PASS"
                else f"Non-uniform distribution across 256 byte values ({n_bytes:,} bytes)."
            )
        tests.append(
            {
                "name": "Byte Uniformity Test (8-bit)",
                "statistic_label": "χ²",
                "statistic": byte_stats["chi2_stat"],
                "p_value": byte_stats["chi2_p_value"],
                "status": byte_status,
                "explanation": byte_note,
            }
        )
    else:
        tests.append(
            {
                "name": "Byte Uniformity Test (8-bit)",
                "statistic_label": "χ²",
                "statistic": float("nan"),
                "p_value": None,
                "status": "INCONCLUSIVE",
                "explanation": "Fewer than 8 bits available; cannot form a single 8-bit byte.",
            }
        )

    # Overall verdict derived strictly from the core bitstream tests
    core_statuses = [chi_status, runs_status]
    if "FAIL" in core_statuses:
        overall = "FAIL"
    elif "INCONCLUSIVE" in core_statuses:
        overall = "INCONCLUSIVE"
    else:
        overall = "PASS"

    audit_obj = audit_bitstream(source_name, bitstream, alpha=alpha)
    return {
        "source_name": source_name,
        "valid": True,
        "error": None,
        "length": n,
        "count_0": c0,
        "count_1": c1,
        "pct_0": pct_0,
        "pct_1": pct_1,
        "entropy": entropy,
        "chi2_stat": chi2_stat,
        "chi2_p_value": chi2_p,
        "runs_count": runs_count,
        "runs_expected": runs_expected,
        "runs_z_stat": runs_z if math.isfinite(runs_z) else None,
        "runs_p_value": runs_p_out,
        "alpha": alpha,
        "entropy_assessment": ent_assessment,
        "entropy_note": ent_note,
        "overall_verdict": overall,
        "audit_result": audit_obj,
        "byte_stats": byte_stats,
        "tests": tests,
    }


def compute_theoretical_bias_overhead(raw_config: dict[str, Any] | None) -> dict[str, float]:
    """Compute theoretical Von Neumann retention & overhead from configured readout bias.

    For an ideal Hadamard superposition P(0)=P(1)=0.5 followed by asymmetric
    readout error probabilities P(0|1) and P(1|0):
        p0 = 0.5 * (1 - p_0_to_1) + 0.5 * p_1_to_0
        p1 = 1 - p0
        retention_per_raw_bit = p0 * p1
        expected_overhead = 1 / (p0 * p1)
    """
    cfg = raw_config or {}
    p_1_to_0 = float(cfg.get("p_readout_1_to_0", 0.0) or 0.0)
    p_0_to_1 = float(cfg.get("p_readout_0_to_1", 0.0) or 0.0)
    p0 = 0.5 * (1.0 - p_0_to_1) + 0.5 * p_1_to_0
    p1 = 1.0 - p0
    rate = p0 * p1
    return {
        "p0_theoretical": p0,
        "p1_theoretical": p1,
        "retention_pct": 100.0 * rate,
        "expected_overhead": (1.0 / rate) if rate > 0 else float("inf"),
        "has_readout_bias": (p_1_to_0 > 0.0 or p_0_to_1 > 0.0),
    }


def make_chunks_for_byte_hist(bitstrings: list[str] | None, bitstream: str, width: int = 8) -> np.ndarray:
    """Return integer bin counts of length ``2**width`` from shots or chunked bitstream."""
    num_bins = 1 << width
    counts = np.zeros(num_bins, dtype=np.int64)
    if bitstrings and len(bitstrings[0]) == width:
        for bs in bitstrings:
            counts[int(bs, 2)] += 1
        return counts
    n_chunks = len(bitstream) // width
    for i in range(n_chunks):
        counts[int(bitstream[i * width : (i + 1) * width], 2)] += 1
    return counts


def run_all_benchmarks(
    num_qubits: int = 8,
    ideal_shots: int = 2048,
    noisy_shots: int = 8192,
    p_1_to_0: float = 0.10,
    p_0_to_1: float = 0.00,
    seed: int | None = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Generate fresh benchmark datasets for all 4 randomness sources."""
    ideal_bits_target = ideal_shots * num_qubits
    prng_rec = run_prng_generation(ideal_bits_target, seed=seed)
    ideal_rec = run_ideal_generation(num_qubits=num_qubits, shots=ideal_shots, seed=seed)
    noisy_rec = run_noisy_generation(
        num_qubits=num_qubits,
        shots=noisy_shots,
        p_1_to_0=p_1_to_0,
        p_0_to_1=p_0_to_1,
        seed=seed,
    )
    extracted_rec = run_von_neumann(noisy_rec, "noisy")

    audits = [
        audit_bitstream(SOURCE_PRNG, prng_rec["bitstream"], alpha=alpha),
        audit_bitstream(SOURCE_IDEAL, ideal_rec["bitstream"], alpha=alpha),
        audit_bitstream(SOURCE_NOISY, noisy_rec["bitstream"], alpha=alpha),
        audit_bitstream(SOURCE_EXTRACTED, extracted_rec["bitstream"], alpha=alpha),
    ]

    return {
        "timestamp": _utc_now(),
        "config": {
            "num_qubits": num_qubits,
            "ideal_shots": ideal_shots,
            "noisy_shots": noisy_shots,
            "p_readout_1_to_0": p_1_to_0,
            "p_readout_0_to_1": p_0_to_1,
            "seed": seed,
            "alpha": alpha,
        },
        "records": {
            "prng": prng_rec,
            "ideal": ideal_rec,
            "noisy": noisy_rec,
            "extracted": extracted_rec,
        },
        "audits": audits,
        "extraction_stats": extracted_rec["stats"],
    }
