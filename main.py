"""End-to-end pipeline for Project 11: True Quantum Random Number Generator & Statistical Tester.

Runs all 7 sequential build stages from the internship handbook:
1. Classical PRNG baseline (Python ``random`` module)
2. 1-qubit quantum coin-flip circuit diagram
3. Scaled n-qubit parallel Hadamard register (default: 8 qubits = 1 byte/shot)
4. Ideal quantum sampling via Qiskit v2 StatevectorSampler (chronological memory)
5. Statistical audit suite (Shannon Entropy, Chi-Square, Wald-Wolfowitz Runs)
   plus an alternating-string sanity check demonstrating why both tests are required
6. Noisy QPU simulation (asymmetric readout error) + Von Neumann debiasing recovery
7. Practical utility API (rejection-sampled bounded integers & cryptographic hex keys)
   plus diagnostic plots and JSON summary export in ``outputs/``
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from post_processor import QRNGUtility, compute_extraction_stats, von_neumann_extract
from qrng_circuit import (
    build_n_qubit_qrng,
    build_noisy_model,
    build_single_qubit_qrng,
    sample_ideal,
    sample_noisy,
    save_shot_log,
)
from stats_validator import (
    AuditResult,
    audit_bitstream,
    byte_uniformity_test,
    format_audit_table,
    generate_classical_prng_bitstream,
)


def plot_statistical_audit(
    results: list[AuditResult],
    die_counts: dict[int, int],
    extraction_stats: dict[str, float],
    output_path: Path,
) -> Path:
    """Create a 4-panel dashboard comparing randomness sources and utility outputs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Project 11: Quantum Random Number Generator (QRNG) — Statistical Audit Dashboard",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    labels = [r.source_name for r in results]
    x = np.arange(len(labels))
    bar_colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"]

    # Panel 1: 0/1 Bit Balance
    ax = axes[0, 0]
    pct_0 = [r.pct_0 for r in results]
    pct_1 = [r.pct_1 for r in results]
    width = 0.36
    ax.bar(x - width / 2, pct_0, width, label="% of 0s", color="#2b6cb0")
    ax.bar(x + width / 2, pct_1, width, label="% of 1s", color="#ed8936")
    ax.axhline(50.0, color="black", linestyle="--", linewidth=1, label="Ideal 50%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(38, 62)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("1. Observed 0 / 1 Bit Balance")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Shannon Entropy
    ax = axes[0, 1]
    entropies = [r.entropy for r in results]
    bars = ax.bar(x, entropies, color=bar_colors[: len(results)], width=0.55)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="Ideal 1.0000")
    for bar, val in zip(bars, entropies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0004,
            f"{val:.5f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    min_e = min(entropies)
    ax.set_ylim(min(0.985, min_e - 0.004), 1.0025)
    ax.set_ylabel("Shannon Entropy (bits/bit)")
    ax.set_title("2. Information Density (Shannon Entropy)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Hypothesis Test p-values (log scale)
    ax = axes[1, 0]
    raw_chi2_p = [r.chi2_p_value for r in results]
    raw_runs_p = [r.runs_p_value for r in results]
    chi2_p = [max(p, 1e-12) for p in raw_chi2_p]
    runs_p = [max(p, 1e-12) for p in raw_runs_p]
    bars_c = ax.bar(x - width / 2, chi2_p, width, label="Chi-Square p-value", color="#38a169")
    bars_r = ax.bar(x + width / 2, runs_p, width, label="Runs Test p-value", color="#805ad5")
    ax.axhline(0.05, color="#e53e3e", linestyle="--", linewidth=1.3, label="α = 0.05 threshold")
    for bar, p in zip(bars_c, raw_chi2_p):
        if p < 1e-12:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                3e-12,
                f"FAIL\n{p:.0e}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#c53030",
                fontweight="bold",
            )
    for bar, p in zip(bars_r, raw_runs_p):
        if p < 1e-12:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                3e-12,
                f"FAIL\n{p:.0e}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#c53030",
                fontweight="bold",
            )
    ax.set_yscale("log")
    ax.set_ylim(1e-12, 2.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("p-value (log scale)")
    ax.set_title("3. Uniformity & Independence Hypothesis Tests")
    ax.legend(fontsize=8, loc="center right")
    ax.grid(axis="y", which="both", alpha=0.3)

    # Panel 4: Rejection-sampled Quantum Die Rolls (1-6)
    ax = axes[1, 1]
    sides = list(range(1, 7))
    counts = [die_counts.get(s, 0) for s in sides]
    total_rolls = sum(counts)
    expected_roll = total_rolls / 6.0
    ax.bar(sides, counts, color="#3182ce", width=0.6, edgecolor="white")
    ax.axhline(expected_roll, color="black", linestyle="--", linewidth=1, label=f"Expected ({expected_roll:.1f})")
    ax.set_xticks(sides)
    ax.set_xlabel("Die Face (1–6)")
    ax.set_ylabel("Observed Count")
    ax.set_title(
        f"4. Rejection-Sampled Quantum Die ({total_rolls} Rolls)\n"
        f"Von Neumann Retention: {extraction_stats['empirical_retention_pct']:.1f}% "
        f"(Theory: {extraction_stats['theoretical_retention_pct']:.1f}%)"
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_byte_distribution(
    ideal_byte_stats: dict,
    noisy_byte_stats: dict,
    output_path: Path,
) -> Path:
    """Plot 8-qubit byte outcome distributions (0..255) for ideal vs. noisy QPU."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bins = np.arange(ideal_byte_stats["num_bins"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    fig.suptitle(
        "8-Qubit Register Output Distribution (256 Possible Byte Values, Normalized Frequency)",
        fontsize=13,
        fontweight="bold",
    )

    panels = [
        (axes[0], ideal_byte_stats, "Ideal StatevectorSampler", "#2f855a"),
        (axes[1], noisy_byte_stats, "Raw Noisy AerSimulator (10% 1→0 Readout Bias)", "#c53030"),
    ]
    for ax, stats, title, color in panels:
        total = stats["total_shots"]
        freqs = 100.0 * np.asarray(stats["counts"], dtype=float) / total
        expected_freq = 100.0 / stats["num_bins"]
        ax.bar(bins, freqs, color=color, width=1.0, alpha=0.85)
        ax.axhline(
            expected_freq,
            color="black",
            linestyle="--",
            linewidth=1.1,
            label=f"Uniform Expected ({expected_freq:.2f}%)",
        )
        p_str = f"{stats['chi2_p_value']:.2e}" if stats["chi2_p_value"] < 1e-4 else f"{stats['chi2_p_value']:.4f}"
        ax.set_title(
            f"{title} ({total:,} shots)\nChi2 p-val = {p_str} ({'PASS' if stats['passed'] else 'FAIL'})",
            fontsize=10,
        )
        ax.set_xlabel("Byte Value (0–255)")
        ax.set_xlim(-1, 256)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Observed Frequency per Byte (%)")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_pipeline(
    num_qubits: int = 8,
    ideal_shots: int = 2048,
    noisy_shots: int = 8192,
    readout_bias: float = 0.10,
    seed: int = 42,
    output_dir: Path = Path("outputs"),
) -> dict:
    """Execute the full Project 11 pipeline and save plots & JSON summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("PROJECT 11: TRUE QUANTUM RANDOM NUMBER GENERATOR (QRNG) & STATISTICAL TESTER")
    print("=" * 78)

    # Stage 1: Classical PRNG Baseline
    ideal_total_bits = ideal_shots * num_qubits
    print(f"\n[Stage 1] Classical PRNG Baseline ({ideal_total_bits:,} bits via random.random)")
    prng_bits = generate_classical_prng_bitstream(ideal_total_bits, seed=seed)
    print(f"  Sample (first 48 bits): {prng_bits[:48]}")

    # Stage 2: 1-Qubit Quantum Coin-Flip Circuit
    print("\n[Stage 2] 1-Qubit Quantum Coin-Flip Circuit")
    coin_qc = build_single_qubit_qrng()
    print(coin_qc.draw(output="text"))

    # Stage 3: Scaled n-Qubit Parallel Register
    print(f"\n[Stage 3] Scaled {num_qubits}-Qubit Parallel Hadamard Register (1 shot = {num_qubits} bits)")
    n_qc = build_n_qubit_qrng(num_qubits=num_qubits)
    print(n_qc.draw(output="text"))

    # Stage 4: Ideal Quantum Sampling (Qiskit v2 StatevectorSampler)
    print(f"\n[Stage 4] Ideal Quantum Sampling ({ideal_shots:,} shots × {num_qubits} qubits = {ideal_total_bits:,} bits)")
    ideal_bitstrings, ideal_bits = sample_ideal(n_qc, shots=ideal_shots, seed=seed)
    ideal_log_path = save_shot_log(
        ideal_bitstrings,
        output_dir / "ideal_shot_log.json",
        metadata={"backend": "StatevectorSampler", "num_qubits": num_qubits, "seed": seed},
    )
    print(f"  Saved chronological shot log -> {ideal_log_path}")
    print(f"  Sample (first 6 shots): {ideal_bitstrings[:6]}")

    # Stage 5: Statistical Audit (Classical vs. Ideal Quantum + Alternating Sanity Check)
    print("\n[Stage 5] Statistical Randomness Validation Suite")
    res_ideal = audit_bitstream("Ideal Quantum Simulator", ideal_bits)
    res_prng = audit_bitstream("Classical PRNG (random)", prng_bits)

    alternating = "01" * (ideal_total_bits // 2)
    res_alt = audit_bitstream("Alternating 0101... (Trap)", alternating)
    print(
        f"  Sanity check — Alternating 0101...: "
        f"Chi2 p={res_alt.chi2_p_value:.4f}, Runs p={res_alt.runs_p_value:.2e} -> {res_alt.verdict}"
    )

    # Stage 6: Noisy QPU Simulation & Von Neumann Debiasing
    # Budget ~4x raw bits so the debiased stream matches ideal_total_bits.
    noisy_total_bits = noisy_shots * num_qubits
    print(
        f"\n[Stage 6] Noisy QPU Simulation ({noisy_shots:,} shots = {noisy_total_bits:,} raw bits; "
        f"asymmetric readout 1→0 error = {readout_bias * 100:.1f}%)"
    )
    noise_model = build_noisy_model(p_readout_1_to_0=readout_bias, p_readout_0_to_1=0.0)
    noisy_bitstrings, noisy_bits = sample_noisy(
        n_qc, shots=noisy_shots, noise_model=noise_model, seed=seed
    )
    noisy_log_path = save_shot_log(
        noisy_bitstrings,
        output_dir / "noisy_shot_log.json",
        metadata={
            "backend": "AerSimulator",
            "num_qubits": num_qubits,
            "p_readout_1_to_0": readout_bias,
            "seed": seed,
        },
    )
    print(f"  Saved noisy shot log -> {noisy_log_path}")

    debiased_bits = von_neumann_extract(noisy_bits)
    extraction_stats = compute_extraction_stats(noisy_bits, debiased_bits)
    print(
        f"  Von Neumann extracted {int(extraction_stats['extracted_bits']):,} clean bits "
        f"from {int(extraction_stats['raw_bits']):,} raw bits "
        f"({extraction_stats['empirical_retention_pct']:.2f}% retention vs. "
        f"{extraction_stats['theoretical_retention_pct']:.2f}% theoretical; "
        f"recommended raw multiplier ≈ {extraction_stats['recommended_raw_multiplier']:.2f}x)"
    )

    res_noisy = audit_bitstream("Raw Noisy QPU Simulation", noisy_bits)
    res_debiased = audit_bitstream("Post-Processed QPU (Von Neumann)", debiased_bits)

    all_results = [res_ideal, res_prng, res_noisy, res_debiased]
    print("\n" + format_audit_table(all_results))

    # Multi-bit byte uniformity audit (when num_qubits == 8 or any n)
    ideal_byte_stats = byte_uniformity_test(ideal_bitstrings, num_qubits=num_qubits)
    noisy_byte_stats = byte_uniformity_test(noisy_bitstrings, num_qubits=num_qubits)
    print(
        f"\n  {num_qubits}-bit Bin Uniformity ({ideal_byte_stats['num_bins']} bins): "
        f"Ideal p={ideal_byte_stats['chi2_p_value']:.4f} ({'PASS' if ideal_byte_stats['passed'] else 'FAIL'}) | "
        f"Noisy p={noisy_byte_stats['chi2_p_value']:.2e} ({'PASS' if noisy_byte_stats['passed'] else 'FAIL'})"
    )

    # Stage 7: Unbiased Integer & Cryptographic Hex Token Utility API
    print("\n[Stage 7] Unbiased Utility API (Von Neumann-Debiased Entropy Pool)")

    def _refill(needed: int) -> str:
        raw_shots_needed = max(256, int(np.ceil((needed * 4.5) / num_qubits)))
        _, fresh_raw = sample_noisy(n_qc, shots=raw_shots_needed, noise_model=noise_model)
        return von_neumann_extract(fresh_raw)

    qrng_util = QRNGUtility(debiased_bits, refill_fn=_refill)
    hex_128 = qrng_util.get_hex_token(num_bytes=16)
    hex_256 = qrng_util.get_hex_token(num_bytes=32)
    bounded_samples = [qrng_util.get_bounded_int(1, 100) for _ in range(10)]
    num_rolls = 600
    die_rolls = [qrng_util.roll_die(6) for _ in range(num_rolls)]
    die_counts = dict(sorted(Counter(die_rolls).items()))

    print(f"  128-bit Hex Token : {hex_128}")
    print(f"  256-bit Hex Key   : {hex_256}")
    print(f"  Bounded [1, 100]  : {bounded_samples}")
    print(f"  6-Sided Die ({num_rolls} rolls, rejection sampling): {die_counts}")
    print(f"  Total candidates rejected (avoiding modulo bias): {qrng_util.total_rejections}")

    # Save diagnostic visualizations & JSON report
    audit_plot = plot_statistical_audit(
        all_results, die_counts, extraction_stats, output_dir / "qrng_statistical_audit.png"
    )
    byte_plot = plot_byte_distribution(
        ideal_byte_stats, noisy_byte_stats, output_dir / "qrng_byte_distribution.png"
    )
    print(f"\nSaved audit dashboard   -> {audit_plot}")
    print(f"Saved byte distribution -> {byte_plot}")

    summary = {
        "config": {
            "num_qubits": num_qubits,
            "ideal_shots": ideal_shots,
            "noisy_shots": noisy_shots,
            "readout_bias_1_to_0": readout_bias,
            "seed": seed,
        },
        "audit_results": [r.to_dict() for r in all_results],
        "alternating_trap_check": res_alt.to_dict(),
        "extraction_stats": extraction_stats,
        "byte_uniformity": {
            "ideal_chi2_p_value": ideal_byte_stats["chi2_p_value"],
            "ideal_passed": ideal_byte_stats["passed"],
            "noisy_chi2_p_value": noisy_byte_stats["chi2_p_value"],
            "noisy_passed": noisy_byte_stats["passed"],
        },
        "utility_demo": {
            "hex_token_128bit": hex_128,
            "hex_key_256bit": hex_256,
            "bounded_ints_1_to_100": bounded_samples,
            "die_rolls_600": {str(k): v for k, v in die_counts.items()},
            "total_rejections": qrng_util.total_rejections,
        },
    }
    summary_path = output_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON summary      -> {summary_path}")
    print("=" * 78)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project 11: True Quantum Random Number Generator (QRNG) & Statistical Tester"
    )
    parser.add_argument("--qubits", type=int, default=8, help="Parallel Hadamard register width (default: 8)")
    parser.add_argument("--ideal-shots", type=int, default=2048, help="Shots for ideal StatevectorSampler (default: 2048)")
    parser.add_argument("--noisy-shots", type=int, default=8192, help="Shots for noisy AerSimulator (default: 8192)")
    parser.add_argument("--readout-bias", type=float, default=0.10, help="Asymmetric 1->0 readout error probability (default: 0.10)")
    parser.add_argument("--seed", type=int, default=42, help="Reproducibility seed for local simulators (default: 42)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for saved plots and reports")
    args = parser.parse_args()

    run_pipeline(
        num_qubits=args.qubits,
        ideal_shots=args.ideal_shots,
        noisy_shots=args.noisy_shots,
        readout_bias=args.readout_bias,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
