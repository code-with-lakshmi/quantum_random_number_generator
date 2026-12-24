"""Statistical randomness validation suite for Quantum Randomness Lab.

Implements:
- Classical PRNG baseline using Python's ``random`` module (Mersenne Twister)
- Binary Shannon Entropy H (ideal ~1.0000 bit/bit)
- Pearson Chi-Square uniformity test (scipy.stats.chisquare)
- Wald-Wolfowitz Runs test for sequential independence
- Multi-bit (byte) uniformity Chi-Square test across 2^n bins
- Structured AuditResult reporting & comparison table formatting
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import chisquare, norm


@dataclass(frozen=True)
class AuditResult:
    """Structured outcome of auditing a single binary bitstream."""

    source_name: str
    length: int
    count_0: int
    count_1: int
    pct_0: float
    pct_1: float
    entropy: float
    chi2_stat: float
    chi2_p_value: float
    runs_count: int
    runs_expected: float
    runs_z_stat: float
    runs_p_value: float
    alpha: float
    passed: bool
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit result to a JSON-friendly dictionary."""
        return asdict(self)


def generate_classical_prng_bitstream(num_bits: int, seed: int | None = None) -> str:
    """Generate a matched-length classical PRNG bitstream via ``random.random()``."""
    if num_bits < 0:
        raise ValueError(f"num_bits must be >= 0, got {num_bits}")
    rng = random.Random(seed)
    return "".join("0" if rng.random() < 0.5 else "1" for _ in range(num_bits))


def _validate_bitstream(bitstream: str) -> None:
    if not bitstream:
        raise ValueError("bitstream must not be empty")
    invalid = set(bitstream) - {"0", "1"}
    if invalid:
        raise ValueError(f"bitstream contains invalid characters: {sorted(invalid)}")


def shannon_entropy(bitstream: str) -> float:
    """Compute binary Shannon entropy in bits per bit (range [0.0, 1.0])."""
    _validate_bitstream(bitstream)
    n = len(bitstream)
    c0 = bitstream.count("0")
    c1 = n - c0
    entropy = 0.0
    for count in (c0, c1):
        if count > 0:
            p = count / n
            entropy -= p * math.log2(p)
    return entropy


def chi_square_uniformity(bitstream: str) -> tuple[float, float]:
    """Run Pearson Chi-Square goodness-of-fit test against a 50/50 split.

    Returns ``(chi2_statistic, p_value)``.
    """
    _validate_bitstream(bitstream)
    n = len(bitstream)
    c0 = bitstream.count("0")
    c1 = n - c0
    stat, p_val = chisquare(f_obs=[c0, c1], f_exp=[n / 2.0, n / 2.0])
    return float(stat), float(p_val)


def wald_wolfowitz_runs_test(bitstream: str) -> tuple[int, float, float, float]:
    """Run the two-sided Wald-Wolfowitz Runs Test for sequential independence.

    Counts maximal contiguous blocks (runs) of identical bits and compares
    against the expected distribution for an i.i.d. sequence with the observed
    counts of 0s and 1s.

    Returns ``(runs_count, expected_runs, z_statistic, p_value)``.
    """
    _validate_bitstream(bitstream)
    n = len(bitstream)
    n0 = bitstream.count("0")
    n1 = n - n0

    # Count runs via vectorized comparison
    arr = np.frombuffer(bitstream.encode("ascii"), dtype=np.uint8)
    runs = 1 + int(np.count_nonzero(arr[1:] != arr[:-1])) if n > 1 else 1

    if n < 2 or n0 == 0 or n1 == 0:
        return runs, float(runs), float("inf") if n >= 2 else 0.0, 0.0 if n >= 2 else 1.0

    expected = (2.0 * n0 * n1) / n + 1.0
    variance = (2.0 * n0 * n1 * (2.0 * n0 * n1 - n)) / (n * n * (n - 1.0))
    if variance <= 0.0:
        return runs, expected, 0.0, 1.0

    z_stat = (runs - expected) / math.sqrt(variance)
    p_value = float(2.0 * norm.sf(abs(z_stat)))
    return runs, expected, float(z_stat), p_value


def byte_uniformity_test(
    bitstrings: list[str],
    num_qubits: int = 8,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run a Chi-Square uniformity test across all 2^num_qubits multi-bit outcomes."""
    if not bitstrings:
        raise ValueError("bitstrings must not be empty")
    num_bins = 1 << num_qubits
    counts = np.zeros(num_bins, dtype=np.int64)
    for bs in bitstrings:
        counts[int(bs, 2)] += 1

    expected = np.full(num_bins, len(bitstrings) / num_bins, dtype=np.float64)
    stat, p_val = chisquare(f_obs=counts, f_exp=expected)
    return {
        "num_qubits": num_qubits,
        "num_bins": num_bins,
        "total_shots": len(bitstrings),
        "counts": counts.tolist(),
        "expected_per_bin": float(expected[0]),
        "chi2_stat": float(stat),
        "chi2_p_value": float(p_val),
        "passed": bool(p_val > alpha),
    }


def audit_bitstream(
    source_name: str,
    bitstream: str,
    alpha: float = 0.05,
) -> AuditResult:
    """Evaluate a binary bitstream across all statistical randomness tests."""
    _validate_bitstream(bitstream)
    n = len(bitstream)
    c0 = bitstream.count("0")
    c1 = n - c0
    pct_0 = 100.0 * c0 / n
    pct_1 = 100.0 * c1 / n

    entropy = shannon_entropy(bitstream)
    chi2_stat, chi2_p = chi_square_uniformity(bitstream)
    runs_count, runs_expected, runs_z, runs_p = wald_wolfowitz_runs_test(bitstream)

    chi2_ok = chi2_p > alpha
    runs_ok = runs_p > alpha
    passed = chi2_ok and runs_ok

    if passed:
        verdict = "PASS"
    elif not chi2_ok and not runs_ok:
        verdict = "FAIL (Biased & Non-Indep.)"
    elif not chi2_ok:
        verdict = "FAIL (Biased)"
    else:
        verdict = "FAIL (Non-Independent)"

    return AuditResult(
        source_name=source_name,
        length=n,
        count_0=c0,
        count_1=c1,
        pct_0=pct_0,
        pct_1=pct_1,
        entropy=entropy,
        chi2_stat=chi2_stat,
        chi2_p_value=chi2_p,
        runs_count=runs_count,
        runs_expected=runs_expected,
        runs_z_stat=runs_z,
        runs_p_value=runs_p,
        alpha=alpha,
        passed=passed,
        verdict=verdict,
    )


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def format_audit_table(results: list[AuditResult]) -> str:
    """Format a list of AuditResult objects as an aligned ASCII benchmark table."""
    headers = (
        "Randomness Source",
        "Bits",
        "0 / 1 Balance",
        "Entropy",
        "Chi2 p-val",
        "Runs p-val",
        "Verdict",
    )
    rows = [
        (
            r.source_name,
            f"{r.length:,}",
            f"{r.pct_0:5.2f}% / {r.pct_1:5.2f}%",
            f"{r.entropy:.5f}",
            _fmt_p(r.chi2_p_value),
            _fmt_p(r.runs_p_value),
            r.verdict,
        )
        for r in results
    ]

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    data_lines = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([sep, header_line, sep, *data_lines, sep])
