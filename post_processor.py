"""Classical debiasing and cryptographic utility API for Quantum Randomness Lab.

Implements:
- Von Neumann extractor for restoring exact 50/50 uniformity from biased QPU streams
- Extraction efficiency / overhead diagnostics (~2p(1-p) <= 25% retention)
- QRNGUtility class exposing:
  * Unbiased bounded integers [low, high] via rejection sampling (no modulo bias)
  * Cryptographic hexadecimal tokens / keys
  * Raw bit / byte consumption with optional auto-refill callback
"""

from __future__ import annotations

import math
from typing import Callable


def von_neumann_extract(raw_bitstream: str) -> str:
    """Apply the Von Neumann extractor over non-overlapping pairs of bits.

    Mapping:
        - ``01`` -> ``0``
        - ``10`` -> ``1``
        - ``00`` -> discard
        - ``11`` -> discard

    For any stationary independent bias P(0) = p, P(1) = 1 - p:
        P(01) = p(1 - p) = (1 - p)p = P(10)
    guaranteeing an exact 50/50 output stream without knowing ``p`` in advance.
    """
    if not raw_bitstream:
        return ""

    invalid = set(raw_bitstream) - {"0", "1"}
    if invalid:
        raise ValueError(f"raw_bitstream contains invalid characters: {sorted(invalid)}")

    out: list[str] = []
    # Step by 2 across non-overlapping pairs; ignore trailing odd bit if present
    limit = len(raw_bitstream) - (len(raw_bitstream) % 2)
    for i in range(0, limit, 2):
        b0 = raw_bitstream[i]
        b1 = raw_bitstream[i + 1]
        if b0 != b1:
            out.append(b0)  # "01" -> "0", "10" -> "1"
    return "".join(out)


def compute_extraction_stats(raw_bitstream: str, extracted_bitstream: str) -> dict[str, float]:
    """Compute empirical vs. theoretical Von Neumann retention & overhead stats."""
    raw_len = len(raw_bitstream)
    ext_len = len(extracted_bitstream)
    if raw_len == 0:
        raise ValueError("raw_bitstream must not be empty")

    p0 = raw_bitstream.count("0") / raw_len
    p1 = 1.0 - p0
    # Each non-overlapping pair (2 raw bits) yields 1 bit with probability 2*p0*p1,
    # so per raw bit the expected output rate is p0*p1 (max 0.25 at p0 = 0.5).
    theoretical_rate_per_raw_bit = p0 * p1
    empirical_rate = ext_len / raw_len
    pair_yield = (2.0 * ext_len) / raw_len

    return {
        "raw_bits": float(raw_len),
        "extracted_bits": float(ext_len),
        "empirical_retention_pct": 100.0 * empirical_rate,
        "theoretical_retention_pct": 100.0 * theoretical_rate_per_raw_bit,
        "pair_yield_pct": 100.0 * pair_yield,
        "recommended_raw_multiplier": (1.0 / theoretical_rate_per_raw_bit) if theoretical_rate_per_raw_bit > 0 else float("inf"),
    }


class QRNGUtility:
    """Practical utility wrapper turning verified quantum bits into keys & integers."""

    def __init__(
        self,
        bitstream: str,
        refill_fn: Callable[[int], str] | None = None,
    ) -> None:
        invalid = set(bitstream) - {"0", "1"}
        if invalid:
            raise ValueError(f"bitstream contains invalid characters: {sorted(invalid)}")
        self._buffer = bitstream
        self._cursor = 0
        self._refill_fn = refill_fn
        self.total_consumed_bits = 0
        self.total_rejections = 0

    @property
    def available_bits(self) -> int:
        """Number of unconsumed bits currently remaining in the buffer."""
        return len(self._buffer) - self._cursor

    def _ensure_bits(self, needed: int) -> None:
        while self.available_bits < needed:
            if self._refill_fn is None:
                raise BufferError(
                    f"Insufficient entropy bits: need {needed}, have {self.available_bits}. "
                    "Provide a larger bitstream or attach a refill_fn."
                )
            fresh = self._refill_fn(max(needed - self.available_bits, 1024))
            if not fresh:
                raise BufferError("refill_fn returned an empty bitstream")
            self._buffer = self._buffer[self._cursor :] + fresh
            self._cursor = 0

    def get_bits(self, num_bits: int) -> str:
        """Consume and return exactly ``num_bits`` verified bits."""
        if num_bits < 0:
            raise ValueError(f"num_bits must be >= 0, got {num_bits}")
        if num_bits == 0:
            return ""
        self._ensure_bits(num_bits)
        chunk = self._buffer[self._cursor : self._cursor + num_bits]
        self._cursor += num_bits
        self.total_consumed_bits += num_bits
        return chunk

    def get_bytes(self, num_bytes: int) -> bytes:
        """Consume ``8 * num_bytes`` bits and return them as a ``bytes`` object."""
        if num_bytes < 0:
            raise ValueError(f"num_bytes must be >= 0, got {num_bytes}")
        if num_bytes == 0:
            return b""
        bits = self.get_bits(num_bytes * 8)
        return int(bits, 2).to_bytes(num_bytes, byteorder="big")

    def get_hex_token(self, num_bytes: int = 32) -> str:
        """Generate a cryptographic hexadecimal key/token of ``num_bytes`` bytes."""
        return self.get_bytes(num_bytes).hex()

    def get_bounded_int(self, low: int, high: int) -> int:
        """Generate a strictly uniform integer in ``[low, high]`` via rejection sampling.

        Avoids modulo bias (``val % span``) by discarding any k-bit candidate
        with ``candidate >= span`` and redrawing.
        """
        if low > high:
            raise ValueError(f"low ({low}) must be <= high ({high})")
        span = high - low + 1
        if span == 1:
            return low

        bits_needed = math.ceil(math.log2(span))
        while True:
            candidate = int(self.get_bits(bits_needed), 2)
            if candidate < span:
                return low + candidate
            self.total_rejections += 1

    def roll_die(self, sides: int = 6) -> int:
        """Roll a strictly fair ``sides``-sided quantum die (1..sides)."""
        if sides < 2:
            raise ValueError(f"sides must be >= 2, got {sides}")
        return self.get_bounded_int(1, sides)
