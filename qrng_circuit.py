"""Quantum circuit construction and backend execution for Quantum Randomness Lab.

Supports:
- 1-qubit quantum coin-flip circuit (H + Z-basis measurement)
- Scalable n-qubit parallel Hadamard register (H^{otimes n} + measurement)
- Ideal execution via Qiskit v2 StatevectorSampler (chronological get_bitstrings)
- Noisy QPU simulation via AerSimulator (asymmetric readout + optional T1/T2 decay)
- JSON shot-log persistence for optional real IBM Quantum QPU benchmark data
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, thermal_relaxation_error


def build_single_qubit_qrng() -> QuantumCircuit:
    """Build a 1-qubit quantum coin-flip circuit preparing |+> and measuring in Z."""
    qc = QuantumCircuit(1, 1, name="single_qubit_qrng")
    qc.h(0)
    qc.measure(0, 0)
    return qc


def build_n_qubit_qrng(num_qubits: int = 8) -> QuantumCircuit:
    """Build an n-qubit parallel Hadamard register circuit.

    Each shot yields ``num_qubits`` independent random bits simultaneously
    (e.g., ``num_qubits=8`` produces 1 random byte per shot).
    """
    if num_qubits < 1:
        raise ValueError(f"num_qubits must be >= 1, got {num_qubits}")

    qc = QuantumCircuit(num_qubits, num_qubits, name=f"qrng_{num_qubits}q")
    qc.h(range(num_qubits))
    qc.measure(range(num_qubits), range(num_qubits))
    return qc


def _extract_bitstrings_from_pub(pub_result: Any) -> list[str]:
    """Extract chronological per-shot bitstrings from a SamplerV2 PubResult."""
    data = pub_result.data
    if hasattr(data, "c"):
        return list(data.c.get_bitstrings())

    for attr_name in dir(data):
        if attr_name.startswith("_"):
            continue
        reg = getattr(data, attr_name)
        if hasattr(reg, "get_bitstrings"):
            return list(reg.get_bitstrings())

    raise RuntimeError("Could not locate a classical BitArray register in PubResult.data")


def sample_ideal(
    circuit: QuantumCircuit,
    shots: int = 2048,
    seed: int | None = None,
) -> tuple[list[str], str]:
    """Execute ``circuit`` on Qiskit v2's noiseless StatevectorSampler.

    Preserves chronological shot ordering via ``get_bitstrings()`` rather than
    aggregated counts so sequential independence tests (Runs Test) remain valid.
    """
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")

    sampler = StatevectorSampler(seed=seed)
    job = sampler.run([circuit], shots=shots)
    pub_result = job.result()[0]
    bitstrings = _extract_bitstrings_from_pub(pub_result)
    return bitstrings, "".join(bitstrings)


def build_noisy_model(
    p_readout_1_to_0: float = 0.10,
    p_readout_0_to_1: float = 0.00,
    t1_us: float | None = None,
    t2_us: float | None = None,
    gate_time_ns: float = 50.0,
) -> NoiseModel:
    """Build a realistic AerSimulator NoiseModel modeling hardware bias.

    Defaults to an asymmetric readout error where excited |1> decays and is
    misread as 0 with probability 10%, producing the characteristic ~55%/45%
    0-bias observed on superconducting qubits.

    Optionally attaches T1/T2 thermal relaxation errors to single-qubit gates.
    """
    if not (0.0 <= p_readout_1_to_0 <= 1.0 and 0.0 <= p_readout_0_to_1 <= 1.0):
        raise ValueError("Readout error probabilities must be in [0.0, 1.0]")

    noise_model = NoiseModel()

    # Matrix row i = true state |i>, col j = measured outcome j
    readout_error = ReadoutError(
        [
            [1.0 - p_readout_0_to_1, p_readout_0_to_1],
            [p_readout_1_to_0, 1.0 - p_readout_1_to_0],
        ]
    )
    noise_model.add_all_qubit_readout_error(readout_error)

    if t1_us is not None and t2_us is not None:
        if t1_us <= 0 or t2_us <= 0:
            raise ValueError("T1 and T2 times must be positive")
        if t2_us > 2.0 * t1_us:
            raise ValueError(f"Physical constraint violated: T2 ({t2_us}) must be <= 2*T1 ({2*t1_us})")
        t1_ns = t1_us * 1_000.0
        t2_ns = t2_us * 1_000.0
        thermal_err = thermal_relaxation_error(t1_ns, t2_ns, gate_time_ns)
        noise_model.add_all_qubit_quantum_error(thermal_err, ["h", "id"])

    return noise_model


def sample_noisy(
    circuit: QuantumCircuit,
    shots: int = 2048,
    noise_model: NoiseModel | None = None,
    seed: int | None = None,
) -> tuple[list[str], str]:
    """Execute ``circuit`` on AerSimulator with ``memory=True``.

    Uses ``get_memory()`` to preserve chronological shot order.
    """
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")

    if noise_model is None:
        noise_model = build_noisy_model()

    simulator = AerSimulator(noise_model=noise_model)
    run_kwargs: dict[str, Any] = {"shots": shots, "memory": True}
    if seed is not None:
        run_kwargs["seed_simulator"] = seed

    result = simulator.run(circuit, **run_kwargs).result()
    bitstrings = list(result.get_memory(circuit))
    return bitstrings, "".join(bitstrings)


def save_shot_log(
    bitstrings: list[str],
    output_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save chronological per-shot bitstrings as JSON (for simulator or IBM QPU logs)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "shots": len(bitstrings),
        "bits_per_shot": len(bitstrings[0]) if bitstrings else 0,
        "metadata": metadata or {},
        "bitstrings": bitstrings,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_shot_log(input_path: str | Path) -> tuple[list[str], str, dict[str, Any]]:
    """Load a chronological shot log saved from a simulator or real IBM QPU."""
    path = Path(input_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    bitstrings = list(payload["bitstrings"])
    return bitstrings, "".join(bitstrings), dict(payload.get("metadata", {}))
