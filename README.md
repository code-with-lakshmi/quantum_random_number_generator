# Project 11: True Quantum Random Number Generator (QRNG) & Statistical Tester

An end-to-end **Quantum Random Number Generator (QRNG)**, statistical randomness auditor, hardware noise/debiasing simulator, and cryptographic utility API built with **Qiskit SDK v2.x**, **qiskit-aer**, **NumPy**, **SciPy**, and **Matplotlib**.

## Project Structure

```text
Random_Number/
├── qrng_circuit.py       # 1-qubit & n-qubit Hadamard circuits, ideal & noisy sampling, JSON shot logs
├── stats_validator.py    # Classical PRNG baseline, Shannon Entropy, Chi-Square, Wald-Wolfowitz Runs, byte uniformity
├── post_processor.py     # Von Neumann extractor & QRNGUtility API (rejection sampling, hex keys)
├── main.py               # Runs all 7 pipeline stages, prints benchmark table, exports plots & JSON report
├── tests/
│   └── test_qrng.py      # Pytest unit test suite
├── outputs/              # Generated dashboards, byte histograms, shot logs, and audit_summary.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the full 7-stage QRNG & statistical audit pipeline:

```bash
.venv/bin/python main.py
```

Optional CLI flags:

```bash
.venv/bin/python main.py --qubits 8 --ideal-shots 2048 --noisy-shots 8192 --readout-bias 0.10 --seed 42
```

Run unit tests:

```bash
.venv/bin/pytest -v
```

## Pipeline Stages

1. **Classical PRNG Baseline** — Matched-length bitstream generated with Python's `random.random()`.
2. **1-Qubit Coin-Flip Circuit** — `H(0)` followed by Z-basis measurement.
3. **Scaled n-Qubit Register** — Parallel `H⊗n` register (default 8 qubits = 1 random byte per shot).
4. **Ideal Quantum Sampling** — Qiskit v2 `StatevectorSampler` extracting chronological per-shot memory via `get_bitstrings()` (never `get_counts()`).
5. **Statistical Randomness Audit** — Shannon Entropy (`~1.0`), Pearson Chi-Square uniformity (`p > 0.05`), and Wald–Wolfowitz Runs independence (`p > 0.05`), including an alternating `0101...` trap check.
6. **Noisy QPU Simulation & Von Neumann Debiasing** — `AerSimulator` with asymmetric `1 → 0` readout error (`10%` default) demonstrating statistical failure, followed by non-overlapping pair extraction (`01 → 0`, `10 → 1`, discard `00`/`11`) to restore 50/50 uniformity.
7. **Unbiased Utility API** — `QRNGUtility` providing cryptographic hex keys/tokens and strictly uniform bounded integers `[a, b]` via **rejection sampling** (avoiding modulo bias).

## Generated Outputs

After running `main.py`, the `outputs/` folder contains:
- `qrng_statistical_audit.png` — 4-panel dashboard (0/1 balance, Shannon entropy, log-scale p-values, rejection-sampled die rolls)
- `qrng_byte_distribution.png` — 8-qubit byte value histograms (0–255) comparing ideal vs. noisy QPU
- `audit_summary.json` — Full quantitative benchmark summary and sample utility outputs
- `ideal_shot_log.json` & `noisy_shot_log.json` — Chronological per-shot bitstring logs
# quantum_random_number_generator
