# Quantum Randomness Lab (QRNG & Statistical Tester)

An end-to-end **Quantum Random Number Generator (QRNG)**, statistical randomness auditor, hardware noise/debiasing simulator, cryptographic demonstration utility, and interactive **Streamlit** research dashboard built with **Qiskit SDK 2.x**, **Qiskit Aer**, **NumPy**, **SciPy**, **Plotly**, and **Matplotlib**.

## Project Objectives

- Demonstrate quantum-inspired random bit generation using
  Hadamard gates and measurement.
- Compare quantum circuit simulation against classical
  pseudorandom number generation.
- Evaluate randomness using statistical hypothesis tests.
- Study the influence of measurement and thermal noise.
- Investigate bias removal using Von Neumann extraction.
- Generate bounded integers and hexadecimal tokens
  using rejection sampling and extracted bitstreams.
- Provide an interactive research dashboard for
  reproducible experimentation.

## Architecture

- **Quantum Circuit & Execution Layer** (`qrng_circuit.py`): 1-qubit and scalable n-qubit parallel `H⊗n` Hadamard circuits, chronological sampling via Qiskit v2 `StatevectorSampler` (`get_bitstrings()`) and `AerSimulator` (`memory=True` / `get_memory()`), asymmetric `ReadoutError` + optional `T₁/T₂` thermal relaxation noise models, and JSON shot-log persistence.
- **Statistical Validation Layer** (`stats_validator.py`): Classical PRNG baseline (`random.random()`), binary Shannon entropy, Pearson Chi-Square uniformity test, Wald–Wolfowitz Runs independence test, and multi-bit bin uniformity test.
- **Post-Processing & Utility Layer** (`post_processor.py`): Non-overlapping Von Neumann extractor (`01 → 0`, `10 → 1`, discard `00`/`11`), retention/overhead diagnostics, and `QRNGUtility` for strictly uniform bounded integers (rejection sampling) and hex tokens.
- **CLI Pipeline** (`main.py`): Automated 7-stage batch runner that prints benchmark tables and saves Matplotlib dashboards + JSON logs in `outputs/`.
- **Interactive Dashboard** (`app.py`, `pages/`, `components/`): Dark navy / electric cyan / quantum purple Streamlit app with Plotly visualizations, persistent `st.session_state`, and 6 pages.

## Project Structure

```text
Random_Number/
├── app.py                        # Streamlit entry point (sidebar navigation, session summary & footer)
├── qrng_circuit.py               # 1-qubit & n-qubit Hadamard circuits, ideal & noisy sampling
├── stats_validator.py            # PRNG baseline, entropy, Chi-Square, Runs, byte uniformity
├── post_processor.py             # Von Neumann extractor & QRNGUtility (rejection sampling)
├── main.py                       # Original 7-stage CLI pipeline
├── pages/
│   ├── 01_Overview.py
│   ├── 02_Quantum_Generator.py
│   ├── 03_Statistical_Analysis.py
│   ├── 04_Noise_Simulation.py
│   ├── 05_Von_Neumann_Extractor.py
│   └── 06_Random_Utility.py
├── components/
│   ├── __init__.py
│   ├── styles.py                 # Dark scientific theme CSS, SVG logo, cards, badges
│   ├── session.py                # Session state management & safe statistical edge-case wrapper
│   └── charts.py                 # Interactive Plotly chart builders
├── tests/
│   ├── test_qrng.py              # Core module unit tests (8 tests)
│   └── test_dashboard.py         # Edge-case, chart, and Streamlit AppTest suite
├── outputs/                      # CLI plots, shot logs, and audit_summary.json
├── .streamlit/config.toml        # Matching dark theme defaults
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

## Installation & Virtual Environment Setup

Requires **Python 3.10+** (tested with Python 3.11).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No IBM Quantum credentials are required for local execution.

## Running the Applications

### Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

Or using the virtual environment directly:
```bash
.venv/bin/streamlit run app.py
```

Dashboard pages:
1. **Overview** — Landing metrics, 0/1 balance, entropy gauge, test summary, recent events
2. **Quantum Generator** — Configure qubits/shots/seed, view circuit diagram & chronological shots, download JSON
3. **Statistical Analysis** — Adjustable `α`, Shannon Entropy, Chi-Square, Runs Test, Byte Uniformity, Classical vs Quantum comparison table & charts, alternating `0101...` demonstration
4. **Noise Simulation** — Asymmetric readout error (`P(0|1)`, `P(1|0)`) + `T₁/T₂` thermal relaxation (enabled by default), fair equal-sample histograms
5. **Von Neumann Extraction** — Extraction rules, pair counts, dynamic theoretical overhead, before/after audit
6. **Random Number Utility** — Rejection-sampled bounded integers & 64/128/192/256-bit hexadecimal keys strictly from extracted bits

### Existing CLI Pipeline
```bash
.venv/bin/python main.py
```

Optional CLI flags:
```bash
.venv/bin/python main.py --qubits 8 --ideal-shots 2048 --noisy-shots 8192 --readout-bias 0.10 --seed 42
```

## Running Tests

```bash
.venv/bin/pytest -v
```

## Deployment (Linux / Streamlit Community Cloud)

### Entry Point
- **Main file path:** `app.py`
- **Recommended Python version:** `3.11` (compatible with `qiskit`, `qiskit-aer`, `numpy`, `scipy`, `matplotlib`, `plotly`, `pandas`, and `streamlit` on Linux `x86_64` / `arm64`).
- **Credentials:** None required for local simulator execution. Never commit `.env` or `.streamlit/secrets.toml`.

### Streamlit Community Cloud
1. Push this repository to GitHub (ensure `.venv/`, caches, and secrets are ignored via `.gitignore`).
2. In Streamlit Community Cloud, click **New app** and select your repository and branch.
3. Set **Main file path** to `app.py`.
4. Under **Advanced settings**, choose Python `3.11`.
5. Click **Deploy** — dependencies install automatically from `requirements.txt`.

### Linux Server / Container
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

## Statistical Methodology & Important Caveats

- **Shannon Entropy (`H`)**: Binary information density in bits/bit (ideal `1.0000`).
- **Pearson Chi-Square (`χ²`)**: Global 0/1 frequency uniformity against a 50/50 null hypothesis (`p > α` passes).
- **Wald–Wolfowitz Runs Test**: Sequential independence via maximal streaks of identical bits; catches deterministic alternating sequences like `010101...` that fool frequency tests.
- **Multi-Bit Bin Uniformity**: Chi-Square uniformity across all `2ⁿ` outcome bins (flags `INCONCLUSIVE` when expected count per bin `< 5`).
- **Rejection Sampling**: Draws `⌈log₂(span)⌉` bits per candidate and rejects values `≥ span` to eliminate modulo bias.

### Limitations
- **Simulator vs. Real QPU:** Local Qiskit simulators (`StatevectorSampler`, `AerSimulator`) compute exact probabilities and sample shots using a classical PRNG—they do **not** generate physical quantum entropy.
- **Statistical PASS ≠ Security:** Passing these tests only indicates consistency with tested hypotheses on a finite sample; it does not prove unpredictability or cryptographic security.
- **Von Neumann Assumptions:** Removes fixed stationary bias under i.i.d. assumptions only; does not guarantee exact 50/50 counts in finite samples and cannot fix arbitrary correlated or time-varying noise.
- **Demo Tokens:** Hex tokens produced from simulated entropy pools are demonstration outputs, not production cryptographic secrets.
- **Readout vs. Thermal Noise:** `ReadoutError` models measurement misclassification, distinct from physical `T₁/T₂` thermal relaxation during gates.

## Future IBM Quantum Hardware Integration

To test true physical quantum entropy on real hardware, add `qiskit-ibm-runtime`, submit `build_n_qubit_qrng(8)` using `SamplerV2` on an IBM Quantum backend, save chronological per-shot bitstrings via `save_shot_log(...)`, and load them back with `load_shot_log(...)` to benchmark real QPU readout bias against local simulation.
