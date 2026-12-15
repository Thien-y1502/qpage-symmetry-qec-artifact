# Exact Symmetry Reduction for Finite-Horizon Logical Quantum Paging Under Error-Budget and Decoder Constraints

**Public Reproducibility Code, Benchmark Data, and Publication Figure Artifact (`v1.0.0`)**

Reproducibility code, benchmark data, and vector figures for QEC-calibrated symmetry reduction in finite-horizon logical quantum paging.

## Repository Structure

- `experiments/` — Executable simulation, statistical analysis, and verification scripts along with exact CSV/JSON result tables.
- `reproducibility/` — Archived baseline verification scripts and preserved benchmark data records (when applicable).
- `figures_studio/` — Standalone LaTeX/TikZ (`.tikz.tex`) and Python/Matplotlib (`script.py`, `q1_figure_kit.py`) figure generators with traceable `plot_data.csv`, `provenance.json`, PDF, SVG, and 600 DPI PNG outputs.
- `requirements.txt` — Python dependencies required to execute reproducibility and plotting scripts.
- `SHA256SUMS.txt` — Cryptographic integrity manifest for all archived files.
- `CITATION.cff` & `.zenodo.json` — Structured citation and Zenodo archival metadata.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

To run live exact orbit-quotient compression, exhaustive Full-DP vs. Typed-Quotient vs. Protection-Blind Bellman parity verification, `scikit-learn` log-scaling analysis, and offline verification of all archived Stim/PyMatching QEC and 96-trace circuit workload tables without installing Stim, PyMatching, or PyTorch:

```bash
pip install -r requirements_cpu.txt
py -3.12 run_sklearn_repro.py
```

Verified parity summaries and plots are saved to `outputs_cpu/` in under 5 seconds.

## License & Scope

Released under the [MIT License](LICENSE). This repository contains strictly the standalone academic code, benchmark data, and figure-generation pipelines required to reproduce the published manuscript results.
