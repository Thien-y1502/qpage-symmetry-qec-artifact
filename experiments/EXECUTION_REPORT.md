# Tier-2 Execution Report (`09_J43_QPAGE_Symmetry`)

**Status:** `EXECUTED_AND_VERIFIED` (Local CPU execution via `py -3.12`)  
**Script:** `experiments/run_local_upgrades.py`  
**Total Runtime:** `128.804 s`  
**Environment:** Python `3.12.10` on `Windows-11-10.0.26300-SP0`, `stim 1.16.0`, `pymatching 2.4.0`, `numpy 2.2.6`

## 1. Executed Experimental Modules

1. **Stim + PyMatching QEC Calibration (`results/qec_calibration.csv`)**:
   - Circuit family: `surface_code:rotated_memory_z`, syndrome rounds $r = d$ for distances $d \in \{3, 5, 7\}$, circuit-level depolarizing noise $p \in \{0.001, 0.003, 0.005\}$.
   - Sample size: $300{,}000$ independent shots per $(d, p)$ point ($2{,}700{,}000$ total shots, deterministic seeds `20261208 + 100*d + round(p*10000)`).
   - Decoder latency benchmark: PyMatching Sparse Blossom `decode_batch` over $50{,}000$-shot batches with $7$ timed repeats after warmup (reporting median, Q1, Q3 $\mu$s/shot and $\mu$s/cycle).
2. **Scalable Exactness & Quotient Scaling (`results/scalable_exactness.csv`, `results/scaling_benchmark.csv`)**:
   - Exact Full-DP vs. Typed-Orbit Quotient DP vs. Protection-Blind Negative Control across $N \in \{3, 4, 5, 6\}$ logical pages ($H=2, B_{\max}=4$, $5$ CPU timing repeats each): **100% exact value agreement** (`1,095/1,095`, `3,135/3,135`, `23,190/23,190`, `199,905/199,905`, max abs diff `0.0`), with `502.79x` measured wall-clock speedup at $N=6$ (`11,961.97 ms -> 23.79 ms`).
   - Large-scale executed Typed-Orbit Quotient DP solves for $N \in \{8, 10, 12\}$ ($7$ CPU timing repeats each): up to $N=12, M=12$ (`53,334,454,417` labeled placements compressed to `424` typed orbits, solved in `459.27 ms`).
3. **QEC Noise, Code Distance & Transition Regime Sweep (`results/qec_regime_transitions.csv`)**:
   - Evaluates minimax Bellman values and viable orbit counts across $p \in \{0.001, 0.003, 0.005\}$, $d_2 \in \{5, 7\}$, and $D_{\max} \in \{1, 2\}$ (`FC`/`PC` gated vs. unlocked) on $N=5, (2,2,1)$ ($H=3, B_{\max}=6$).
4. **Multi-Horizon Protection-Blind Mismatch Diagnostic (`results/blind_horizon_mismatches.csv`)**:
   - Exhaustive state-budget-stage comparison across $N \in \{3, 4, 5\}$ and $H \in \{1, 2, 3, 4\}$.
5. **Viability & Decoder Saturation Sweep (`results/viability_saturation.csv`)**:
   - Compares viable orbit counts across $N \in \{3, 4, 5, 6\}$, error budgets $b \in \{0..6\}$, and decoder channel capacities $D_{\max} \in \{1, 2\}$.

## 2. Preserved Frozen 3-Page Pilot Reference

Original frozen 3-page (`73 -> 11 / 25`, `7,300/7,300`, `5,110/5,110`, `343` mismatches, `781/781` vs. `772/781` lifecycle traces, and 21-repeat CPU timings) is preserved unmodified in `reproducibility/frozen_pilot_3page/`.

## 3. SHA-256 Output Checksums (`results/manifest_sha256.json`)

All 6 CSV output files in `experiments/results/` have verified SHA-256 hashes recorded in `results/manifest_sha256.json`.
