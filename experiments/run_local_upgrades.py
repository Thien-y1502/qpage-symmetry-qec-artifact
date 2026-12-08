#!/usr/bin/env python3
"""Tier-2 Local Upgrades for J43 (QPAGE Symmetry Reduction).

Resolves AE Critiques 1, 2, and 3 from IEEE TC (TC-2026-11-1355):
  1. Genuine QEC Physics Calibration via Stim 1.16.0 + PyMatching 2.4.0:
     Rotated surface-code memory circuits across distances d in {3, 5, 7}
     and physical depolarizing error rates p in {0.001, 0.003, 0.005}.
     Measures logical error rate P_L(d, p), per-cycle p_L(d, p), physical
     qubit footprint 2d^2 - 1, and real MWPM decoder CPU latency.
  2. Scalable N-Page Exact Full-DP vs. Typed-Orbit Quotient & Protection-Blind
     Negative Control:
     - Exact exhaustive comparison for N in {3, 4, 5, 6} (100% value parity
       verification + negative-control mismatches + measured wall-clock time).
     - Large-scale executed typed-orbit quotient solves for N in {8, 10, 12}
       contrasted with exact combinatorial labeled-state cardinalities.
  3. Explicit Fast-Cold (FC) & Protected-Cold (PC) Transition Semantics:
     Evaluates both Restricted Compute-Zone (D_max=1, FC/PC gated) and
     Full-Tier Migration (D_max=2, FC/PC unlocked) regimes across QEC noise p.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import pymatching
import stim


ABSENT = -1
TIERS = ("FAST", "PROTECTED", "COLD")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Empty CSV rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ==============================================================================
# PART 1: Genuine Stim + PyMatching Rotated Surface-Code QEC Calibration
# ==============================================================================
def run_qec_calibration(
    distances: tuple[int, ...] = (3, 5, 7),
    noise_rates: tuple[float, ...] = (0.001, 0.003, 0.005),
    shots: int = 300_000,
    decode_repeats: int = 7,
    decode_batch_size: int = 50_000,
    seed: int = 20261208,
) -> list[dict]:
    """Simulate rotated surface-code Z-memory circuits with Stim + PyMatching."""
    rows: list[dict] = []
    for d in distances:
        for p in noise_rates:
            circuit = stim.Circuit.generated(
                "surface_code:rotated_memory_z",
                distance=d,
                rounds=d,
                after_clifford_depolarization=p,
                after_reset_flip_probability=p,
                before_measure_flip_probability=p,
                before_round_data_depolarization=p,
            )
            flat = circuit.flattened()
            used_qubits = set()
            for inst in flat:
                if inst.name not in ("QUBIT_COORDS", "TICK", "SHIFT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE"):
                    for t in inst.targets_copy():
                        if t.is_qubit_target:
                            used_qubits.add(t.value)

            dem = circuit.detector_error_model(decompose_errors=True)
            matcher = pymatching.Matching.from_detector_error_model(dem)
            sampler = circuit.compile_detector_sampler(seed=seed + 100 * d + int(round(p * 10000)))

            # Logical error rate estimation over `shots`
            det, obs = sampler.sample(shots, separate_observables=True)
            pred = matcher.decode_batch(det)
            logical_errors = int(np.sum(np.any(pred != obs, axis=1)))
            p_l_epoch = logical_errors / shots
            ci_lo, ci_hi = wilson_ci(logical_errors, shots)
            p_l_cycle = 1.0 - (1.0 - p_l_epoch) ** (1.0 / d)
            p_l_cycle_lo = 1.0 - (1.0 - ci_lo) ** (1.0 / d)
            p_l_cycle_hi = 1.0 - (1.0 - ci_hi) ** (1.0 / d)

            # Warmup + repeated CPU batch timing for MWPM decoder latency
            det_bench = det[:decode_batch_size]
            _ = matcher.decode_batch(det_bench[:1000])
            us_per_shot_runs = []
            for _ in range(decode_repeats):
                t0 = time.perf_counter()
                _ = matcher.decode_batch(det_bench)
                dt = time.perf_counter() - t0
                us_per_shot_runs.append(dt * 1e6 / decode_batch_size)
            dec_med = statistics.median(us_per_shot_runs)
            dec_q1 = float(np.percentile(us_per_shot_runs, 25))
            dec_q3 = float(np.percentile(us_per_shot_runs, 75))

            rows.append({
                "distance": d,
                "rounds": d,
                "physical_p": p,
                "active_qubits": len(used_qubits),
                "padded_2d2_qubits": 2 * d * d,
                "stim_grid_qubits": circuit.num_qubits,
                "num_detectors": circuit.num_detectors,
                "dem_error_mechanisms": dem.num_errors,
                "shots": shots,
                "logical_errors": logical_errors,
                "P_L_epoch": round(p_l_epoch, 8),
                "P_L_epoch_ci95_lo": round(ci_lo, 8),
                "P_L_epoch_ci95_hi": round(ci_hi, 8),
                "p_L_per_cycle": round(p_l_cycle, 8),
                "p_L_cycle_ci95_lo": round(p_l_cycle_lo, 8),
                "p_L_cycle_ci95_hi": round(p_l_cycle_hi, 8),
                "mwpm_us_per_shot_median": round(dec_med, 4),
                "mwpm_us_per_shot_q1": round(dec_q1, 4),
                "mwpm_us_per_shot_q3": round(dec_q3, 4),
                "mwpm_us_per_cycle_median": round(dec_med / d, 4),
            })
    return rows


def build_qec_model_params(
    qec_rows: list[dict],
    physical_p: float = 0.003,
    d_fast: int = 3,
    d_prot: int = 5,
    decoder_budget: int = 1,
    include_pc: bool = False,
) -> dict:
    """Derive QPAGE tier/transition costs & budgets directly from Stim+PyMatching."""
    lookup = {(r["distance"], r["physical_p"]): r for r in qec_rows}
    r_fast = lookup[(d_fast, physical_p)]
    r_prot = lookup[(d_prot, physical_p)]

    p_l_fast = r_fast["p_L_per_cycle"]
    p_l_prot = r_prot["p_L_per_cycle"]
    dec_ratio = r_prot["mwpm_us_per_shot_median"] / max(r_fast["mwpm_us_per_shot_median"], 1e-9)
    q_fast = r_fast["active_qubits"]
    q_prot = r_prot["active_qubits"]

    # Error-budget quantum = 1 d_fast epoch logical error P_L(d_fast, p)
    eps_quantum = r_fast["P_L_epoch"]

    # Physically grounded residency & move costs
    res_fast = round(3.0 + 500.0 * p_l_fast, 4)
    res_prot = round((q_prot / 50.0) + 500.0 * p_l_prot, 4)
    res_cold = round(0.25 + 500.0 * p_l_prot, 4)

    mv_ff = 0.05
    mv_fp = round(0.10 * dec_ratio, 4)
    mv_pc = round(0.50 * (q_prot / 49.0), 4)
    mv_fc = round(1.50 * (1.0 + 0.10 * dec_ratio), 4)

    return {
        "physical_p": physical_p,
        "d_fast": d_fast,
        "d_prot": d_prot,
        "q_fast": q_fast,
        "q_prot": q_prot,
        "p_L_fast_cycle": p_l_fast,
        "p_L_prot_cycle": p_l_prot,
        "dec_ratio_prot_over_fast": round(dec_ratio, 4),
        "eps_quantum": eps_quantum,
        "decoder_budget": decoder_budget,
        "include_pc": include_pc,
        "residency_cost": {"FAST": res_fast, "PROTECTED": res_prot, "COLD": res_cold},
        "move_cost": {"FF": mv_ff, "FP": mv_fp, "PC": mv_pc, "FC": mv_fc},
        "create_cost": 0.20,
        "release_cost": 0.10,
        "high_res_extra": {
            "FAST": 0.0,
            "PROTECTED": round(0.80 + 200.0 * p_l_prot, 4),
            "COLD": round(2.50 + 400.0 * p_l_prot, 4),
        },
        "primitive_specs": {
            "FF": {"decoder": 0, "err_quanta": 0},
            "FP": {"decoder": 1, "err_quanta": 1},
            "PC": {"decoder": 1, "err_quanta": 1},
            "FC": {"decoder": 2, "err_quanta": 2},
        },
    }


# ==============================================================================
# PART 2: Scalable General N-Page, Multi-Slot QPAGE Minimax DP Engine
# ==============================================================================
class QPageSystem:
    """Scalable N-page, M-slot QPAGE engine supporting Full DP, Typed Quotient, and Blind Quotient."""

    def __init__(self, n_pages: int, tier_caps: tuple[int, int, int], n_high: int, params: dict):
        self.n_pages = int(n_pages)
        self.tier_caps = tuple(int(c) for c in tier_caps)  # (m_F, m_P, m_C)
        self.n_slots = sum(self.tier_caps)
        self.n_high = int(n_high)
        self.params = params

        # Slot -> Tier index (0=FAST, 1=PROTECTED, 2=COLD) and Tier name
        slot_tiers = []
        slot_tier_idx = []
        for t_idx, (t_name, cap) in enumerate(zip(TIERS, self.tier_caps)):
            slot_tiers.extend([t_name] * cap)
            slot_tier_idx.extend([t_idx] * cap)
        self.slot_tiers: tuple[str, ...] = tuple(slot_tiers)
        self.slot_tier_idx: tuple[int, ...] = tuple(slot_tier_idx)
        self.fast_slots = tuple(i for i, t in enumerate(self.slot_tier_idx) if t == 0)

        # Tier slot slices
        self.tier_slots: tuple[tuple[int, ...], ...] = tuple(
            tuple(i for i, t in enumerate(self.slot_tier_idx) if t == ti) for ti in range(3)
        )
        # Page classes: 1 for HIGH (first n_high pages), 0 for LOW (remaining)
        self.page_is_high: tuple[int, ...] = tuple(1 if p < self.n_high else 0 for p in range(self.n_pages))

        self.res_cost = tuple(params["residency_cost"][t] for t in TIERS)
        self.high_extra = tuple(params["high_res_extra"][t] for t in TIERS)
        self.mv_cost = params["move_cost"]
        self.prim_specs = params["primitive_specs"]
        self.dec_budget = int(params["decoder_budget"])
        self.include_pc = bool(params["include_pc"])
        self.create_cost = float(params["create_cost"])
        self.release_cost = float(params["release_cost"])

    def valid_state(self, state: tuple[int, ...]) -> bool:
        if len(state) != self.n_pages:
            return False
        occ = [s for s in state if s != ABSENT]
        return len(occ) == len(set(occ)) and all(0 <= s < self.n_slots for s in occ)

    def enumerate_all_states(self) -> list[tuple[int, ...]]:
        """Enumerate all exact partial injections from N pages to M slots."""
        states = []
        for k in range(min(self.n_pages, self.n_slots) + 1):
            for pages_subset in itertools.combinations(range(self.n_pages), k):
                for slots_perm in itertools.permutations(range(self.n_slots), k):
                    st = [ABSENT] * self.n_pages
                    for p, s in zip(pages_subset, slots_perm):
                        st[p] = s
                    states.append(tuple(st))
        return states

    def typed_key(self, state: tuple[int, ...]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        h = [0, 0, 0]
        l = [0, 0, 0]
        for p, s in enumerate(state):
            if s != ABSENT:
                ti = self.slot_tier_idx[s]
                if self.page_is_high[p]:
                    h[ti] += 1
                else:
                    l[ti] += 1
        return (tuple(h), tuple(l))

    def blind_key(self, state: tuple[int, ...]) -> tuple[int, int, int]:
        occ = [0, 0, 0]
        for s in state:
            if s != ABSENT:
                occ[self.slot_tier_idx[s]] += 1
        return tuple(occ)

    def enumerate_typed_keys(self) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
        keys = []
        n_l = self.n_pages - self.n_high
        for h_occ in itertools.product(*[range(c + 1) for c in self.tier_caps]):
            if sum(h_occ) > self.n_high:
                continue
            rem = [c - h for c, h in zip(self.tier_caps, h_occ)]
            for l_occ in itertools.product(*[range(r + 1) for r in rem]):
                if sum(l_occ) <= n_l:
                    keys.append((h_occ, l_occ))
        return keys

    def enumerate_blind_keys(self) -> list[tuple[int, int, int]]:
        return [
            occ
            for occ in itertools.product(*[range(c + 1) for c in self.tier_caps])
            if sum(occ) <= self.n_pages
        ]

    def rep_from_typed(self, key: tuple[tuple[int, int, int], tuple[int, int, int]]) -> tuple[int, ...]:
        h_occ, l_occ = key
        st = [ABSENT] * self.n_pages
        h_pages = [p for p in range(self.n_high)]
        l_pages = [p for p in range(self.n_high, self.n_pages)]
        hi = 0
        li = 0
        for ti in range(3):
            slots = self.tier_slots[ti]
            idx = 0
            for _ in range(h_occ[ti]):
                st[h_pages[hi]] = slots[idx]
                hi += 1
                idx += 1
            for _ in range(l_occ[ti]):
                st[l_pages[li]] = slots[idx]
                li += 1
                idx += 1
        return tuple(st)

    def rep_from_blind(self, key: tuple[int, int, int]) -> tuple[int, ...]:
        # Protection-blind representative places page indices 0, 1, ... greedily into FAST, PROTECTED, COLD
        st = [ABSENT] * self.n_pages
        pi = 0
        for ti in range(3):
            slots = self.tier_slots[ti]
            for idx in range(key[ti]):
                st[pi] = slots[idx]
                pi += 1
        return tuple(st)

    def stage_residency_cost(self, state: tuple[int, ...], extra_mv: float) -> float:
        total = extra_mv
        for p, s in enumerate(state):
            if s != ABSENT:
                ti = self.slot_tier_idx[s]
                total += self.res_cost[ti]
                if self.page_is_high[p]:
                    total += self.high_extra[ti]
        return round(total, 8)

    def kind_of_swap(self, i: int, j: int) -> str:
        ti, tj = self.slot_tier_idx[i], self.slot_tier_idx[j]
        a, b = (ti, tj) if ti <= tj else (tj, ti)
        if a == 0 and b == 0:
            return "FF"
        if a == 0 and b == 1:
            return "FP"
        if a == 0 and b == 2:
            return "FC"
        if a == 1 and b == 2:
            return "PC"
        # Intra-tier P-P or C-C swaps are redundant no-ops for placement value
        return "SAME_NONFAST"

    def transitions_full(self, state: tuple[int, ...], staged_coh: bool = False) -> list[list[tuple[tuple[int, ...], float, int]]]:
        """Return list of event option-lists [(next_state, cost, err_quanta), ...] for Full DP."""
        occupied_slots = {s for s in state if s != ABSENT}
        empty_slots = [s for s in range(self.n_slots) if s not in occupied_slots]
        active = [p for p in range(self.n_pages) if state[p] != ABSENT]
        inactive = [p for p in range(self.n_pages) if state[p] == ABSENT]

        events_opts = []

        # Helper to enumerate swaps for READ / IDLE / COH
        def gen_move_opts(req_pages: tuple[int, ...]) -> list[tuple[tuple[int, ...], float, int]]:
            opts = []
            if not req_pages or all(self.slot_tier_idx[state[p]] == 0 for p in req_pages):
                opts.append((state, self.stage_residency_cost(state, 0.0), 0))
            for i, j in itertools.combinations(range(self.n_slots), 2):
                if i not in occupied_slots and j not in occupied_slots:
                    continue
                kind = self.kind_of_swap(i, j)
                if kind == "SAME_NONFAST":
                    continue
                if kind == "PC" and not self.include_pc:
                    continue
                spec = self.prim_specs[kind]
                if spec["decoder"] > self.dec_budget:
                    continue
                nxt = list(state)
                high_cross = False
                for p in range(self.n_pages):
                    if state[p] == i:
                        nxt[p] = j
                        if self.page_is_high[p] and self.slot_tier_idx[i] != self.slot_tier_idx[j]:
                            high_cross = True
                    elif state[p] == j:
                        nxt[p] = i
                        if self.page_is_high[p] and self.slot_tier_idx[i] != self.slot_tier_idx[j]:
                            high_cross = True
                nxt_t = tuple(nxt)
                if any(self.slot_tier_idx[nxt_t[p]] != 0 for p in req_pages):
                    continue
                err_q = spec["err_quanta"] + (1 if high_cross else 0)
                opts.append((nxt_t, self.stage_residency_cost(nxt_t, self.mv_cost[kind]), err_q))
            return opts

        # 1. IDLE
        events_opts.append(gen_move_opts(()))
        # 2. CREATE_p (one option per empty slot)
        if empty_slots:
            for p in inactive:
                opts = []
                for dest in empty_slots:
                    nxt = list(state)
                    nxt[p] = dest
                    nxt_t = tuple(nxt)
                    opts.append((nxt_t, self.stage_residency_cost(nxt_t, self.create_cost), 0))
                events_opts.append(opts)
        # 3. RELEASE_p
        for p in active:
            nxt = list(state)
            nxt[p] = ABSENT
            nxt_t = tuple(nxt)
            events_opts.append([(nxt_t, self.stage_residency_cost(nxt_t, self.release_cost), 0)])
        # 4. READ_p
        for p in active:
            events_opts.append(gen_move_opts((p,)))
        # 5. COH_p_q
        for p, q in itertools.combinations(active, 2):
            if staged_coh and self.slot_tier_idx[state[p]] != 0 and self.slot_tier_idx[state[q]] != 0:
                continue
            events_opts.append(gen_move_opts((p, q)))

        return events_opts

    def transitions_orbit(
        self, state: tuple[int, ...], is_blind: bool = False, staged_coh: bool = False
    ) -> list[list[tuple[tuple[int, ...], float, int]]]:
        """Exact stabilizer-compressed event orbits & slot-role-compressed action orbits."""
        occupied_slots = {s for s in state if s != ABSENT}
        empty_by_tier = [
            [s for s in self.tier_slots[ti] if s not in occupied_slots] for ti in range(3)
        ]
        # Page signature for deduplicating event orbits
        if is_blind:
            p_cls = lambda p: 0
        else:
            p_cls = lambda p: self.page_is_high[p]

        active_by_ct: dict[tuple[int, int], list[int]] = {}
        inactive_by_c: dict[int, list[int]] = {}
        for p in range(self.n_pages):
            c = p_cls(p)
            if state[p] == ABSENT:
                inactive_by_c.setdefault(c, []).append(p)
            else:
                ti = self.slot_tier_idx[state[p]]
                active_by_ct.setdefault((c, ti), []).append(p)

        slot_to_page = {s: p for p, s in enumerate(state) if s != ABSENT}

        def gen_move_opts_orbit(req_pages: tuple[int, ...]) -> list[tuple[tuple[int, ...], float, int]]:
            opts = []
            if not req_pages or all(self.slot_tier_idx[state[p]] == 0 for p in req_pages):
                opts.append((state, self.stage_residency_cost(state, 0.0), 0))

            # Pick one representative slot per stabilizer role among non-target slots
            req_set = set(req_pages)
            rep_slots = [state[p] for p in req_pages]
            seen_roles = set()
            for s in range(self.n_slots):
                if s in slot_to_page:
                    p = slot_to_page[s]
                    if p in req_set:
                        continue
                    role = ("OCC", p_cls(p), self.slot_tier_idx[s])
                else:
                    role = ("EMPTY", self.slot_tier_idx[s])
                if role not in seen_roles:
                    seen_roles.add(role)
                    rep_slots.append(s)

            # Also keep pairwise swaps inside same (class, tier) unnecessary except F-F;
            # iterate over pairs of representative slots (note: if 2 non-target slots share a role,
            # swapping two identical non-target roles cannot change next_key or req_pages!)
            for idx_a in range(len(rep_slots)):
                for idx_b in range(idx_a + 1, len(rep_slots)):
                    i, j = rep_slots[idx_a], rep_slots[idx_b]
                    if i not in occupied_slots and j not in occupied_slots:
                        continue
                    kind = self.kind_of_swap(i, j)
                    if kind == "SAME_NONFAST":
                        continue
                    if kind == "PC" and not self.include_pc:
                        continue
                    spec = self.prim_specs[kind]
                    if spec["decoder"] > self.dec_budget:
                        continue
                    nxt = list(state)
                    high_cross = False
                    for p in range(self.n_pages):
                        if state[p] == i:
                            nxt[p] = j
                            if (not is_blind) and self.page_is_high[p] and self.slot_tier_idx[i] != self.slot_tier_idx[j]:
                                high_cross = True
                        elif state[p] == j:
                            nxt[p] = i
                            if (not is_blind) and self.page_is_high[p] and self.slot_tier_idx[i] != self.slot_tier_idx[j]:
                                high_cross = True
                    nxt_t = tuple(nxt)
                    if any(self.slot_tier_idx[nxt_t[p]] != 0 for p in req_pages):
                        continue
                    err_q = spec["err_quanta"] + (1 if high_cross else 0)
                    opts.append((nxt_t, self.stage_residency_cost(nxt_t, self.mv_cost[kind]), err_q))
            return opts

        events_opts = []
        # 1. IDLE
        events_opts.append(gen_move_opts_orbit(()))
        # 2. CREATE event orbits (at most 1 per class)
        if any(empty_by_tier):
            for c, plist in sorted(inactive_by_c.items()):
                p = plist[0]
                opts = []
                for ti in range(3):
                    if empty_by_tier[ti]:
                        dest = empty_by_tier[ti][0]
                        nxt = list(state)
                        nxt[p] = dest
                        nxt_t = tuple(nxt)
                        opts.append((nxt_t, self.stage_residency_cost(nxt_t, self.create_cost), 0))
                events_opts.append(opts)
        # 3. RELEASE event orbits (at most 1 per (class, tier))
        for ct, plist in sorted(active_by_ct.items()):
            p = plist[0]
            nxt = list(state)
            nxt[p] = ABSENT
            nxt_t = tuple(nxt)
            events_opts.append([(nxt_t, self.stage_residency_cost(nxt_t, self.release_cost), 0)])
        # 4. READ event orbits
        for ct, plist in sorted(active_by_ct.items()):
            events_opts.append(gen_move_opts_orbit((plist[0],)))
        # 5. COH event orbits
        ct_keys = sorted(active_by_ct.keys())
        for i1, ct1 in enumerate(ct_keys):
            plist1 = active_by_ct[ct1]
            if len(plist1) >= 2 and (not staged_coh or ct1[1] == 0):
                events_opts.append(gen_move_opts_orbit((plist1[0], plist1[1])))
            for ct2 in ct_keys[i1 + 1 :]:
                if staged_coh and ct1[1] != 0 and ct2[1] != 0:
                    continue
                events_opts.append(gen_move_opts_orbit((plist1[0], active_by_ct[ct2][0])))
        return events_opts


def solve_dp(
    sys_model: QPageSystem,
    horizon: int,
    max_error: int,
    mode: str = "typed",  # "full", "typed", "blind"
    staged_coh: bool = False,
) -> dict:
    """Bottom-up table-driven minimax DP for exact comparison & wall-clock timing."""
    t0 = time.perf_counter()
    if mode == "full":
        keys = sys_model.enumerate_all_states()
        key_fn = lambda s: s
        rep_fn = lambda k: k
        trans_fn = lambda rep: sys_model.transitions_full(rep, staged_coh=staged_coh)
    elif mode == "typed":
        keys = sys_model.enumerate_typed_keys()
        key_fn = sys_model.typed_key
        rep_fn = sys_model.rep_from_typed
        trans_fn = lambda rep: sys_model.transitions_orbit(rep, is_blind=False, staged_coh=staged_coh)
    elif mode == "blind":
        keys = sys_model.enumerate_blind_keys()
        key_fn = sys_model.blind_key
        rep_fn = sys_model.rep_from_blind
        trans_fn = lambda rep: sys_model.transitions_orbit(rep, is_blind=True, staged_coh=staged_coh)
    else:
        raise ValueError(mode)

    # Precompute compressed transition structure per key (independent of stage/budget)
    transitions_by_key = {}
    edges_per_stage_per_budget = 0
    for k in keys:
        rep = rep_fn(k)
        ev_opts = trans_fn(rep)
        comp_ev = []
        for opts in ev_opts:
            comp_opts = []
            for nxt_st, cost, err_q in opts:
                comp_opts.append((key_fn(nxt_st), cost, err_q))
                edges_per_stage_per_budget += 1
            comp_ev.append(comp_opts)
        transitions_by_key[k] = comp_ev

    # Bottom-up Bellman recursion: V[t][k][b]
    v_next = {k: [0.0] * (max_error + 1) for k in keys}
    v_all = [None] * (horizon + 1)
    v_all[horizon] = v_next
    total_edges = 0

    for t in range(horizon - 1, -1, -1):
        v_curr = {}
        for k in keys:
            ev_list = transitions_by_key[k]
            row = [0.0] * (max_error + 1)
            for b in range(max_error + 1):
                worst = -math.inf
                infeasible = False
                for opts in ev_list:
                    best = math.inf
                    for nk, cost, err_q in opts:
                        total_edges += 1
                        if err_q <= b:
                            nv = v_next[nk][b - err_q]
                            if math.isfinite(nv):
                                cand = cost + nv
                                if cand < best:
                                    best = cand
                    if not math.isfinite(best):
                        infeasible = True
                        break
                    if best > worst:
                        worst = best
                row[b] = math.inf if infeasible else round(worst, 8)
            v_curr[k] = row
        v_all[t] = v_curr
        v_next = v_curr

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mode": mode,
        "keys": keys,
        "v_table": v_all,
        "n_keys": len(keys),
        "cache_entries": len(keys) * (horizon + 1) * (max_error + 1),
        "total_edges": total_edges,
        "elapsed_ms": elapsed_ms,
    }


def run_scaling_and_exactness(qec_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Run N=3..6 exact Full vs Typed vs Blind benchmarks and N=8,10,12 Quotient solves."""
    params_r1 = build_qec_model_params(qec_rows, physical_p=0.003, d_fast=3, d_prot=5, decoder_budget=1, include_pc=False)
    horizon = 2
    max_error = 4
    repeats_small = 5
    repeats_large = 7

    exactness_rows = []
    blind_rows = []
    scaling_rows = []

    # 1. Exact Full-DP vs Typed-Quotient vs Protection-Blind Negative Control for N=3,4,5,6
    small_configs = [
        (3, (2, 1, 1), 1),
        (4, (2, 1, 1), 1),
        (5, (2, 2, 1), 1),
        (6, (3, 2, 1), 1),
    ]
    for n_pages, caps, n_high in small_configs:
        sys_m = QPageSystem(n_pages, caps, n_high, params_r1)
        all_states = sys_m.enumerate_all_states()

        # Time Full DP
        full_times = []
        full_res = None
        for _ in range(repeats_small):
            full_res = solve_dp(sys_m, horizon=horizon, max_error=max_error, mode="full")
            full_times.append(full_res["elapsed_ms"])

        # Time Typed Quotient DP
        typed_times = []
        typed_res = None
        for _ in range(repeats_small):
            typed_res = solve_dp(sys_m, horizon=horizon, max_error=max_error, mode="typed")
            typed_times.append(typed_res["elapsed_ms"])

        # Blind negative control
        blind_res = solve_dp(sys_m, horizon=horizon, max_error=max_error, mode="blind")

        # Exhaustive value comparison across ALL (t, state, b)
        total_cmp = 0
        typed_matches = 0
        finite_count = 0
        blind_mismatches = 0
        max_abs_diff = 0.0
        for t in range(horizon + 1):
            vt_full = full_res["v_table"][t]
            vt_typed = typed_res["v_table"][t]
            vt_blind = blind_res["v_table"][t]
            for st in all_states:
                tk = sys_m.typed_key(st)
                bk = sys_m.blind_key(st)
                for b in range(max_error + 1):
                    total_cmp += 1
                    vf = vt_full[st][b]
                    vq = vt_typed[tk][b]
                    vb = vt_blind[bk][b]
                    if math.isfinite(vf):
                        finite_count += 1
                    ok_typed = (math.isinf(vf) and math.isinf(vq)) or (
                        math.isfinite(vf) and math.isfinite(vq) and abs(vf - vq) <= 1e-7
                    )
                    if ok_typed:
                        typed_matches += 1
                        if math.isfinite(vf):
                            max_abs_diff = max(max_abs_diff, abs(vf - vq))
                    ok_blind = (math.isinf(vf) and math.isinf(vb)) or (
                        math.isfinite(vf) and math.isfinite(vb) and abs(vf - vb) <= 1e-7
                    )
                    if not ok_blind:
                        blind_mismatches += 1

        full_med = statistics.median(full_times)
        typed_med = statistics.median(typed_times)
        exactness_rows.append({
            "n_pages": n_pages,
            "tier_caps": str(caps),
            "n_slots": sum(caps),
            "horizon": horizon,
            "max_error": max_error,
            "labeled_placements": len(all_states),
            "typed_orbits": typed_res["n_keys"],
            "blind_orbits": blind_res["n_keys"],
            "state_compression_ratio": round(len(all_states) / typed_res["n_keys"], 2),
            "total_comparisons": total_cmp,
            "typed_exact_matches": typed_matches,
            "finite_entries": finite_count,
            "max_abs_diff": max_abs_diff,
            "blind_mismatches": blind_mismatches,
            "blind_mismatch_pct": round(100.0 * blind_mismatches / total_cmp, 3),
        })
        blind_rows.append({
            "n_pages": n_pages,
            "tier_caps": str(caps),
            "horizon": horizon,
            "total_comparisons": total_cmp,
            "blind_mismatches": blind_mismatches,
            "blind_mismatch_pct": round(100.0 * blind_mismatches / total_cmp, 3),
        })
        scaling_rows.append({
            "n_pages": n_pages,
            "tier_caps": str(caps),
            "n_slots": sum(caps),
            "horizon": horizon,
            "regime": "exact_verification",
            "labeled_placements": len(all_states),
            "typed_orbits": typed_res["n_keys"],
            "blind_orbits": blind_res["n_keys"],
            "compression_ratio": round(len(all_states) / typed_res["n_keys"], 2),
            "full_dp_executed": True,
            "full_median_ms": round(full_med, 3),
            "full_edges": full_res["total_edges"],
            "typed_median_ms": round(typed_med, 3),
            "typed_q1_ms": round(float(np.percentile(typed_times, 25)), 3),
            "typed_q3_ms": round(float(np.percentile(typed_times, 75)), 3),
            "typed_edges": typed_res["total_edges"],
            "speedup_full_over_typed": round(full_med / max(typed_med, 1e-6), 2),
        })
        print(
            f"[Exactness N={n_pages}] full={len(all_states)} typed={typed_res['n_keys']} "
            f"matches={typed_matches}/{total_cmp} blind_err={blind_mismatches} "
            f"full_ms={full_med:.2f} typed_ms={typed_med:.2f} ({full_med/typed_med:.2f}x)"
        )

    # 2. Large-Scale Executed Typed-Quotient Solve for N=8, 10, 12
    large_configs = [
        (8, (3, 3, 2), 1),
        (10, (4, 3, 3), 1),
        (12, (4, 4, 4), 1),
    ]
    for n_pages, caps, n_high in large_configs:
        m_slots = sum(caps)
        n_label = sum(
            math.comb(n_pages, k) * math.factorial(m_slots) // math.factorial(m_slots - k)
            for k in range(min(n_pages, m_slots) + 1)
        )
        sys_m = QPageSystem(n_pages, caps, n_high, params_r1)
        typed_times = []
        typed_res = None
        for _ in range(repeats_large):
            typed_res = solve_dp(sys_m, horizon=horizon, max_error=max_error, mode="typed")
            typed_times.append(typed_res["elapsed_ms"])
        typed_med = statistics.median(typed_times)
        blind_n = len(sys_m.enumerate_blind_keys())
        scaling_rows.append({
            "n_pages": n_pages,
            "tier_caps": str(caps),
            "n_slots": m_slots,
            "horizon": horizon,
            "regime": "large_scale_quotient",
            "labeled_placements": n_label,
            "typed_orbits": typed_res["n_keys"],
            "blind_orbits": blind_n,
            "compression_ratio": round(n_label / typed_res["n_keys"], 2),
            "full_dp_executed": False,
            "full_median_ms": None,
            "full_edges": None,
            "typed_median_ms": round(typed_med, 3),
            "typed_q1_ms": round(float(np.percentile(typed_times, 25)), 3),
            "typed_q3_ms": round(float(np.percentile(typed_times, 75)), 3),
            "typed_edges": typed_res["total_edges"],
            "speedup_full_over_typed": None,
        })
        print(
            f"[Large-Scale N={n_pages}] N_label={n_label:,} typed={typed_res['n_keys']} "
            f"comp={n_label/typed_res['n_keys']:,.1f}x typed_ms={typed_med:.2f} edges={typed_res['total_edges']:,}"
        )

    return exactness_rows, blind_rows, scaling_rows


# ==============================================================================
# PART 3: QEC Noise Regime, Distance Trade-off & FC/PC Transition Analysis
# ==============================================================================
def run_qec_regime_sweep(qec_rows: list[dict]) -> list[dict]:
    """Compare QPAGE minimax values & viable state fractions across (p, d2, D_max/PC)."""
    rows = []
    horizon = 3
    max_error = 6
    n_pages = 5
    caps = (2, 2, 1)
    n_high = 1

    configs = [
        # (physical_p, d_prot, decoder_budget, include_pc, label)
        (0.001, 5, 1, False, "Restricted (D=1, FC/PC off)"),
        (0.001, 5, 2, True, "Full-Tier (D=2, FC/PC on)"),
        (0.003, 5, 1, False, "Restricted (D=1, FC/PC off)"),
        (0.003, 5, 2, True, "Full-Tier (D=2, FC/PC on)"),
        (0.005, 5, 1, False, "Restricted (D=1, FC/PC off)"),
        (0.005, 5, 2, True, "Full-Tier (D=2, FC/PC on)"),
        (0.003, 7, 1, False, "Restricted d2=7 (D=1)"),
        (0.003, 7, 2, True, "Full-Tier d2=7 (D=2)"),
    ]

    for p_val, d_prot, d_bud, inc_pc, regime_label in configs:
        params = build_qec_model_params(
            qec_rows, physical_p=p_val, d_fast=3, d_prot=d_prot, decoder_budget=d_bud, include_pc=inc_pc
        )
        sys_m = QPageSystem(n_pages, caps, n_high, params)
        res = solve_dp(sys_m, horizon=horizon, max_error=max_error, mode="typed")
        v0 = res["v_table"][0]
        # Canonical states:
        # 1) Empty: ((0,0,0), (0,0,0))
        # 2) H in Protected, 2 L in Fast: ((0,1,0), (2,0,0)) -> tests FP promotion
        # 3) H in Cold, 2 L in Fast: ((0,0,1), (2,0,0)) -> tests FC direct recall (infeasible if D=1, finite if D=2!)
        # 4) H in Cold, 1 L in Fast, 1 L in Protected: ((0,0,1), (1,1,0)) -> tests PC/FC two-tier staging
        empty_key = ((0, 0, 0), (0, 0, 0))
        h_prot_key = ((0, 1, 0), (2, 0, 0))
        h_cold_key = ((0, 0, 1), (2, 0, 0))
        h_cold_mix_key = ((0, 0, 1), (1, 1, 0))

        for b in (0, 1, 2, 3, 4, 6):
            if b > max_error:
                continue
            viable_orbits = sum(1 for k in res["keys"] if math.isfinite(v0[k][b]))
            vemp = v0[empty_key][b]
            vprot = v0[h_prot_key][b]
            vcold = v0[h_cold_key][b]
            vmix = v0[h_cold_mix_key][b]
            finite_vals = [v0[k][b] for k in res["keys"] if math.isfinite(v0[k][b])]
            rows.append({
                "physical_p": p_val,
                "d_fast": 3,
                "d_prot": d_prot,
                "decoder_budget": d_bud,
                "include_pc_fc": inc_pc,
                "regime_label": regime_label,
                "error_budget_b": b,
                "error_budget_prob_cap": round(b * params["eps_quantum"], 6),
                "total_orbits": res["n_keys"],
                "viable_orbits": viable_orbits,
                "viable_orbit_pct": round(100.0 * viable_orbits / res["n_keys"], 2),
                "mean_viable_cost": round(statistics.mean(finite_vals), 4) if finite_vals else None,
                "val_empty": None if math.isinf(vemp) else vemp,
                "val_h_in_prot_2f": None if math.isinf(vprot) else vprot,
                "val_h_in_cold_2f": None if math.isinf(vcold) else vcold,
                "val_h_in_cold_mix": None if math.isinf(vmix) else vmix,
                "res_fast": params["residency_cost"]["FAST"],
                "res_prot": params["residency_cost"]["PROTECTED"],
                "mv_fp": params["move_cost"]["FP"],
                "mv_pc": params["move_cost"]["PC"],
                "mv_fc": params["move_cost"]["FC"],
            })
    return rows


def run_viability_saturation_sweep(qec_rows: list[dict]) -> list[dict]:
    """Evaluate orbit viability saturation across page count N, error budget b, and D_max."""
    rows = []
    configs = [
        (3, (2, 1, 1), 1),
        (4, (2, 1, 1), 1),
        (5, (2, 2, 1), 1),
        (6, (3, 2, 1), 1),
    ]
    horizon = 3
    max_error = 6
    for d_bud, inc_pc, dec_label in [
        (1, False, "Restricted (D=1, FC/PC off)"),
        (2, True, "Full-Tier (D=2, FC/PC on)"),
    ]:
        params = build_qec_model_params(
            qec_rows, physical_p=0.003, d_fast=3, d_prot=5, decoder_budget=d_bud, include_pc=inc_pc
        )
        for n_pages, caps, n_high in configs:
            sys_m = QPageSystem(n_pages, caps, n_high, params)
            res = solve_dp(sys_m, horizon=horizon, max_error=max_error, mode="typed")
            v0 = res["v_table"][0]
            for b in range(max_error + 1):
                viable = sum(1 for k in res["keys"] if math.isfinite(v0[k][b]))
                finite_vals = [v0[k][b] for k in res["keys"] if math.isfinite(v0[k][b])]
                rows.append({
                    "n_pages": n_pages,
                    "tier_caps": str(caps),
                    "decoder_budget": d_bud,
                    "regime_label": dec_label,
                    "error_budget_b": b,
                    "error_budget_prob_cap": round(b * params["eps_quantum"], 6),
                    "total_orbits": res["n_keys"],
                    "viable_orbits": viable,
                    "viable_orbit_pct": round(100.0 * viable / res["n_keys"], 2),
                    "mean_viable_cost": round(statistics.mean(finite_vals), 4) if finite_vals else None,
                })
    return rows


# ==============================================================================
# PART 4: Multi-Horizon 3-Page Cross-Check with Frozen H1 & Protection-Blind Sweep
# ==============================================================================
def run_blind_horizon_diagnostic(qec_rows: list[dict]) -> list[dict]:
    """Compare protection-blind mismatches across horizons H=1..4 for N=3,4,5."""
    params = build_qec_model_params(qec_rows, physical_p=0.003, d_fast=3, d_prot=5, decoder_budget=1, include_pc=False)
    rows = []
    for n_pages, caps in [(3, (2, 1, 1)), (4, (2, 1, 1)), (5, (2, 2, 1))]:
        sys_m = QPageSystem(n_pages, caps, 1, params)
        all_states = sys_m.enumerate_all_states()
        for h in (1, 2, 3, 4):
            full_res = solve_dp(sys_m, horizon=h, max_error=4, mode="full")
            typed_res = solve_dp(sys_m, horizon=h, max_error=4, mode="typed")
            blind_res = solve_dp(sys_m, horizon=h, max_error=4, mode="blind")
            total_cmp = 0
            typed_ok = 0
            blind_err = 0
            for t in range(h + 1):
                for st in all_states:
                    tk = sys_m.typed_key(st)
                    bk = sys_m.blind_key(st)
                    for b in range(5):
                        total_cmp += 1
                        vf = full_res["v_table"][t][st][b]
                        vq = typed_res["v_table"][t][tk][b]
                        vb = blind_res["v_table"][t][bk][b]
                        if (math.isinf(vf) and math.isinf(vq)) or (math.isfinite(vf) and math.isfinite(vq) and abs(vf - vq) <= 1e-7):
                            typed_ok += 1
                        if not ((math.isinf(vf) and math.isinf(vb)) or (math.isfinite(vf) and math.isfinite(vb) and abs(vf - vb) <= 1e-7)):
                            blind_err += 1
            rows.append({
                "n_pages": n_pages,
                "tier_caps": str(caps),
                "horizon": h,
                "total_comparisons": total_cmp,
                "typed_exact_matches": typed_ok,
                "blind_mismatches": blind_err,
                "blind_mismatch_pct": round(100.0 * blind_err / total_cmp, 3),
            })
    return rows


# ==============================================================================
# PART 5: Real Quantum Circuit Page-Access Workloads (QFT, QAOA, MSD)
# ==============================================================================
def build_circuit_workload(
    circuit_name: str, n_pages: int, caps: tuple[int, int, int], n_high: int
) -> dict:
    """Generate deterministic page-access trace + Stim Clifford skeleton for QFT/QAOA/MSD."""
    m_f, m_p, m_c = caps
    n_slots = sum(caps)
    assert n_slots >= n_pages
    stim_circ = stim.Circuit()
    events: list[tuple[str, tuple[int, ...]]] = []

    if circuit_name == "QFT":
        # Unknown input quantum state lives across all N logical pages at entry:
        # place page 0..m_f-1 in FAST, next m_p in PROTECTED, rest in COLD.
        init_state = tuple(range(n_pages))
        for i in range(n_pages):
            stim_circ.append("H", [i])
            events.append(("READ", (i,)))
            # Banded controlled-phase interactions (bandwidth=2)
            for j in range(i + 1, min(n_pages, i + 3)):
                stim_circ.append("CZ", [i, j])
                events.append(("COH", (i, j)))
            if i % 2 == 1:
                stim_circ.append("TICK")
                events.append(("IDLE", ()))
        # Bit-reversal logical SWAP pairs (outer pairs)
        for k in range(min(2, n_pages // 2)):
            p, q = k, n_pages - 1 - k
            stim_circ.append("SWAP", [p, q])
            events.append(("READ", (p,)))
            events.append(("COH", (p, q)))

    elif circuit_name == "QAOA":
        # p=2 MaxCut QAOA on circulant 3-regular-like topology (ring + half-chord)
        init_state = tuple(range(n_pages))
        edges: list[tuple[int, int]] = []
        for u in range(n_pages):
            v1 = (u + 1) % n_pages
            v2 = (u + n_pages // 2) % n_pages
            for v in (v1, v2):
                e = (min(u, v), max(u, v))
                if e not in edges and e[0] != e[1]:
                    edges.append(e)
        # Group edges by vertex u for compiler locality
        for layer in range(2):
            used_edges = set()
            for u in range(n_pages):
                adj = [e for e in edges if e not in used_edges and (e[0] == u or e[1] == u)]
                if not adj:
                    continue
                stim_circ.append("H", [u])
                events.append(("READ", (u,)))
                for a, b in adj:
                    used_edges.add((a, b))
                    stim_circ.append("CNOT", [a, b])
                    stim_circ.append("S", [b])
                    stim_circ.append("CNOT", [a, b])
                    events.append(("COH", (a, b)))
            # Mixer layer Rx -> modeled by single-qubit access + syndrome sync
            for u in range(n_pages):
                stim_circ.append("H", [u])
                events.append(("READ", (u,)))
            stim_circ.append("TICK")
            if layer == 0:
                events.append(("IDLE", ()))

    elif circuit_name == "MagicStateDistillation":
        # Concatenated T-factory: page 0 (HIGH) is distilled target stored in PROTECTED
        # while raw |T> ancillae are created, entangled via parity checks, read, and released.
        init_list = [ABSENT] * n_pages
        init_list[0] = m_f  # put high-protection target page 0 into first PROTECTED slot
        init_state = tuple(init_list)
        # Two rounds of raw injection + parity check + T-gate injection into target 0
        raw_pool = list(range(1, n_pages))
        batch_sz = min(len(raw_pool), max(3, m_f))
        for rnd in range(2):
            batch = raw_pool[:batch_sz]
            for p in batch:
                stim_circ.append("R", [p])
                stim_circ.append("H", [p])
                events.append(("CREATE", (p,)))
            # Parity checks among raw ancillae
            for idx in range(len(batch) - 1):
                p, q = batch[idx], batch[idx + 1]
                stim_circ.append("CNOT", [p, q])
                events.append(("READ", (p,)))
                events.append(("COH", (p, q)))
            # Inject distilled state into target page 0
            stim_circ.append("CNOT", [0, batch[0]])
            events.append(("READ", (batch[0],)))
            events.append(("COH", (0, batch[0])))
            # Syndrome measurement & release of raw ancillae
            for p in batch:
                stim_circ.append("M", [p])
                events.append(("READ", (p,)))
                events.append(("RELEASE", (p,)))
            stim_circ.append("TICK")
            events.append(("IDLE", ()))
            # Rotate raw_pool indices across rounds to exercise all N logical pages
            raw_pool = raw_pool[batch_sz:] + raw_pool[:batch_sz]
    else:
        raise ValueError(f"Unknown circuit: {circuit_name}")

    # Count Stim circuit gate metrics
    flat = stim_circ.flattened()
    n_1q = 0
    n_2q = 0
    for inst in flat:
        if inst.name in ("H", "S", "R", "M"):
            n_1q += len(inst.targets_copy())
        elif inst.name in ("CZ", "CX", "CNOT", "SWAP"):
            n_2q += len(inst.targets_copy()) // 2

    return {
        "circuit": circuit_name,
        "n_pages": n_pages,
        "tier_caps": caps,
        "n_high": n_high,
        "init_state": init_state,
        "events": events,
        "stim_1q_ops": n_1q,
        "stim_2q_ops": n_2q,
        "stim_ticks": sum(1 for inst in flat if inst.name == "TICK"),
    }


def legal_actions_for_event(
    sys_m: QPageSystem, state: tuple[int, ...], budget: int, ev_kind: str, ev_args: tuple[int, ...]
) -> list[tuple[tuple[int, ...], float, int, str, int]]:
    """Enumerate all legal concrete labeled actions (nxt_state, cost, err_q, prim_kind, moved_page)."""
    occupied = {s for s in state if s != ABSENT}
    empty_slots = [s for s in range(sys_m.n_slots) if s not in occupied]
    opts: list[tuple[tuple[int, ...], float, int, str, int]] = []

    if ev_kind == "CREATE":
        p = ev_args[0]
        if state[p] != ABSENT:
            return []
        for dest in empty_slots:
            nxt = list(state)
            nxt[p] = dest
            nxt_t = tuple(nxt)
            opts.append((nxt_t, sys_m.stage_residency_cost(nxt_t, sys_m.create_cost), 0, "CREATE", p))
        return opts

    if ev_kind == "RELEASE":
        p = ev_args[0]
        if state[p] == ABSENT:
            return []
        nxt = list(state)
        nxt[p] = ABSENT
        nxt_t = tuple(nxt)
        return [(nxt_t, sys_m.stage_residency_cost(nxt_t, sys_m.release_cost), 0, "RELEASE", p)]

    req_pages = ev_args if ev_kind in ("READ", "COH") else ()
    if any(state[p] == ABSENT for p in req_pages):
        return []

    if not req_pages or all(sys_m.slot_tier_idx[state[p]] == 0 for p in req_pages):
        opts.append((state, sys_m.stage_residency_cost(state, 0.0), 0, "STAY", -1))

    for i, j in itertools.combinations(range(sys_m.n_slots), 2):
        if i not in occupied and j not in occupied:
            continue
        kind = sys_m.kind_of_swap(i, j)
        if kind == "SAME_NONFAST":
            continue
        if kind == "PC" and not sys_m.include_pc:
            continue
        spec = sys_m.prim_specs[kind]
        if spec["decoder"] > sys_m.dec_budget:
            continue
        nxt = list(state)
        high_cross = False
        moved_p = -1
        for p in range(sys_m.n_pages):
            if state[p] == i:
                nxt[p] = j
                moved_p = p
                if sys_m.page_is_high[p] and sys_m.slot_tier_idx[i] != sys_m.slot_tier_idx[j]:
                    high_cross = True
            elif state[p] == j:
                nxt[p] = i
                if moved_p == -1:
                    moved_p = p
                if sys_m.page_is_high[p] and sys_m.slot_tier_idx[i] != sys_m.slot_tier_idx[j]:
                    high_cross = True
        nxt_t = tuple(nxt)
        if any(sys_m.slot_tier_idx[nxt_t[p]] != 0 for p in req_pages):
            continue
        err_q = spec["err_quanta"] + (1 if high_cross else 0)
        if err_q <= budget:
            opts.append((nxt_t, sys_m.stage_residency_cost(nxt_t, sys_m.mv_cost[kind]), err_q, kind, moved_p))
    return opts


def simulate_circuit_trace(
    sys_m: QPageSystem,
    workload: dict,
    controller: str,
    dp_res: dict | None,
    dp_horizon: int,
    dp_max_error: int,
    trace_budget: int,
    qec_params: dict,
    qec_lookup: dict,
) -> dict:
    """Execute closed-loop tier management across a quantum circuit trace."""
    state = workload["init_state"]
    budget = trace_budget
    events = workload["events"]

    last_used = {p: 0 for p in range(sys_m.n_pages)}
    total_cost = 0.0
    window_cost = 0.0
    win_len = min(dp_horizon, len(events))
    total_err_quanta = 0
    total_qubit_cycles = 0
    total_mwpm_us = 0.0
    total_cycle_err = 0.0
    prim_counts = {"STAY": 0, "CREATE": 0, "RELEASE": 0, "FF": 0, "FP": 0, "PC": 0, "FC": 0}
    completed_steps = 0
    failure_reason = None

    r_fast = qec_lookup[(qec_params["d_fast"], qec_params["physical_p"])]
    r_prot = qec_lookup[(qec_params["d_prot"], qec_params["physical_p"])]

    for step_idx, (ev_kind, ev_args) in enumerate(events):
        # If a COH request arrives with neither page in FAST (could happen only if prior step evicted),
        # reject/mark deadlock rather than bypassing physical constraint.
        opts = legal_actions_for_event(sys_m, state, budget, ev_kind, ev_args)
        if not opts:
            failure_reason = f"infeasible_{ev_kind}_at_step_{step_idx}"
            break

        # Controller action selection
        rem_idx = (step_idx + 1) if step_idx < dp_horizon else 1
        if controller == "QPAGE_Typed_Minimax":
            v_next_table = dp_res["v_table"][rem_idx]
            def score(opt):
                nxt_t, c, eq, kind, _ = opt
                b_rem = min(dp_max_error, budget - eq)
                cont = v_next_table[sys_m.typed_key(nxt_t)][b_rem]
                # Tie-break by conserving error budget (lower eq) when continuation values tie
                return (0 if math.isfinite(cont) else 1, round(c + (cont if math.isfinite(cont) else 1e9), 8), eq, c)
            chosen = min(opts, key=score)
        elif controller == "Blind_Quotient_Ctrl":
            v_next_table = dp_res["v_table"][rem_idx]
            def score_blind(opt):
                nxt_t, c, eq, kind, _ = opt
                b_rem = min(dp_max_error, budget - eq)
                cont = v_next_table[sys_m.blind_key(nxt_t)][b_rem]
                return (0 if math.isfinite(cont) else 1, round(c + (cont if math.isfinite(cont) else 1e9), 8), eq, c)
            chosen = min(opts, key=score_blind)
        elif controller == "Greedy_Myopic":
            chosen = min(opts, key=lambda o: (o[1], o[2], o[3]))
        elif controller == "LRU_Tier_Mgr":
            # Prefer STAY; otherwise place in FAST/PROTECTED by evicting least-recently-used FAST page
            def score_lru(opt):
                nxt_t, c, eq, kind, _ = opt
                if kind == "STAY":
                    return (0, 0, c)
                if kind == "CREATE":
                    # Prefer placing in FAST, then PROTECTED, then COLD
                    dest_tier = sys_m.slot_tier_idx[nxt_t[ev_args[0]]]
                    return (1, dest_tier, c)
                if kind == "RELEASE":
                    return (0, 0, c)
                # Find any page that left FAST and score by recency
                demoted = [last_used[p] for p in range(sys_m.n_pages) if state[p] != ABSENT and sys_m.slot_tier_idx[state[p]] == 0 and sys_m.slot_tier_idx[nxt_t[p]] > 0]
                tier_pen = {"FF": 0, "FP": 1, "PC": 2, "FC": 3}[kind]
                lru_val = min(demoted) if demoted else 0
                return (2, tier_pen, lru_val, c)
            chosen = min(opts, key=score_lru)
        else:
            raise ValueError(controller)

        nxt_t, stage_c, eq, kind, _ = chosen
        state = nxt_t
        budget -= eq
        total_cost += stage_c
        if step_idx < win_len:
            window_cost += stage_c
        total_err_quanta += eq
        prim_counts[kind] += 1
        completed_steps += 1
        for p in ev_args:
            last_used[p] = step_idx + 1

        # Accumulate Stim/PyMatching physical metrics for this cycle
        for p, s in enumerate(state):
            if s != ABSENT:
                ti = sys_m.slot_tier_idx[s]
                if ti == 0:
                    total_qubit_cycles += r_fast["active_qubits"]
                    total_mwpm_us += r_fast["mwpm_us_per_cycle_median"]
                    total_cycle_err += r_fast["p_L_per_cycle"]
                else:
                    total_qubit_cycles += r_prot["active_qubits"]
                    total_mwpm_us += r_prot["mwpm_us_per_cycle_median"]
                    total_cycle_err += r_prot["p_L_per_cycle"]
        # Add migration decoder channel latency
        dec_ch = sys_m.prim_specs.get(kind, {}).get("decoder", 0)
        if dec_ch > 0:
            total_mwpm_us += dec_ch * r_prot["mwpm_us_per_shot_median"]

    completed = completed_steps == len(events)
    err_bound = total_cycle_err + total_err_quanta * qec_params["eps_quantum"]
    return {
        "completed": completed,
        "steps_completed": completed_steps,
        "total_steps": len(events),
        "failure_reason": failure_reason or "OK",
        "total_cost": round(total_cost, 6),
        "mean_step_cost": round(total_cost / max(completed_steps, 1), 6),
        "window_realized_cost": round(window_cost, 6) if completed_steps >= win_len else None,
        "error_quanta_used": total_err_quanta,
        "budget_remaining": budget,
        "stim_error_prob_bound": round(err_bound, 8),
        "qubit_cycles_total": total_qubit_cycles,
        "mwpm_decode_us_total": round(total_mwpm_us, 4),
        "moves_stay": prim_counts["STAY"],
        "moves_create": prim_counts["CREATE"],
        "moves_release": prim_counts["RELEASE"],
        "moves_ff": prim_counts["FF"],
        "moves_fp": prim_counts["FP"],
        "moves_pc": prim_counts["PC"],
        "moves_fc": prim_counts["FC"],
    }


def run_circuit_workload_traces(qec_rows: list[dict]) -> tuple[list[dict], dict]:
    """Run QFT, QAOA, Magic-State Distillation (N=6..12) across D_max in {1,2} & controllers."""
    qec_lookup = {(r["distance"], r["physical_p"]): r for r in qec_rows}
    configs = [
        (6, (3, 2, 1), 1),
        (8, (3, 3, 2), 1),
        (10, (4, 3, 3), 1),
        (12, (4, 4, 4), 1),
    ]
    circuits = ("QFT", "QAOA", "MagicStateDistillation")
    controllers = ("QPAGE_Typed_Minimax", "Blind_Quotient_Ctrl", "Greedy_Myopic", "LRU_Tier_Mgr")
    dp_horizon = 4
    dp_max_error = 12
    # Allocate budget sufficient for full QFT/QAOA/MSD circuit lengths up to N=12
    default_trace_budget = 96

    # First verify staged_coh exact parity at N=6, H=2, B=4
    p_r2 = build_qec_model_params(qec_rows, physical_p=0.003, d_fast=3, d_prot=5, decoder_budget=2, include_pc=True)
    sm_chk = QPageSystem(6, (3, 2, 1), 1, p_r2)
    full_chk = solve_dp(sm_chk, horizon=2, max_error=4, mode="full", staged_coh=True)
    typed_chk = solve_dp(sm_chk, horizon=2, max_error=4, mode="typed", staged_coh=True)
    parity_matches = 0
    parity_total = 0
    for t in range(3):
        for st in sm_chk.enumerate_all_states():
            tk = sm_chk.typed_key(st)
            for b in range(5):
                parity_total += 1
                vf = full_chk["v_table"][t][st][b]
                vq = typed_chk["v_table"][t][tk][b]
                if (math.isinf(vf) and math.isinf(vq)) or (math.isfinite(vf) and math.isfinite(vq) and abs(vf - vq) <= 1e-7):
                    parity_matches += 1

    rows: list[dict] = []
    for d_bud, inc_pc, dec_label in [
        (1, False, "Restricted (D=1, FC/PC off)"),
        (2, True, "Full-Tier (D=2, FC/PC on)"),
    ]:
        params = build_qec_model_params(
            qec_rows, physical_p=0.003, d_fast=3, d_prot=5, decoder_budget=d_bud, include_pc=inc_pc
        )
        for n_pages, caps, n_high in configs:
            sys_m = QPageSystem(n_pages, caps, n_high, params)
            dp_typed = solve_dp(sys_m, horizon=dp_horizon, max_error=dp_max_error, mode="typed", staged_coh=True)
            dp_blind = solve_dp(sys_m, horizon=dp_horizon, max_error=dp_max_error, mode="blind", staged_coh=True)

            for cname in circuits:
                wl = build_circuit_workload(cname, n_pages, caps, n_high)
                init_tk = sys_m.typed_key(wl["init_state"])
                mm_bound = dp_typed["v_table"][0][init_tk][dp_max_error]
                mm_bound_val = None if math.isinf(mm_bound) else round(mm_bound, 6)

                for ctrl in controllers:
                    dp_used = dp_typed if ctrl == "QPAGE_Typed_Minimax" else (dp_blind if ctrl == "Blind_Quotient_Ctrl" else None)
                    dp_ms = dp_typed["elapsed_ms"] if ctrl == "QPAGE_Typed_Minimax" else (dp_blind["elapsed_ms"] if ctrl == "Blind_Quotient_Ctrl" else 0.0)
                    sim = simulate_circuit_trace(
                        sys_m, wl, ctrl, dp_used, dp_horizon, dp_max_error, default_trace_budget, params, qec_lookup
                    )
                    within_mm = None
                    if mm_bound_val is not None and sim["window_realized_cost"] is not None:
                        within_mm = sim["window_realized_cost"] <= mm_bound_val + 1e-6

                    rows.append({
                        "circuit": cname,
                        "n_pages": n_pages,
                        "tier_caps": str(caps),
                        "n_high": n_high,
                        "decoder_budget": d_bud,
                        "regime_label": dec_label,
                        "controller": ctrl,
                        "stim_1q_ops": wl["stim_1q_ops"],
                        "stim_2q_ops": wl["stim_2q_ops"],
                        "stim_ticks": wl["stim_ticks"],
                        "dp_orbits": dp_typed["n_keys"] if ctrl != "Blind_Quotient_Ctrl" else dp_blind["n_keys"],
                        "dp_solve_ms": round(dp_ms, 3),
                        "window_horizon": dp_horizon,
                        "minimax_window_bound": mm_bound_val,
                        "within_minimax_bound": within_mm,
                        **sim,
                    })

    summary = {
        "staged_coh_n6_exact_parity": f"{parity_matches}/{parity_total}",
        "physical_p": 0.003,
        "d_fast": 3,
        "d_prot": 5,
        "dp_horizon": dp_horizon,
        "dp_max_error": dp_max_error,
        "trace_budget": default_trace_budget,
        "total_runs": len(rows),
        "by_regime_controller": {},
    }
    for d_bud in (1, 2):
        for ctrl in controllers:
            sub = [r for r in rows if r["decoder_budget"] == d_bud and r["controller"] == ctrl]
            comp = [r for r in sub if r["completed"]]
            summary["by_regime_controller"][f"D{d_bud}_{ctrl}"] = {
                "runs": len(sub),
                "completed_count": len(comp),
                "mean_total_cost_completed": round(statistics.mean(r["total_cost"] for r in comp), 4) if comp else None,
                "mean_step_cost_completed": round(statistics.mean(r["mean_step_cost"] for r in comp), 4) if comp else None,
                "mean_error_quanta_completed": round(statistics.mean(r["error_quanta_used"] for r in comp), 4) if comp else None,
                "mean_mwpm_us_completed": round(statistics.mean(r["mwpm_decode_us_total"] for r in comp), 4) if comp else None,
                "all_completed_within_minimax_window_bound": all(r["within_minimax_bound"] for r in comp if r["minimax_window_bound"] is not None),
            }
    return rows, summary


def load_qec_csv(path: Path) -> list[dict]:
    int_cols = {
        "distance", "rounds", "active_qubits", "padded_2d2_qubits", "stim_grid_qubits",
        "num_detectors", "dem_error_mechanisms", "shots", "logical_errors",
    }
    with path.open("r", encoding="utf-8") as f:
        return [
            {k: (int(v) if k in int_cols else float(v)) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-workloads", action="store_true", help="Reuse existing qec_calibration.csv and run Part 5 circuit workloads")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    if args.only_workloads and (results_dir / "qec_calibration.csv").is_file():
        print("=== Reusing existing Stim + PyMatching QEC Calibration ===")
        qec_rows = load_qec_csv(results_dir / "qec_calibration.csv")
    else:
        print("=== Step 1: Stim + PyMatching QEC Calibration ===")
        qec_rows = run_qec_calibration()
        write_csv(results_dir / "qec_calibration.csv", qec_rows)

        print("=== Step 2: Scalable N=3..12 Exactness & Quotient Scaling ===")
        exactness_rows, blind_rows, scaling_rows = run_scaling_and_exactness(qec_rows)
        write_csv(results_dir / "scalable_exactness.csv", exactness_rows)
        write_csv(results_dir / "scaling_benchmark.csv", scaling_rows)

        print("=== Step 3: QEC Noise, Code Distance & FC/PC Transition Regime Sweep ===")
        regime_rows = run_qec_regime_sweep(qec_rows)
        write_csv(results_dir / "qec_regime_transitions.csv", regime_rows)

        print("=== Step 4: Protection-Blind Mismatches Across N=3..5 and H=1..4 ===")
        blind_h_rows = run_blind_horizon_diagnostic(qec_rows)
        write_csv(results_dir / "blind_horizon_mismatches.csv", blind_h_rows)

        print("=== Step 5: Viability Saturation Across N=3..6, Budget b, and Decoder D_max ===")
        viab_rows = run_viability_saturation_sweep(qec_rows)
        write_csv(results_dir / "viability_saturation.csv", viab_rows)

    print("=== Step 6: Real Quantum Circuit Workloads (QFT, QAOA, MagicStateDistillation, N=6..12) ===")
    wl_rows, wl_summary = run_circuit_workload_traces(qec_rows)
    write_csv(results_dir / "circuit_workload_traces.csv", wl_rows)
    write_json(results_dir / "circuit_workload_summary.json", wl_summary)

    # Manifest with SHA-256 checksums
    files = sorted(p for p in results_dir.iterdir() if p.is_file() and p.name != "manifest_sha256.json")
    manifest = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "stim_version": stim.__version__,
        "pymatching_version": pymatching.__version__,
        "numpy_version": np.__version__,
        "total_runtime_seconds": round(time.perf_counter() - t_start, 3),
        "files": {f.name: sha256_bytes(f.read_bytes()) for f in files},
    }
    write_json(results_dir / "manifest_sha256.json", manifest)
    print(f"Done in {manifest['total_runtime_seconds']}s. Outputs in {results_dir}")


if __name__ == "__main__":
    main()
