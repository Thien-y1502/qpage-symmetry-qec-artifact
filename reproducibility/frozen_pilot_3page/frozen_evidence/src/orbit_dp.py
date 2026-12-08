"""Exact orbit-reduced Bellman reference for the LOCKED homogeneous QPAGE H1 pilot.

The transformation is standard group symmetry reduction, NOT an independently
novel quantum paging algorithm.  Applicable only when pages are permutation-
exchangeable and the FAST slots have identical primitive/channel semantics.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import combinations
import math
import sys
from pathlib import Path

try:
    from . import unified_paging as p
except ImportError:
    import unified_paging as p


def orbit_signature(state):
    """Coordinates are (#FAST, #PROTECTED, #COLD) occupied slots."""
    assert p.valid_state(state)
    occ = set(p.occupied(state))
    return (int(0 in occ) + int(1 in occ), int(2 in occ), int(3 in occ))


def representative(sig):
    """One canonical labeled representative for each joint page/FAST symmetry orbit."""
    nf, np_, nc = sig
    if not (0 <= nf <= 2 and np_ in (0, 1) and nc in (0, 1) and sum(sig) <= len(p.PAGES)):
        raise ValueError('Invalid symmetry signature: '+str(sig))
    positions = tuple(range(nf)) + ((2,) if np_ else ()) + ((3,) if nc else ())
    return positions + (p.ABSENT,) * (len(p.PAGES) - len(positions))


SIGNATURES = tuple(sorted({orbit_signature(s) for s in p.STATES}))


class OrbitDP:
    """Exact minimax state quotient; event action index is reconstructed online."""
    def __init__(self, horizon, max_error=p.ERROR_BUDGET, use_fast_slot_symmetry=True):
        self.horizon = int(horizon)
        self.max_error = max_error
        self.use_fast_slot_symmetry = bool(use_fast_slot_symmetry)
        self.calls = 0
        self.action_edges = 0
        self._value = lru_cache(None)(self._compute)
        if use_fast_slot_symmetry:
            self.sigs = SIGNATURES
        else:
            self.sigs = tuple(sorted({tuple(sorted(p.occupied(s))) for s in p.STATES}))

    def key(self, state):
        return orbit_signature(state) if self.use_fast_slot_symmetry else tuple(sorted(p.occupied(state)))

    def rep(self, key):
        if self.use_fast_slot_symmetry: return representative(key)
        return tuple(key) + (p.ABSENT,)*(len(p.PAGES)-len(key))

    def value(self, t, state, budget):
        return self._value(t, self.key(state), budget)

    def _compute(self, t, key, budget):
        self.calls += 1
        if t == self.horizon: return 0.0
        state = self.rep(key)
        worst = -math.inf
        for e in p.envelope(state):
            candidate = []
            for a in p.options(state,e):
                self.action_edges += 1
                if a.error_units > budget: continue
                v = self._value(t+1, self.key(a.next_state), budget-a.error_units)
                if math.isfinite(v): candidate.append(a.cost+v)
            if not candidate: return math.inf
            worst = max(worst, min(candidate))
        return round(worst,8)

    def solve_all(self):
        for t in range(self.horizon+1):
            for key in self.sigs:
                for b in range(self.max_error+1):
                    self._value(t,key,b)
        return self

    def online_action(self, t, state, b, event):
        """Choose minimax-optimal concrete action for arbitrary *labeled* state."""
        candidates = []
        for a in p.options(state,event):
            if a.error_units > b: continue
            v = self.value(t+1,a.next_state,b-a.error_units)
            if math.isfinite(v):
                candidates.append((a.cost+v,a.error_units,a.name,a))
        return min(candidates,key=lambda z:(z[0],z[1],z[2]))[3] if candidates else None

    @property
    def state_entries(self):
        return self._value.cache_info().currsize


def audit_exactness(horizons=(1,2,3,4,5),max_error=p.ERROR_BUDGET):
    records = []
    failures = []
    for horizon in horizons:
        full = p.RobustDP(horizon=horizon,max_error=max_error).solve_all()
        orb = OrbitDP(horizon,max_error).solve_all()
        orb_labeled = OrbitDP(horizon,max_error,False).solve_all()
        matched = 0
        finite = 0
        for t in range(horizon+1):
            for state in p.STATES:
                for b in range(max_error+1):
                    ref = full.value(t,state,b)
                    z = orb.value(t,state,b)
                    label_only = orb_labeled.value(t,state,b)
                    correct = (all(math.isinf(a) for a in (ref,z,label_only)) or
                               (all(math.isfinite(a) for a in (ref,z,label_only)) and
                                max(abs(ref-z),abs(ref-label_only)) <= 1e-7))
                    if not correct: failures.append({'horizon':horizon,'t':t,'state':state,'budget':b,
                                                     'full':ref,'orbit':z,'page_only':label_only})
                    else: matched += 1
                    finite += int(math.isfinite(ref))
        records.append({'horizon':horizon,'full_comparisons':len(p.STATES)*(horizon+1)*(max_error+1),
                        'matches':matched,'finite_values':finite,
                        'full_cache_entries':len(full._memo),'page_orbits':len(orb_labeled.sigs),
                        'page_orbit_cache_entries':orb_labeled.state_entries,
                        'joint_orbits':len(orb.sigs),'joint_orbit_cache_entries':orb.state_entries,
                        'full_action_edges':full.stats['transitions_evaluated'],
                        'page_orbit_edges':orb_labeled.action_edges,'joint_orbit_edges':orb.action_edges})
    return records, failures


def analytic_labeled_states(n_pages, n_slots):
    """Number of partial injections pages to slots (incl absent)."""
    return sum(math.comb(n_pages,k)*math.factorial(n_slots)//math.factorial(n_slots-k)
               for k in range(min(n_pages,n_slots)+1))


def analytic_tier_orbits(n_pages, tier_caps):
    """Only for slots indistinguishable WITHIN each tier; exhaustive cardinality."""
    from itertools import product
    return sum(1 for occ in product(*[range(z+1) for z in tier_caps]) if sum(occ) <= n_pages)


if __name__=='__main__':
    data, failures = audit_exactness()
    for rec in data: print(rec)
    print('TOTAL_FAILURES',len(failures))
    if failures: sys.exit(1)
