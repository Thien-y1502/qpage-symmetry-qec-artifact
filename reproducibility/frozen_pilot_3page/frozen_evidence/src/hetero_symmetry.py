"""Synthetic two-class resource sensitivity: exact class-preserving orbit quotient.

Still an ABSTRACT research falsifier.  HIGH priority page 0 has synthetic
residency and crossing-budget penalties, not real QEC/code/calibration data.
"""
from functools import lru_cache
import math

from . import unified_paging as p


def class_signature(state):
    occ=set(p.occupied(state))
    high=state[0]
    high_tier='ABSENT' if high==p.ABSENT else p.TIERS[high]
    low_occ={state[k] for k in (1,2) if state[k]!=p.ABSENT}
    return high_tier,(int(0 in low_occ)+int(1 in low_occ),int(2 in low_occ),int(3 in low_occ))


def class_representative(sig):
    high_tier,low_sig=sig
    if high_tier=='ABSENT':high=p.ABSENT
    elif high_tier=='FAST':high=0
    elif high_tier=='PROTECTED':high=2
    elif high_tier=='COLD':high=3
    else: raise ValueError(high_tier)
    avail=[i for i in (0,1,2,3) if i!=high]
    used=[]
    for kind,k in zip(('FAST','PROTECTED','COLD'),low_sig):
        possibilities=[s for s in avail if p.TIERS[s]==kind]
        if k>len(possibilities):raise ValueError(sig)
        used.extend(possibilities[:k])
    if len(used)>2: raise ValueError(sig)
    return (high,)+(tuple(used)+(p.ABSENT,)*(2-len(used)))


CLASS_SIGS=tuple(sorted({class_signature(s) for s in p.STATES}))


def decorated_cost_budget(state, act):
    """Two synthetic QEC classes with HIGH=p0; all units hypothetical."""
    new=act.next_state[0]
    tier='ABSENT' if new==p.ABSENT else p.TIERS[new]
    extra_cost = 0 if tier in ('FAST','ABSENT') else 0.8 if tier=='PROTECTED' else 2.5
    extra_budget = int(act.name.startswith('SWAP_') and
                       new!=state[0] and new!=p.ABSENT and state[0]!=p.ABSENT and
                       p.TIERS[new]!=p.TIERS[state[0]])
    return round(act.cost+extra_cost,8), act.error_units+extra_budget


class HeteroDP:
    def __init__(self,horizon,max_error=4, quotient=False, naive=False):
        self.horizon=horizon
        self.max_error=max_error
        self.quotient=quotient
        self.naive=naive
        self.calls=0
        self.transitions=0
        self.keys=CLASS_SIGS if quotient and not naive else (tuple(sorted({(int(0 in p.occupied(s))+int(1 in p.occupied(s)),int(2 in p.occupied(s)),int(3 in p.occupied(s))) for s in p.STATES})) if naive else p.STATES)
        self._v=lru_cache(None)(self._compute)

    def key(self,state):
        if self.naive:
            occ=p.occupied(state)
            return (int(0 in occ)+int(1 in occ),int(2 in occ),int(3 in occ))
        return class_signature(state) if self.quotient else state

    def representative(self,key):
        if self.naive:
            fast,prot,cold=key
            slots=tuple(range(fast)) + ((2,) if prot else ()) + ((3,) if cold else ())
            return slots+(p.ABSENT,)*(3-len(slots))
        return class_representative(key) if self.quotient else key

    def val(self,t,state,b):return self._v(t,self.key(state),b)

    def _compute(self,t,key,b):
        self.calls+=1
        if t==self.horizon:return 0.0
        state=self.representative(key)
        worst=-math.inf
        for ev in p.envelope(state):
            opts=[]
            for act in p.options(state,ev):
                self.transitions+=1
                price,eps=decorated_cost_budget(state,act)
                if eps>b:continue
                value=self._v(t+1,self.key(act.next_state),b-eps)
                if math.isfinite(value):opts.append(price+value)
            if not opts:return math.inf
            worst=max(worst,min(opts))
        return round(worst,8)

    def solve_all(self):
        for t in range(self.horizon+1):
            for key in self.keys:
                for b in range(self.max_error+1):
                    self._v(t,key,b)
        return self

    @property
    def cache_entries(self):return self._v.cache_info().currsize


def audit_hetero(horizons=(1,2,3,4)):
    report=[]; bad=[]
    for h in horizons:
        full=HeteroDP(h).solve_all()
        correct=HeteroDP(h,quotient=True).solve_all()
        naive=HeteroDP(h,naive=True).solve_all()
        eq_count=0; false_merges=0
        example=None
        for t in range(h+1):
            for state in p.STATES:
                for b in range(5):
                    ref=full.val(t,state,b)
                    est=correct.val(t,state,b)
                    est0=naive.val(t,state,b)
                    if not ((math.isinf(ref) and math.isinf(est)) or
                            (math.isfinite(ref) and math.isfinite(est) and abs(ref-est)<1e-7)):
                        bad.append({'h':h,'t':t,'state':state,'budget':b,'full':ref,'quotient':est})
                    else: eq_count+=1
                    mismatch=not ((math.isinf(ref) and math.isinf(est0)) or
                                  (math.isfinite(ref) and math.isfinite(est0) and abs(ref-est0)<1e-7))
                    if mismatch:
                        false_merges+=1
                        if example is None:
                            example={'horizon':h,'t':t,'state':list(state),'budget':b,
                                     'full_value':None if math.isinf(ref) else ref,
                                     'naive_quotient_value':None if math.isinf(est0) else est0}
        report.append({'horizon':h,'comparisons':73*(h+1)*5,'exact_matches':eq_count,
                       'full_states':73,'valid_class_orbits':len(CLASS_SIGS),
                       'naive_untyped_orbits':len(naive.keys),
                       'full_cache':full.cache_entries,'class_cache':correct.cache_entries,
                       'full_edges':full.transitions,'class_edges':correct.transitions,
                       'unsafe_untyped_mismatches':false_merges,'example':example})
    return report,bad
