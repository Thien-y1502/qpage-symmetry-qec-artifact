import itertools, math, pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src import unified_paging as p
from src.orbit_dp import OrbitDP, SIGNATURES, orbit_signature, representative, audit_exactness,analytic_labeled_states,analytic_tier_orbits


def test_state_counts():
    assert len(p.STATES)==73 and len(SIGNATURES)==11
    assert analytic_labeled_states(3,4)==73
    assert analytic_tier_orbits(3,(2,1,1))==11


def test_representative_orbits():
    for s in p.STATES:
        key=orbit_signature(s)
        assert key in SIGNATURES
        assert orbit_signature(representative(key))==key


def test_full_vs_orbit_values():
    rows,failures=audit_exactness((1,2,3,4,5))
    assert not failures, failures[:3]
    assert sum(row['full_comparisons'] for row in rows)==73*5*sum(range(2,7))


def test_online_action_value_optimal():
    for h in (1,2,3):
        full=p.RobustDP(horizon=h).solve_all()
        orb=OrbitDP(h).solve_all()
        for t in range(h):
            for s in p.STATES:
                for b in range(5):
                    if not math.isfinite(full.value(t,s,b)):
                        continue
                    for e in p.envelope(s):
                        ref=full.policy.get((t,s,b,e))
                        act=orb.online_action(t,s,b,e)
                        assert (ref is None)==(act is None),(h,t,s,b,e)
                        if act is not None:
                            a=act.cost+full.value(t+1,act.next_state,b-act.error_units)
                            v=ref.cost+full.value(t+1,ref.next_state,b-ref.error_units)
                            assert abs(a-v)<1e-7,(h,t,s,b,e,a,v)


def test_no_coherence_physically_certified():
    for s in p.STATES:
        for e in p.envelope(s):
            assert all(not p.valid_physical_claim(a) for a in p.options(s,e))


def test_symmetry_breaks_with_page_specific_cost():
    # A demonstration that treating differently protected pages as exchangeable
    # would be false, independent of all QPU facts.
    state_a=(0,2,-1)
    state_b=(2,0,-1)
    assert orbit_signature(state_a)==orbit_signature(state_b)
    # If p0 incurs extra per-step protection cost when in PROTECTED, difference.
    def hetero_cost(s): return 5*(s[0]==2)
    assert hetero_cost(state_a)!=hetero_cost(state_b)


def test_symmetry_breaks_with_unknown_channel_signature():
    # Same location occupancy does not mean same channel instrument.
    state_a=(0,2,-1)
    state_b=(2,0,-1)
    sig={0:'WHICH_PATH_CERTIFIED',1:'CHANNEL_UNRESOLVED'}
    assert orbit_signature(state_a)==orbit_signature(state_b)
    assert sig[0]!=sig[1]
