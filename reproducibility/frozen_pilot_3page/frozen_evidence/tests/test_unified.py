"""Falsification tests for QPAGE-H1 unified pilot (not a hardware report)."""
from __future__ import annotations
import json
import math
from pathlib import Path
import pytest
from src import unified_paging as u


def test_state_space_injective_with_deallocation():
    assert len(u.STATES) == 73
    assert all(u.valid_state(s) for s in u.STATES)
    assert (u.ABSENT,)*3 in u.STATES
    assert (0,1,2) in u.STATES
    assert not u.valid_state((0,0,1))


def test_event_causality_and_lifecycle():
    s=(0,1,u.ABSENT)
    e=u.envelope(s)
    assert 'CREATE_2' in e and 'RELEASE_0' in e
    assert 'READ_2' not in e and 'COH_0_1' in e
    assert 'CREATE_0' not in e
    with pytest.raises(ValueError):u.options(s,'READ_2')


def test_create_release_does_not_clone():
    s=(0,1,u.ABSENT)
    a=u.options(s,'CREATE_2')
    assert a
    for x in a:
        assert x.next_state[0]==0 and x.next_state[1]==1
        assert len(u.occupied(x.next_state))==3
    r=u.options((0,1,2),'RELEASE_2')
    assert len(r)==1 and r[0].next_state==(0,1,u.ABSENT)


def test_same_step_pair_access():
    actions=u.options((0,1,2),'COH_0_2')
    assert actions
    assert all(a.next_state[0] in u.FAST_SLOTS and a.next_state[2] in u.FAST_SLOTS for a in actions)
    assert all(a.name != 'STAY' for a in actions)


def test_full_cold_swap_illegal_at_one_decoder():
    # Cold-to-fast needs two decoder tokens; never accepted at budget 1.
    for act in u.options((0,1,3),'READ_2'):
        assert act.decoder<=1
        assert 'SWAP_0_3'!=act.name and 'SWAP_1_3'!=act.name


def test_untested_physical_claim_fails_closed():
    for s in u.STATES:
        for e in u.envelope(s):
            for a in u.options(s,e):
                assert not u.valid_physical_claim(a)


def test_error_budget_applied():
    dp=u.RobustDP().solve_all()
    init=(0,1,2)
    t=('READ_0','COH_0_1','READ_2')
    r=u.rollout(dp,'exact_dp',t,init,budget=4)
    assert r['status']=='SUCCESS'
    assert r['error'] <= u.ERROR_BUDGET
    assert sum(step['error_used'] for step in r['history']) >= r['error']


def test_exact_dp_against_separate_recursive_minimax():
    for s in [(-1,-1,-1),(0,1,2),(0,1,3),(2,0,1),(0,-1,2),(-1,0,1),(3,1,2)]:
        for b in (0,1,3,4):
            a=u.RobustDP(horizon=2).value(0,s,b)
            ref=u.independent_reference(0,s,b,2)
            assert (math.isinf(a) and math.isinf(ref)) or abs(a-ref)<1e-8


def test_exact_and_shield_win_all_fixed_lifecycle_traces():
    dp=u.RobustDP().solve_all()
    traces=u.lifecycle_traces()
    assert len(traces)==781
    for tr in traces:
        for m in ('exact_dp','shield'):
            o=u.rollout(dp,m,tr)
            assert o['status']=='SUCCESS',(m,tr,o)
            assert o['cost'] <= dp.value(0,(0,1,2),u.ERROR_BUDGET)+1e-8


def test_greedy_failures_are_preserved_not_omitted():
    dp=u.RobustDP().solve_all()
    traces=u.lifecycle_traces()
    failed=[tr for tr in traces if u.rollout(dp,'greedy',tr)['status']!='SUCCESS']
    assert len(failed)==9,failed
    assert ('RELEASE_2','CREATE_2','READ_2') in failed


def test_reference_stats_monotonicity():
    dp=u.RobustDP().solve_all()
    win=[sum(math.isfinite(dp.value(0,s,b)) for s in u.STATES) for b in range(5)]
    assert win==sorted(win)
    assert win == [1,10,28,34,34]


def test_no_false_novelty_or_qpu_report():
    assert u.CONTRACT['contribution_status'].startswith('UNRESOLVED')
    assert 'no keys' in u.CONTRACT['qpu']


def test_checkpoint_resume_unchanged(tmp_path):
    a=u.run_experiment(tmp_path)
    b=u.run_experiment(tmp_path)
    assert a['checkpoint']=='NEW_EXECUTED'
    assert b['checkpoint']=='REUSED_VERIFIED'
    assert (tmp_path/'checksums.json').exists()


def test_tampered_checkpoint_rejected(tmp_path):
    u.run_experiment(tmp_path)
    with (tmp_path/'raw_results.json').open('ab') as f:f.write(b' ')
    with pytest.raises(RuntimeError,match='INVALIDATED'):
        u.run_experiment(tmp_path)


def test_tampered_lock_rejected(tmp_path):
    u.run_experiment(tmp_path)
    p=tmp_path/'science_lock.json'
    data=json.loads(p.read_text());data['contract_hash']='0'*64;p.write_text(json.dumps(data))
    with pytest.raises(RuntimeError,match='INVALIDATED'):
        u.run_experiment(tmp_path)


def test_zip_crc_and_checksum(tmp_path):
    import zipfile
    u.run_experiment(tmp_path)
    z=tmp_path.parent/'result.zip';u.package_results(tmp_path,z)
    assert zipfile.ZipFile(z).testzip() is None
    files=json.loads((tmp_path/'checksums.json').read_text())
    assert all(u.digest((tmp_path/name).read_bytes())==h for name,h in files.items())


def test_state_swap_involution():
    for s in u.STATES:
        for i,j in __import__('itertools').combinations(u.SLOTS,2):
            assert u.swap_state(u.swap_state(s,i,j),i,j)==s


def test_channel_probe_previously_checked_as_submodule():
    from src.legacy_channel_probe import isometric_migration_check, reference_entanglement_check
    r=isometric_migration_check(1,1j,math.pi/2)
    assert abs(r['branch_max_trace_distance'])<1e-10
    assert abs(r['whole_input_trace_distance']-.5)<1e-10
    assert abs(reference_entanglement_check()['whole_with_reference_trace_distance']-.5)<1e-10
