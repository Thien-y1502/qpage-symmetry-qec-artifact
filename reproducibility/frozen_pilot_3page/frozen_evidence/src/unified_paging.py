#!/usr/bin/env python3
"""QPAGE-H1 unified online paging reference model (2026-10-20).

A deliberately SMALL, ABSTRACT logical-memory model for falsifying the system
contract.  NOT a hardware-calibrated QEC simulator, a new algorithm, a physical
migration certificate, or evidence of quantum computational advantage.

A memory state maps logical pages to physical locations or to ABSENT (-1).
Every policy observes the current public event, not future events.  The online
uncertainty model gives the public set of possible future state-valid events.

A quantum-preserving MOVE is ASSUMED to implement ideal reversible SWAP of the
underlying unknown page, with an identity channel on arbitrary reference R.
Stage error charges are ASSUMED conservative upper bounds, NOT measured QEC
errors.  Correlated environments invalidate additive certificate use unless a
composable conditional channel bound is separately supplied.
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
import sys
import time
import zipfile

MODEL_ID = 'QPAGE-H1-UNIFIED-PAGING-ABSTRACT-20261020'
ABSENT = -1
PAGES = (0, 1, 2)
SLOTS = (0, 1, 2, 3)
TIERS = ('FAST', 'FAST', 'PROTECTED', 'COLD')
FAST_SLOTS = (0, 1)
HORIZON = 3
ERROR_BUDGET = 4
DECODER_BUDGET = 1
# These dimensionless values are assumed pilot settings, NOT empirical QPU data.
RESIDENCE_COST = {'FAST': 4.0, 'PROTECTED': 1.0, 'COLD': 0.25}
MOVE_COST = {'FF': 0.05, 'FP': 1.0, 'FC': 3.0, 'PC': 0.5}
CREATE_COST = 0.2
RELEASE_COST = 0.1
# The *physical realizability* of a coherent swap is NOT established.
PRIMITIVE_LIBRARY = {
    'FF': {'decoder': 0, 'epsilon_units': 0, 'channel_model': 'IDEAL_SWAPPED_QUBIT_NO_ENVIRONMENT'},
    'FP': {'decoder': 1, 'epsilon_units': 1, 'channel_model': 'HYPOTHETICAL_CHANNEL_BOUND_NOT_QPU_VALIDATED'},
    'FC': {'decoder': 2, 'epsilon_units': 2, 'channel_model': 'HYPOTHETICAL_CHANNEL_BOUND_NOT_QPU_VALIDATED'},
    'PC': {'decoder': 1, 'epsilon_units': 1, 'channel_model': 'HYPOTHETICAL_CHANNEL_BOUND_NOT_QPU_VALIDATED'},
}
CONTRACT = {
    'id': MODEL_ID,
    'research_question': 'Online admission, release, placement, eviction, migration and coherent access for heterogeneous quantum memory under causal and certificate gates',
    'status': 'FINITE_MODEL_REFERENCE_ONLY_NOVELTY_UNRESOLVED',
    'tier_model': list(TIERS), 'pages': list(PAGES),
    'state': 'injective positions for active logical pages, -1 means absent, plus remaining channel-error-budget units',
    'current_event_visibility': 'event observed BEFORE same-slot action',
    'future_information': 'public envelope of all state-valid events, no future realized trace',
    'events': ['IDLE','CREATE_i','RELEASE_i','READ_i','COH_i_j'],
    'actions': ['STAY','CREATE','RELEASE','SWAP'],
    'coherence': 'COH event may not measure quantum address; action must carry whole-address--data certificate, here ideal unitary or assumed bound only',
    'coherence_assumption': 'No path/syndrome information leaks into inaccessible environment; invalid for general CPTP black box',
    'certification_truth': 'all numerical epsilon charges hypothetical; physical QEC and noisy quantum channel NOT IMPLEMENTED',
    'qec': 'abstract tier labels only; no logical syndrome-extraction/decoding cycle or physical code conversion',
    'decoder_budget_per_step': DECODER_BUDGET,
    'risk_budget_units': ERROR_BUDGET,
    'error_accounting': 'additive assumed per-action half-diamond upper bounds, only if conditional channel and memorylessness assumptions verified',
    'horizon': HORIZON,
    'objective': 'min worst-case SUM of synthetic migration+post-step residency costs over state-valid event sequences, infinity for missed deadlines',
    'strongest_baseline': 'exact robust Bellman DP with same states/actions/envelope/certificate gates',
    'ablation': 'unshielded immediate-cost greedy with same available actions',
    'candidate': 'viability-gated myopic cost, expected to be safe but potentially cost-inferior to robust DP',
    'contribution_status': 'UNRESOLVED; inherited DP and viability results are NOT novelty',
    'qpu': 'NOT_AUTHORIZED_NOT_READY; no keys, SDK, remote calls, jobs or spark usage',
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    atomic_write(path, json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False).encode() + b'\n')


def write_csv(path, rows):
    import io
    rows = list(rows)
    if not rows:
        raise ValueError('CSV must contain data')
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, buf.getvalue().encode())


def valid_state(state):
    return (len(state) == len(PAGES) and all(p in SLOTS or p == ABSENT for p in state)
            and len([p for p in state if p != ABSENT]) == len(set(p for p in state if p != ABSENT)))


def enumerate_states():
    return tuple(s for s in itertools.product((ABSENT, *SLOTS), repeat=len(PAGES)) if valid_state(s))


STATES = enumerate_states()


def occupied(state):
    return {v for v in state if v != ABSENT}


def live(state):
    return tuple(p for p in PAGES if state[p] != ABSENT)


def envelope(state):
    """State-valid PUBLIC requests; creation/release are explicit authority."""
    active = live(state)
    inactive = [p for p in PAGES if p not in active]
    e = ['IDLE']
    if len(occupied(state)) < len(SLOTS):
        e += ['CREATE_'+str(p) for p in inactive]
    e += ['RELEASE_'+str(p) for p in active]
    e += ['READ_'+str(p) for p in active]
    e += ['COH_'+str(i)+'_'+str(j) for i, j in itertools.combinations(active, 2)]
    return tuple(e)


def parse_event(event):
    p = event.split('_')
    if p[0] == 'IDLE' and len(p) == 1:
        return 'IDLE', ()
    if p[0] in ('CREATE', 'RELEASE', 'READ') and len(p) == 2:
        return p[0], (int(p[1]),)
    if p[0] == 'COH' and len(p) == 3:
        return 'COH', (int(p[1]), int(p[2]))
    raise ValueError('Invalid event: '+event)


def kind_of_swap(i, j):
    a, b = TIERS[i], TIERS[j]
    if a == b == 'FAST':
        return 'FF'
    pair = {a,b}
    if pair == {'FAST','PROTECTED'}: return 'FP'
    if pair == {'FAST','COLD'}: return 'FC'
    if pair == {'PROTECTED','COLD'}: return 'PC'
    raise ValueError('Unsupported tier swap')


def swap_state(state, i, j):
    return tuple(j if x == i else i if x == j else x for x in state)


@dataclass(frozen=True)
class Action:
    name: str
    next_state: tuple[int, ...]
    cost: float
    decoder: int
    error_units: int
    assumed_channel: str


def stage_cost(s, move_cost):
    return round(move_cost + sum(RESIDENCE_COST[TIERS[slot]] for slot in s if slot != ABSENT), 8)


def options(state, event, *, budget=DECODER_BUDGET, include_untested=False):
    """Generation uses single-step state and known current event only.

    Every listed SWAP is *hypothetically* phase-safe. Setting include_untested
    exposes PC/FC as a sensitivity check, NEVER a physically certified action.
    """
    if not valid_state(state) or event not in envelope(state):
        raise ValueError('Out-of-envelope event/state')
    operation, pages = parse_event(event)
    out = []
    if operation == 'CREATE':
        p = pages[0]
        for dest in SLOTS:
            if dest in occupied(state): continue
            nxt = tuple(dest if q == p else state[q] for q in PAGES)
            out.append(Action(f'CREATE_{p}_AT_{dest}', nxt, stage_cost(nxt,CREATE_COST),0,0,'PREPARE_NEW_PAGE_NO_QPU'))
    elif operation == 'RELEASE':
        p = pages[0]
        nxt = tuple(ABSENT if q == p else state[q] for q in PAGES)
        out.append(Action(f'RELEASE_{p}',nxt,stage_cost(nxt,RELEASE_COST),0,0,'AUTHORIZED_DISCARD'))
    else:
        if (operation == 'IDLE' or all(state[p] in FAST_SLOTS for p in pages)):
            out.append(Action('STAY',state,stage_cost(state,0.0),0,0,'IDENTITY'))
        for i,j in itertools.combinations(SLOTS,2):
            nxt = swap_state(state,i,j)
            if nxt == state: continue
            if any(nxt[p] not in FAST_SLOTS for p in pages): continue
            kind=kind_of_swap(i,j)
            spec=PRIMITIVE_LIBRARY[kind]
            if spec['decoder']>budget: continue
            # PC is not physically characterized, so the default safe library
            # only includes FF/FP. This is a MODEL choice, not a quantum result.
            if kind == 'PC' and not include_untested: continue
            out.append(Action(f'SWAP_{i}_{j}',nxt,stage_cost(nxt,MOVE_COST[kind]),
                              spec['decoder'],spec['epsilon_units'],spec['channel_model']))
    return sorted(out,key=lambda a:(a.cost,a.error_units,a.name))


def valid_physical_claim(action):
    """Fail closed: ideal/hypothetical model never certifies hardware."""
    return False


class RobustDP:
    def __init__(self, horizon=HORIZON, max_error=ERROR_BUDGET, include_untested=False):
        self.horizon=horizon
        self.max_error=max_error
        self.include_untested=include_untested
        self.values={}
        self.policy={}
        self.stats={'event_visits':0,'transitions_evaluated':0,'robust_states':0}
        self._memo={}

    def value(self,t,state,b):
        key=(t,state,b)
        if key in self._memo: return self._memo[key]
        self.stats['event_visits']+=1
        if t==self.horizon:
            self._memo[key]=0.0
            return 0.0
        worst=-math.inf
        chosen={}
        for event in envelope(state):
            vals=[]
            for action in options(state,event,include_untested=self.include_untested):
                self.stats['transitions_evaluated']+=1
                if action.error_units > b:continue
                v=self.value(t+1,action.next_state,b-action.error_units)
                if math.isfinite(v):
                    vals.append((action.cost+v,action.error_units,action.name,action))
            if not vals:
                self._memo[key]=math.inf
                return math.inf
            z=min(vals,key=lambda a:(a[0],a[1],a[2]))
            chosen[event]=z[3]
            worst=max(worst,z[0])
        self._memo[key]=round(worst,8)
        for event,action in chosen.items():
            self.policy[(t,state,b,event)]=action
        return self._memo[key]

    def solve_all(self):
        start=time.perf_counter()
        for t in range(self.horizon,-1,-1):
            for s in STATES:
                for b in range(self.max_error+1):
                    self.value(t,s,b)
        self.stats['time_seconds']=round(time.perf_counter()-start,7)
        self.stats['memoized_values']=len(self._memo)
        self.stats['robust_states']=sum(1 for s in STATES if math.isfinite(self.value(0,s,self.max_error)))
        return self


def shield_action(controller,t,s,b,event):
    """Safety-only policy: minimum immediate cost among next winning states."""
    candidates=[]
    for a in options(s,event,include_untested=controller.include_untested):
        if a.error_units>b:continue
        if math.isfinite(controller.value(t+1,a.next_state,b-a.error_units)):
            candidates.append(a)
    return min(candidates,key=lambda a:(a.cost,a.error_units,a.name)) if candidates else None


def greedy_action(s,b,event,include_untested=False):
    choices=[a for a in options(s,event,include_untested=include_untested) if a.error_units<=b]
    return choices[0] if choices else None


def rollout(controller, method, events, init=(0,1,2), budget=ERROR_BUDGET):
    state=init
    used=0
    cost=0.0
    error=0
    history=[]
    decoder_total=0
    for t,event in enumerate(events):
        if event not in envelope(state):
            return {'status':'INAPPLICABLE_TRACE','cost':None,'error':error,'steps':t,'history':history,'decoder_total':decoder_total}
        b=budget-error
        if method=='exact_dp':
            action=controller.policy.get((t,state,b,event))
        elif method=='shield':
            action=shield_action(controller,t,state,b,event)
        elif method=='greedy':
            action=greedy_action(state,b,event)
        else: raise ValueError(method)
        if action is None:
            return {'status':'FAILED_DEADLINE_OR_ROBUST_SAFETY','cost':None,'error':error,'steps':t,'history':history,'decoder_total':decoder_total}
        if action.error_units>b or action.decoder>DECODER_BUDGET:
            raise AssertionError('Invalid chosen action')
        cost+=action.cost
        error+=action.error_units
        decoder_total+=action.decoder
        history.append({'t':t,'event':event,'action':action.name,
                        'positions':list(action.next_state),'error_used':error})
        state=action.next_state
    return {'status':'SUCCESS','cost':round(cost,8),'error':error,'steps':len(events),'history':history,'decoder_total':decoder_total}


def enumerate_adaptive_traces(max_depth=3,initial=(0,1,2)):
    """Enumerate all strings of possible requests for *some* valid action path.

    Actual policy trajectories may invalidate a trace; such rows must be
    excluded from success-rate comparisons to avoid incomparable populations.
    """
    frontier=[(initial,())]
    for _ in range(max_depth):
        nxt=[]
        for s,tr in frontier:
            for e in envelope(s):
                for a in options(s,e):
                    nxt.append((a.next_state,tr+(e,)))
        frontier=nxt
    return {tr for _,tr in frontier}


def lifecycle_traces(initial_live=(0, 1, 2), depth=HORIZON):
    """All legal PUBLIC event strings; independent of policy placement.

    Each CREATE requires a currently absent page, each RELEASE an active page.
    The total page count <= three and location capacity four, so storage does
    not affect event *availability*. All methods face the same trace strings.
    """
    records=[(frozenset(initial_live),())]
    for _ in range(depth):
        next_records=[]
        for living,trace in records:
            ev=['IDLE']
            ev.extend('CREATE_'+str(p) for p in PAGES if p not in living)
            ev.extend('RELEASE_'+str(p) for p in sorted(living))
            ev.extend('READ_'+str(p) for p in sorted(living))
            ev.extend('COH_'+str(i)+'_'+str(j) for i,j in itertools.combinations(sorted(living),2))
            for e in ev:
                op,pp=parse_event(e)
                updated=(living|frozenset(pp)) if op=='CREATE' else (living-frozenset(pp)) if op=='RELEASE' else living
                next_records.append((updated,trace+(e,)))
        records=next_records
    return [tr for _,tr in records]


def independent_reference(t,s,b,horizon,*,_cache=None):
    """Independent brute-force nested minimax: no RobustDP cache/policy reuse."""
    if t==horizon: return 0.0
    worst=-math.inf
    for ev in envelope(s):
        candidates=[]
        for act in options(s,ev):
            if act.error_units <= b:
                future=independent_reference(t+1,act.next_state,b-act.error_units,horizon)
                if math.isfinite(future):candidates.append(act.cost+future)
        if not candidates:return math.inf
        worst=max(worst,min(candidates))
    return round(worst,8)


def check_invariants():
    """Adversarial tests for create/release, causal events and certificates."""
    assert len(STATES)==73,len(STATES)
    for s in STATES:
        assert valid_state(s)
        for e in envelope(s):
            actions=options(s,e)
            for a in actions:
                assert valid_state(a.next_state)
                assert a.decoder<=DECODER_BUDGET
                assert a.error_units>=0
                if e.startswith('COH'):
                    assert all(a.next_state[p] in FAST_SLOTS for p in parse_event(e)[1])
                if e.startswith('CREATE'):
                    p=parse_event(e)[1][0]
                    assert s[p]==ABSENT and a.next_state[p]!=ABSENT
                if e.startswith('RELEASE'):
                    p=parse_event(e)[1][0]
                    assert s[p]!=ABSENT and a.next_state[p]==ABSENT
    return True


def run_experiment(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    contract_hash=digest(canonical(CONTRACT))
    science_lock=root/'science_lock.json'
    scientific={'contract_hash':contract_hash,'source_sha256':digest(Path(__file__).read_bytes()),
                'note':'stable content hash, not runtime timestamp'}
    if science_lock.exists():
        stored=json.loads(science_lock.read_text())
        if stored!=scientific:
            raise RuntimeError('INVALIDATED: config/source science lock differs')
    else: write_json(science_lock,scientific)
    results_path=root/'raw_results.json'
    if results_path.exists():
        raw=results_path.read_bytes()
        verified=root/'raw_sha256.txt'
        if not verified.exists() or verified.read_text().strip()!=digest(raw):
            raise RuntimeError('INVALIDATED: raw checkpoint hash mismatch')
        obj=json.loads(raw)
        if obj['science_lock']!=scientific:
            raise RuntimeError('INVALIDATED: science identity changed')
        checkpoint='REUSED_VERIFIED'
    else:
        assert check_invariants()
        model=RobustDP().solve_all()
        checks=[]
        # independent minimax, genuinely separate recursion with horizon 2
        selected=[(-1,-1,-1),(0,1,2),(2,0,1),(0,1,3),(0,2,-1),(-1,0,1),(3,1,2)]
        for s in selected:
            for b in (0,1,3,4):
                assert valid_state(s)
                a=RobustDP(horizon=2,max_error=4).value(0,s,b)
                bval=independent_reference(0,s,b,2)
                assert (math.isinf(a) and math.isinf(bval)) or abs(a-bval)<1e-8, (s,b,a,bval)
                checks.append({'state':list(s),'budget':b,'dp':None if math.isinf(a) else a,
                               'oracle':None if math.isinf(bval) else bval,'matched':True})
        # Frontier of state/event pairs, not samples from a stochastic population.
        pair_rows=[]
        for s in STATES:
            for event in envelope(s):
                moves=options(s,event)
                pair_rows.append({'state':str(s),'event':event,'n_legal_actions':len(moves),
                                  'coherent':int(event.startswith('COH')),
                                  'state_is_robust_winning':int(math.isfinite(model.value(0,s,ERROR_BUDGET)))})
        # Find an explicit state-event case in which a myopic viable action
        # differs from the minimax action (if such a case exists).
        policy_divergence=[]
        for s in STATES:
            for b in range(ERROR_BUDGET+1):
                if not math.isfinite(model.value(0,s,b)):continue
                for e in envelope(s):
                    dp_a=model.policy.get((0,s,b,e))
                    sh_a=shield_action(model,0,s,b,e)
                    if dp_a is not None and sh_a is not None and dp_a.name!=sh_a.name:
                        policy_divergence.append({'state':list(s),'budget':b,'event':e,
                                                  'dp':dp_a.name,'shield':sh_a.name})
        # Check comparable rollout on policy-compatible traces.  The dataset
        # records only trace strings valid for every observed policy state.
        init=(0,1,2)
        sample_traces=[('READ_0','COH_0_1','READ_2'),('IDLE','READ_2','COH_0_1'),
                       ('RELEASE_2','CREATE_2','READ_2'),('READ_1','IDLE','READ_0'),
                       ('READ_0','READ_2','READ_1')]
        rollouts=[]
        for trace in sample_traces:
            rec={m:rollout(model,m,trace,init=init) for m in ('exact_dp','shield','greedy')}
            rollouts.append({'trace':'>'.join(trace),**{m+'_status':rec[m]['status'] for m in rec},
                             **{m+'_cost':rec[m]['cost'] for m in rec}})
        # Enumerate identical lifecycle event strings for each policy.  Legal
        # events are defined by the live page set, not the policy's placement.
        # This tests CREATE/RELEASE as well as READ/COH without cherry-picking.
        exhaustive=[]
        all_traces=lifecycle_traces(depth=HORIZON)
        for trace in all_traces:
            rec={m:rollout(model,m,trace,init=init) for m in ('exact_dp','shield','greedy')}
            for m,r in rec.items():
                exhaustive.append({'trace':'>'.join(trace), 'method':m,'status':r['status'],
                                   'cost_if_success':r['cost'], 'error_used':r['error'],
                                   'decoder_total':r.get('decoder_total',0)})
        method_summary=[]
        for m in ('exact_dp','shield','greedy'):
            rows=[r for r in exhaustive if r['method']==m]
            success=[r for r in rows if r['status']=='SUCCESS']
            method_summary.append({'method':m,'n_trace':len(rows),
                                   'n_success':len(success),'n_failure':len(rows)-len(success),
                                   'n_inapplicable':sum(r['status']=='INAPPLICABLE_TRACE' for r in rows),
                                   'success_rate':len(success)/len(rows),
                                   'mean_cost_cond_success':round(sum(r['cost_if_success'] for r in success)/len(success),6) if success else None,
                                   'max_cost_cond_success':max((r['cost_if_success'] for r in success),default=None)})
        obj={'model_id':MODEL_ID,'science_lock':scientific,'n_states':len(STATES),
             'max_budget':ERROR_BUDGET,'horizon':HORIZON,
             'exact_dp':{'winning_initial':math.isfinite(model.value(0,init,ERROR_BUDGET)),
                         'initial_worst_cost':(model.value(0,init,ERROR_BUDGET) if math.isfinite(model.value(0,init,ERROR_BUDGET)) else None),
                         'stats':model.stats,
                         'winning_counts_by_budget':{str(b):sum(math.isfinite(model.value(0,s,b)) for s in STATES) for b in range(ERROR_BUDGET+1)}},
             'oracle_tests':checks,'policy_divergence':policy_divergence[:120],
             'n_policy_divergence_total':len(policy_divergence),
             'policy_examples':rollouts,'state_event_rows':pair_rows,
             'matched_lifecycle_traces':exhaustive,'method_summary':method_summary,
             'qpu_gate':'NOT_READY',
             'method_novelty':'UNRESOLVED; exact DP and viability kernel inherited',
             'synthetic_parameters':True,'physical_qec_executed':False}
        write_json(results_path,obj)
        atomic_write(root/'raw_sha256.txt',(digest(results_path.read_bytes())+'\n').encode())
        checkpoint='NEW_EXECUTED'
    write_json(root/'contract.json',CONTRACT)
    write_json(root/'execution_metadata.json',{'runtime':'Python '+sys.version.split()[0],
                 'platform':platform.platform(),'checkpoint_status':checkpoint,
                 'credentials_read':False,'qpu_jobs_submitted':0,'backend_hardware_observed':False})
    write_csv(root/'state_event_table.csv',obj['state_event_rows'])
    write_csv(root/'oracle.csv',obj['oracle_tests'])
    write_csv(root/'rollouts.csv',obj['policy_examples'])
    write_csv(root/'matched_trace_results.csv',obj['matched_lifecycle_traces'])
    write_csv(root/'summary_by_method.csv',obj['method_summary'])
    write_json(root/'decision.json',{'software_gate':'PASS_FINITE_MODEL' if len(obj['oracle_tests'])==28 else 'FAIL',
                                    'main_contribution':'ONLINE_PAGING_UNIFIED_NOT_CCLM_SEPARATE',
                                    'novelty':'UNRESOLVED','physical_qec':'NOT_TESTED',
                                    'qpu':'NO_GO',
                                    'reason':'No physical-code conversion, validated channel certificate, or algorithmic advantage over exact DP established'})
    names=['science_lock.json','raw_results.json','raw_sha256.txt','contract.json','execution_metadata.json','state_event_table.csv','oracle.csv','rollouts.csv','matched_trace_results.csv','summary_by_method.csv','decision.json']
    integrity={name:digest((root/name).read_bytes()) for name in names}
    write_json(root/'checksums.json',integrity)
    return {'checkpoint':checkpoint,'n_traces':obj['method_summary'][0]['n_trace'],'n_states':obj['n_states'],'oracle_checks':len(obj['oracle_tests']),
            'initial_winning':obj['exact_dp']['winning_initial'],
            'initial_cost':obj['exact_dp']['initial_worst_cost'],
            'policy_divergence_n':obj['n_policy_divergence_total'],
            'files':len(names),'root':str(root)}


def package_results(root,target):
    root=Path(root);target=Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(root.iterdir()):
            if f.is_file():z.write(f,arcname=f.name)
    with zipfile.ZipFile(target) as z:
        bad=z.testzip()
        if bad:raise RuntimeError('ZIP CRC failure: '+bad)
    return str(target)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=Path('results_unified'))
    ap.add_argument('--zip',type=Path,default=None)
    args=ap.parse_args()
    result=run_experiment(args.output)
    if args.zip:result['results_zip']=package_results(args.output,args.zip)
    print(json.dumps(result,indent=2))
