"""Deterministic QPAGE-H1 CPU evidence + repeated runtime samples.
All costs in the new two-class study are synthetic illustrative units.
"""
from pathlib import Path
import csv
import hashlib
import json
import platform
import statistics
import sys
import time

from . import unified_paging as pilot
from .orbit_dp import OrbitDP,audit_exactness,analytic_labeled_states,analytic_tier_orbits
from .hetero_symmetry import HeteroDP,audit_hetero

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'


def dump_csv(name,rows):
    assert rows
    with (DATA/name).open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader();out.writerows(rows)


def run():
    DATA.mkdir(exist_ok=True)
    hom,bad=audit_exactness((1,2,3,4,5)); assert not bad,bad[:3]
    typed,bad2=audit_hetero((1,2,3,4));assert not bad2,bad2[:3]
    dump_csv('homogeneous_exactness.csv',hom)
    # example counterexample kept as separate field not in the CSV by flattening JSON
    dump_csv('heterogeneous_exactness.csv',[{k:v for k,v in row.items() if k!='example'} for row in typed])
    (DATA/'heterogeneous_failure_examples.json').write_text(json.dumps([x['example'] for x in typed],indent=2)+'\n')
    # CPU wall timing is DESCRIPTIVE (same host); no independent replication.
    timings=[]
    for regime in ('homogeneous','two_class'):
        for h in (2,3,4,5,8):
            for rep in range(21):
                # Alternating order controls basic first-run bias, no deliberate warmup advantage.
                algos=('orbit','full') if rep%2 else ('full','orbit')
                for which in algos:
                    begin=time.perf_counter_ns()
                    if regime=='homogeneous':
                        model=(pilot.RobustDP(horizon=h) if which=='full' else OrbitDP(h)).solve_all()
                        edges=model.stats['transitions_evaluated'] if which=='full' else model.action_edges
                        entries=len(model._memo) if which=='full' else model.state_entries
                    else:
                        model=HeteroDP(h,quotient=(which=='orbit')).solve_all()
                        edges=model.transitions
                        entries=model.cache_entries
                    ms=(time.perf_counter_ns()-begin)/1e6
                    timings.append({'regime':regime,'horizon':h,'rep':rep,'method':which,
                                    'elapsed_ms':round(ms,6),'state_cache_entries':entries,
                                    'action_edges':edges})
    dump_csv('runtime_raw.csv',timings)
    summary=[]
    for reg in ('homogeneous','two_class'):
        for h in (2,3,4,5,8):
            row={'regime':reg,'horizon':h}
            for which in ('full','orbit'):
                runs=sorted(v['elapsed_ms'] for v in timings if v['regime']==reg and v['horizon']==h and v['method']==which)
                row[f'{which}_median_ms']=round(statistics.median(runs),6)
                row[f'{which}_q1_ms']=round(runs[5],6)
                row[f'{which}_q3_ms']=round(runs[15],6)
                row[f'{which}_cache']=next(v['state_cache_entries'] for v in timings if v['regime']==reg and v['horizon']==h and v['method']==which)
                row[f'{which}_edges']=next(v['action_edges'] for v in timings if v['regime']==reg and v['horizon']==h and v['method']==which)
            row['median_runtime_ratio_full_over_orbit']=round(row['full_median_ms']/row['orbit_median_ms'],3)
            summary.append(row)
    dump_csv('runtime_summary.csv',summary)
    # Combinatorial counts are ANALYTICAL, not timings or tested large system.
    scales=[]
    for n,caps in ((3,(2,1,1)),(5,(2,2,1)),(6,(3,2,1)),(10,(4,2,2))):
        m=sum(caps)
        scales.append({'pages':n,'tier_capacities':str(caps),'physical_slots':m,
                       'labeled_partial_injections':analytic_labeled_states(n,m),
                       'occupation_orbits_under_full_within_tier_exchangeability':analytic_tier_orbits(n,caps),
                       'computed_not_benchmarked':True})
    dump_csv('analytic_scaling_counts.csv',scales)
    # Independent new execution of historical finite pilot, not a new hardware experiment.
    archived_dir=DATA/'rerun_unified_pilot'
    pilot_result=pilot.run_experiment(archived_dir)
    (DATA/'rerun_pilot_manifest.json').write_text(json.dumps(pilot_result,indent=2)+'\n')
    meta={'run_kind':'CPU_ONLY; no OpenQuantum calls, no GPU, no QPU',
          'python':sys.version,'platform':platform.platform(),
          'new_qpu_jobs':0,'statistical_unit':'finite model state/horizon, not independent random draws',
          'timing_repeats_per_method_horizon_regime':21,
          'source_synthetic':True,'hardware_certified':False,
          'inference_limits':'The quotient is exact only under the stated group automorphisms; large-n table is count-only.',
          'source_homology':'reused locked src/unified_paging.py without editing; newer orbit code independent'}
    (DATA/'execution.json').write_text(json.dumps(meta,indent=2)+'\n')
    hashes={}
    for f in sorted(DATA.rglob('*')):
        if f.is_file() and f.name not in ('file_sha256.json','console_run_log.json'):
            hashes[str(f.relative_to(DATA))]=hashlib.sha256(f.read_bytes()).hexdigest()
    (DATA/'file_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps({'total_homogeneous_values':sum(x['matches'] for x in hom),
                      'total_typed_values':sum(x['exact_matches'] for x in typed),
                      'wrong_naive_typed_quotient':sum(x['unsafe_untyped_mismatches'] for x in typed),
                      'historical_rerun':pilot_result,'runtime_summary':summary},indent=2))


if __name__=='__main__':run()
