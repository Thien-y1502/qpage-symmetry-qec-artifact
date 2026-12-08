"""Independent mechanical verifier for all released files and headline counts."""
import csv,hashlib,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'


def rows(name):return list(csv.DictReader((D/name).open()))


def main():
    sha=json.loads((D/'file_sha256.json').read_text())
    for fn,expected in sha.items():
        assert hashlib.sha256((D/fn).read_bytes()).hexdigest()==expected,fn
    hom=rows('homogeneous_exactness.csv')
    het=rows('heterogeneous_exactness.csv')
    assert len(hom)==5 and len(het)==4
    assert sum(int(r['matches']) for r in hom)==7300
    assert all(r['matches']==r['full_comparisons'] for r in hom)
    assert sum(int(r['exact_matches']) for r in het)==5110
    assert sum(int(r['unsafe_untyped_mismatches']) for r in het)==343
    assert all(r['exact_matches']==r['comparisons'] for r in het)
    assert all(int(r['joint_orbits'])==11 and int(r['page_orbits'])==15 for r in hom)
    assert all(int(r['valid_class_orbits'])==25 for r in het)
    ref=json.loads((D/'rerun_unified_pilot'/'raw_results.json').read_text())
    assert len(ref['method_summary'])==3
    assert [r['n_success'] for r in ref['method_summary']]==[781,781,772]
    assert ref['n_policy_divergence_total']==0
    timing=rows('runtime_raw.csv')
    assert len(timing)==2*5*21*2
    assert all(float(r['elapsed_ms'])>0 for r in timing)
    scaling=rows('analytic_scaling_counts.csv')
    assert [int(r['labeled_partial_injections']) for r in scaling]==[73,1546,13327,12975561]
    print(json.dumps({'sha256_files':len(sha),'homogeneous_exact_checks':7300,'typed_exact_checks':5110,
                     'naive_quotient_wrong_comparisons':343,'runtime_observations':len(timing),
                     'baseline_successes':[781,781,772],'qpu_jobs':0},indent=2))

if __name__=='__main__':main()
