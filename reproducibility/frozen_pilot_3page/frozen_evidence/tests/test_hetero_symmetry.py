import math,pathlib,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src import unified_paging as p
from src.hetero_symmetry import class_signature,class_representative,CLASS_SIGS,audit_hetero


def test_class_representatives():
    for s in p.STATES:
        key=class_signature(s)
        assert class_signature(class_representative(key))==key


def test_hetero_quotient_all_states():
    rows,bad=audit_hetero((1,2,3,4))
    assert not bad,bad[:4]
    assert sum(row['unsafe_untyped_mismatches'] for row in rows)>0
    assert all(row['valid_class_orbits']<73 for row in rows)
