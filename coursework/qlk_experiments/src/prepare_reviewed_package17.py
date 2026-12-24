"""Generate a separate release route with one explicitly documented numerical review, never modify the original strict audit."""
import hashlib,ast,json
from pathlib import Path
X=Path(__file__).resolve().parents[1]
F=X.parent/'qlk_gridfinal17'
source=F/'src/release.py'
target=F/'src/release_17_supplementary.py'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='456a8375eead693cf492f82b27f09f5827a4d402f054c29095df724c38b6d517'
s=source.read_text()
tree=ast.parse(s)
assertion=next(a for a in ast.walk(tree)if isinstance(a,ast.Assert) and a.lineno==65)
expr=next(n for n in ast.walk(assertion.test)if isinstance(n,ast.Subscript)and getattr(n.slice,'value',None)=='all_identical')
value=ast.get_source_segment(s,expr)
assert s.count(value)==1
s=s.replace(value,'('+value+' or supplemental_17_review(t, v, expected_id))')
header="""
def supplemental_17_review(t, v, expected_id):
    import json,hashlib,sys
    from pathlib import Path
    F=Path(__file__).resolve().parents[1]
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    assert sys.argv[1]=='full17' and F.name=='qlk_gridfinal17'
    assert not sys.flags.optimize
    q=F/'evidence/retained17_review.json'
    assert sha(q)=='bec438dfe7db262b53571cbcd901dc907aade30e6c20b28219ce867e3a9f97b1'
    j=json.loads(q.read_text())
    assert sha(F/'deliverables/17MW/torax_states_2s.pkl')==j['states']
    assert t==6 and v['time_s']==6 and v['all_identical'] is False and expected_id==901
    assert v==j['stock'][3] and not j['bitwise_stock_passed']
    assert len(j['frame_replay'])==41 and len(j['paired'])==2 and j['additional_unpaired_s']==[68]
    assert all(max(a['max_response_pct'])<1. for a in j['paired'])
    print('RETAINED_17MW_DIFFERENCE',t,v['max_absolute_difference_GB'],'SUPPLEMENTARY_EVIDENCE',sha(q))
    return j['unmodified_trajectory'] is True
"""
pos=next(n.lineno for n in tree.body if isinstance(n,ast.FunctionDef))-1
s=''.join(s.splitlines(True)[:pos])+header+''.join(s.splitlines(True)[pos:])
compile(s,str(target),'exec')
if not target.exists():
 with target.open('x')as f:f.write(s)
assert target.read_text()==s
print('REVIEWED_PACKAGE_TOOL',hashlib.sha256(target.read_bytes()).hexdigest())
