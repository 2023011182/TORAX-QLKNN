"""Isolated 17 MW controller. Only the proposal for the next small step may grow earlier on a flat residual history."""
from pathlib import Path
import os,hashlib,sys,ast,json
D=Path(os.environ['D']);S=D/'src'
assert not sys.flags.optimize
inputs={'power_sweep_fresh17':'5fe8cf0998ac945558f7180146bb7e217181787da4c927bdbbdc41c1df1170e3','advance_fresh17':'494adc214b202b79194e0492b2a9f1dd9f0bc2501cd477735e641360a4f05c4d','single_fresh17':'e88d08e553e2baf2c47753fca747c005905a93a012cdc1d0646b045c2eb81dff'}
def sha(u):return hashlib.sha256(u.read_bytes()).hexdigest()
prov={'sources':inputs,'update':sha(Path(__file__)),'compiled':{},'time_acceptance':.01,'residual':1e-8,'proposal_only':True}
for name,h in inputs.items():
 p=S/(name+'.py');assert sha(p)==h
 new=S/(name.replace('_fresh17','_bounded17')+'.py')
 raw=p.read_text();updated=raw
 for other in inputs:updated=updated.replace(other,other.replace('_fresh17','_bounded17'))
 if name=='advance_fresh17':
    tree=ast.parse(updated)
    def nums(a):return [b for b in ast.walk(a)if isinstance(b,ast.Constant)and isinstance(b.value,float)]
    eligible=[n for n in ast.walk(tree)if isinstance(n,ast.If)and all(k in [t.value for t in nums(n.test)]for k in (.0053,.00865,.0081))]
    assert len(eligible)==1
    element=eligible[0]
    assert element.test.lineno==156 and any(t.value==1.25 for t in nums(element))
    oldtext=[v.value for v in ast.walk(tree)if isinstance(v,ast.Constant)and isinstance(v.value,str)and '0.81%'in v.value]
    assert len(oldtext)==1 and oldtext[0].startswith('For small steps')
    repl='For small steps below 5.3 ms with unchanged flat-or-decreasing criterion, terminal discrepancy <=0.90% and peak below 0.93%, allow a 1.25x proposal. Actual 1% hard checks, residual and both independent time grids unchanged.'
    edits=[]
    for n in nums(element.test):
        if n.value not in [.0081,.00865]:continue
        val={.0081:.009,.00865:.0093}[n.value];n.value=val
        edits.append((n.lineno-1,n.col_offset,n.end_col_offset,str(val)))
    assert len(edits)==2
    lines=updated.splitlines(keepends=True)
    for i,a,b,c in sorted(edits,reverse=True):lines[i]=lines[i][:a]+c+lines[i][b:]
    updated=''.join(lines)
    assert ast.dump(ast.parse(updated))==ast.dump(tree)
    assert updated.count(oldtext[0])==1
    updated=updated.replace(oldtext[0],repl)
    assert [z.value for z in nums(ast.parse(updated))].count(.01)==3
    assert 'from fresh17 import FreshFlux as CubatureChecked'in updated
 assert updated!=raw
 compile(updated,str(new),'exec')
 if not new.exists():
    with new.open('x') as out:out.write(updated)
 assert new.read_text()==updated
 prov['compiled'][new.name]=sha(new)
 print('NEW_DRIVER',new.name,sha(new),flush=True)
f=D/'config/performance/bounded_proposal17.json'
if not f.exists():
 with f.open('x')as out:json.dump(prov,out,indent=2,sort_keys=True)
assert json.loads(f.read_text())==prov
print('PROPOSALS_ONLY',sha(f),flush=True)
