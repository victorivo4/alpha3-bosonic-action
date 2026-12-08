from full_field_fixed_10d import *
from full_field_symbolic_trace import epsilon
from full_covariant_fermion_hessian import GS
from itertools import product
from collections import Counter
from pathlib import Path
import numpy as np,random,json,math

def gamma_value(groups,d,chirality=False):
    mask=0;sign=1
    for block in groups:
        if len(block)>1 and len(set(block))<len(block):return QI()
        for j in block:
            sign*=(-1)**((mask>>(j+1)).bit_count());mask^=1<<j
    if chirality:return QI(0,-sign) if mask==(1<<d)-1 else QI()
    return QI(sign) if mask==0 else QI()

def fixed10_value(atom,env):
    ii=tuple(env[x] for x in atom.indices);name=atom.name
    if name in ('delta','delta10'):return QI(int(ii[0]==ii[1]))
    if name.startswith('P10_'):
        from itertools import permutations
        rank=int(name[4:]);return QI(sum(all(ii[r]==ii[rank+p[r]] for r in range(rank)) for p in permutations(range(rank))))
    if name=='epsilon10':return QI(epsilon(ii))
    if name=='Gaussian10':
        counts=Counter(ii);q=F(1)
        for n in counts.values():
            if n%2:return QI()
            q*=F(math.prod(range(1,n,2)),2**(n//2))
        return QI(q)
    if name.startswith('C10'):
        prefix,sep,suffix=name.partition('_alt_');lengths=tuple(map(int,suffix.split('_'))) if sep else (1,)*len(ii)
        groups=[];i=0
        for n in lengths:groups.append(ii[i:i+n]);i+=n
        return gamma_value(groups,10,'chiral' in prefix)
    raise ValueError(name)

def reduced_value(groups):
    pp=tuple(tuple(VERTICAL if x==10 else h(str(x)) for x in block) for block in groups)
    result=reduce_clifford(pp)
    if result is None:return QI()
    s,hh,ch=result
    return gamma_value(tuple(tuple(int(x) for x in block) for block in hh),10,ch)*s

def matrix_value(groups):
    out=np.eye(32,dtype=complex)
    for block in groups:
        if len(block)>1 and len(set(block))<len(block):return 0j
        for x in block:out=out@GS[x].toarray()
    return np.trace(out)/32

rng=random.Random(105361);cases=[]
# Nonzero ordinary cases, including vertical pairs crossing horizontal slots.
for _ in range(120):
    v=[]
    for j in range(rng.randrange(0,8)):
        x=rng.randrange(11);v.extend((x,x))
    rng.shuffle(v);cuts=sorted(set([0,len(v)]+[rng.randrange(len(v)+1) for _ in range(3)])) if v else [0]
    cases.append(tuple(tuple(v[a:b]) for a,b in zip(cuts,cuts[1:])) or ((),))
# Nonzero chiral cases: horizontal volume plus one vertical gamma.
for _ in range(100):
    v=list(range(11));rng.shuffle(v)
    # Insert gamma-square pairs across arbitrary positions.
    for j in range(rng.randrange(3)):
        x=rng.randrange(11);v.insert(rng.randrange(len(v)+1),x);v.insert(rng.randrange(len(v)+1),x)
    cuts=sorted(set([0,len(v)]+[rng.randrange(len(v)+1) for _ in range(3)]))
    cases.append(tuple(tuple(v[a:b]) for a,b in zip(cuts,cuts[1:])))
for _ in range(100):
    cases.append(tuple(tuple(rng.randrange(11) for _ in range(rng.randrange(1,7))) for j in range(rng.randrange(1,4))))
nonzero=0;maxerr=0
for groups in cases:
    actual=reduced_value(groups);target=matrix_value(groups)
    err=abs(complex(float(actual.r),float(actual.i))-target);maxerr=max(maxerr,err)
    assert err<1e-13,(groups,actual,target)
    nonzero+=bool(actual)

# Pure epsilon projection sign at every possible vertical slot.
for k in range(11):
    values=list(range(10));values.insert(k,10)
    atom=Atom('epsilon11',tuple('a'+str(j) for j in range(11)))
    assignment={x:(VERTICAL if v==10 else h(str(v))) for x,v in zip(atom.indices,values)}
    ans=project_fixed(atom,assignment)
    assert ans is not None and ans.c==QI((-1)**(10-k))
    assert ans.atoms[0].indices==tuple(map(str,range(10)))

# W reduction has precisely the resummed moments 1,-1,0, with horizontal
# Gaussian variance1/2. No ordinary11D Gaussian is inserted.
wmoments={}
for nz in range(0,9):
    ps=[h('i')]*4+[VERTICAL]*nz
    if len(ps)%2:continue
    atom=Atom('W',tuple('p'+str(j) for j in range(len(ps))))
    ans=project_fixed(atom,dict(zip(atom.indices,ps)))
    value=QI() if ans is None else ans.c*fixed10_value(ans.atoms[0],{'i':3}) if ans.atoms else ans.c
    target=QI(F(3,4)*(1 if nz==0 else -1 if nz==2 else 0))
    assert value==target,(nz,value,target)
    wmoments[str(nz)]=value.json()

# Contradictory H/N constraints vanish before any expansion.
p=reduction_plan(Term(1,(Atom('delta11',('A','B')),Atom('N',('A',)),Atom('H',('B','i')))),('A','B'),('i',))
assert p['zero']

def evaluate_plan(plan):
    ans=QI()
    for term,base in materialize_plan(plan):
        for vals in product(range(10),repeat=len(base)):
            env=dict(zip(base,vals));q=term.c
            for a in term.atoms:q*=fixed10_value(a,env)
            ans+=q
    return ans
# An isolated ambient loop has dimension11=10+1.
p=reduction_plan(Term(1,(Atom('delta11',('A','A')),)),('A',))
assert evaluate_plan(p)==QI(11)
# Joint moments share their ambient sums with the Clifford tensor.
joint={}
for n,target in ((2,4),(4,20)):
    ii=tuple('A'+str(j) for j in range(n))
    p=reduction_plan(Term(1,(Atom('C',ii),Atom('W',ii))),ii)
    ans=evaluate_plan(p);assert ans==QI(target),(n,ans,target)
    joint[str(n)]=ans.json()

# High jets use an UNNORMALIZED permutation tensor: repeated derivatives
# retain the appropriate multi-index factorial.
permutation_checks=0
for rank in range(1,5):
    full=tuple('D'+str(j) for j in range(rank));base=tuple('I'+str(j) for j in range(rank))
    atom=Atom('P_'+str(rank),full+base)
    ass={x:h('x'+str(j)) for j,x in enumerate(full)}
    out=project_fixed(atom,ass);assert out is not None
    env={x:0 for x in out.atoms[0].indices}
    assert fixed10_value(out.atoms[0],env)==QI(math.factorial(rank));permutation_checks+=1
    ass[full[-1]]=VERTICAL;assert project_fixed(atom,ass) is None;permutation_checks+=1

report={'Clifford11_vs_reduced10_cases':len(cases),'nonzero_cases':nonzero,'max_matrix_error':maxerr,'epsilon_vertical_positions':11,'high_jet_permutation_checks':permutation_checks,'W_moments':wmoments,'contradictory_H_N_constraints':True,'isolated_loop_11_equals10_plus1':True,'joint_Clifford_W_contractions':joint,'scope':'Fixed numerical tensors and index domains only; no additional physical-action coefficient supplied.'}
Path('tmp/full_field_fixed_10d_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
