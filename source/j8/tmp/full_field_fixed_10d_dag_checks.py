from full_field_fixed_10d_dag import *
from full_field_fixed_10d_checks import fixed10_value,gamma_value,matrix_value
from itertools import product
from pathlib import Path
import json

def evaluate(nodes,n,env=None):
    env=env or {};r=nodes[n];op=r[0]
    if op=='q':return QI(F(r[1],r[2]),F(r[3],r[4]))
    if op=='atom':return fixed10_value(Atom(r[1],r[2],r[3]),env)
    if op=='add':return sum((evaluate(nodes,j,env) for j in r[1]),QI())
    if op=='mul':
        q=QI(1)
        for j in r[1]:q*=evaluate(nodes,j,env)
        return q
    if op=='sum':
        bindings=r[1];answer=QI()
        assert all(domain=='base' for _,domain in bindings)
        for vals in product(range(10),repeat=len(bindings)):
            answer+=evaluate(nodes,r[2],env|dict(zip((i for i,_ in bindings),vals)))
        return answer
    raise ValueError(op)

def simple(n):
    I=tuple('A'+str(j) for j in range(n))
    nodes=[('atom','C',I,()),('atom','W',I,()),('mul',(0,1)),('sum',tuple((i,'ambient') for i in I),2)]
    p=Projector(nodes);root=p.project(3)
    return p,root
checks={}
for n,target in ((2,4),(4,20)):
    p,root=simple(n);v=evaluate(p.out.nodes,root);assert v==QI(target)
    assert all(not(r[0]=='sum' and any(t!='base' for _,t in r[1])) for r in p.out.nodes)
    assert all(not(r[0]=='atom' and (r[1] in ('C','W','H','N','delta11','epsilon11') or r[1].startswith('C_alt_'))) for r in p.out.nodes)
    checks['joint_'+str(n)]={'value':v.json(),'nodes':len(p.out.nodes)}
# P_n actual-jet permutation tensor keeps its unnormalized factorial.
nodes=[('atom','P_2',('A','B','i','j'),()),('sum',(('A','ambient'),('B','ambient'),('i','base'),('j','base')),0)]
p=Projector(nodes);root=p.project(1);v=evaluate(p.out.nodes,root);assert v==QI(200)
checks['actual_jet_P2_factorial']=v.json()
# Generic-coordinate P_n slots already knownbase require noambientchoice.
nodes=[('atom','P_1',('i','j'),()),('sum',(('i','base'),('j','base')),0)]
p=Projector(nodes);root=p.project(1);v=evaluate(p.out.nodes,root);assert v==QI(10)
checks['base_coordinate_jet_slots']=True
# Reusing a bound subtree must preserve independent sums.
nodes=[('atom','delta11',('A','A'),()),('sum',(('A','ambient'),),0),('mul',(1,1))]
p=Projector(nodes);v=evaluate(p.out.nodes,p.project(2));assert v==QI(121);checks['independent_reused_binders']=True
# An explicit complex scalar coefficient remains exact.
nodes=[('q',0,1,1,144),('atom','delta11',('A','A'),()),('mul',(0,1)),('sum',(('A','ambient'),),2)]
p=Projector(nodes);v=evaluate(p.out.nodes,p.project(3));assert v==QI(0,F(11,144));checks['complex_coefficients']=True
# Two separately traceless factors must not be erased before multiplication.
factors=[[{'scalar_expr':0,'numeric_C_slots':[('i',)]}],[{'scalar_expr':0,'numeric_C_slots':[('j',)]}]]
p=project_factorized_clifford(factors,{'i':h('i'),'j':h('j')},lambda x:QI(1),lambda q,s:q*s)
assert len(p['factors'])==2 and all(len(a)==1 for a in p['factors']);checks['partial_trace_zero_not_applied']=True
# Verify graded tensor rule including vertical-gamma crossings.
source_factors=[[(('n',),('a',)),(('a',),)],[(('b',),('n',)),(('b',),)]]
assignment={'n':VERTICAL,'a':h('a'),'b':h('b')}
ff=[[{'scalar_expr':0,'numeric_C_slots':g} for g in choices] for choices in source_factors]
proj=project_factorized_clifford(ff,assignment,lambda x:QI(1),lambda q,s:q*s)
for choices in product((0,1),repeat=2):
    alts=[proj['factors'][j][k] for j,k in enumerate(choices)]
    coeff=QI(1);groups=[];nu=0;cross=0
    for j,a in enumerate(alts):
        coeff*=a['scalar_expr'];nu+=a['chirality_bit'];cross+=a['chirality_bit']*sum(b['horizontal_rank'] for b in alts[j+1:]);groups.extend(a['C10_slots'])
    indices={'a':2,'b':2};actual=coeff*((-1)**cross)*gamma_value(tuple(tuple(indices[x] for x in g) for g in groups),10,nu%2)
    original=tuple(g for j,k in enumerate(choices) for g in source_factors[j][k]);numbers=tuple(tuple(10 if x=='n' else indices[x] for x in g) for g in original)
    target=matrix_value(numbers);assert complex(float(actual.r),float(actual.i))==target
checks['factorized_graded_chirality_cases']=4
Path('tmp/full_field_fixed_10d_dag_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
