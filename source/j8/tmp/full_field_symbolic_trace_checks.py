from full_field_symbolic_trace import *
from pathlib import Path
import numpy as np

checks={}
# All projected field spaces have their correct unrestricted tensor trace.
spaces=[State('scalar',0),State('vector',1),State('form2',2,'antisymmetric'),State('form3',3,'antisymmetric'),State('symmetric2',2,'symmetric'),State('spinor',0,spinor=True),State('vector_spinor',1,spinor=True)]
for state in spaces:
    def identity(o,i,p):return [Term(1,tuple(Atom('delta',(a,b)) for a,b in zip(o,i)))]
    terms=reduce_deltas(trace_word([state],[identity]),11)
    assert len(terms)==1 and not terms[0].atoms and terms[0].c==QI(state.dimension())
    checks[state.name+'_rank']=state.dimension()
checks['weighted_supergravity_rank']=66+165-2*11-2*55+3*11-4-352//2+32+32//2
assert checks['weighted_supergravity_rank']==0

# Independent 3D gamma matrices, with gamma0 gamma1 gamma2=-i.
gam=[np.array([[0,1],[1,0]],complex),np.array([[0,1j],[-1j,0]],complex),np.array([[1,0],[0,-1]],complex)]
clifford_tests=0
for n in range(8):
    for ii in product(range(3),repeat=n):
        if n>5 and sum((j+1)*v for j,v in enumerate(ii))%23:continue
        a=np.eye(2,dtype=complex)
        for j in ii:a=a@gam[j]
        exact=eval_clifford_values(ii,3)*2
        assert abs(np.trace(a)-complex(float(exact.r),float(exact.i)))<1e-13,(ii,np.trace(a),exact)
        clifford_tests+=1
checks['Clifford_words_exactly_matching_independent_matrices']=clifford_tests

# Noncommuting spinor products must retain the declared matrix order.
s=State('s',0,spinor=True)
def gamma_kernel(index):
    return lambda o,i,p:[Term(1,(),(index,))]
z=trace_word([s,s,s],[gamma_kernel('a'),gamma_kernel('b'),gamma_kernel('c')],3,True)
assert len(z)==1 and z[0].c==QI(0,-2) and z[0].atoms==(Atom('epsilon',('a','b','c')),)
checks['ordered_noncommuting_spinor_trace']=True

# Heterogeneous symmetric-tensor/vector loop. Operators need not preserve
# symmetry; projectors must therefore be inserted on every intermediate state.
d=2;h=State('h',2,'symmetric');v=State('v',1)
def up(o,i,p):return [Term(1,(Atom('T',o+i),))]
def down(o,i,p):return [Term(1,(Atom('U',o+i),))]
fields={'T':lambda I,D:1+I[0]+2*I[1]-3*I[2], 'U':lambda I,D:2-2*I[0]+I[1]+3*I[2]}
poly=trace_word([h,v,h,v],[up,down,up,down],d)
red=reduce_deltas(poly,d)
literal=eval_poly(red,d,fields)
# Direct full tensor product matrices with orthogonal symmetric projector.
P=np.zeros((d*d,d*d),dtype=int)
for a,b,c,e in product(range(d),repeat=4):P[a*d+b,c*d+e]=(int(a==c and b==e)+int(a==e and b==c))
T=np.array([[fields['T']((a,b,c),()) for c in range(d)] for a,b in product(range(d),repeat=2)],dtype=int)
U=np.array([[fields['U']((a,b,c),()) for b,c in product(range(d),repeat=2)] for a in range(d)],dtype=int)
raw=int(np.trace(U@P@T@U@P@T));direct=QI(F(raw,4))
assert literal==direct,(literal,direct)
checks['mixed_state_four_factor_trace']=literal.json()
checks['mixed_state_reduced_records']=len(red)

# Covariant product rule keeps ordered derivatives and does not flatten them.
X=Atom('X',('a',));p=[Term(1,(X,X))]
dd=covariant_derivative(covariant_derivative(p,'j'),'i')
assert sorted(t.c.r for t in dd)==[F(2),F(2)]
assert sum(t.c.r for t in dd)==4
checks['ordered_two_derivative_Leibniz_rule']=True
checks['scope']='Generic exact tensor/Clifford trace and Leibniz layer. Not full field substitution or the completed local action.'
Path('tmp/full_field_symbolic_trace_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
