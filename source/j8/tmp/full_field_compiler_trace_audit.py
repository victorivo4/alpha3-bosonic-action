"""Independent numerical tensor trace tests of the exported graph routing."""
from fractions import Fraction as F
from itertools import product,permutations
from math import factorial
from pathlib import Path
import json,numpy as np
from full_field_polynomial_compile import graph_record,required_templates,template_key
from full_field_symbolic_kernels import BLOCKS
from full_covariant_fermion_hessian import GS

def parity(p):return (-1)**sum(p[i]>p[j]for i in range(len(p))for j in range(i+1,len(p)))
def projector(st,d):
 basis=list(product(range(d),repeat=st.arity));entries=[];mat=np.zeros((len(basis),len(basis)))
 for i,L in enumerate(basis):
  for j,R in enumerate(basis):
   v=F(0)
   if st.symmetry=='none':v=F(L==R)
   else:
    for pi in permutations(range(st.arity)):
     if all(L[k]==R[pi[k]]for k in range(st.arity)):
      v+=F(parity(pi)if st.symmetry=='antisymmetric'else 1,factorial(st.arity))
   if v:entries.append((L,R,v));mat[i,j]=float(v)
 return basis,entries,mat

def kval(v,out,inn):return ((sum((i+2)*x for i,x in enumerate(out))+sum((i+3)*x for i,x in enumerate(inn))+v*7)%11)-5

# Tensor trace with both symmetric and antisymmetric states and offdiagonal kernels.
row={'coefficient':[1,1],'word':['B','B'],'edges':[],'vertical_slots':[]}
templates={template_key(*s):{'alternatives':[{}]}for s in required_templates([row])}
rec=graph_record(row,0,templates);d=3;states=BLOCKS['B']['states'];info={s.name:(s,)+projector(s,d)for s in states}
compiled=F(0);direct=0.
for choice in rec['finite_state_choices']:
 if choice['block']!='B':continue
 st0=info[choice['projectors'][0]['state']];st1=info[choice['projectors'][1]['state']]
 _,basis0,E0,P0=st0;_,basis1,E1,P1=st1
 K0=np.array([[kval(0,L,R)for R in basis1]for L in basis0],float)
 K1=np.array([[kval(1,L,R)for R in basis0]for L in basis1],float)
 direct+=np.trace(P0@K0@P1@K1)
 for L0,R0,p0 in E0:
  for L1,R1,p1 in E1:
   env=dict(zip(choice['projectors'][0]['left'],L0));env.update(zip(choice['projectors'][0]['right'],R0))
   env.update(zip(choice['projectors'][1]['left'],L1));env.update(zip(choice['projectors'][1]['right'],R1))
   prodv=p0*p1
   for j,call in enumerate(choice['factors']):
    arout=len(choice['projectors'][j]['right']);arin=len(choice['projectors'][(j+1)%2]['left'])
    args=[env[x]for x in call['arguments']]
    prodv*=kval(j,args[:arout],args[arout:arout+arin])
   compiled+=prodv
assert abs(float(compiled)-direct)<1e-10,(compiled,direct)

# Ordered Clifford trace: Γ01 Γ12 Γ20=+1, reversing last two gives−1.
row={'coefficient':[1,1],'word':['A','B','B'],
     'edges':[[[-1,0],[0,0]],[[-1,0],[1,1]],[[-1,0],[2,1]],[[-1,0],[2,1]]],
     'vertical_slots':[]}
templates={template_key(*s):{'alternatives':[{}]}for s in required_templates([row])}
rec=graph_record(row,0,templates)
choice=next(c for c in rec['finite_state_choices']if c['block']=='VS')
gam=[(GS[a]@GS[b]).toarray()for a,b in [(0,1),(1,2),(2,0)]]
cc=np.trace(gam[0]@gam[1]@gam[2])/32
assert cc==1 and np.trace(gam[0]@gam[2]@gam[1])/32==-1
Ks=[np.array([[kval(v,(a,),(b,))for b in range(d)]for a in range(d)],int)for v in range(3)]
want=np.trace(np.kron(Ks[0],gam[0])@np.kron(Ks[1],gam[1])@np.kron(Ks[2],gam[2]))
got=0
for vals in product(range(d),repeat=3):
 env={x:0 for x,dom in rec['summed_indices']}
 for j,v in enumerate(vals):env[choice['projectors'][j]['left'][0]]=v;env[choice['projectors'][j]['right'][0]]=v
 prodv=choice['spinor_factor']*cc
 for j,call in enumerate(choice['factors']):
  args=[env[x]for x in call['arguments']];prodv*=kval(j,(args[-2],),(args[-1],))
 got+=prodv
assert got==want,(got,want)
out={'heterogeneous_tensor_trace':{'compiled_exact':str(compiled),'direct_projected_matrix_trace':direct,'passed':True},
     'ordered_spinor_trace':{'compiled':float(got.real),'direct_96_by_96_matrix':float(want.real),'normalized_Clifford':1,'reverse_last_factors':-1,'passed':True},
     'scope':'Tests graph routing, projector normalization and Clifford ordering; not the values of field templates.'}
Path('tmp/full_field_compiler_trace_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
