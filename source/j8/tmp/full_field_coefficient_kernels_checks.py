"""Exact checks of field-only M/a/b coefficient bridge, independent matrix assembly."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json,time,numpy as np
from base_rnc_kk_jets import Jet,variable,assemble,antisymmetric_tensor
from base_rnc_curvature_input import coframe_from_curvature,constant_sectional_components
from full_field_geometry_dag import Geometry
from full_field_geometry_independent_audit import LexicalEvaluator,jet_value
from full_field_coefficient_kernels import CoefficientKernels
from kk_matrix_symbol_jets import assemble as operator_assemble

def matrixjet(entries,n):
 out={}
 for i,j in product(range(n),repeat=2):
  for a,c in entries[i][j].c.items():
   if a not in out:out[a]=np.zeros((n,n),complex)
   out[a][i,j]=complex(c)
 return out

def main():
 start=time.time();base=2;dim=base+1;order=3
 Jet.configure(base,order);x,y=variable(0),variable(1)
 curv={(0,0):constant_sectional_components(base,F(2,7))}
 coframe=coframe_from_curvature(curv)
 s=x/3+y/4+x*y/5+x*x/6
 rho=Jet(1);power=Jet(1)
 for n in range(1,order+1):
  power*=s;rho+=power/F(__import__('math').factorial(n))
 ff=antisymmetric_tensor(base,{(0,1):F(3,8)})
 data=assemble(coframe,rho,ff,validate=True)
 fields={'R_h':lambda I,D:curv[(0,0)].get(I,0) if not D else 0,
         'F2_KK':lambda I,D:jet_value(ff.get(I,Jet()),D),'s':lambda I,D:jet_value(s,D),
         'F4_h':lambda I,D:0,'H3_KK':lambda I,D:0}
 results={}
 for block in ('form0','diff'):
  rank=1 if block=='form0' else dim;rawV={};gens={}
  if block=='diff':
   RV=[[sum((data['R'].get((k,i,k,j),Jet()) for k in range(dim)),Jet()) for j in range(dim)] for i in range(dim)]
   rawV=matrixjet([[-v for v in row] for row in RV],dim)
   for a,b in __import__('itertools').combinations(range(dim),2):
    J=np.zeros((dim,dim));J[a,b]=1;J[b,a]=-1;gens[a,b]=J
  target=operator_assemble(data,[{} for _ in range(dim)],rawV,gens,rank)
  g=Geometry(order);K=CoefficientKernels(block,g,fixed_jets=False);state=K.states[0];ev=LexicalEvaluator(g,base,fields)
  out=('o',) if block=='diff' else ();inn=('i',) if block=='diff' else ()
  count=0;actualA=[np.zeros((rank,rank),complex) for _ in range(dim)];actualB=np.zeros((rank,rank),complex)
  for kind,N in [('A',0),('A',1),('B',0)]:
   D=tuple('d'+str(j) for j in range(N));P=('mu',) if kind=='A' else ()
   parts=K.J(kind,D,P,state,state,out,inn,'case'+kind+str(N)+'_')
   assert all(not b.numeric_C_slots for b in parts)
   for I in product(range(dim),repeat=len(out)+len(inn)+len(P)+len(D)):
    env=dict(zip(out+inn+P+D,I));got=sum(complex(b.coefficient.r,b.coefficient.i)*complex(ev.value(b.scalar_expression,env)) for b in parts)
    oo=I[0] if out else 0;ii=I[1] if inn else 0;mu=env['mu'] if P else None
    jet=target['a'][mu] if kind=='A' else target['b']
    DD=tuple(env[d] for d in D)
    if dim-1 in DD:want=0
    else:
     alpha=tuple(DD.count(j) for j in range(base));factor=__import__('math').prod(__import__('math').factorial(k) for k in alpha)
     want=factor*jet.get(alpha,np.zeros((rank,rank)))[oo,ii]
    assert abs(got-want)<1e-10,(block,kind,N,I,got,want)
    if N==0:
     if kind=='A':actualA[mu][oo,ii]=got
     else:actualB[oo,ii]=got
    count+=1
  key=(0,)*base;targetA=[p.get(key,np.zeros((rank,rank))) for p in target['a']];targetB=target['b'].get(key,np.zeros((rank,rank)))
  words=[]
  for mu,nu in product(range(dim),repeat=2):
   gotword=np.trace(actualA[mu]@actualB@actualA[nu]@actualB);wantword=np.trace(targetA[mu]@targetB@targetA[nu]@targetB)
   assert abs(gotword-wantword)<1e-10,(block,mu,nu,gotword,wantword)
   words.append(float(abs(gotword)))
  results[block]={'closed_ordered_A_B_A_B_words':len(words),'largest_word_absolute_value':max(words),'components':count,'dag_nodes':len(g.d.nodes),'passed':True}
 result={'scope':'Curved-base, nonzero F2 and varying radius coefficient bridge vs independent numeric matrix/Christoffel assembler','tests':results,'passed':True,'seconds':time.time()-start}
 Path('tmp/full_field_coefficient_kernels_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
