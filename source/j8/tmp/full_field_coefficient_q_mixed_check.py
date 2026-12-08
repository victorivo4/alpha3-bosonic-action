"""Actual Q symbol kernels against an independent mixed-background matrix jet.

Five active directions (four base plus the circle) are embedded in the full
32-component eleven-dimensional Clifford representation. F4,H3,F2 and radius
gradients are simultaneously nonzero. No heat coefficient or amplitude used.
"""
from fractions import Fraction as F
from itertools import combinations,product
from functools import lru_cache
from pathlib import Path
import json,time
import numpy as np
from base_rnc_kk_jets import Jet,variable,eye,assemble,antisymmetric_tensor
from full_field_geometry_dag import Geometry
from full_field_geometry_independent_audit import LexicalEvaluator,jet_value
from full_field_coefficient_kernels import CoefficientKernels
from full_covariant_fermion_hessian import GS
from kk_matrix_symbol_jets import assemble as matrix_symbol,add,mul,scale

gam=[g.toarray() for g in (GS[0],GS[1],GS[2],GS[3],GS[10])]

@lru_cache(None)
def blade(mask):
    x=np.eye(32,dtype=complex)
    for i in range(5):
        if mask>>i&1:x=x@gam[i]
    return x

def multiply_word(word):
    sign=1;mask=0
    for i in word:
        sign*=(-1)**sum((mask>>j)&1 for j in range(i+1,5));mask^=1<<i
    return sign,mask

def assignments(groups,fixed):
    allvars=[];constraints=[]
    for group in groups:
        if isinstance(group,tuple):
            if len(set(group))!=len(group):return
            constraints.append(group)
        else:group=(group,)
        for v in group:
            if v not in fixed and v not in allvars:allvars.append(v)
    env=dict(fixed)
    def rec(k):
        if k==len(allvars):yield dict(env);return
        v=allvars[k]
        for x in range(5):
            env[v]=x
            if all(len([env[q] for q in c if q in env])==len(set(env[q] for q in c if q in env)) for c in constraints):yield from rec(k+1)
        del env[v]
    yield from rec(0)

def evaluate_branches(parts,ev,fixed):
    coeff={};count=0
    for part in parts:
        groups=part.numeric_C_slots
        for env in assignments(groups,fixed):
            q=ev.value(part.scalar_expression,env)
            if not q:continue
            c=complex(part.coefficient.r,part.coefficient.i)*complex(q)
            word=tuple(env[x] for g in groups for x in (g if isinstance(g,tuple) else (g,)))
            sign,mask=multiply_word(word);coeff[mask]=coeff.get(mask,0)+sign*c;count+=1
    return sum((c*blade(mask) for mask,c in coeff.items()),np.zeros((32,32),complex)),count

def matrixjet_scalar(p,m):return {a:complex(c)*m for a,c in p.c.items() if c}

def check(fixed_probe_only=False):
    start=time.time();base=4;n=5;order=2;Jet.configure(base,order)
    xs=[variable(i) for i in range(base)];s=xs[0]/3+xs[1]/4+xs[0]*xs[2]/5
    rho=1+s+s*s/2
    ff=antisymmetric_tensor(base,{(2,3):F(3,8)})
    hh=antisymmetric_tensor(base,{(0,1,2):F(2,7)})
    f4=antisymmetric_tensor(base,{(0,1,2,3):F(1,2)+xs[0]/5})
    data=assemble(eye(base),rho,ff,hh,f4,validate=True)
    W={}
    for I in combinations(range(n),4):
        p=data['G'].get(I,Jet());sign,mask=multiply_word(I)
        W=add(W,matrixjet_scalar(p,-sign*blade(mask)/12))
    rawB=[]
    for g in gam:rawB.append(add({a:-g@v for a,v in W.items()},{a:-v@g for a,v in W.items()}))
    scalarR=sum((data['R'].get((a,b,a,b),Jet()) for a,b in product(range(n),repeat=2)),Jet())
    rawV=add(matrixjet_scalar(scalarR,np.eye(32)/4),scale(mul(W,W),-1))
    for a in range(n):
        dw={}
        for I in combinations(range(n),4):
            p=data['DG'].get((a,)+I,Jet());sign,mask=multiply_word(I)
            dw=add(dw,matrixjet_scalar(p,-sign*blade(mask)/12))
        rawV=add(rawV,{alpha:-gam[a]@v for alpha,v in dw.items()})
    gens={(a,b):gam[a]@gam[b]/2 for a,b in combinations(range(n),2)}
    target=matrix_symbol(data,rawB,rawV,gens,32)
    fields={'R_h':lambda I,D:0,'F2_KK':lambda I,D:jet_value(ff.get(I,Jet()),D),
            's':lambda I,D:jet_value(s,D),'F4_h':lambda I,D:jet_value(f4.get(I,Jet()),D),
            'H3_KK':lambda I,D:jet_value(hh.get(I,Jet()),D)}
    geo=Geometry(order);K=CoefficientKernels('Q',geo,fixed_jets=fixed_probe_only);ev=LexicalEvaluator(geo,base,fields);state=K.states[0]
    rows=[];total_terms=0
    cases=[('A',0,(0,))] if fixed_probe_only else [('A',0,()),('A',4,()),('B',None,())]
    for kind,mu,derivs in cases:
        dlabels=tuple('d'+str(j) for j in range(len(derivs)))
        parts=K.J(kind,dlabels,('mu',) if kind=='A' else (),state,state,(),(),'check'+kind+str(mu)+'_')
        env={'mu':mu} if mu is not None else {};env.update(zip(dlabels,derivs))
        got,terms=evaluate_branches(parts,ev,env)
        total_terms+=terms
        alpha=tuple(derivs.count(j) for j in range(base))
        want=(target['a'][mu] if kind=='A' else target['b']).get(alpha,np.zeros((32,32),complex))
        error=float(np.max(abs(got-want)));assert error<3e-12,(kind,mu,error)
        public=({'mu'} if kind=='A' else set())|set(dlabels)
        for part in parts:
            cliff={v for group in part.numeric_C_slots for v in (group if isinstance(group,tuple) else (group,))}
            assert geo.d.free(part.scalar_expression)<=public|cliff
        rows.append({'kind':kind,'direction':mu,'coordinate_derivatives':derivs,'matrix_entries':1024,'max_error':error,'nonzero_Clifford_contractions':terms})
    out={'scope':'Actual Q coefficient kernels vs independent full32spinor matrixjet on mixed F4/H3/F2/radius background; no heat/action claim',
         'active_directions':'base0,1,2,3 and circle10','checks':rows,
         'nonzero_inputs':{'F2_23':'3/8','H3_012':'2/7','F4_0123':'1/2+x0/5','s':'x0/3+x1/4+x0x2/5'},
         'fixed_P_jet_extraction':fixed_probe_only,'coefficient_private_scope_check':True,'evaluator_cache_entries':len(ev.memo),'seconds':time.time()-start}
    path='tmp/full_field_coefficient_q_fixed_jet_check.json' if fixed_probe_only else 'tmp/full_field_coefficient_q_mixed_check.json'
    Path(path).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':
    import sys
    check('--fixed' in sys.argv)
