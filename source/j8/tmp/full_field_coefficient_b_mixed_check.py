"""Coupled-boson coefficient test with F4,H3,F2,u all nonzero.

Symbolic field jets are evaluated with full11D ambient sums, retaining the
DeWitt trace. The independent coordinate/matrix reference uses a five-active-
direction metric embedded in eleven dimensions, with all231 bosonic states.
"""
from fractions import Fraction as F
from itertools import combinations,permutations,product
from collections import Counter
from math import factorial
from pathlib import Path
import json,time,numpy as np
from base_rnc_kk_jets import Jet,variable,eye,assemble,antisymmetric_tensor
from full_field_geometry_dag import Geometry
from full_field_geometry_independent_audit import jet_value
from full_field_coefficient_kernels import CoefficientKernels
from full_field_symbolic_kernels import SYM2,FORM3
from full_covariant_boson_hessian import build as buildB
from abjm_direct_boson import S2,L3,generator_h,generator_form
from scipy.linalg import block_diag
from kk_matrix_symbol_jets import assemble as matrix_symbol
import kk_matrix_symbol_jets as ms

class FullAmbientEvaluator:
    def __init__(self,g,base,fields):
        self.g=g;self.d=base;self.fields=fields;self.memo={};self.support={};self.allowed_cache={}
        for name,rank,orders in [('F2_KK',2,[0]),('H3_KK',3,[0]),('F4_h',4,[0,1]),('s',0,[1,2])]:
            for nd in orders:
                self.support[name,nd]=[v for v in product(range(base),repeat=nd+rank) if fields[name](v[nd:],v[:nd])]

    def allowed(self,node,label,env,domain):
        free=self.g.d.free(node)
        if label not in free:return set(domain)
        key=(node,label,tuple((k,env[k]) for k in sorted(free-{label}) if k in env))
        if key not in self.allowed_cache:self.allowed_cache[key]=self._allowed(node,label,env,set(range(11)))
        return self.allowed_cache[key]&set(domain)
    def _allowed(self,node,label,env,domain):
        row=self.g.d.nodes[node];op=row[0];domain=set(domain)
        if label not in self.g.d.free(node):return domain
        if op=='atom':
            _,name,I,D=row
            if name in self.fields:
                slots=D+I;possible=set()
                for record in self.support.get((name,len(D)),[]):
                    bind={};ok=True
                    for key,value in zip(slots,record):
                        if key in bind and bind[key]!=value or key in env and env[key]!=value:ok=False;break
                        bind[key]=value
                    if ok and label in bind:possible.add(bind[label])
                return domain&possible
            if name=='N' and I==(label,):return domain&{10}
            if name in ('delta','delta11','H') and len(I)==2 and label in I:
                a,b=I
                if a==b:return {x for x in domain if name=='delta11' or x<self.d}
                other=b if a==label else a
                if other in env:
                    x=env[other]
                    return domain&{x} if name=='delta11' or x<self.d else set()
            return domain
        if op=='mul':
            out=domain
            for child in row[1]:
                out &= self.allowed(child,label,env,out)
                if not out:break
            return out
        if op=='sum':
            bound={i for i,_ in row[1]}
            if label in bound:return domain
            return self.allowed(row[2],label,{k:v for k,v in env.items() if k not in bound},domain)
        if op=='add':
            out=set()
            for child in row[1]:out |= self.allowed(child,label,env,domain)
            return out
        return domain
    def priority(self,node):
        op=self.g.d.nodes[node][0]
        if op=='q':return 0
        if op=='atom':return 1
        if op=='mul':return 2
        if op=='add':return 3
        return 4
    def value(self,node,env):
        free=tuple(sorted(self.g.d.free(node)));missing=set(free)-set(env)
        if missing:raise AssertionError(('unbound',missing))
        key=(node,tuple(env[k] for k in free))
        if key in self.memo:return self.memo[key]
        row=self.g.d.nodes[node];op=row[0]
        if op=='q':v=row[1]/row[2]
        elif op=='atom':
            _,name,I,D=row;ii=tuple(env[a] for a in I);dd=tuple(env[a] for a in D)
            if name=='delta':v=int(ii[0]==ii[1] and ii[0]<self.d)
            elif name=='delta11':v=int(ii[0]==ii[1])
            elif name=='H':v=int(ii[0]==ii[1] and ii[0]<self.d)
            elif name=='N':v=int(ii[0]==10)
            elif name.startswith('P_'):
                rank=int(name[2:]);a,b=ii[:rank],ii[rank:]
                v=float(np.prod([factorial(k) for k in Counter(a).values()])) if all(x<self.d for x in a+b) and sorted(a)==sorted(b) else 0.0
            elif name=='epsilon11':
                v=0 if len(set(ii))<11 else (-1)**sum(ii[i]>ii[j] for i in range(11) for j in range(i+1,11))
            else:v=0 if any(a>=self.d for a in ii+dd) else float(self.fields[name](ii,dd))
        elif op=='add':v=sum((self.value(a,env) for a in row[1]),0.0)
        elif op=='mul':
            v=1.0
            for a in sorted(row[1],key=self.priority):
                v*=self.value(a,env)
                if not v:break
        elif op=='sum':
            bindings=row[1]
            def recur(k,ee):
                if k==len(bindings):return self.value(row[2],ee)
                label,domain=bindings[k];rng=range(self.d if domain=='base' else 11)
                return sum((recur(k+1,ee|{label:j}) for j in self.allowed(row[2],label,ee,rng)),0.0)
            v=recur(0,env)
        else:raise ValueError(op)
        self.memo[key]=v;return v

def value(p):return p.c.get((0,)*Jet.n,0)

def specialize_background(g,root,memo):
    """Substitute only tensor identities true throughout this exact test jet.

    R_h=0, F2/H3 constant, F4 affine, s quadratic. Full11D R/G
    covariant derivatives are NOT set to zero; their KK connection pieces
    have already been expanded and remain in this scalar field DAG.
    """
    if root in memo:return memo[root]
    row=g.d.nodes[root];op=row[0]
    if op=='atom':
        name,I,D=row[1:]
        iszero=(name=='R_h' or name in ('F2_KK','H3_KK') and len(D)>0 or name=='F4_h' and len(D)>1 or name=='s' and (len(D)>2 or not D))
        ans=g.d.zero if iszero else root
    elif op in ('q','x'):ans=root
    elif op in ('add','mul'):ans=getattr(g.d,op)(*(specialize_background(g,x,memo) for x in row[1]))
    elif op=='sum':
        child=specialize_background(g,row[2],memo)
        ans=g.d.zero if child==g.d.zero else g.d.intern(('sum',row[1],child))
    else:raise ValueError(op)
    memo[root]=ans;return ans

def projected_component(parts,ev,out_state,in_state,out,inn,extra):
    result=0j
    outs=list(permutations(out)) if out_state.symmetry!='none' else [out]
    inns=list(permutations(inn)) if in_state.symmetry!='none' else [inn]
    def sign(seq):return (-1)**sum(seq[i]>seq[j] for i in range(len(seq)) for j in range(i+1,len(seq)))
    # Out/input tuples in this test are already sorted, with repeated symmetric
    # slots allowed. Duplicate permutations correctly cancel their factorial.
    for oo in outs:
        so=sign(oo) if out_state.symmetry=='antisymmetric' else 1
        for ii in inns:
            si=sign(ii) if in_state.symmetry=='antisymmetric' else 1
            env=extra|dict(zip(('o'+str(j) for j in range(len(oo))),oo))|dict(zip(('i'+str(j) for j in range(len(ii))),ii))
            result+=so*si*sum(complex(b.coefficient.r,b.coefficient.i)*complex(ev.value(b.scalar_expression,env)) for b in parts)
    return result/(len(outs)*len(inns))

def point_symbol(data,rawB,rawV,gens,rank):
    """Exact constantpart optimization: project products AFTER derivatives.

    Keep Jet.order and the full unmultiplied Omega jets so derivative(Omega)
    retains its constantpart. Constantpart is an algebra homomorphism for
    products, hence each matrix product needs only its constant input values.
    """
    z=(0,)*Jet.n;old_mul,old_smul=ms.mul,ms.smul
    def point_mul(p,q):
        if z not in p or z not in q:return {}
        v=p[z]@q[z];return {z:v} if np.any(v) else {}
    def point_smul(s,p):
        scalar=Jet(s).c.get(z,0)
        if not scalar or z not in p:return {}
        v=complex(scalar)*p[z];return {z:v} if np.any(v) else {}
    try:
        ms.mul,ms.smul=point_mul,point_smul
        return ms.assemble(data,rawB,rawV,gens,rank,half_density=True)
    finally:ms.mul,ms.smul=old_mul,old_smul

def check():
    start=time.time();base=4;dim=5;Jet.configure(base,2)
    x,y,z,w=[variable(i) for i in range(base)]
    s=x/3+y/4+x*z/5;rho=1+s+s*s/2
    ff=antisymmetric_tensor(base,{(2,3):F(3,8)})
    hh=antisymmetric_tensor(base,{(0,1,2):F(2,7)})
    f4=antisymmetric_tensor(base,{(0,1,2,3):F(1,2)+x/5})
    data=assemble(eye(base),rho,ff,hh,f4,validate=True)
    active=(0,1,2,3,10);r=np.zeros((11,)*4);G=np.zeros((11,)*4);DG=np.zeros((11,)*5)
    for name,target in [('R',r),('G',G),('DG',DG)]:
        for I,p in data[name].items():target[tuple(active[i] for i in I)]=float(value(p))
    raw=buildB(r,G,DG,complete=False);zero=(0,)*base
    print('inputnorms',np.max(abs(G)),np.max(abs(DG)),np.max(abs(raw['B'])),np.max(abs(raw['V'])),flush=True)
    # All231states are retained even though geometric nontriviality is five-dimensional.
    gens={(a,b):block_diag(generator_h(active[a],active[b]),generator_form(active[a],active[b],3)) for a,b in combinations(range(dim),2)}
    rawB=[{zero:raw['B'][active[a]]} for a in range(dim)];rawV={zero:raw['V']}
    # Retain inputorder2: the matrix assembler's validity guards require
    # a throughdegree1 andb throughdegree0. Lowering Jet.order would erase
    # these outputs and would give a false zero-reference check.
    # Verify the constant-product optimization against the full jet assembler
    # on a noncommuting rank2bundle before using it for231states.
    small_gens={(a,b):np.array([[0,a+1],[-b-1,0]],complex) for a,b in combinations(range(dim),2)}
    small_B=[{zero:np.array([[a+1,2],[3,-a]],complex)} for a in range(dim)]
    small_V={zero:np.array([[2,1],[0,3]],complex)}
    full_small=matrix_symbol(data,small_B,small_V,small_gens,2,half_density=True)
    point_small=point_symbol(data,small_B,small_V,small_gens,2)
    optimizer_error=max([float(np.max(abs(full_small['b'].get(zero,0)-point_small['b'].get(zero,0))))]+[float(np.max(abs(a.get(zero,0)-b.get(zero,0)))) for a,b in zip(full_small['a'],point_small['a'])])
    assert optimizer_error<1e-12,optimizer_error
    num=point_symbol(data,rawB,rawV,gens,231)
    targetA=[p.get(zero,np.zeros((231,231),complex)) for p in num['a']]
    targetB=num['b'].get(zero,np.zeros((231,231),complex))
    print('outputnorms',np.max(abs(targetB)),[float(np.max(abs(a))) for a in targetA],flush=True)
    fields={'R_h':lambda I,D:0,'F2_KK':lambda I,D:jet_value(ff.get(I,Jet()),D),'s':lambda I,D:jet_value(s,D),
            'F4_h':lambda I,D:jet_value(f4.get(I,Jet()),D),'H3_KK':lambda I,D:jet_value(hh.get(I,Jet()),D)}
    geo=Geometry(2);K=CoefficientKernels('B',geo,fixed_jets=True);ev=FullAmbientEvaluator(geo,base,fields)
    import sys
    if '--tensor' in sys.argv:
        from full_field_tensor_dag_evaluator import TensorEvaluator
        ev=TensorEvaluator(ev)
    # Pick a nonzero active component in each mixed zeroth-order block.
    hidx=[(j,I) for j,I in enumerate(S2) if all(i in active for i in I)]
    cidx=[(j+66,I) for j,I in enumerate(L3) if all(i in active for i in I)]
    cases=[]
    for out_state,in_state,oo,ii in [(SYM2,FORM3,hidx,cidx),(FORM3,SYM2,cidx,hidx)]:
        row,col=max(((a,b) for a in oo for b in ii),key=lambda ab:abs(targetB[ab[0][0],ab[1][0]]))
        print('target_block',out_state.name,in_state.name,row,col,targetB[row[0],col[0]],flush=True)
        assert abs(targetB[row[0],col[0]])>1e-8
        cases.append(('B',None,out_state,in_state,row,col))
    row,col=max(((a,b) for a in hidx for b in cidx),key=lambda ab:abs(targetA[0][ab[0][0],ab[1][0]]))
    assert abs(targetA[0][row[0],col[0]])>1e-8
    cases.append(('A',0,SYM2,FORM3,row,col))
    results=[];specialization_memo={}
    for kind,mu,outs,ins,row,col in cases:
        ol=tuple('o'+str(i) for i in range(outs.arity));il=tuple('i'+str(i) for i in range(ins.arity))
        parts=K.J(kind,(),('mu',) if kind=='A' else (),outs,ins,ol,il,'test_'+kind+'_'+outs.name+ins.name+'_')
        assert all(not p.numeric_C_slots for p in parts)
        from full_field_coefficient_kernels import JetBranch
        parts=[JetBranch(p.coefficient,specialize_background(geo,p.scalar_expression,specialization_memo),p.numeric_C_slots) for p in parts]
        print('specialized',kind,outs.name,ins.name,len(specialization_memo),flush=True)
        got=projected_component(parts,ev,outs,ins,row[1],col[1],{'mu':mu} if mu is not None else {})
        factor=F(1,factorial(ins.arity)) if ins.symmetry=='antisymmetric' else F(1,2) if ins.symmetry=='symmetric' and len(set(col[1]))==2 else F(1)
        target=(targetA[mu] if kind=='A' else targetB)[row[0],col[0]]*float(factor)
        err=abs(got-target);assert err<3e-11,(kind,outs.name,ins.name,got,target,err)
        result={'kind':kind,'direction':mu,'out_state':outs.name,'in_state':ins.name,'out_component':row[1],'in_component':col[1],
                'input_projection_factor':str(factor),'symbolic':[got.real,got.imag],'matrix_reference':[target.real,target.imag],'absolute_error':float(err),'nonzero':bool(abs(target)>1e-10)}
        results.append(result);print(result,flush=True)
    report={'scope':'Selected mixed coupled-boson symbol components with FULL11D ambient sums and231states. No heatcoefficient computed.',
      'background':{'F2_23':'3/8','H3_012':'2/7','F4_0123':'1/2+x0/5','logrho':'x0/3+x1/4+x0*x2/5'},
      'checks':results,'normalization':'Unrestricted projected tensor components. Threeform input columns carry1/6, offdiagonal symmetric-tensor input columns carry1/2; the full231state operator alreadyuses the prescribed DeWitt pairing.','all_passed':True,'max_error':max(r['absolute_error'] for r in results),'seconds':time.time()-start,'evaluator_cache_entries':len(ev.memo),'constant_product_optimization_error':optimizer_error,'background_zero_specialization':'OnlyR_h and knownhigherbasefieldjets were settozero; full11Dcovariantderivatives andKKcurvature retained.','scalar_evaluation':'IEEE double withexactrationalinputcoefficients; comparison tolerance3e-11'}
    Path('tmp/full_field_coefficient_b_mixed_check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':check()
