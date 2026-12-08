"""Independent tests of bound-index hygiene and ordered geometry derivatives.

This file deliberately does not use full_field_geometry_checks.Evaluator.
It interprets lexical sum nodes directly with exact fractions, and compares
against independent coordinate metric/Taylor matrix calculations.
"""
from fractions import Fraction as F
from collections import Counter
from functools import lru_cache
from itertools import product
from math import factorial
from pathlib import Path
import json,time
from full_field_geometry_dag import Geometry
from base_rnc_kk_jets import Jet,eye,variable,assemble,mm,transpose,inverse_matrix,antisymmetric_tensor
from base_rnc_curvature_input import coframe_from_curvature

def jet_value(p,D):
    for i in D:p=p.derivative(i)
    return p.c.get((0,)*Jet.n,0)

class LexicalEvaluator:
    def __init__(self,g,d,fields):self.g=g;self.d=d;self.fields=fields;self.memo={}
    def value(self,node,env):
        free=tuple(sorted(self.g.d.free(node)))
        missing=set(free)-set(env)
        if missing:raise AssertionError(('unbound free indices',missing,self.g.d.nodes[node]))
        key=(node,tuple(env[k] for k in free))
        if key in self.memo:return self.memo[key]
        row=self.g.d.nodes[node];op=row[0]
        if op=='q':v=F(row[1],row[2])
        elif op=='atom':
            _,name,I,D=row;ii=tuple(env[a] for a in I);dd=tuple(env[a] for a in D)
            if name=='delta':v=int(ii[0]==ii[1] and ii[0]<self.d)
            elif name=='delta11':v=int(ii[0]==ii[1])
            elif name=='H':v=int(ii[0]==ii[1] and ii[0]<self.d)
            elif name=='N':v=int(ii[0]==self.d)
            elif name.startswith('P_'):
                rank=int(name.split('_')[1]);left,right=ii[:rank],ii[rank:]
                v=(F(__import__('math').prod(factorial(k) for k in Counter(left).values()))
                   if all(a<self.d for a in left+right) and sorted(left)==sorted(right) else F(0))
            else:v=0 if any(a>=self.d for a in ii+dd) else F(self.fields[name](ii,dd))
        elif op=='add':v=sum((self.value(a,env) for a in row[1]),F(0))
        elif op=='mul':
            v=F(1)
            for a in row[1]:
                v*=self.value(a,env)
                if not v:break
        elif op=='sum':
            labels=tuple(a for a,domain in row[1]);dims=tuple(self.d if domain=='base' else self.d+1 for a,domain in row[1])
            v=F(0)
            for vals in product(*(range(n) for n in dims)):
                sub=dict(env);sub.update(zip(labels,vals));v+=self.value(row[2],sub)
        elif op=='x':raise AssertionError('Coordinate remained in a field-only jet')
        else:raise ValueError(op)
        self.memo[key]=v;return v

def zeros(I,D):return 0

def assert_closed_scope(g,node,allowed):
    leaked=g.d.free(node)-set(allowed)
    assert not leaked,('private dummy escaped',leaked)
    assert not any(g.d.nodes[n][0]=='x' for n in g.d.reachable([node]))

def scalar_hygiene():
    Jet.configure(2,4);x,y=variable(0),variable(1);s=2*x+3*y+5*x*y+x*x/7
    g=Geometry(4);ev=LexicalEvaluator(g,2,{'s':lambda I,D:jet_value(s,D)})
    ss=g.mul(g.s(),g.s());rho=g.rho();rho_num=Jet(1);power=Jet(1)
    for r in range(1,5):power*=s;rho_num+=power/F(factorial(r))
    checks=0
    for ps,target in ((ss,s*s),(rho,rho_num)):
        for a in range(5):
            for b in range(5-a):
                D=(0,)*a+(1,)*b;labels=tuple('d'+str(i) for i in range(len(D)))
                node=g.jet(ps,labels);assert_closed_scope(g,node,labels)
                got=ev.value(node,dict(zip(labels,D)));want=jet_value(target,D)
                assert got==want,('scalar power',D,got,want)
                checks+=1
    mixed=g.jet(ss,('a','b'))
    assert ev.value(mixed,{'a':0,'b':1})==12
    return {'mixed_s_square_01':12,'checks':checks,'all_exact':True,'evaluator_cache_entries':len(ev.memo)}

def sectional_anisotropic(d,ks):
    R={}
    for (a,b),k in ks.items():
        R[a,b,a,b]=R[b,a,b,a]=F(k)
        R[a,b,b,a]=R[b,a,a,b]=-F(k)
    return R

def curvature_hygiene():
    Jet.configure(3,5);d=3
    curv={(0,0,0):sectional_anisotropic(3,{(0,1):1,(0,2):2,(1,2):3}),
          (1,0,0):sectional_anisotropic(3,{(0,1):2,(0,2):-1}),
          (0,1,0):sectional_anisotropic(3,{(0,2):1,(1,2):-2})}
    e=coframe_from_curvature(curv);hinv=inverse_matrix(mm(transpose(e),e))
    def rf(I,D):
        alpha=tuple(D.count(i) for i in range(d))
        return curv.get(alpha,{}).get(I,0)*F(__import__('math').prod(factorial(a) for a in alpha))
    g=Geometry(5);ev=LexicalEvaluator(g,d,{'R_h':rf})
    # Fourth degree contains R0 R0; fifth degree contains both R0 R1 orders.
    cases=[((0,0),(0,0,1,1)),((0,1),(0,1,2,2)),((1,2),(0,0,1,2)),
           ((0,0),(0,0,0,1,1)),((0,1),(0,0,1,1,2)),((1,2),(0,1,1,2,2))]
    checks=0
    for I,D in cases:
        ds=tuple('q'+str(j) for j in range(len(D)));node=g.jet(g.hi('i','j'),ds)
        assert_closed_scope(g,node,('i','j')+ds)
        got=ev.value(node,dict(zip(('i','j')+ds,I+D)));want=jet_value(hinv[I[0]][I[1]],D)
        assert got==want,('inverse metric',I,D,got,want)
        checks+=1
    # Reuse the same cached component twice: its private sums must remain
    # independent, even though public i,j are intentionally fixed together.
    p=g.mul(g.hi('i','j'),g.hi('i','j'))
    D=(0,0,1,1);ds=tuple('q'+str(j) for j in range(4));node=g.jet(p,ds)
    for I in ((0,0),(0,1),(1,2)):
        got=ev.value(node,dict(zip(('i','j')+ds,I+D)));want=jet_value(hinv[I[0]][I[1]]**2,D)
        assert got==want,('cached inverse component square',I,got,want)
        checks+=1
    # Curvature trace is a scalar with private tensor sums; cache powers too.
    ps=g.mul(g.log_volume(),g.log_volume());ds=('a','b','c','d');node=g.jet(ps,ds)
    # Independently obtain logdet(e) through order4 using its matrix series.
    e2=[[e[i][j]-int(i==j) for j in range(d)] for i in range(d)]
    ee=mm(e2,e2);logvol=sum((e2[i][i]-ee[i][i]/2 for i in range(d)),Jet())
    got=ev.value(node,dict(zip(ds,D)));want=jet_value(logvol*logvol,D)
    assert got==want,('cached curvature scalar square',got,want);checks+=1
    return {'formal_R0_squared_and_R0_R1_tests':checks,'all_exact':True,
            'note':'Tests polynomial curvature-jet contractions; does not assert arbitrary chosen R1 realizes all differential Bianchi constraints.',
            'evaluator_cache_entries':len(ev.memo)}

def coordinate_covariant_derivative(T,rank,data):
    n=Jet.n+1;Ga=data['Christoffel'];out={}
    for a in range(n):
        for I in product(range(n),repeat=rank):
            z=T.get(I,Jet()).derivative(a)
            for s,b in enumerate(I):
                for c in range(n):z-=Ga[c,a,b]*T.get(I[:s]+(c,)+I[s+1:],Jet())
            if z:out[(a,)+I]=z
    return out

def derivative_slots():
    Jet.configure(2,4);x,y=variable(0),variable(1);s=2*x+3*y+5*x*y+x*x/7
    rho=Jet(1);power=Jet(1)
    for r in range(1,5):power*=s;rho+=power/F(factorial(r))
    ff=antisymmetric_tensor(2,{(0,1):F(1,5)});data=assemble(eye(2),rho,ff)
    T=[{():s}]
    for rank in range(3):T.append(coordinate_covariant_derivative(T[-1],rank,data))
    fields={'R_h':zeros,'F2_KK':lambda I,D:jet_value(ff.get(I,Jet()),D),
            's':lambda I,D:jet_value(s,D),'F4_h':zeros,'H3_KK':zeros}
    g=Geometry(4);ev=LexicalEvaluator(g,2,fields);n=2;checks=0
    base=lambda:g.s()
    for rank in (1,2,3):
        labels=tuple('r'+str(i) for i in range(rank))
        ps=g.covariant_tensor(base,(),labels);node=g.jet(ps)
        assert_closed_scope(g,node,labels)
        for D in product(range(3),repeat=rank):
            got=ev.value(node,dict(zip(labels,D)));want=jet_value(T[rank].get(D,Jet()),())
            # At x=0 the full frame is the coordinate identity, since C=0,
            # rho=1 and the base frame is orthonormal there.
            assert got==want,('ordered covariant derivatives',D,got,want)
            checks+=1
    node=g.jet(g.covariant_tensor(base,(),('a','b')))
    assert ev.value(node,{'a':n,'b':n})==13 # |grad s|²=2²+3²
    return {'coordinate_Christoffel_comparisons':checks,'all_exact':True,
            'normal_normal_Hessian_s':13,'prior_derivative_slots_present':True,
            'nonzero_KK_F2':'1/5','evaluator_cache_entries':len(ev.memo)}

def main():
    start=time.time()
    out={'scope':'Independent scoped-index and derivative audit of the field-only geometry DAG; no heat/action claim',
         'scalar_hygiene':scalar_hygiene(), 'curvature_hygiene':curvature_hygiene(),
         'ordered_covariant_derivative_slots':derivative_slots()}
    out['seconds']=time.time()-start
    Path('tmp/full_field_geometry_independent_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
