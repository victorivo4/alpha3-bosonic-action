"""Independent component tests of the symbolic field-only KK geometry."""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
from pathlib import Path
import json,numpy as np
from full_field_geometry_dag import Geometry
from base_rnc_kk_jets import Jet,variable,assemble,eye,antisymmetric_tensor
from base_rnc_curvature_input import coframe_from_curvature,constant_sectional_components

def terms(d,x,env=None,counter=None):
    if env is None:env={}
    if counter is None:counter=[0]
    row=d.nodes[x]
    if row[0]=='q':return [(F(row[1],row[2]),())]
    if row[0]=='atom':return [(F(1),(('atom',row[1],tuple(env.get(i,i) for i in row[2]),tuple(env.get(i,i) for i in row[3])),))]
    if row[0]=='x':raise ValueError('coordinate not eliminated')
    if row[0]=='add':return sum((terms(d,y,env,counter) for y in row[1]),[])
    if row[0]=='sum':
        new=dict(env);masks=[]
        for i,domain in row[1]:
            counter[0]+=1;new[i]='_lower'+str(counter[0])
            if domain=='base':masks.append(('atom','_base_mask',(new[i],),()))
        return [(q,I+tuple(masks)) for q,I in terms(d,row[2],new,counter)]
    out=[(F(1),())]
    for y in row[1]:out=[(a*b,I+J) for a,I in out for b,J in terms(d,y,env,counter)]
    return out

class Evaluator:
    def __init__(self,geo,dim,fields):self.geo=geo;self.dim=dim;self.fields=fields
    @lru_cache(None)
    def component_array(self,atom,fixed):
        _,name,I,D=atom;n=self.dim;fixed=dict(fixed)
        if name=='delta11':return np.eye(n)
        if name=='delta':
            a=np.eye(n);a[n-1,n-1]=0;return a
        if name=='_base_mask':a=np.ones(n);a[n-1]=0;return a
        if name=='H':
            a=np.eye(n);a[n-1,n-1]=0;return a
        if name=='N':a=np.zeros(n);a[n-1]=1;return a
        if name not in self.fields:raise KeyError(name)
        fn=self.fields[name];shape=(n,)*(len(I)+len(D));a=np.zeros(shape)
        for inds in product(range(n),repeat=len(shape)):
            ii=inds[:len(I)];dd=inds[len(I):]
            if all(k<n-1 for k in inds):a[inds]=float(fn(ii,dd))
        return a
    def value(self,node,**fixed):
        total=0.
        for q,atoms in terms(self.geo.d,node):
            labels={};args=[]
            for atom in atoms:
                I=atom[2]+atom[3];arr=self.component_array(atom,())
                # Substitute external test indices, leaving dummy Einstein sums.
                for pos in range(len(I)-1,-1,-1):
                    if I[pos] in fixed:arr=np.take(arr,fixed[I[pos]],axis=pos)
                I=tuple(i for i in I if i not in fixed)
                nums=[]
                for i in I:
                    if i not in labels:labels[i]=len(labels)
                    nums.append(labels[i])
                args.extend([arr,nums])
            if not atoms:total+=float(q)
            else:
                args.append([]);total+=float(q)*float(np.einsum(*args,optimize=True))
        return total

def component_jet(p,derivatives):
    for i in derivatives:p=p.derivative(i)
    return p.c.get((0,)*Jet.n,0)

def check():
    dim=2;N=4;Jet.configure(dim,N);x=variable(0)
    k=F(2,7);curv={(0,0):constant_sectional_components(dim,k)}
    e=coframe_from_curvature(curv)
    s=F(1,3)*x+F(1,5)*x*x;rho=Jet(1);power=Jet(1)
    for n in range(1,N+1):power=power*s;rho+=power/F(__import__('math').factorial(n))
    ff=antisymmetric_tensor(dim,{(0,1):F(3,8)})
    data=assemble(e,rho,ff,validate=True)
    fields={
       'R_h':lambda I,D: curv.get((0,0),{}).get(I,0) if not D else 0,
       'F2_KK':lambda I,D: component_jet(ff.get(I,Jet()),D),
       's':lambda I,D: component_jet(s,D),
       'F4_h':lambda I,D:0,'H3_KK':lambda I,D:0}
    geo=Geometry(3);ev=Evaluator(geo,dim+1,fields)
    errors=[];counts={}
    for kind,constructor,target,rank,orders in [
      ('M',geo.M,lambda I:data['inverse_metric'][I[0]][I[1]]-int(I[0]==I[1]),2,[0,1,2]),
      ('omega',geo.omega,lambda I:data['omega'][I],3,[0,1]),
      ('beta',geo.beta,lambda I:sum((data['frame'][j][A]*data['coframe'][A][j].derivative(I[0])/2 for j,A in product(range(dim+1),repeat=2)),Jet()),1,[0,1]),
      ('R11',geo.R11,lambda I:data['R'].get(I,Jet()),4,[0]),
      ]:
        count=0
        labels=tuple('v'+str(i) for i in range(rank));p=constructor(*labels)
        for order in orders:
            dl=tuple('d'+str(i) for i in range(order));node=geo.jet(p,dl)
            assert not any(geo.d.nodes[n][0]=='x' for n in geo.d.reachable([node]))
            for I in product(range(dim+1),repeat=rank):
              for D in product(range(dim+1),repeat=order):
                got=ev.value(node,**dict(zip(labels+dl,I+D)))
                want=float(component_jet(target(I),D));err=abs(got-want)
                if err>1e-9:errors.append((kind,I,D,got,want))
                count+=1
        counts[kind]=count
    assert not errors,errors[:12]
    return {'scope':'Component check against independent coordinate Christoffel/curvature KK assembler; genuinely curved base, nonzero F2, variable rho',
            'checks':counts,'max_error_bound':1e-9,'passed':True,
            'fields':'R_h=constant sectional2/7,F2_01=3/8,logrho=x0/3+x0²/5',
            'DAG_nodes':len(geo.d.nodes)}

if __name__=='__main__':
    result=check();Path('tmp/full_field_geometry_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
