"""Independent sparse-index evaluation of literal symbolic Hessian kernels."""
from full_field_symbolic_kernels import *
from pathlib import Path
from collections import defaultdict
import numpy as np
from full_covariant_boson_hessian import build as buildB
from full_covariant_fermion_hessian import build as buildF,GS
from abjm_direct_boson import HB as H, CB as C, form

D=11

def evaluate_kernel(poly,free,field_tables,spinor=False):
    # A sparse relational join evaluates actual tensor components directly;
    # no matrix kernel, field conversion, or Hessian builder is reused.
    answer=defaultdict(QI)
    for t in poly:
        parent={}
        def find(a):
            parent.setdefault(a,a)
            if parent[a]!=a:parent[a]=find(parent[a])
            return parent[a]
        def union(a,b):
            aa=find(a);bb=find(b)
            if aa!=bb:parent[max(aa,bb)]=min(aa,bb)
        for a in t.atoms:
            if a.name=='delta':union(*a.indices)
        assigned={};valid=True
        for a,v in free.items():
            r=find(a)
            if r in assigned and assigned[r]!=v:valid=False;break
            assigned[r]=v
        if not valid:continue
        envs=[(assigned,t.c)]
        for atom in t.atoms:
            if atom.name in ('delta','epsilon'):continue
            table=field_tables.get((atom.name,len(atom.derivatives)),{})
            slots=tuple(find(x) for x in atom.derivatives+atom.indices);new=[]
            for env,c in envs:
                for I,v in table.items():
                    ee=dict(env);ok=True
                    for x,j in zip(slots,I):
                        if x in ee and ee[x]!=j:ok=False;break
                        ee[x]=j
                    if ok:new.append((ee,c*v))
            envs=new
            if not envs:break
        labels={find(x) for a in t.atoms for x in a.indices+a.derivatives}
        for g in t.gamma:
            labels.update(find(x) for x in ((g,) if isinstance(g,str) else g))
        # Closed delta-only components contribute one ordinary index sum.
        labels.update(find(x) for x in parent)
        for env,c in envs:
            unassigned=sorted(labels-set(env))
            for vals in product(range(D),repeat=len(unassigned)):
                ee=env|dict(zip(unassigned,vals));q=c
                for a in t.atoms:
                    if a.name=='epsilon':q*=epsilon(tuple(ee[find(x)] for x in a.indices))
                if not q:continue
                mask=0;sgn=1
                for g in t.gamma:
                    ii=tuple(ee[find(x)] for x in ((g,) if isinstance(g,str) else g))
                    if not isinstance(g,str) and len(set(ii))<len(ii):sgn=0;break
                    for j in ii:
                        sgn*=(-1)**((mask>>(j+1)).bit_count());mask^=1<<j
                if sgn:answer[mask]+=q*sgn
    if not spinor:
        assert all(k==0 or not c for k,c in answer.items())
        return complex(float(answer[0].r),float(answer[0].i))
    ans=np.zeros((32,32),complex)
    for mask,c in answer.items():
        if not c:continue
        mat=np.eye(32,dtype=complex)
        for j in range(D):
            if mask>>j&1:mat=mat@GS[j].toarray()
        ans+=complex(float(c.r),float(c.i))*mat
    return ans

def sparse(a):return {I:int(v) for I,v in np.ndenumerate(a) if v}

# Generic nonzero curvature, multiple fluxes, nonparallel derivative.
R0=np.zeros((D,)*4,int)
for a,b,v in ((0,1,2),(2,5,-1),(3,9,3)):
    R0[a,b,a,b]=R0[b,a,b,a]=v;R0[a,b,b,a]=R0[b,a,a,b]=-v
G0=np.zeros((D,)*4,int)
for I,v in (((0,1,2,3),2),((1,4,6,10),-1)):
    for J in permutations(I):G0[J]=v*sign(tuple(I.index(i) for i in J))
DG=np.zeros((D,)*5,int)
for I,v in (((0,0,1,2,3),1),((7,2,4,7,10),-2)):
    q,*inds=I
    for J in permutations(inds):DG[(q,)+J]=v*sign(tuple(inds.index(i) for i in J))
tables={('R',0):sparse(R0),('G',0):sparse(G0),('G',1):sparse(DG)}
ref=buildB(R0,G0,DG,complete=False);results={}
# Use component actions rather than relying on the 231-state normalization.
# h basis arrays are orthonormal, and form basis array values are unnormalized
# antisymmetric components; compare each template by direct action on h/c.
for so,si,outs,ins in [('h','h',(0,1),(0,1)),('h','h',(2,2),(3,3)),('h','h',(4,4),(4,4)),('h','c',(0,0),(1,2,3)),('h','c',(0,1),(0,2,3)),('c','h',(0,1,2),(3,3)),('c','h',(1,4,6),(0,0)),('c','c',(0,1,2),(1,4,6)),('c','c',(0,1,2),(0,1,2)),('c','h',(1,2,3),(0,0)),('c','c',(8,9,10),(5,6,7))]:
    st_o=SYM2 if so=='h' else FORM3;st_i=SYM2 if si=='h' else FORM3
    o=tuple('o'+str(i) for i in range(len(outs)));inn=tuple('i'+str(i) for i in range(len(ins)))
    free=dict(zip(o,outs))|dict(zip(inn,ins))
    # Fully project both sides so a fixed tensor component is meaningful.
    oo=tuple('u'+str(i) for i in range(len(o)));jj=tuple('j'+str(i) for i in range(len(inn)))
    for kind,P in [('V',None),('B',0),('B',4),('B',5)]:
        raw=raw_kernel('B',kind,st_o,st_i,oo,jj,'test_',P='P')
        poly=multiply(projector(st_o,o,oo),raw,projector(st_i,jj,inn))
        if P is not None:free['P']=P
        val=evaluate_kernel(poly,free,tables)
        # Build an input with exactly the projected delta tensor P(I;ins),
        # decompose into the actual reference h/c basis, apply reference.
        basis=H if si=='h' else C
        bv=np.array([a[ins] for a in basis],complex)
        # H is orthonormal in full tensor sum. C uses each independent form
        # once, so projected delta contributes 1/3! to its coefficient.
        if si=='c':bv/=6
        elif len(set(ins))==2:bv/=2
        vec=np.zeros(231,complex);vec[:66] = bv if si=='h' else 0
        if si=='c':vec[66:]=bv
        mat=ref['V'] if kind=='V' else ref['B'][P]
        y=mat@vec
        outbasis=H if so=='h' else C
        yy=y[:66] if so=='h' else y[66:]
        exp=sum(c*a[outs] for c,a in zip(yy,outbasis))
        err=abs(val-exp);key=f'{so}{si}_{outs}_{ins}_{kind}{P}'
        results[key]=float(err)
        print(key,float(err),flush=True)
        assert err<1e-11,(key,val,exp)

# Separate Ricci/Hodge ghost kernels, including nonzero diagonal tests.
from full_covariant_boson_hessian import hodge as numeric_hodge
from abjm_direct_boson import L2
ric0=np.einsum('abad->bd',R0)
for sec,st,ii,expected in [('diff',VEC,(0,),-ric0[0,0]),('form1',VEC,(0,),ric0[0,0]),('form2',FORM2,(0,2),numeric_hodge(R0,2)[L2.index((0,2)),L2.index((0,2))]/2),('form0',SCALAR,(),0)]:
    o=tuple('o'+str(i) for i in range(len(ii)));inn=tuple('i'+str(i) for i in range(len(ii)))
    oo=tuple('u'+str(i) for i in range(len(ii)));jj=tuple('j'+str(i) for i in range(len(ii)))
    pp=multiply(projector(st,o,oo),raw_kernel(sec,'V',st,st,oo,jj,'g_'),projector(st,jj,inn))
    val=evaluate_kernel(pp,dict(zip(o,ii))|dict(zip(inn,ii)),tables)
    results[sec]=abs(val-expected);assert abs(val-expected)<1e-12,(sec,val,expected)

# Full spinor block entries, including noncommuting MUM and nablaG terms.
for sec,indices in [('Q',[((),())]),('D',[((),())]),('VS',[((0,),(1,)),((4,),(4,))])]:
    rr=buildF(R0,G0,DG,sector=sec)
    for outs,ins in indices:
        state=VS if sec=='VS' else SPIN
        o=tuple('o'+str(i) for i in range(len(outs)));inn=tuple('i'+str(i) for i in range(len(ins)));free=dict(zip(o,outs))|dict(zip(inn,ins))
        for kind,P in [('V',None),('B',2)]:
            poly=raw_kernel(sec,kind,state,state,o,inn,'test_',P='P')
            if P is not None:free['P']=P
            val=evaluate_kernel(poly,free,tables,True)
            mat=(rr['V'] if kind=='V' else rr['B'][P]).toarray()
            exp=mat if sec!='VS' else mat[outs[0]*32:(outs[0]+1)*32,ins[0]*32:(ins[0]+1)*32]
            err=float(np.max(abs(val-exp)));results[f'{sec}_{outs}_{ins}_{kind}{P}']=err
            print(sec,outs,ins,kind,P,err,flush=True)
            assert err<1e-11,(sec,outs,ins,kind,err)
report={'checked_entries':len(results),'maximum_error':max(results.values()),'errors':results,'scope':'Raw all-block symbolic kernel interface only; no order-eight action evaluated.'}
Path('tmp/full_field_symbolic_kernels_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
