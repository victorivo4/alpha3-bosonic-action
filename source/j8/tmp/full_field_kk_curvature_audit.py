"""Independent ordinary-Christoffel audit of KK curvature and tensor slots.

No Ricci-flat or field equation restriction is used. All polynomial arithmetic
is rational. The direct route differentiates the coordinate KK metric; the
comparison route uses the split connection and the explicit curvature formulas.
"""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json,time
import base_rnc_kk_jets as j

def conn(g,gi,n):
    return {(a,b,c):sum((gi[a][m]*(g[m][c].derivative(b)+g[m][b].derivative(c)-g[b][c].derivative(m))/2 for m in range(n)),j.Jet())for a,b,c in product(range(n),repeat=3)}

def curvature(g,G,n,degree):
    out={}
    for a,b,c,d in product(range(n),repeat=4):
        if a==b or c==d:continue
        val=j.Jet()
        for e in range(n):
            z=G[e,d,b].derivative(c)-G[e,c,b].derivative(d)
            z+=sum((G[e,c,f]*G[f,d,b]-G[e,d,f]*G[f,c,b]for f in range(n)),j.Jet())
            val+=g[a][e]*z
        out[a,b,c,d]=val.truncate(degree)
    return out

def tr(T,E,rank,n,degree):
    out={}
    nz={I:v for I,v in T.items()if v}
    for A in product(range(n),repeat=rank):
        z=j.Jet()
        for I,v in nz.items():
            f=j.prod(E[I[k]][A[k]]for k in range(rank))
            if f:z+=f*v
        if z:out[A]=z.truncate(degree)
    return out

def D(T,G,n,rank,lam=Q(0)):
    out={}
    for a in range(n):
        for I in product(range(n),repeat=rank):
            z=T.get(I,j.Jet()).derivative(a)
            if a==n-1:z+=lam*T.get(I,j.Jet())
            for s,b in enumerate(I):
                for c in range(n):
                    J=I[:s]+(c,)+I[s+1:]
                    z-=G[c,a,b]*T.get(J,j.Jet())
            if z:out[(a,)+I]=z
    return out

def split_D(T,O,C,rho,n,rank,lam=Q(0)):
    out={};d=n-1
    for a in range(n):
        for I in product(range(n),repeat=rank):
            z=T.get(I,j.Jet()).derivative(a)if a<d else j.Jet()
            z+=( -lam*C[a] if a<d else j.Jet(lam)/rho)*T.get(I,j.Jet())
            for s,b in enumerate(I):
                for c in range(n):z-=O[c,a,b]*T.get(I[:s]+(c,)+I[s+1:],j.Jet())
            if z:out[(a,)+I]=z
    return out

def check(seed,d=3,degree=1):
    start=time.time();j.Jet.configure(d,4);x=[j.variable(a)for a in range(d)];n=d+1
    # A curved, non-RNC base is intentional: Christoffel terms in covariant
    # derivatives cannot be hidden by a normal-coordinate choice here.
    e=j.eye(d)
    for a,b in product(range(d),repeat=2):
        e[a][b]+=Q(((seed+3*a+5*b)%7)-3,17)*x[(a+b)%d]
        e[a][b]+=Q(((2*seed+a+4*b)%5)-2,23)*x[a]*x[b]
    h=j.mm(j.transpose(e),e);hi=j.inverse_matrix(h);Gh=conn(h,hi,d);Rh=curvature(h,Gh,d,degree)
    rho=j.Jet(Q(7,5))+sum((Q(((seed+2*a)%5)-2,7)*x[a]for a in range(d)),j.Jet())
    rho+=sum((Q(a+1,19)*x[a]*x[(a+1)%d]for a in range(d)),j.Jet())
    C=[j.Jet(Q((a+seed)%4-1,9))for a in range(d)]
    for a,b in product(range(d),repeat=2):
        C[a]+=Q(((seed+a+3*b)%9)-4,13)*x[b]+Q(((seed+2*a+b)%5)-2,29)*x[a]*x[b]
    g=j.matrix(n)
    for a,b in product(range(d),repeat=2):g[a][b]=h[a][b]+rho*rho*C[a]*C[b]
    for a in range(d):g[a][d]=g[d][a]=rho*rho*C[a]
    g[d][d]=rho*rho;gi=j.inverse_matrix(g);Gc=conn(g,gi,n);Rc=curvature(g,Gc,n,degree)
    E=j.eye(n)
    for a in range(d):E[d][a]=-C[a]
    E[d][d]=j.Jet(1)/rho
    R=tr(Rc,E,4,n,degree)
    F={(a,b):C[b].derivative(a)-C[a].derivative(b)for a,b in product(range(d),repeat=2)}
    B={(a,b):rho*F[a,b]/2 for a,b in product(range(d),repeat=2)}
    Bu={(a,b):sum((B[a,c]*hi[c][b]for c in range(d)),j.Jet())for a,b in product(range(d),repeat=2)}
    u=[rho.derivative(a)/rho for a in range(d)]
    uu=[sum((hi[a][b]*u[b]for b in range(d)),j.Jet())for a in range(d)]
    nB={}
    for k,a,b in product(range(d),repeat=3):
        nB[k,a,b]=B[a,b].derivative(k)-sum((Gh[c,k,a]*B[c,b]+Gh[c,k,b]*B[a,c]for c in range(d)),j.Jet())
    nu={(a,b):u[b].derivative(a)-sum((Gh[c,a,b]*u[c]for c in range(d)),j.Jet())for a,b in product(range(d),repeat=2)}
    tests={}
    hor=[];mixed=[];vert=[]
    for a,b,c,t in product(range(d),repeat=4):
        pred=Rh.get((a,b,c,t),j.Jet())-2*B[a,b]*B[c,t]-B[a,c]*B[b,t]+B[a,t]*B[b,c]
        hor.append((R.get((a,b,c,t),j.Jet())-pred).truncate(degree))
    for a,b,c in product(range(d),repeat=3):
        pred=-nB[c,a,b]-u[c]*B[a,b]-u[b]*B[a,c]+u[a]*B[b,c]
        mixed.append((R.get((a,b,c,d),j.Jet())-pred).truncate(degree))
    for a,b in product(range(d),repeat=2):
        pred=-nu[a,b]-u[a]*u[b]+sum((B[a,c]*Bu[b,c]for c in range(d)),j.Jet())
        vert.append((R.get((a,d,b,d),j.Jet())-pred).truncate(degree))
    for label,values in [('horizontal_curvature',hor),('mixed_curvature',mixed),('two_vertical_curvature',vert)]:
        tests[label]=all(not z for z in values)
        if not tests[label]:raise AssertionError((seed,label,next(z.c for z in values if z)))
    ricbase={(a,b):sum((hi[k][l]*Rh.get((k,a,l,b),j.Jet())for k,l in product(range(d),repeat=2)),j.Jet())for a,b in product(range(d),repeat=2)}
    ricerrors=[]
    for a,b in product(range(d),repeat=2):
        actual=sum((hi[k][l]*R.get((k,a,l,b),j.Jet())for k,l in product(range(d),repeat=2)),j.Jet())+R.get((d,a,d,b),j.Jet())
        expect=ricbase[a,b]-nu[a,b]-u[a]*u[b]-2*sum((B[a,k]*Bu[b,k]for k in range(d)),j.Jet())
        ricerrors.append((actual-expect).truncate(degree))
    for a in range(d):
        actual=sum((hi[k][l]*R.get((k,a,l,d),j.Jet())for k,l in product(range(d),repeat=2)),j.Jet())
        expect=sum((hi[k][l]*nB[l,a,k]for k,l in product(range(d),repeat=2)),j.Jet())+2*sum((uu[k]*B[a,k]for k in range(d)),j.Jet())
        ricerrors.append((actual-expect).truncate(degree))
    actual=sum((hi[a][b]*R.get((a,d,b,d),j.Jet())for a,b in product(range(d),repeat=2)),j.Jet())
    Bsq=sum((hi[a][b]*B[a,k]*Bu[b,k]for a,b,k in product(range(d),repeat=3)),j.Jet())
    divu=sum((hi[a][b]*nu[a,b]for a,b in product(range(d),repeat=2)),j.Jet());usq=sum((u[a]*uu[a]for a in range(d)),j.Jet())
    ricerrors.append((actual+divu+usq-Bsq).truncate(degree))
    tests['all_Ricci_projections']=all(not z for z in ricerrors)
    assert tests['all_Ricci_projections'],next((z.c for z in ricerrors if z),{})
    if seed==1:
        # Independent existing bridge: it reconstructs a radial-gauge C
        # from the same closed F and computes the spin-connection curvature.
        # Curvature in the adapted frame is invariant under this C gauge
        # change. Convert our nonorthonormal horizontal slots to its frame.
        ei=j.inverse_matrix(e);Fframe=j.frame_to_coordinate_form(F,ei,2)
        bridge=j.assemble(e,rho,Fframe,validate=True)
        Eo=j.eye(n)
        for a,b in product(range(d),repeat=2):Eo[a][b]=ei[a][b]
        orth=tr(R,Eo,4,n,degree)
        tests['existing_circle_adapted_bridge_curvature']=all(not(orth.get(I,j.Jet())-bridge['R'].get(I,j.Jet())).truncate(degree)for I in product(range(n),repeat=4))
        assert tests['existing_circle_adapted_bridge_curvature']
    # Split connection, with output, derivative-direction, and input slots.
    O={(a,b,c):j.Jet()for a,b,c in product(range(n),repeat=3)}
    for a,b,c in product(range(d),repeat=3):O[a,b,c]=Gh[a,b,c]
    for a,b in product(range(d),repeat=2):
        O[d,a,b]=-B[a,b];O[b,a,d]=Bu[a,b];O[b,d,a]=Bu[a,b]
    for a in range(d):O[d,d,a]=u[a];O[a,d,d]=-uu[a]
    # Arbitrary covariant rank-two tensor with a nonzero Fourier eigenvalue;
    # its first covariant derivative is rank three, so the second check must
    # include the derivative-index connection as well as both original slots.
    T={(a,b):j.Jet(Q(1+a+2*b,11))+Q(1+a*b,31)*x[(a+b)%d]+Q(2+a+b,37)*x[a%d]*x[b%d]for a,b in product(range(n),repeat=2)}
    lam=Q(2);Ta=tr(T,E,2,n,degree+2)
    Dc=D(T,Gc,n,2,lam);Da=tr(Dc,E,3,n,degree+1);predD=split_D(Ta,O,C,rho,n,2,lam)
    tests['generic_rank2_first_derivative']=all(not(Da.get(I,j.Jet())-predD.get(I,j.Jet())).truncate(degree)for I in product(range(n),repeat=3))
    DDc=D(Dc,Gc,n,3,lam);DDa=tr(DDc,E,4,n,degree);predDD=split_D(predD,O,C,rho,n,3,lam)
    tests['rank2_second_derivative_including_derivative_slot']=all(not(DDa.get(I,j.Jet())-predDD.get(I,j.Jet())).truncate(degree)for I in product(range(n),repeat=4))
    assert all(tests.values()),(seed,tests)
    return {'seed':seed,'base_dimension':d,'checked_jet_degree':degree,'checks':tests,'nonzero_F2':any(F.values()),'nonconstant_rho':any(rho.derivative(a)for a in range(d)),'nonzero_base_Riemann':bool(Rh),'seconds':time.time()-start}

if __name__=='__main__':
    rows=[check(seed)for seed in [1,4]]
    result={'scope':'Full KK curvature and generic split tensor derivative action; no Ricci or field equations imposed','arithmetic':'exact rational polynomial jets','curvature_convention':'R_ABCD=g(A,R(C,D)B), [nabla_C,nabla_D]v^A=R^A_BCD v^B','checks':rows}
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
