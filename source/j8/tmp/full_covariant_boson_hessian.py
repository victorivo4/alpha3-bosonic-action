"""Arbitrary-point 11D bosonic Hessian, including nonparallel closed G.

Input R_abcd has R_abcd=k(delta_ac delta_bd-delta_ad delta_bc)
on a constant-curvature factor; DG[a,b,c,d,e]=(nabla_a G)_bcde.
All components refer to an orthonormal basis at ONE point.  The formula
defines a covariant operator; it is not a flat-background approximation.
No on-shell Ricci substitution, heat kernel, or target amplitude enters.
"""
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from abjm_direct_boson import (D, S2, L3, L2, HB, CB, form, sign,
                               generator_form, components_h)

I=np.eye(D)
NH=np.array([[np.einsum('mn,mn->',h,k)/2-np.trace(h)*np.trace(k)/4
              for k in HB] for h in HB])
N=np.zeros((231,231));N[:66,:66]=NH;N[66:,66:]=np.eye(165)

def hodge(R,p):
    """Weitzenbock endomorphism from its literal covariant-index formula."""
    if not np.any(R):return np.zeros((len(list(combinations(range(D),p))),)*2,dtype=np.result_type(R.dtype,float))
    Ric=np.einsum('abad->bd',R)
    basis=list(combinations(range(D),p)); out=np.zeros((len(basis),len(basis)),dtype=np.result_type(R.dtype,float))
    for col,J in enumerate(basis):
        f=form(J)
        for row,K in enumerate(basis):
            z=0.
            for r in range(p):
                for a in range(D):
                    L=list(K);L[r]=a;z+=Ric[K[r],a]*f[tuple(L)]
            for r in range(p):
                for s in range(r+1,p):
                    for a in range(D):
                        for b in range(D):
                            L=list(K);L[r]=a;L[s]=b
                            z-=2*R[K[r],a,K[s],b]*f[tuple(L)]
            out[row,col]=z
    return out

def first_order(G):
    """All B^a, including CS=+i, with the chosen real conformal pairing."""
    B=np.zeros((D,231,231),complex)
    if not np.any(G):return B
    nonzero=[(J,G[J]) for J in combinations(range(D),4) if G[J]!=0]
    for a in range(D):
        for j,c in enumerate(CB):
            u=np.einsum('mijk,ijk->m',G,c)
            v=np.einsum('mbc,nbc->mn',G[:,a],c)
            h=-(np.outer(I[:,a],u)+np.outer(u,I[:,a]))/6+(v+v.T)/2
            h+=I*np.einsum('ijk,ijk->',G[a],c)/9
            B[a,:66,66+j]=components_h(h)
            for K,z in nonzero:
                used=list(K)+[a]+list(L3[j])
                if len(set(used))==8:
                    L=tuple(x for x in range(D) if x not in used)
                    B[a,66+L3.index(L),66+j]+=1j*z*sign(list(L)+used)
        B[a,66:,:66]=-B[a,:66,66:].T@NH
    return B

def build(R,G,DG=None,complete=True):
    R=np.asarray(R);G=np.asarray(G)
    if DG is None:DG=np.zeros((D,)*5,dtype=complex)
    Ric=np.einsum('abad->bd',R);s=np.trace(Ric)
    T=np.einsum('mabc,nabc->mn',G,G);g2=np.einsum('abcd,abcd->',G,G)
    V=np.zeros((231,231),complex)
    for col,h in enumerate(HB):
        t=np.trace(h);hr=np.einsum('mn,mn->',h,Ric);ht=np.einsum('mn,mn->',h,T)
        YR=Ric@h+h@Ric-s*h/2-I*hr/2-t*Ric/2+s*t*I/4
        YG=-(T@h+h@T)/12-np.einsum('mpab,nqab,pq->mn',G,G,h)/4
        YG+=I*ht/24+t*T/24-t*g2*I/192+g2*h/96
        Y=YR+YG;GY=Y-I*np.trace(Y)/9
        EL=-2*np.einsum('mpnq,pq->mn',R,h)+Ric@h+h@Ric
        V[:66,col]=components_h(EL-2*GY)
    V[66:,66:]=hodge(R,3)
    B=first_order(G)
    divB=sum((first_order(DG[a])[a] for a in range(D) if np.any(DG[a])),
             np.zeros((231,231),complex))
    V[66:,:66]=divB[66:,:66]
    C=-B/2
    E=V-divB/2+sum(c@c for c in C) if complete else None
    return dict(B=B,C=C,V=V,E=E,divB=divB,N=N,Nh=NH,Ricci=Ric,R=s,
                E_diff=-Ric,E_form1=Ric,E_form2=hodge(R,2),E_form0=np.zeros((1,1)))

def norm(A):return float(np.max(np.abs(A)))

def tests():
    from abjm_direct_boson import build as reference
    d=reference();o=build(d['Riemann'],d['G'])
    special={k:norm(o[k]-d[k]) for k in ('B','C','V','E','N','Nh','E_diff','E_form1','E_form2','E_form0')}
    assert max(special.values())<1e-12,special
    # General algebraic Riemann from a Kulkarni-Nomizu product, unrelated to G.
    rng=np.random.default_rng(7221);A=rng.integers(-2,3,(D,D));A=(A+A.T)/2
    Q=rng.integers(-2,3,(D,D));Q=(Q+Q.T)/2
    R=(np.einsum('ac,bd->abcd',A,Q)+np.einsum('ac,bd->abcd',Q,A)
       -np.einsum('ad,bc->abcd',A,Q)-np.einsum('ad,bc->abcd',Q,A))
    G=(form((0,1,2,3))+2*form((1,4,6,10))-form((2,5,7,9))).astype(complex)
    DG=np.zeros((D,)*5,complex)
    # Each derivative-a contribution includes a in G: dG=0, div G nonzero.
    DG[0]=2*form((0,1,5,8));DG[3]=-form((3,4,6,10));DG[7]=form((0,2,7,9))
    z=build(R,G,DG)
    tests={'B_metric_antisymmetry':max(norm(N@b+b.T@N) for b in z['B']),
           'formal_adjoint_zero_order':norm(N@z['V']-z['V'].T@N-N@z['divB']),
           'E_metric_symmetry':norm(N@z['E']-z['E'].T@N),
           'closed_G_CS_divergence':norm(z['divB'][66:,66:]),
           'nonzero_flux_gradient_block':norm(z['divB'][66:,:66])}
    assert max(v for k,v in tests.items() if k!='nonzero_flux_gradient_block')<2e-11,tests
    assert tests['nonzero_flux_gradient_block']>0
    # Independent Casimir evaluation of the form curvature map.
    Js=[csr_matrix(generator_form(*ij,3)) for ij in L2]
    cas=csr_matrix((165,165),dtype=float)
    for r,(a,b) in enumerate(L2):
        for s,(c,e) in enumerate(L2):
            if R[a,b,c,e]:cas-=R[a,b,c,e]*(Js[r]@Js[s])
    tests['hodge3_vs_generator_Casimir']=norm(hodge(R,3)-cas.toarray())
    assert tests['hodge3_vs_generator_Casimir']<2e-11
    result={'scope':'Full arbitrary-point covariant bosonic Hessian; NOT evaluated eight-derivative action',
            'reference_ABJM_errors':special,'general_curved_nonparallel_G_checks':tests,
            'equations':'general_flux_boson.md equations (9)-(15)',
            'ghosts':'diff=-Ric; 2form/1form/0form Hodge curvature; triangular mixed FP block determinant'}
    Path('tmp/full_covariant_boson_hessian_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':tests()
