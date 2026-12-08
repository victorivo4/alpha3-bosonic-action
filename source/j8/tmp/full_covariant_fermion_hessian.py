"""Generic covariant VS/Q/D squared operators for arbitrary R,G,nabla G.

Uses the physical Clifford volume -i and the analytic square -(D+W)^2.
It supplies local coefficient matrices only; no heat coefficient is evaluated.
"""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix,eye,kron,bmat
from abjm_direct_fermion import gammas,maxabs

D=11
GS=[-g for g in gammas()];I=eye(32,format='csr');Z=csr_matrix((32,32),dtype=complex)
IV=eye(D,format='csr');GVS=[kron(IV,g,format='csr') for g in GS]
M=bmat([[(I if m==n else Z)-GS[m]@GS[n]/9 for n in range(D)] for m in range(D)],format='csr')

@lru_cache(None)
def blade(indices):
    if len(set(indices))<len(indices):return Z
    out=I
    for a in indices:out=out@GS[a]
    return out

def pauli(G,sector):
    terms=[(J,G[J]) for J in combinations(range(D),4) if G[J]!=0]
    if sector=='Q':return sum((-z*blade(J)/12 for J,z in terms),Z.copy())
    U=[]
    for m in range(D):
        row=[]
        for n in range(D):
            x=sum((z*blade((m,n)+J)/4 for J,z in terms),Z.copy())
            x+=sum((G[m,n,a,b]*blade((a,b))/4 for a,b in combinations(range(D),2) if G[m,n,a,b]!=0),Z.copy())
            row.append(x)
        U.append(row)
    return M@bmat(U,format='csr')@M

def curvature(R,sector):
    scal=np.einsum('abab->',R)
    if sector!='VS':return scal*I/4
    out=[]
    for m in range(D):
        row=[]
        for n in range(D):
            x=(scal*I/4 if m==n else Z.copy())
            x-=sum((R[m,n,a,b]*blade((a,b)) for a,b in combinations(range(D),2) if R[m,n,a,b]!=0),Z.copy())
            row.append(x)
        out.append(row)
    return bmat(out,format='csr')

def build(R,G,DG=None,sector='VS'):
    if sector not in ('VS','Q','D'):raise ValueError(sector)
    E0=curvature(R,sector)
    if sector=='D':
        return dict(E0=E0,V=E0,E=E0,B=[0*I for _ in range(D)],C=[0*I for _ in range(D)],W=0*I)
    if DG is None:DG=np.zeros((D,)*5,dtype=complex)
    W=pauli(G,sector);gam=GVS if sector=='VS' else GS
    B=[-g@W-W@g for g in gam];C=[-b/2 for b in B]
    derivative=0*W;divB=0*W
    for a in range(D):
        if np.any(DG[a]):
            dW=pauli(DG[a],sector)
            derivative+=gam[a]@dW
            divB-=gam[a]@dW+dW@gam[a]
    V=E0-W@W-derivative
    E=V-divB/2+sum((c@c for c in C),0*W)
    return dict(E0=E0,W=W,B=B,C=C,V=V,E=E,divB=divB)

def tests():
    from abjm_direct_boson import build as boson_reference,form
    from abjm_direct_fermion import electric_physical_data
    b=boson_reference();ref=electric_physical_data();errors={}
    for sector,key in [('VS','vs'),('Q','q')]:
        d=build(b['Riemann'],b['G'],sector=sector)
        errors[sector]={
            'Pauli':maxabs(d['W']-ref['V' if sector=='VS' else 'Z']),
            'connection':max(maxabs(a-c) for a,c in zip(d['C'],ref['C'+key])),
            'endomorphism':maxabs(d['E']-ref['E'+key])}
    assert max(v for e in errors.values() for v in e.values())<2e-12,errors
    R=b['Riemann'];G=(form((0,1,2,3))+2*form((1,4,6,10))).astype(complex)
    DG=np.zeros((D,)*5,complex);DG[0]=form((0,1,5,8));DG[3]=2*form((3,4,6,10))
    generic={}
    for sector in ('VS','Q'):
        d=build(R,G,DG,sector=sector);gam=GVS if sector=='VS' else GS
        raw=d['E0']-d['W']@d['W']
        comm=0*d['W']
        for a in range(D):
            if np.any(DG[a]):
                dw=pauli(DG[a],sector);comm+=(dw@gam[a]-gam[a]@dw)/2
        rhs=raw+comm+sum((c@c for c in d['C']),0*d['W'])
        generic[sector]={'product_rule_completion_error':maxabs(d['E']-rhs),
                         'nonzero_gradient_potential':maxabs(d['V']-raw)}
    assert max(x['product_rule_completion_error'] for x in generic.values())<1e-12
    out={'scope':'Full arbitrary-point physical VS/Q/D square; no heat coefficient evaluated',
         'ABJM_reference_errors':errors,'nonparallel_flux_checks':generic,
         'weights_inside_one_half_supertrace':{'VS':'-1/2','Q':'1','D':'1/2'}}
    Path('tmp/full_covariant_fermion_hessian_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':tests()
