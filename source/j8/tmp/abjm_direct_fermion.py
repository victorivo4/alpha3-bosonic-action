"""Original-D-gauge fermion algebra and both reference/physical squares.

IMPORTANT: data() returns the early real-flux-adjoint reference square;
electric_physical_data() is the corrected physical ABJM input (CS=+i,
Clifford volume=-i, actual electric square=-H^2). See
abjm_direct_fermion_audit.md and the exact Noether sign audit.

No ABJM target, physical KK spectrum, or inferred effective invariant is input.
The finite-dimensional matrices are the covariant Hessian ones.  R is S7 radius.
Electric continuation is analytic: construct the real-flux adjoint algebra first,
then set g=i6/R. Do NOT Hermitian-conjugate the continued flux coefficient.
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, eye, kron, bmat

def gammas():
    I=csr_matrix(np.eye(2)); X=csr_matrix([[0,1],[1,0]])
    Y=csr_matrix([[0,-1j],[1j,0]]); Z=csr_matrix([[1,0],[0,-1]])
    def tp(factors):
        out=csr_matrix([[1.]])
        for a in factors:out=kron(out,a,format='csr')
        return out
    gs=[]
    for j in range(5):
        gs.extend([tp([Z]*j+[X]+[I]*(4-j)),tp([Z]*j+[Y]+[I]*(4-j))])
    gs.append(tp([Z]*5))
    return gs

def comm(A,B):return A@B-B@A
def maxabs(A):
    A.eliminate_zeros()
    return float(np.max(np.abs(A.data))) if A.nnz else 0.

def data(radius=2.,electric=True):
    gs=gammas(); Id=eye(32,format='csr'); zero=csr_matrix((32,32))
    G=gs[0]@gs[1]@gs[2]@gs[3]
    g=(1j if electric else 1.)*6/radius
    kappas=[-4/radius**2]*4+[1/radius**2]*7
    Rscalar=sum((4-1)*kappas[a] if a<4 else (7-1)*kappas[a] for a in range(11))
    # Direct Pauli matrix from U_mn=G_ABCD gamma_mnABCD/96+G_mnAB gamma_AB/8.
    U=[]; M=[]
    for m in range(11):
        ur=[];mr=[]
        for n in range(11):
            gab=gs[m]@gs[n]-(Id if m==n else zero)
            u=(-g/4 if m<4 else g/4)*(gab@G) if ((m<4)==(n<4)) else zero
            ur.append(u);mr.append((Id if m==n else zero)-(gs[m]@gs[n])/9)
        U.append(ur);M.append(mr)
    U=bmat(U,format='csr');M=bmat(M,format='csr')
    V=M@U@M
    # Explicit closed block form is an independent simplification check.
    vb=[]
    for m in range(11):
        row=[]
        for n in range(11):
            gmgn=gs[m]@gs[n];gab=gmgn-(Id if m==n else zero)
            if m<4 and n<4:v=-g/4*gab@G
            elif m<4:v=-g/12*gmgn@G
            elif n<4:v=g/12*gmgn@G
            else:v=g*(gab/12-(Id if m==n else zero)/6)@G
            row.append(v)
        vb.append(row)
    Vblock=bmat(vb,format='csr')
    assert maxabs(V-Vblock)<1e-12
    IV=eye(11,format='csr'); gVS=[kron(IV,a,format='csr') for a in gs]
    Z=-g/12*G
    Cvs=[-comm(V,a)/2 for a in gVS]
    Cq=[-comm(Z,a)/2 for a in gs]
    # E0 is the twisted Lichnerowicz endomorphism; same-factor vector curvature.
    e0=[]
    for m in range(11):
        row=[]
        for n in range(11):
            e=(Rscalar/4*Id if m==n else zero)
            if ((m<4)==(n<4)) and m!=n:e=e-kappas[m]*(gs[m]@gs[n])
            row.append(e)
        e0.append(row)
    E0vs=bmat(e0,format='csr')
    Evs=E0vs+V@V+sum((a@a for a in Cvs),csr_matrix(V.shape))
    Eq=Rscalar/4*Id+Z@Z+sum((a@a for a in Cq),csr_matrix(Id.shape))
    Ed=Rscalar/4*Id
    def omega_lc_vs(a,b):
        if (a<4)!=(b<4):return csr_matrix((352,352))
        spin=kappas[a]/2*(gs[a]@gs[b])
        vl=np.zeros((11,11));vl[a,b]=kappas[a];vl[b,a]=-kappas[a]
        return kron(IV,spin,format='csr')+kron(csr_matrix(vl),Id,format='csr')
    def omega_lc_q(a,b):
        return kappas[a]/2*(gs[a]@gs[b]) if ((a<4)==(b<4)) else zero
    return dict(gamma=gs,IV=IV,Id=Id,chirality4=G,g=g,kappa=kappas,Rscalar=Rscalar,
                V=V,Z=Z,Cvs=Cvs,Cq=Cq,Evs=Evs,Eq=Eq,Ed=Ed,E0vs=E0vs,
                omega_lc_vs=omega_lc_vs,omega_lc_q=omega_lc_q)

def summarize(radius=2.):
    d=data(radius)
    out={'radius_S7':radius,'flux_g':str(d['g']),'Rscalar':d['Rscalar'],'gauge':'original D gauge; weights VS=-1/2,Q=+1,D=+1/2', 'dimensions':{'VS':352,'Q':32,'D':32}}
    for name,E,C,omega in [('VS',d['Evs'],d['Cvs'],d['omega_lc_vs']),('Q',d['Eq'],d['Cq'],d['omega_lc_q'])]:
        omegaD={(a,b):omega(a,b)+comm(C[a],C[b]) for a in range(11) for b in range(a+1,11)}
        vals=[(a,maxabs(comm(C[a],E))) for a in range(11)]
        curved=[(a,b,c,maxabs(comm(C[c],om))) for (a,b),om in omegaD.items() for c in range(11)]
        out[name]={'traceE':str(E.diagonal().sum()),'C_nnz':[a.nnz for a in C],'E_nnz':E.nnz,
                   'max_D_E':max(x[1] for x in vals),'D_E_by_direction':vals,
                   'max_D_Omega':max(x[3] for x in curved),'nonzero_D_Omega_count':sum(x[3]>1e-10 for x in curved),
                   'Omega_norms':{f'{a},{b}':maxabs(om) for (a,b),om in omegaD.items()}}
    out['D']={'traceE':str(d['Ed'].diagonal().sum())}
    print(json.dumps(out,indent=2))
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
    return out

if __name__=='__main__':summarize()

def electric_physical_data(radius=2.):
    """Physical electric square with CS=+i C G G/6 and gamma volume=-i.

    The plus-volume Pauli-chain matrices used by data() must all be negated
    for this bosonic Chern--Simons convention, as verified independently by
    the supercovariant Noether-integrability test. On the imaginary electric
    saddle the first-order matrices are anti-Hermitian, so P=-H^2.

    V and Z contain only even gamma products and are unchanged by the flip;
    the differential Clifford symbol changes sign. No background flux is
    reversed here. Equivalently one may use the original symbol and -V,-Z,
    since the resulting first-order operator differs by an overall minus.
    """
    d=data(radius=radius,electric=True)
    gs=[-a for a in d['gamma']]
    gvs=[kron(d['IV'],a,format='csr') for a in gs]
    cvs=[(a@d['V']+d['V']@a)/2 for a in gvs]
    cq=[(a@d['Z']+d['Z']@a)/2 for a in gs]
    vvs=d['E0vs']-d['V']@d['V']
    vq=d['Ed']-d['Z']@d['Z']
    evs=vvs+sum((a@a for a in cvs),csr_matrix(vvs.shape))
    eq=vq+sum((a@a for a in cq),csr_matrix(vq.shape))
    return dict(d,gamma=gs,Cvs=cvs,Cq=cq,Evs=evs,Eq=eq,Vlap_vs=vvs,Vlap_q=vq,
                gamma_volume='-i',euclidean_CS='+i C3 wedge G4 wedge G4/6',
                square='physical electric -H^2; not real-flux adjoint continuation')
