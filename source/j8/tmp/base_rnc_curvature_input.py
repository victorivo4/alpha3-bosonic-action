"""Convert covariant base-curvature Taylor jets to the KK assembler's coframe.

curvature[alpha][a,c,b,d] is the symmetric covariant derivative component
(nabla_(1)^alpha1 ... nabla_(n)^alphan R)_[a,c,b,d] / alpha! at the origin,
expressed in the radial parallel orthonormal basis.  Supply all nonzero tensor
components, not only the antisymmetrically independent ones.
"""
from fractions import Fraction as Q
from math import factorial
from itertools import product
from pathlib import Path
import json
from base_rnc_kk_jets import Jet,variable,matrix,eye,mm,transpose,assemble,identity_errors


def radial_curvature_matrices(curvature):
    n=Jet.n;out=[matrix(n) for _ in range(max(0,Jet.order-1))];xs=[variable(i) for i in range(n)]
    for alpha,components in curvature.items():
        r=sum(alpha)
        if r+2>Jet.order:continue
        mon=Jet({tuple(alpha):Q(1)})
        for (a,c,b,d),value in components.items():
            out[r][a][b]+=value*mon*xs[c]*xs[d]
    return out


def coframe_from_radial_matrices(K):
    n=Jet.n;parts=[matrix(n) for _ in range(Jet.order+1)];parts[0]=eye(n)
    for degree in range(2,Jet.order+1):
        total=matrix(n)
        for r in range(min(degree-1,len(K))):
            term=mm(K[r],parts[degree-r-2])
            for a,b in product(range(n),repeat=2):total[a][b]+=term[a][b]
        factor=-Q(1,degree*(degree+1))
        parts[degree]=[[value*factor for value in row] for row in total]
    return [[sum((p[a][b] for p in parts),Jet()) for b in range(n)] for a in range(n)]


def coframe_from_curvature(curvature):
    return coframe_from_radial_matrices(radial_curvature_matrices(curvature))


def constant_sectional_components(n,k):
    return {(a,c,b,d):Q(k)*(int(a==b)*int(c==d)-int(a==d)*int(c==b))
            for a,c,b,d in product(range(n),repeat=4)
            if (int(a==b)*int(c==d)-int(a==d)*int(c==b))}


def check():
    # A truly curved 2D base, exact through eight Taylor degrees. Its curvature
    # is reconstructed independently by the KK assembler from metric derivatives.
    Jet.configure(2,8);k=Q(3,5);curvature={(0,0):constant_sectional_components(2,k)}
    coframe=coframe_from_curvature(curvature);data=assemble(coframe,Jet(1),{},validate=True)
    assert all(identity_errors(data).values()),identity_errors(data)
    R=data['R'];target=Jet(k)
    assert (R[0,1,0,1]-target).zero(6),(R[0,1,0,1]-target).c
    assert all(value.zero(6) for inds,value in R.items() if 2 in inds)
    # The radial coframe is symmetric on constant curvature and preserves x.
    xs=[variable(i) for i in range(2)]
    assert all((sum((coframe[a][b]*xs[b] for b in range(2)),Jet())-xs[a]).zero() for a in range(2))
    assert all((coframe[a][b]-coframe[b][a]).zero() for a,b in product(range(2),repeat=2))
    return {'base_dimension':2,'Taylor_degree':8,'sectional_curvature':'3/5','KK_metric_and_frame_identities':identity_errors(data),
            'independent_reconstructed_curvature_equals_input_through_degree':6,'radial_coframe_identity':True,'coframe_symmetry':True}

if __name__=='__main__':
    result=check();Path('tmp/base_rnc_curvature_input_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
