"""Finite Taylor assembly of a full covariant KK operator into M/a/b jets.

Scalar geometric coefficients are base_rnc_kk_jets.Jet. Matrix coefficients
are dictionaries alpha -> ordinary complex arrays. This bridge has no heat
kernel or supertrace operation. Input raw_B/raw_V are the coefficients of
-nabla^2+B^A nabla_A+V in the full orthonormal frame, BEFORE completing a
connection square. The same bridge applies separately to all eight blocks.
"""
import numpy as np
from itertools import product
from pathlib import Path
import json
from base_rnc_kk_jets import Jet,eye,variable,assemble as geometry

def add(*ps):
    d={}
    for p in ps:
        for a,v in p.items():d[a]=d.get(a,0)+v
    return {a:v for a,v in d.items() if np.any(v)}

def scale(p,c):return {a:v*c for a,v in p.items() if np.any(v*c)}

def smul(s,p):
    s=Jet(s);out={}
    for a,c in s.c.items():
        for b,v in p.items():
            k=tuple(x+y for x,y in zip(a,b))
            if sum(k)<=Jet.order:out[k]=out.get(k,0)+c*v
    return {a:v for a,v in out.items() if np.any(v)}

def mul(p,q):
    out={}
    for a,v in p.items():
        for b,w in q.items():
            k=tuple(x+y for x,y in zip(a,b))
            if sum(k)<=Jet.order:out[k]=out.get(k,0)+v@w
    return {a:v for a,v in out.items() if np.any(v)}

def derivative(p,i):
    if i==Jet.n:return {}
    out={}
    for a,v in p.items():
        if a[i]:
            b=list(a);b[i]-=1;out[tuple(b)]=a[i]*v
    return out

def identity(s,rank):return {a:complex(v)*np.eye(rank) for a,v in Jet(s).c.items() if v}

def connection(data,generators,rank):
    """generators[(a,b)] is J_ab, a<b; spinor J_ab=gamma_ab/2."""
    n=Jet.n+1;out=[]
    for mu in range(n):
        p={}
        for (a,b),J in generators.items():
            p=add(p,{alpha:complex(v)*J for alpha,v in data['omega'][mu,a,b].c.items()})
        out.append(p)
    return out

def assemble(data,raw_B,raw_V,generators,rank,half_density=True):
    """Return scalar M jets and matrix a/b jets in circle-adapted coordinates.

    raw_B has one MatrixJet per full frame direction, raw_V one MatrixJet.
    No commutation between raw_B, omega or raw_V is performed.
    """
    d=Jet.n;n=d+1;gi=data['inverse_metric'];Ga=data['Christoffel'];fr=data['frame']
    Om=connection(data,generators,rank)
    B=[add(*(smul(fr[mu][A],raw_B[A]) for A in range(n))) for mu in range(n)]
    a=[];b=dict(raw_V)
    for mu in range(n):
        x=add(B[mu],identity(sum((gi[i][j]*Ga[mu,i,j] for i,j in product(range(n),repeat=2)),Jet()),rank))
        x=add(x,*(scale(smul(gi[mu][j],Om[j]),-2) for j in range(n)))
        a.append(x)
    for i in range(n):
        b=add(b,mul(B[i],Om[i]))
        for j in range(n):
            p=add(derivative(Om[j],i),mul(Om[i],Om[j]),
                  *(scale(smul(Ga[k,i,j],Om[k]),-1) for k in range(n)))
            b=add(b,scale(smul(gi[i][j],p),-1))
    if half_density:
        f=data['coframe'];fi=data['frame']
        beta=[sum((fi[j][A]*f[A][j].derivative(i)/2 for j,A in product(range(n),repeat=2)),Jet()) for i in range(n)]
        old_a=a
        a=[add(old_a[i],identity(2*sum((gi[i][j]*beta[j] for j in range(n)),Jet()),rank)) for i in range(n)]
        b=add(b,*(scale(smul(beta[i],old_a[i]),-1) for i in range(n)))
        b=add(b,identity(sum((gi[i][j]*(beta[j].derivative(i)-beta[i]*beta[j]) for i,j in product(range(n),repeat=2)),Jet()),rank))
    M=[[gi[i][j]-int(i==j) for j in range(n)] for i in range(n)]
    # The working geometry was supplied through degreeN. These are exactly
    # the reliable jets requested by the orderN local graph formula.
    a=[{alpha:v for alpha,v in p.items() if sum(alpha)<=Jet.order-1} for p in a]
    b={alpha:v for alpha,v in b.items() if sum(alpha)<=Jet.order-2}
    return {'M':M,'a':a,'b':b,'connection':Om,'raw_B_coordinate':B,
            'valid_degrees':{'M':Jet.order,'a':Jet.order-1,'b':Jet.order-2}}

def test():
    # Independent scalar half-density result for variable radius.
    Jet.configure(2,5);x=variable(0);rho=1+x+2*x*x/3
    data=geometry(eye(2),rho,{})
    ans=assemble(data,[{} for _ in range(3)],{}, {},1)
    assert not ans['a'][0] and not ans['a'][1] and not ans['a'][2]
    expected=rho.derivative(0).derivative(0)/(2*rho)-rho.derivative(0)**2/(4*rho*rho)
    discrepancy={alpha:v[0,0]-complex(expected.c.get(alpha,0)) for alpha,v in ans['b'].items()}
    for alpha,v in expected.truncate(Jet.order-2).c.items():discrepancy[alpha]=ans['b'].get(alpha,np.zeros((1,1)))[0,0]-complex(v)
    assert max((abs(v) for v in discrepancy.values()),default=0)<1e-12,discrepancy
    out={'scope':'Full coordinate-symbol jet bridge; no heat coefficient evaluated',
         'check':'scalar variable-radius half-density potential rho_second/(2rho)-rho_prime²/(4rho²)',
         'error':max((abs(v) for v in discrepancy.values()),default=0),
         'first_derivative_coefficients_vanish':True,'valid_degrees':ans['valid_degrees']}
    Path('tmp/kk_matrix_symbol_jets_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':test()
