"""Independent direct-action test of coordinate half-density coefficients.

No heat kernel or target observable enters. Noncommuting two-by-two matrices,
a nondiagonal variable metric, and polynomial test sections are used.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from base_rnc_kk_jets import Jet,variable,inverse_matrix

def zero(n):return [[Jet() for j in range(n)] for i in range(n)]
def eye(n):return [[Jet(int(i==j)) for j in range(n)] for i in range(n)]
def add(*As):return [[sum((A[i][j] for A in As),Jet()) for j in range(len(As[0]))] for i in range(len(As[0]))]
def scale(A,s):return [[s*a for a in row] for row in A]
def mm(A,B):return [[sum((A[i][k]*B[k][j] for k in range(len(B))),Jet()) for j in range(len(B[0]))] for i in range(len(A))]
def mv(A,v):return [sum((a*b for a,b in zip(row,v)),Jet()) for row in A]
def va(*vs):return [sum((v[i] for v in vs),Jet()) for i in range(len(vs[0]))]
def vs(v,s):return [s*a for a in v]
def dv(v,i):return [a.derivative(i) for a in v]
def dm(A,i):return [[a.derivative(i) for a in row] for row in A]
def binomial_jet(p,w):
    assert p.c.get((0,)*Jet.n,0)==1
    out=Jet(1);power=Jet(1);q=F(1)
    for r in range(1,Jet.order+1):
        power*=p-1;q*=F(w-r+1,r);out+=q*power
    return out

def raw_action(v,gi,Ga,Om,B,V):
    d=len(gi);D=[va(dv(v,i),mv(Om[i],v)) for i in range(d)]
    out=mv(V,v)
    for i,j in product(range(d),repeat=2):
        term=va(dv(D[j],i),mv(Om[i],D[j]),
                *[vs(D[k],-Ga[k][i][j]) for k in range(d)])
        out=va(out,vs(term,-gi[i][j]))
    return va(out,*[mv(B[i],D[i]) for i in range(d)])

def proposed_coefficients(gi,Om,B,V,beta):
    d=len(gi);Id=eye(len(V));a=[];b=V
    for mu in range(d):
        a.append(add(B[mu],scale(Id,-sum((gi[nu][mu].derivative(nu) for nu in range(d)),Jet())),
                     *[scale(Om[nu],-2*gi[mu][nu]) for nu in range(d)]))
    for mu,nu in product(range(d),repeat=2):
        b=add(b,scale(dm(Om[nu],mu),-gi[mu][nu]),
              scale(Om[nu],-gi[mu][nu].derivative(mu)),
              scale(mm(Om[mu],Om[nu]),-gi[mu][nu]),
              scale(Id,(gi[mu][nu]*beta[nu]).derivative(mu)+gi[mu][nu]*beta[mu]*beta[nu]))
    for mu in range(d):b=add(b,mm(B[mu],Om[mu]),scale(B[mu],-beta[mu]))
    return a,b

def proposed_action(v,gi,a,b):
    out=mv(b,v)
    for mu in range(len(gi)):
        out=va(out,mv(a[mu],dv(v,mu)))
        for nu in range(len(gi)):out=va(out,vs(dv(dv(v,nu),mu),-gi[mu][nu]))
    return out

def residual(v,w,degree):
    out={}
    for i,(a,b) in enumerate(zip(v,w)):
        for alpha,q in (a-b).truncate(degree).c.items():
            if q:out[str((i,alpha))]=str(q)
    return out

def check():
    Jet.configure(2,5);x,y=variable(0),variable(1);d=2
    g=[[1+x+x*x/3,x*y/5+y/7],[x*y/5+y/7,1+2*y+y*y/4]]
    gi=inverse_matrix(g);det=g[0][0]*g[1][1]-g[0][1]*g[1][0]
    Ga=[[[Jet() for j in range(d)] for i in range(d)] for k in range(d)]
    for k,i,j in product(range(d),repeat=3):
        Ga[k][i][j]=sum((gi[k][l]*(g[l][j].derivative(i)+g[l][i].derivative(j)-g[i][j].derivative(l))/2 for l in range(d)),Jet())
    beta=[det.derivative(i)/(4*det) for i in range(d)]
    w=binomial_jet(det,F(1,4));wi=binomial_jet(det,-F(1,4))
    Om=[[[x,1+y],[x*x/2,-y]],[[y,x],[1+x,-x]]]
    B=[[[1+x,2*y],[Jet(3),1-y]],[[x,Jet(-1)],[1+y,x*y]]]
    V=[[x+y,Jet(1)],[Jet(-2),x-y]]
    a,b=proposed_coefficients(gi,Om,B,V,beta)
    probes=[[1+x+x*y,2-y+x*x],[y+x*x*y,1+x+y*y]]
    rows=[];bad=[]
    swapped=add(b,*[add(mm(Om[i],B[i]),scale(mm(B[i],Om[i]),-1)) for i in range(d)])
    for v in probes:
        direct=vs(raw_action(vs(v,wi),gi,Ga,Om,B,V),w)
        candidate=proposed_action(v,gi,a,b)
        rows.append(residual(direct,candidate,3));bad.append(residual(direct,proposed_action(v,gi,a,swapped),3))
    assert all(not r for r in rows),rows
    assert any(r for r in bad),'Negative control failed to detect swapped B*Omega order'
    # Check the metric divergence identity separately; this is the scalar
    # cancellation that simplifies the half-density first-order coefficient.
    for k in range(d):
        q=sum((gi[i][j]*Ga[k][i][j] for i,j in product(range(d),repeat=2)),Jet())
        q+=sum((gi[i][k].derivative(i)+2*gi[i][k]*beta[i] for i in range(d)),Jet())
        assert q.zero(4)
    return {'direct_conjugation_tests':2,'Taylor_coefficients_checked_through_degree':3,
            'exact_zero_residuals':True,'variable_nondiagonal_metric':True,
            'noncommuting_Omega_and_B':True,'swapping_B_Omega_detected':True,
            'metric_divergence_identity_exact':True,
            'negative_control_first_residual':next(iter(next(r for r in bad if r).items()))}

if __name__=='__main__':
    result=check();Path('tmp/full_field_coefficient_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
