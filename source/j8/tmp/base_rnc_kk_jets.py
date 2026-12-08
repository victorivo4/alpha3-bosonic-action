"""Exact finite Taylor jets for a circle-adapted KK metric.

Inputs are a base radial coframe, rho, and frame components of F2/H3/F4.
Every polynomial variable is horizontal: z invariance is exact.  The class
uses ordinary Taylor coefficients; symmetric covariant jets in a radial
parallel frame are entered with coefficient 1/(alpha_1! ... alpha_d!).
This assembles geometry and covariant flux jets, not an effective action.
"""
from fractions import Fraction as Q
from itertools import product, permutations, combinations
from math import factorial
from pathlib import Path
import json

class Jet:
    n=0; order=0
    @classmethod
    def configure(cls,n,order):cls.n=n;cls.order=order
    def __init__(self,x=0):
        self.c=dict(x.c) if isinstance(x,Jet) else dict(x) if isinstance(x,dict) else ({(0,)*self.n:x} if x else {})
        self.c={a:v for a,v in self.c.items() if sum(a)<=self.order and v!=0}
    def __add__(self,b):
        b=Jet(b);d=dict(self.c)
        for a,v in b.c.items():d[a]=d.get(a,0)+v
        return Jet(d)
    __radd__=__add__
    def __neg__(self):return Jet({a:-v for a,v in self.c.items()})
    def __sub__(self,b):return self+-Jet(b)
    def __rsub__(self,b):return Jet(b)+-self
    def __mul__(self,b):
        b=Jet(b);d={}
        for a,v in self.c.items():
            for e,w in b.c.items():
                k=tuple(x+y for x,y in zip(a,e))
                if sum(k)<=self.order:d[k]=d.get(k,0)+v*w
        return Jet(d)
    __rmul__=__mul__
    def __truediv__(self,b):return self*Jet(b).inverse()
    def __pow__(self,n):
        if n<0:return self.inverse()**(-n)
        ans=Jet(1);a=self
        while n:
            if n&1:ans=ans*a
            a=a*a;n//=2
        return ans
    def inverse(self):
        c=self.c.get((0,)*self.n,0)
        if not c:raise ZeroDivisionError('Taylor inverse needs nonzero constant')
        ic=Q(1,c) if isinstance(c,(int,Q)) else 1/c
        r=-(self*ic-1);term=Jet(1);ans=term
        for k in range(1,self.order+1):term=term*r;ans=ans+term
        return ans*ic
    def derivative(self,i):
        if i==self.n:return Jet() # exact circle invariance
        d={}
        for a,v in self.c.items():
            if a[i]:
                b=list(a);b[i]-=1;d[tuple(b)]=a[i]*v
        return Jet(d)
    def truncate(self,order):return Jet({a:v for a,v in self.c.items() if sum(a)<=order})
    def zero(self,order=None):return not self.c if order is None else not self.truncate(order).c
    def __bool__(self):return bool(self.c)

def variable(i):
    a=[0]*Jet.n;a[i]=1
    return Jet({tuple(a):Q(1)})

def matrix(n,m=None):return [[Jet() for j in range(m or n)] for i in range(n)]
def eye(n):return [[Jet(int(i==j)) for j in range(n)] for i in range(n)]
def mm(A,B):return [[sum((A[i][k]*B[k][j] for k in range(len(B))),Jet()) for j in range(len(B[0]))] for i in range(len(A))]
def transpose(A):return list(map(list,zip(*A)))

def inverse_matrix(A):
    n=len(A);a=[[Jet(x) for x in row]+[Jet(int(i==j)) for j in range(n)] for i,row in enumerate(A)]
    for k in range(n):
        if not a[k][k].c.get((0,)*Jet.n,0):
            r=next(i for i in range(k+1,n) if a[i][k].c.get((0,)*Jet.n,0));a[k],a[r]=a[r],a[k]
        v=a[k][k].inverse();a[k]=[x*v for x in a[k]]
        for i in range(n):
            if i!=k and a[i][k]:
                v=a[i][k];a[i]=[x-v*y for x,y in zip(a[i],a[k])]
    return [row[n:] for row in a]

def tensor(rank,dim):return {I:Jet() for I in product(range(dim),repeat=rank)}

def antisymmetric_tensor(dim,components):
    p=len(next(iter(components))) if components else 0;out={}
    for I,v in components.items():
        for J in permutations(I):
            s=(-1)**sum(J[i]>J[j] for i in range(p) for j in range(i+1,p))
            out[J]=Jet(v)*s
    return out

def frame_to_coordinate_form(F,e,p):
    d=len(e);out={}
    for I in combinations(range(d),p):
        z=Jet()
        for A,v in F.items():
            z+=v*prod(e[A[r]][I[r]] for r in range(p))
        if z:
            for J in permutations(I):
                s=(-1)**sum(J[i]>J[j] for i in range(p) for j in range(i+1,p))
                out[J]=s*z
    return out

def prod(xs):
    out=Jet(1)
    for x in xs:out*=x
    return out

def radial_potential(F):
    """C_i=integral_0^1 t x^j F_ji(tx)dt, exact termwise homotopy."""
    d=Jet.n;C=[Jet() for _ in range(d)]
    for (j,i),p in F.items():
        C[i]+=variable(j)*Jet({a:v/Q(sum(a)+2) for a,v in p.c.items()})
    return C

def closedness(F,p,order):
    d=Jet.n;errors={}
    for I in product(range(d),repeat=p+1):
        if tuple(sorted(I))!=I or len(set(I))<p+1:continue
        z=sum(((-1)**s*F.get(I[:s]+I[s+1:],Jet()).derivative(I[s]) for s in range(p+1)),Jet())
        if not z.zero(order):errors[I]=z.c
    return errors

def exterior_derivative(F,p,dim=None):
    """Coordinate exterior derivative, with antisymmetric full components."""
    d=dim or Jet.n;out={}
    for I in combinations(range(d),p+1):
        v=sum(((-1)**s*F.get(I[:s]+I[s+1:],Jet()).derivative(I[s]) for s in range(p+1)),Jet())
        if v:
            for J in permutations(I):
                sign=(-1)**sum(J[i]>J[j] for i in range(p+1) for j in range(i+1,p+1))
                out[J]=sign*v
    return out

def wedge(A,p,B,q,dim=None):
    d=dim or Jet.n;out={}
    for I in combinations(range(d),p+q):
        v=Jet()
        for chosen in combinations(range(p+q),p):
            rest=tuple(i for i in range(p+q) if i not in chosen)
            slots=chosen+rest
            sign=(-1)**sum(slots[i]>slots[j] for i in range(p+q) for j in range(i+1,p+q))
            v+=sign*A.get(tuple(I[i] for i in chosen),Jet())*B.get(tuple(I[i] for i in rest),Jet())
        if v:
            for J in permutations(I):
                sign=(-1)**sum(J[i]>J[j] for i in range(p+q) for j in range(i+1,p+q))
                out[J]=sign*v
    return out

def from_potentials(e,rho,C1,B2,C3,validate=True):
    """Derive closed flux jets from local potentials in our stated convention.

    F2=dC1; H3=dB2; F4=dC3+B2 wedge F2.  The assembler uses the equivalent
    radial-gauge C1 obtained from F2, ensuring C1(0)=0 for the symbol engine.
    C1/B2/C3 carry full antisymmetric coordinate components (one-form C1 may
    simply be {(i,):Jet}). This enforces dF4=H3 wedge F2 identically.
    """
    F2=exterior_derivative(C1,1);H3=exterior_derivative(B2,2)
    F4=exterior_derivative(C3,3)
    for I,p in wedge(B2,2,F2,2).items():F4[I]=F4.get(I,Jet())+p
    ei=inverse_matrix(e)
    ff2=frame_to_coordinate_form(F2,ei,2)
    hh3=frame_to_coordinate_form(H3,ei,3)
    ff4=frame_to_coordinate_form(F4,ei,4)
    data=assemble(e,rho,ff2,hh3,ff4,validate=validate)
    data.update(H3_coordinate=H3,F4_coordinate=F4)
    return data

def assemble(e,rho,F2,H3=None,F4=None,validate=True):
    """Circle-adapted geometry in a full orthonormal frame.

    e[a][i] is the base coframe. F2/H3/F4 carry base frame indices.
    Return coordinate metric/inverse, coframe/frame, Christoffel, spin
    connection, R_abcd, G_abcd and (nabla_a G)_bcde as Taylor jets.
    Curvature and DG are reliable through input order-2 and order-1.
    """
    d=len(e);n=d+1;rho=Jet(rho);ei=inverse_matrix(e)
    Fcoord=frame_to_coordinate_form(F2,e,2)
    if validate:
        err=closedness(Fcoord,2,Jet.order-1)
        if err:raise ValueError('F2 jets violate dF2=0: '+str(err))
    C=radial_potential(Fcoord)
    f=matrix(n)
    for a in range(d):
        for i in range(d):f[a][i]=e[a][i]
    for i in range(d):f[d][i]=rho*C[i]
    f[d][d]=rho
    fi=matrix(n)
    for i in range(d):
        for a in range(d):fi[i][a]=ei[i][a]
    for a in range(d):fi[d][a]=-sum((C[i]*ei[i][a] for i in range(d)),Jet())
    fi[d][d]=rho.inverse()
    g=mm(transpose(f),f);gi=mm(fi,transpose(fi))
    Gamma={}
    for m,a,b in product(range(n),repeat=3):
        Gamma[m,a,b]=sum((gi[m][q]*(g[q][b].derivative(a)+g[q][a].derivative(b)-g[a][b].derivative(q))/2 for q in range(n)),Jet())
    omega={}
    for mu,a,b in product(range(n),repeat=3):
        z=Jet()
        for j in range(n):
            z-=f[a][j].derivative(mu)*fi[j][b]
            for k in range(n):z+=f[a][j]*Gamma[j,mu,k]*fi[k][b]
        omega[mu,a,b]=z
    # Compute R_abmu nu from the spin-connection curvature before converting
    # only its two derivative slots to the orthonormal basis.
    Rc={}
    for a,b,mu,nu in product(range(n),repeat=4):
        if a>=b or mu>=nu:continue
        z=omega[nu,a,b].derivative(mu)-omega[mu,a,b].derivative(nu)
        z+=sum((omega[mu,a,c]*omega[nu,c,b]-omega[nu,a,c]*omega[mu,c,b] for c in range(n)),Jet())
        if z:
            Rc[a,b,mu,nu]=z;Rc[b,a,mu,nu]=-z;Rc[a,b,nu,mu]=-z;Rc[b,a,nu,mu]=z
    R={}
    for a,b,c,t in product(range(n),repeat=4):
        if a>=b or c>=t:continue
        z=sum((fi[mu][c]*fi[nu][t]*Rc.get((a,b,mu,nu),Jet()) for mu in range(n) for nu in range(n)),Jet()).truncate(Jet.order-2)
        if z:R[a,b,c,t]=z;R[b,a,c,t]=-z;R[a,b,t,c]=-z;R[b,a,t,c]=z
    G={I:Jet(v) for I,v in (F4 or {}).items()}
    for I,v in (H3 or {}).items():
        # Generate only missing positions of the normal index. H already
        # carries every antisymmetric horizontal permutation.
        for s in range(4):G[I[:s]+(d,)+I[s:]]=(-1)**(3-s)*Jet(v)/rho
    DG={}
    for a in range(n):
        for I in combinations(range(n),4):
            z=Jet()
            for mu in range(n):
                v=G.get(I,Jet()).derivative(mu)
                for s,j in enumerate(I):
                    for b in range(n):v-=omega[mu,b,j]*G.get(I[:s]+(b,)+I[s+1:],Jet())
                z+=fi[mu][a]*v
            if z:
                z=z.truncate(Jet.order-1)
                for J in permutations(I):
                    s=(-1)**sum(J[i]>J[j] for i in range(4) for j in range(i+1,4))
                    DG[(a,)+J]=s*z
    dG_errors={}
    for I in combinations(range(n),5):
        z=sum(((-1)**s*DG.get((I[s],)+I[:s]+I[s+1:],Jet()) for s in range(5)),Jet())
        if not z.zero(Jet.order-1):dG_errors[I]=z.c
    if validate and dG_errors:raise ValueError('H/F4 jets violate dG=0: '+str(dG_errors))
    return dict(coframe=f,frame=fi,metric=g,inverse_metric=gi,C=C,
                Christoffel=Gamma,omega=omega,R=R,G=G,DG=DG,
                base_coframe=e,rho=rho,F2_coordinate=Fcoord,dG_errors=dG_errors)

def identity_errors(data):
    d=Jet.n;n=d+1;N=Jet.order
    ident=mm(data['metric'],data['inverse_metric'])
    inverse_ok=all((ident[i][j]-int(i==j)).zero() for i,j in product(range(n),repeat=2))
    frame_ok=all((mm(data['coframe'],data['frame'])[i][j]-int(i==j)).zero() for i,j in product(range(n),repeat=2))
    spin_ok=all((data['omega'][mu,a,b]+data['omega'][mu,b,a]).zero(N-1) for mu,a,b in product(range(n),repeat=3))
    C=data['C'];F=data['F2_coordinate']
    F_ok=all((C[j].derivative(i)-C[i].derivative(j)-F.get((i,j),Jet())).zero(N-1) for i,j in product(range(d),repeat=2))
    R=data['R']
    sym_ok=all((v-R.get((c,e,a,b),Jet())).zero(N-2) for (a,b,c,e),v in R.items())
    bianchi_ok=all((R.get((a,b,c,e),Jet())+R.get((a,c,e,b),Jet())+R.get((a,e,b,c),Jet())).zero(N-2) for a,b,c,e in product(range(n),repeat=4))
    return dict(metric_inverse_exact=inverse_ok,coframe_inverse_exact=frame_ok,
                spin_connection_antisymmetry=spin_ok,radial_C_recovers_F2=F_ok,
                Riemann_pair_symmetry=sym_ok,Riemann_Bianchi=bianchi_ok)

def at_zero_derivative(p,*indices):
    a=[0]*Jet.n
    for i in indices:a[i]+=1
    return p.c.get(tuple(a),0)*prod_number(factorial(x) for x in a)

def prod_number(xs):
    z=1
    for x in xs:z*=x
    return z

def principal_jet_checks(data):
    """First two exact principal jets in base RNC, C(0)=0, rho(0)=1."""
    d=Jet.n;gi=data['inverse_metric'];F=data['F2_coordinate'];rho=data['rho']
    sig=[at_zero_derivative(rho,i) for i in range(d)]
    sig2=[[at_zero_derivative(rho,i,j)-sig[i]*sig[j] for j in range(d)] for i in range(d)]
    getF=lambda i,j:F.get((i,j),Jet())
    errors=[]
    for i,j,k in product(range(d),repeat=3):errors.append(at_zero_derivative(gi[i][j],k))
    for i,k in product(range(d),repeat=2):
        errors.append(at_zero_derivative(gi[i][d],k)+at_zero_derivative(getF(k,i))/2)
    for k in range(d):errors.append(at_zero_derivative(gi[d][d],k)+2*sig[k])
    for i,k,l in product(range(d),repeat=3):
        rhs=-(at_zero_derivative(getF(l,i),k)+at_zero_derivative(getF(k,i),l))/3
        errors.append(at_zero_derivative(gi[i][d],k,l)-rhs)
    for k,l in product(range(d),repeat=2):
        rhs=4*sig[k]*sig[l]-2*sig2[k][l]
        rhs+=sum(at_zero_derivative(getF(k,i))*at_zero_derivative(getF(l,i))/2 for i in range(d))
        errors.append(at_zero_derivative(gi[d][d],k,l)-rhs)
    return all(x==0 for x in errors)

def test():
    Jet.configure(3,4);x=[variable(i) for i in range(3)];r2=sum((a*a for a in x),Jet());k=Q(2)
    # Constant sectional-curvature base in radial parallel coframe.
    e=eye(3)
    for a,i in product(range(3),repeat=2):
        P=int(a==i)*r2-x[a]*x[i]
        e[a][i]+=(-k/Q(6)+k*k*r2/Q(120))*P
    ei=inverse_matrix(e)
    # Pick a closed constant coordinate F2, then convert it to frame jets.
    Fc=antisymmetric_tensor(3,{(0,1):2+3*x[2],(1,2):-1-3*x[0]})
    F={}
    for a,b in product(range(3),repeat=2):
        if a==b:continue
        F[a,b]=sum((ei[i][a]*ei[j][b]*v for (i,j),v in Fc.items()),Jet())
    rho=1+x[0]+Q(1,3)*x[1]*x[2]+Q(1,7)*x[2]**3
    H=antisymmetric_tensor(3,{(0,1,2):1+x[1]+x[0]*x[2]})
    data=assemble(e,rho,F,H3=H)
    check=identity_errors(data);assert all(check.values()),check
    # Isometry invariance is represented structurally: no polynomial has z.
    check['exact_z_invariance']=all(p.derivative(3).zero() for p in data['R'].values())
    check['nonzero_circle_curvature']=any(any(3 in I for I in [key]) and bool(p) for key,p in data['R'].items())
    check['first_two_adapted_principal_jets']=principal_jet_checks(data)
    assert check['first_two_adapted_principal_jets']
    out={'scope':'Exact base-RNC KK input assembler, generic variable radius and nonzero F2. Not an evaluated heat coefficient.',
         'Taylor_order':Jet.order,'base_dimension_test':Jet.n,'checks':check,
         'nonzero_R_components':len(data['R']),'nonzero_DG_components':len(data['DG'])}
    Path('tmp/base_rnc_kk_jets_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

def flux_bianchi_test():
    # A dimension-five base is required for H3 wedge F2 to be nonzero.
    Jet.configure(5,3);x=[variable(i) for i in range(5)];e=eye(5)
    rho=1+x[4]/3+x[0]*x[2]/7
    C1={(3,):-x[4]/2,(4,):x[3]/2}
    B2=antisymmetric_tensor(5,{(1,2):x[0]});C3={}
    data=from_potentials(e,rho,C1,B2,C3)
    H=data['H3_coordinate'];F=data['F2_coordinate'];FF=data['F4_coordinate']
    target=wedge(H,3,F,2)
    actual=exterior_derivative(FF,4)
    nonzero=target.get((0,1,2,3,4),Jet())
    assert nonzero and at_zero_derivative(nonzero)==1
    assert all((actual.get(I,Jet())-v).zero(Jet.order-1) for I,v in target.items())
    assert not data['dG_errors']
    out={'base_dimension':5,'order':3,'H_wedge_F2_nonzero':True,
         'dF4_equals_H_wedge_F2_exact':True,'dG11_exact':True,
         'F4_1234':'x0','H3_012':1,'F2_34':1,
         'variable_rho':'1+x4/3+x0*x2/7'}
    Path('tmp/base_rnc_kk_flux_bianchi_check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':test();flux_bianchi_test()
