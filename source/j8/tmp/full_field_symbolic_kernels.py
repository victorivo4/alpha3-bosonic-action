"""Explicit covariant raw Hessian kernels for all eight determinant blocks.

Output consists of ordinary Riemann/G4 tensor factors, covariant derivative
slots, delta/epsilon, and ordered (possibly antisymmetrized) gamma slots.
Use full_field_symbolic_trace to eliminate all matrix indices. No input is
assumed Ricci-flat and no EOM or flat-space derivative replacement is used.
This is input algebra, NOT the fully substituted order-eight field action.
"""
from full_field_symbolic_trace import *

SCALAR=State('0',0);VEC=State('1',1);FORM2=State('2',2,'antisymmetric');FORM3=State('c',3,'antisymmetric');SYM2=State('h',2,'symmetric');SPIN=State('s',0,spinor=True);VS=State('vs',1,spinor=True)

def delta(a,b):return Atom('delta',(a,b))
def R(a,b,c,d):return Atom('R',(a,b,c,d))
def G(*I):return Atom('G',I)
def ric(a,b,p):return R(p+'t',a,p+'t',b)
def scal(p):return R(p+'t',p+'u',p+'t',p+'u')
def stress(a,b,p):
    j,k,l=[p+x for x in ('j','k','l')]
    return (G(a,j,k,l),G(b,j,k,l))
def gnorm(p):
    I=tuple(p+x for x in ('j','k','l','m'))
    return (G(*I),G(*I))

def identity(out,inn):return tuple(delta(a,b) for a,b in zip(out,inn))

def hodge(out,inn,prefix='e'):
    assert len(out)==len(inn)
    p=len(out);terms=[]
    for a in range(p):terms.append(Term(1,(ric(out[a],inn[a],prefix+str(a)),)+tuple(delta(out[j],inn[j]) for j in range(p) if j!=a)))
    for a,b in combinations(range(p),2):terms.append(Term(-2,(R(out[a],inn[a],out[b],inn[b]),)+tuple(delta(out[j],inn[j]) for j in range(p) if j not in (a,b))))
    return terms

def graviton_potential(out,inn,p='v'):
    a,b=out;c,d=inn
    return [
      Term(-2,(R(a,c,b,d),)),
      Term(-1,(ric(a,c,p+'0'),delta(b,d))),Term(-1,(ric(b,c,p+'1'),delta(a,d))),
      Term(1,(scal(p+'2'),delta(a,c),delta(b,d))),
      Term(F(2,9),(delta(a,b),ric(c,d,p+'3'))),
      Term(1,(delta(c,d),ric(a,b,p+'4'))),
      Term(-F(1,9),(scal(p+'5'),delta(c,d),delta(a,b))),
      Term(F(1,6),stress(a,c,p+'6')+(delta(b,d),)),
      Term(F(1,6),stress(b,c,p+'7')+(delta(a,d),)),
      Term(F(1,2),(G(a,c,p+'u',p+'v'),G(b,d,p+'u',p+'v'))),
      Term(-F(2,27),(delta(a,b),)+stress(c,d,p+'8')),
      Term(-F(1,12),(delta(c,d),)+stress(a,b,p+'9')),
      Term(F(1,108),(delta(c,d),delta(a,b))+gnorm(p+'A')),
      Term(-F(1,48),(delta(a,c),delta(b,d))+gnorm(p+'B'))]

def hc_B(P,out,inn,p='a'):
    a,b=out;i,j,k=inn
    return [Term(-F(1,6),(delta(P,a),G(b,i,j,k))),Term(-F(1,6),(delta(P,b),G(a,i,j,k))),
      Term(F(1,2),(G(a,P,j,k),delta(b,i))),Term(F(1,2),(G(b,P,j,k),delta(a,i))),
      Term(F(1,9),(delta(a,b),G(P,i,j,k)))]

def ch_B(P,out,inn,p='a'):
    # -B^dagger=-3 B_hc^T G_DeWitt. Intermediate symmetric slots are
    # unrestricted; hc_B is already symmetric in those two slots.
    a,b=inn;r,s=p+'r',p+'s'
    return multiply(hc_B(P,(r,s),out,p+'h'),[Term(-3,(delta(r,a),delta(s,b))),Term(F(3,2),(delta(r,s),delta(a,b)))])

def cc_B(P,out,inn,p='a'):
    J=tuple(p+x for x in ('j','k','l','m'))
    return [Term(QI(0,F(1,144)),(Atom('epsilon',out+J+(P,)+inn),G(*J)))]

def boson_B(P,out_state,in_state,out,inn,p='a'):
    if (out_state,in_state)==('h','c'):return hc_B(P,out,inn,p)
    if (out_state,in_state)==('c','h'):return ch_B(P,out,inn,p)
    if (out_state,in_state)==('c','c'):return cc_B(P,out,inn,p)
    return []

def boson_V(out_state,in_state,out,inn,p='v'):
    if (out_state,in_state)==('h','h'):return graviton_potential(out,inn,p)
    if (out_state,in_state)==('c','c'):return hodge(out,inn,p)
    if (out_state,in_state)==('c','h'):
        q=p+'d';return covariant_derivative(ch_B(q,out,inn,p),q)
    return []

def spin_W(sector,out=(),inn=(),p='w'):
    I=tuple(p+x for x in ('a','b','c','d'))
    if sector=='Q':return [Term(-F(1,288),(G(*I),),(I,))]
    if sector=='D':return []
    assert sector=='VS'
    m=out[0];n=inn[0];a,b,c,d=I
    # Explicit grade decomposition of M U M; all five branches were
    # independently checked against the unreduced MUM matrix operator.
    return [Term(F(1,288),(G(*I),),((m,n)+I,)),
            Term(F(1,72),(delta(n,a),G(*I)),((m,b,c,d),)),
            Term(F(1,72),(delta(m,a),G(*I)),((n,b,c,d),)),
            Term(-F(1,144),(delta(m,n),G(*I)),(I,)),
            Term(F(1,8),(delta(m,a),delta(n,b),G(*I)),((c,d),))]

def spin_B(sector,P,out=(),inn=(),p='b'):
    W=spin_W(sector,out,inn,p)
    return [Term(-t.c,t.atoms,(P,)+t.gamma) for t in W]+[Term(-t.c,t.atoms,t.gamma+(P,)) for t in W]

def spin_V(sector,out=(),inn=(),p='v'):
    terms=[Term(F(1,4),(scal(p+'R'),)+identity(out,inn))]
    if sector=='VS':
        a,b=p+'a',p+'b'
        terms.append(Term(-F(1,2),(R(out[0],inn[0],a,b),),((a,b),)))
    if sector=='D':return terms
    mid=(p+'m',) if sector=='VS' else ()
    terms += [Term(-t.c,t.atoms,t.gamma) for t in multiply(spin_W(sector,out,mid,p+'L'),spin_W(sector,mid,inn,p+'R'))]
    q=p+'q'
    terms += [Term(-t.c,t.atoms,(q,)+t.gamma) for t in covariant_derivative(spin_W(sector,out,inn,p+'D'),q)]
    return terms

BLOCKS={'B':{'states':[SYM2,FORM3],'weight':F(1)},
 'diff':{'states':[VEC],'weight':F(-2)},'form2':{'states':[FORM2],'weight':F(-2)},'form1':{'states':[VEC],'weight':F(3)},'form0':{'states':[SCALAR],'weight':F(-4)},
 'VS':{'states':[VS],'weight':-F(1,2)},'Q':{'states':[SPIN],'weight':F(1)},'D':{'states':[SPIN],'weight':F(1,2)}}

def raw_kernel(block,kind,out_state,in_state,out,inn,p='v',P=None):
    if kind not in ('B','V'):raise ValueError('Raw kernel kind is B(first order) or V(potential), not a coordinate A/B jet.')
    if block=='B':return boson_V(out_state.name,in_state.name,out,inn,p) if kind=='V' else boson_B(P,out_state.name,in_state.name,out,inn,p)
    if block in ('VS','Q','D'):return spin_V(block,out,inn,p) if kind=='V' else spin_B(block,P,out,inn,p)
    if kind=='B' or block=='form0':return []
    if block=='diff':return [Term(-1,(ric(out[0],inn[0],p),))]
    return hodge(out,inn,p)

def lorentz_generator(A,B,out_state,in_state,out,inn,p='J'):
    """J_AB; the full double-sum connection is Omega=1/2 omega^AB J_AB.

    For a spinor J_AB=gamma_[A gamma_B]/2. Every covariant tensor slot
    contributes delta_(slot)A delta_B^input - (A<->B).
    """
    if out_state!=in_state:return []
    terms=[]
    for k in range(out_state.arity):
        rest=tuple(delta(out[j],inn[j]) for j in range(out_state.arity) if j!=k)
        terms.append(Term(1,rest+(delta(out[k],A),delta(B,inn[k]))))
        terms.append(Term(-1,rest+(delta(out[k],B),delta(A,inn[k]))))
    if out_state.spinor:terms.append(Term(F(1,2),identity(out,inn),((A,B),)))
    return terms

def connection_kernel(mu,out_state,in_state,out,inn,p='O'):
    """Same convention as full tensor/spinor covariant derivative.

    The omega leaf is an explicit geometry input to be supplied by the KK
    branch, and must be substituted before declaring a field-only action.
    """
    A,B=p+'A',p+'B'
    return [Term(t.c/2,(Atom('omega',(mu,A,B)),)+t.atoms,t.gamma)
            for t in lorentz_generator(A,B,out_state,in_state,out,inn,p)]
