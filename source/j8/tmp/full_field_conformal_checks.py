"""Independent exact checks of curvature and ordered conformal derivatives."""
from fractions import Fraction as F
from itertools import product
from math import factorial
from pathlib import Path
import json
from base_rnc_kk_jets import Jet,eye,variable,assemble
from full_field_conformal_rules import convert_atom,seed,multiply
from full_field_symbolic_trace import Atom

def expjet(p):
    assert p.c.get((0,)*Jet.n,0)==0
    out=Jet(1);power=Jet(1)
    for r in range(1,Jet.order+1):power=power*p;out+=power/F(factorial(r))
    return out

def covariant_derivative(T,rank,geo):
    d=Jet.n;fr=geo['frame'];om=geo['omega'];out={}
    for a in range(d):
        for I in product(range(d),repeat=rank):
            p=Jet()
            for mu in range(d):
                q=T.get(I,Jet()).derivative(mu)
                for s,j in enumerate(I):
                    for b in range(d):q-=om[mu,b,j]*T.get(I[:s]+(b,)+I[s+1:],Jet())
                p+=fr[mu][a]*q
            if p:out[(a,)+I]=p
    return out

def scalar_at_zero(p):return p.c.get((0,)*Jet.n,0)

def eval_expression(poly,free,fields):
    total=F(0);d=Jet.n
    for term in poly:
        assert term.c.i==0
        labels={i for a in term.atoms for i in a.indices+a.derivatives}
        dummy=sorted(labels-set(free));value=F(0)
        for assignment in product(range(d),repeat=len(dummy)):
            env=dict(free);env.update(zip(dummy,assignment));v=term.c.r
            for a in term.atoms:
                if a.name=='delta':q=int(env[a.indices[0]]==env[a.indices[1]])
                else:
                    inds=tuple(env[x] for x in a.derivatives+a.indices)
                    q=scalar_at_zero(fields[a.name][len(a.derivatives)].get(inds,Jet()))
                v*=q
                if not v:break
            value+=v
        # phi(0)=0 in this exact test; every exponential prefactor is one.
        total+=value
    return total

def main():
    Jet.configure(3,6);d=Jet.n;x=[variable(i) for i in range(d)]
    r2=sum((q*q for q in x),Jet());k=F(3,5);e=eye(d)
    for a,i in product(range(d),repeat=2):
        P=int(a==i)*r2-x[a]*x[i]
        e[a][i]+=(-k/F(6)+k*k*r2/F(120)-k**3*r2*r2/F(5040))*P
    phi=2*x[0]/3+x[0]*x[1]/5+x[2]**2/7+x[1]**3/11
    eg=assemble(e,Jet(1),{})
    eh=[[expjet(-phi/F(12))*p for p in row] for row in e]
    hg=assemble(eh,Jet(1),{})
    ph=[{():phi}]
    for rank in range(3):ph.append(covariant_derivative(ph[-1],rank,eg))
    grad=ph[1];hess=ph[2];norm=sum((grad.get((a,),Jet())**2 for a in range(d)),Jet())
    T={(a,b):hess.get((a,b),Jet())/12+grad.get((a,),Jet())*grad.get((b,),Jet())/144-int(a==b)*norm/288 for a,b in product(range(d),repeat=2)}
    errors=[]
    scale=expjet(phi/F(6))
    for a,b,c,f in product(range(d),repeat=4):
        pred=scale*(eg['R'].get((a,b,c,f),Jet())+int(a==c)*T[b,f]+int(b==f)*T[a,c]-int(a==f)*T[b,c]-int(b==c)*T[a,f])
        errors.append((pred-hg['R'].get((a,b,c,f),Jet())).zero(Jet.order-2))
    assert all(errors)
    TE={(0,1):1+x[0]+x[2]*x[1]/3,(1,0):-1-x[0]-x[2]*x[1]/3,
        (1,2):2+x[1]**2,(2,1):-2-x[1]**2}
    TH={I:expjet(phi/F(6))*p for I,p in TE.items()}
    E=[TE];H=[TH]
    for rank in range(2,5):
        E.append(covariant_derivative(E[-1],rank,eg))
        H.append(covariant_derivative(H[-1],rank,hg))
    fields={'F2':E,'phi':ph}
    checked={}
    for order in (1,2,3):
        labels=tuple('p'+str(i) for i in range(order));poly=convert_atom(Atom('F2_h',('b','c'),labels),prefix='test'+str(order)+'_')
        # For order3 add enough phi jets; differentiation of the curvature
        # conversion is not used in this test.
        while len(ph)<=order:ph.append(covariant_derivative(ph[-1],len(ph)-1,eg))
        tuples=list(product(range(d),repeat=order+2)) if order<3 else [(0,1,2,0,1),(2,0,1,1,2),(1,1,0,0,2)]
        for values in tuples:
            env=dict(zip(labels+('b','c'),values))
            got=eval_expression(poly,env,fields);want=scalar_at_zero(H[order].get(values,Jet()))
            assert got==want,(order,values,got,want)
        checked[str(order)]={'components_checked':len(tuples),'symbolic_terms':len(poly),'exact_agreement':True}
    # Distinct ordered second derivatives were not silently symmetrized.
    order_sensitive=any(scalar_at_zero(H[2].get((a,b,c,f),Jet())-H[2].get((b,a,c,f),Jet()))!=0 for a,b,c,f in product(range(d),repeat=4))
    assert order_sensitive
    # rho0 is a constant chart normalization, not rho(x). At phi(0)=0 its
    # multiplication changes no derivative coefficient; a naive local weight
    # 5/6 for the normalized F2 leaf would fail this comparison.
    anchor_checks={}
    for natural,normalized,inds,anchor in (
        ('F2_h','F2_KK',('b','c'),F(2,3)),
        ('H3_h','H3_KK',('b','c','d'),-F(2,3))):
        for order in (0,1,2):
            ds=tuple('a'+str(i) for i in range(order))
            lhs=convert_atom(Atom(natural,inds,ds),prefix='same_')
            rhs=convert_atom(Atom(normalized,inds,ds),prefix='same_')
            assert [(t.weight,t.c,t.atoms) for t in lhs]==[(t.weight,t.c,t.atoms) for t in rhs]
            assert all(t.anchor==anchor for t in rhs)
        anchor_checks[normalized]='same local derivative coefficients; constant anchor '+str(anchor)
    vertical=multiply(seed('rho_KK_inv',()),seed('H3_KK',('a','b','c')))
    assert [(t.weight,t.anchor,t.c,t.atoms) for t in vertical]==[(t.weight,t.anchor,t.c,t.atoms) for t in seed('G_vertical',('a','b','c'))]
    horiz=multiply(seed('rho_KK',()),seed('F2_KK',('a','b')))
    assert all(t.weight==F(5,6) and t.anchor==0 for t in horiz)
    assert convert_atom(Atom('s'))==[]
    result={'curvature_formula_exact_through_coordinate_degree':Jet.order-2,
            'base_dimension':d,'base_curvature':'3/5','dilaton':'2x0/3+x0x1/5+x2^2/7+x1^3/11',
            'ordered_tensor_derivative_checks':checked,'noncommuting_second_derivatives_retained':True,
            'constant_chart_anchor_checks':anchor_checks,
            'rho_prime_H3_prime_equals_physical_vertical_G':True,
            'rho_prime_F2_prime_has_physical_B_weight':True,
            'density_exponents':{'measure':'-1/6','rho^-3':'-2','weight8':'2/3','total':'-3/2'}}
    assert -F(1,6)-2+F(2,3)==-F(3,2)
    Path('tmp/full_field_conformal_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
