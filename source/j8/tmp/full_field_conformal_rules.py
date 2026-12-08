"""Ordered field-only conversion from h=e^{-phi/6}g_E to Einstein variables.

The symbolic API uses Atom/Term from full_field_symbolic_trace. Derivatives
are outer-first and never commuted. Exponential factors are kept as exact
rational weights, separately from tensor indices. This prerequisite layer
does not claim that the full order-eight action has been evaluated.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from itertools import count
from full_field_symbolic_trace import Atom,Term,QI

@dataclass(frozen=True)
class WeightedTerm:
    weight:F
    c:QI
    atoms:tuple=()
    anchor:F=F(0)
    def __post_init__(self):
        object.__setattr__(self,'weight',F(self.weight))
        object.__setattr__(self,'c',QI.of(self.c))
        object.__setattr__(self,'anchor',F(self.anchor))
    @property
    def point_weight(self):return self.weight+self.anchor

def combine(poly):
    ans=defaultdict(QI)
    for t in poly:ans[(t.weight,t.anchor,tuple(sorted(t.atoms)))]+=t.c
    return [WeightedTerm(w,c,a,anchor) for (w,anchor,a),c in ans.items() if c]

def phi(*derivatives):return Atom('phi',(),tuple(derivatives))
def delta(a,b):return Atom('delta',(a,b))
def parallel(atom):return atom.name in ('delta','epsilon','C','H','N') or atom.name.startswith('C_alt_')

def weighted_derivative(poly,a,free_indices,prefix='cf'):
    """nabla^h_a[e^{w phi} T_free] after identifying orthonormal frames.

    The new common weight is w+1/12. Every old tensor index, including every
    earlier derivative index, is in free_indices and receives the connection
    difference. Prefix must be fresh when combining separately built atoms.
    """
    out=[];serial=count()
    for t in poly:
        w=t.weight+F(1,12)
        for k,b in enumerate(t.atoms):
            if parallel(b):continue
            aa=list(t.atoms);aa[k]=Atom(b.name,b.indices,(a,)+b.derivatives)
            out.append(WeightedTerm(w,t.c,tuple(aa),t.anchor))
        if t.weight:out.append(WeightedTerm(w,t.c*t.weight,t.atoms+(phi(a),),t.anchor))
        for b in free_indices:
            out.append(WeightedTerm(w,t.c/F(12),
                tuple(z.replace({b:a}) for z in t.atoms)+(phi(b),),t.anchor))
            d=prefix+'d'+str(next(serial))
            out.append(WeightedTerm(w,-t.c/F(12),
                tuple(z.replace({b:d}) for z in t.atoms)+(delta(a,b),phi(d)),t.anchor))
    return combine(out)

def riemann_seed(I):
    """R_h(abcd)=e^{phi/6}(R_E+delta wedge T), T=phi''/12+... ."""
    a,b,c,d=I;w=F(1,6)
    out=[WeightedTerm(w,1,(Atom('R_E',I),))]
    for q,x,y,u,v in ((1,a,c,b,d),(1,b,d,a,c),(-1,a,d,b,c),(-1,b,c,a,d)):
        out.append(WeightedTerm(w,F(q,12),(delta(x,y),phi(u,v))))
        out.append(WeightedTerm(w,F(q,144),(delta(x,y),phi(u),phi(v))))
        z=str(I[0])+'_'+str(I[-1])+'_norm'
        out.append(WeightedTerm(w,-F(q,288),(delta(x,y),delta(u,v),phi(z),phi(z))))
    return combine(out)

NATURAL={'F2_h':('F2',F(1,6),2),'H3_h':('H3',F(1,4),3),
         'F4_h':('F4',F(1,3),4),'G_vertical':('H3',-F(5,12),3)}

def seed(name,indices):
    if name=='R_h':
        assert len(indices)==4;return riemann_seed(indices)
    if name in NATURAL:
        out,w,rank=NATURAL[name];assert len(indices)==rank
        return [WeightedTerm(w,1,(Atom(out,indices),))]
    if name=='F2_KK':
        assert len(indices)==2
        return [WeightedTerm(F(1,6),1,(Atom('F2',indices),),F(2,3))]
    if name=='H3_KK':
        assert len(indices)==3
        return [WeightedTerm(F(1,4),1,(Atom('H3',indices),),-F(2,3))]
    if name=='s':
        assert not indices;return [WeightedTerm(0,F(2,3),(phi(),))]
    if name=='rho':
        assert not indices;return [WeightedTerm(F(2,3),1,())]
    if name=='rho_inv':
        assert not indices;return [WeightedTerm(-F(2,3),1,())]
    if name=='rho_KK':
        assert not indices;return [WeightedTerm(F(2,3),1,(),-F(2,3))]
    if name=='rho_KK_inv':
        assert not indices;return [WeightedTerm(-F(2,3),1,(),F(2,3))]
    if name=='B_h':
        assert len(indices)==2;return [WeightedTerm(F(5,6),F(1,2),(Atom('F2',indices),))]
    if name=='u_h':
        assert len(indices)==1;return [WeightedTerm(F(1,12),F(2,3),(phi(indices[0]),))]
    if name=='phi_h':
        assert not indices;return [WeightedTerm(0,1,(phi(),))]
    if name in ('delta','epsilon','C','H','N'):
        return [WeightedTerm(0,1,(Atom(name,indices),))]
    raise ValueError('Unknown h-frame tensor: '+name)

def convert_atom(atom,prefix='cf'):
    """Convert one h-frame Atom, retaining all ordered covariant derivatives.

    Temporary distinct free labels are essential when the input already has
    traced indices: connection terms act on slots, not on label occurrences.
    """
    if parallel(atom):return [] if atom.derivatives else seed(atom.name,atom.indices)
    if atom.name=='s' and not atom.derivatives:return [] # s=log(rho/rho0), so s(0)=0.
    ii=tuple(prefix+'i'+str(j) for j in range(len(atom.indices)))
    dd=tuple(prefix+'p'+str(j) for j in range(len(atom.derivatives)))
    out=seed(atom.name,ii);free=ii
    for j in reversed(range(len(dd))):
        out=weighted_derivative(out,dd[j],free,prefix+'step'+str(j)+'_')
        free=(dd[j],)+free
    rename=dict(zip(ii,atom.indices));rename.update(zip(dd,atom.derivatives))
    return combine([WeightedTerm(t.weight,t.c,tuple(a.replace(rename) for a in t.atoms),t.anchor) for t in out])

def multiply(*polys):
    out=[WeightedTerm(0,1,())]
    for p in polys:
        out=combine([WeightedTerm(a.weight+b.weight,a.c*b.c,a.atoms+b.atoms,a.anchor+b.anchor) for a in out for b in p])
    return out

def as_terms(poly):
    """Terminal field records. exp_phi_pN_qD means exp((N/D)phi)."""
    out=[]
    for t in poly:
        w=t.point_weight
        if w:
            name='exp_phi_p'+str(w.numerator)+'_q'+str(w.denominator)
            atoms=t.atoms+(Atom(name),)
        else:atoms=t.atoms
        out.append(Term(t.c,atoms))
    return out

def derivative_rule_spec():
    return {
      'signature':'T_h=e^(w phi) T_E, r free orthonormal base indices',
      'output_exponential_weight':'w+1/12',
      'terms':[
        {'coefficient':'1','operation':'nabla_E_a T'},
        {'coefficient':'w','operation':'phi_a T'},
        {'coefficient':'1/12','sum':'each free slot b','operation':'phi_b T[b->a]'},
        {'coefficient':'-1/12','sum':'each free slot b','operation':'delta_ab phi^c T[b->c]'}],
      'iteration':'After each derivative, prepend its index to the free slots; preserve derivative order.',
      'anchor':'WeightedTerm.anchor multiplies phi0 and is constant under derivatives; collect weight+anchor only at the basepoint.',
      'normalized_circle_leaves':{'F2_KK':{'weight':'1/6','anchor':'2/3'},'H3_KK':{'weight':'1/4','anchor':'-2/3'},'rho_KK':{'weight':'2/3','anchor':'-2/3'}},
      'metric_conformal_parameter':'sigma_conf=-phi/12; distinct from circle s=logrho=2phi/3',
      'density':{'sqrt_g11':'exp(-phi/6) sqrt_gE','winding_factor':'rho^-3=exp(-2phi)',
                 'weight8_common_scale':'exp(2phi/3)','combined':'exp(-3phi/2) sqrt_gE'},
      'dressed_fields':{'F2':'exp(3phi/4) F2','F4':'exp(phi/4) F4','H3':'exp(-phi/2) H3'}}

if __name__=='__main__':
    import json
    from pathlib import Path
    Path('tmp/full_field_conformal_rules.json').write_text(json.dumps(derivative_rule_spec(),indent=2)+'\n')
    print(json.dumps({'seed_R_terms':len(seed('R_h',('a','b','c','d'))),
                      'one_derivative_F4_terms':len(convert_atom(Atom('F4_h',('a','b','c','d'),('e',))))},indent=2))
