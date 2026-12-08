"""Exact field-only tensor records for projected tensor/spinor traces.

This is the trace-elimination layer, not a completed supergravity action.
Kernels contain ordinary field tensors and optional ordered Clifford slots.
All tensor-state projectors are explicit finite delta sums. A closed spinor
index becomes the fixed numerical Clifford tensor C, defined below, never an
uncomputed field-dependent matrix trace. No sympy dependency is used.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import permutations,product,combinations
from collections import defaultdict
import json,math

@dataclass(frozen=True)
class QI:
    r:F=F(0)
    i:F=F(0)
    def __post_init__(self):
        object.__setattr__(self,'r',F(self.r));object.__setattr__(self,'i',F(self.i))
    @staticmethod
    def of(x):return x if isinstance(x,QI) else QI(x)
    def __add__(self,x):
        x=QI.of(x);return QI(self.r+x.r,self.i+x.i)
    __radd__=__add__
    def __neg__(self):return QI(-self.r,-self.i)
    def __sub__(self,x):return self+-QI.of(x)
    def __mul__(self,x):
        x=QI.of(x);return QI(self.r*x.r-self.i*x.i,self.r*x.i+self.i*x.r)
    __rmul__=__mul__
    def __truediv__(self,x):
        x=QI.of(x);d=x.r*x.r+x.i*x.i
        return QI((self.r*x.r+self.i*x.i)/d,(self.i*x.r-self.r*x.i)/d)
    def __bool__(self):return bool(self.r or self.i)
    def json(self):return [[self.r.numerator,self.r.denominator],[self.i.numerator,self.i.denominator]]

@dataclass(frozen=True,order=True)
class Atom:
    name:str
    indices:tuple=()
    derivatives:tuple=()
    def replace(self,m):return Atom(self.name,tuple(m.get(x,x) for x in self.indices),tuple(m.get(x,x) for x in self.derivatives))
    def json(self):
        d={'tensor':self.name,'indices':self.indices}
        if self.derivatives:d['covariant_derivatives']=self.derivatives
        return d

@dataclass(frozen=True)
class Term:
    c:QI
    atoms:tuple=()
    gamma:tuple=()
    def __post_init__(self):object.__setattr__(self,'c',QI.of(self.c))
    def __mul__(self,other):
        if not isinstance(other,Term):return Term(self.c*other,self.atoms,self.gamma)
        return Term(self.c*other.c,self.atoms+other.atoms,self.gamma+other.gamma)
    __rmul__=__mul__
    def json(self):
        assert not self.gamma,'Open gamma word is not a field-only record; close_spinor first.'
        return {'coefficient':self.c.json(),'tensors':[a.json() for a in self.atoms]}

@dataclass(frozen=True)
class State:
    name:str
    arity:int
    symmetry:str='none' # symmetric, antisymmetric, or none
    spinor:bool=False
    def __post_init__(self):
        assert self.symmetry in ('none','symmetric','antisymmetric')
        assert self.symmetry!='none' or self.arity<=1
    def dimension(self,d=11):
        n=math.comb(d+self.arity-1,self.arity) if self.symmetry=='symmetric' else math.comb(d,self.arity) if self.symmetry=='antisymmetric' else d**self.arity
        return n*(2**((d-1)//2) if self.spinor else 1)

def sign(p):return (-1)**sum(p[i]>p[j] for i in range(len(p)) for j in range(i+1,len(p)))

def projector(state,left,right):
    """P(left;right), acting with ordinary unrestricted Einstein summation."""
    assert len(left)==len(right)==state.arity
    if state.symmetry=='none':return [Term(1,tuple(Atom('delta',(a,b)) for a,b in zip(left,right)))]
    norm=F(1,math.factorial(state.arity));out=[]
    for p in permutations(range(state.arity)):
        c=norm*(sign(p) if state.symmetry=='antisymmetric' else 1)
        out.append(Term(c,tuple(Atom('delta',(left[i],right[p[i]])) for i in range(state.arity))))
    return out

def multiply(*polys):
    out=[Term(1)]
    for p in polys:out=[a*b for a in out for b in p if a.c*b.c]
    return out

def combine(poly):
    d=defaultdict(QI)
    for t in poly:d[(tuple(sorted(t.atoms)),t.gamma)]+=t.c
    return [Term(c,a,g) for (a,g),c in d.items() if c]

def covariant_derivative(poly,i):
    """Leibniz derivative of scalar/tensor field factors; delta,epsilon,C parallel.

    This operation presupposes covariant field tensors as its input; it must
    not be used to reinterpret coordinate coefficient jets as covariant ones.
    Derivative order is retained (no commuting derivatives or EOM).
    """
    out=[]
    for t in poly:
        for k,a in enumerate(t.atoms):
            if a.name in ('delta','epsilon') or a.name.startswith('C'):continue
            aa=list(t.atoms);aa[k]=Atom(a.name,a.indices,(i,)+a.derivatives)
            out.append(Term(t.c,tuple(aa),t.gamma))
    return combine(out)

def pfaffian_pairs(indices):
    """Exact recursion Pf(M), M_ij=delta(i,j) for i<j."""
    if not indices:return [(QI(1),())]
    assert len(indices)%2==0
    out=[]
    for j in range(1,len(indices)):
        rem=indices[1:j]+indices[j+1:]
        for c,a in pfaffian_pairs(rem):out.append((c*((-1)**(j+1)),(Atom('delta',(indices[0],indices[j])),)+a))
    return out

def clifford(indices,d=11):
    """Normalized fixed Clifford trace written entirely as delta/epsilon."""
    n=len(indices)
    if n%2==0:return pfaffian_pairs(indices)
    if n<d:return []
    out=[]
    for selected in combinations(range(n),d):
        rest=tuple(i for i in range(n) if i not in selected)
        eps=Atom('epsilon',tuple(indices[i] for i in selected))
        s=sign(selected+rest)
        for c,a in pfaffian_pairs(tuple(indices[i] for i in rest)):
            out.append((QI(0,-s)*c,(eps,)+a))
    return out

def trace_word(states,kernels,d=11,expand_clifford=False):
    """Trace a closed heterogeneous tensor word, with explicit projectors.

    states[j] is the output of kernels[j]; input is states[(j+1)%m].
    kernels[j](out_indices,in_indices,prefix) returns Term list. If the cycle
    carries spinor indices every state must do so; all gamma slots are then
    traced once. No implicit component or tensor-space trace remains.
    """
    m=len(states);assert m==len(kernels) and m
    assert all(s.spinor==states[0].spinor for s in states)
    left=[tuple(f's{j}L{k}' for k in range(s.arity)) for j,s in enumerate(states)]
    right=[tuple(f's{j}R{k}' for k in range(s.arity)) for j,s in enumerate(states)]
    polys=[]
    for j in range(m):
        polys.append(projector(states[j],left[j],right[j]))
        polys.append(kernels[j](right[j],left[(j+1)%m],f'v{j}_'))
    out=multiply(*polys)
    return close_spinor(out,d,expand_clifford) if states[0].spinor else combine(out)

def all_indices(poly):return sorted({x for t in poly for a in t.atoms for x in a.indices+a.derivatives})

def epsilon(vals):
    return 0 if len(set(vals))<len(vals) else sign(tuple(vals))

def eval_poly(poly,d,fields=None):
    """Small-dimensional exact independent Einstein-sum oracle for tests."""
    fields=fields or {};total=QI()
    for t in poly:
        labels=sorted({x for a in t.atoms for x in a.indices+a.derivatives})
        for values in product(range(d),repeat=len(labels)):
            env=dict(zip(labels,values));c=t.c
            for a in t.atoms:
                ii=tuple(env[x] for x in a.indices);dd=tuple(env[x] for x in a.derivatives)
                if a.name=='delta':v=int(ii[0]==ii[1])
                elif a.name=='epsilon':v=epsilon(ii)
                elif a.name=='C':v=eval_clifford_values(ii,d)
                elif a.name.startswith('C_alt_'):
                    blocks=[];pos=0
                    for k in map(int,a.name[6:].split('_')):
                        blocks.append(ii[pos:pos+k]);pos+=k
                    v=QI()
                    for q,aa in antisym_clifford(blocks,d):
                        w=q
                        for z in aa:w*=int(z.indices[0]==z.indices[1]) if z.name=='delta' else epsilon(z.indices)
                        v+=w
                else:v=fields[a.name](ii,dd)
                c*=v
                if not c:break
            total+=c
    return total

def eval_clifford_values(ii,d):
    total=QI()
    for c,atoms in clifford(ii,d):
        for a in atoms:
            c*=int(a.indices[0]==a.indices[1]) if a.name=='delta' else epsilon(a.indices)
        total+=c
    return total

def dump(poly,path,header):
    import gzip
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'wt') as f:
        f.write(json.dumps({'type':'header',**header})+'\n')
        for t in poly:f.write(json.dumps(t.json(),separators=(',',':'))+'\n')

def reduce_deltas(poly,d=11):
    """Eliminate explicit Kronecker deltas in a closed scalar contraction.

    A connected delta component without a remaining tensor slot is a closed
    index loop and gives d. We do not impose field symmetries or derivative
    commutations. All labels are summed over the same d-dimensional space.
    """
    out=[]
    for t in poly:
        parent={}
        def find(x):
            parent.setdefault(x,x)
            if parent[x]!=x:parent[x]=find(parent[x])
            return parent[x]
        def union(a,b):
            a=find(a);b=find(b)
            if a!=b:parent[max(a,b)]=min(a,b)
        for a in t.atoms:
            if a.name=='delta':union(*a.indices)
        other=[a for a in t.atoms if a.name!='delta'];occupied=set()
        for a in other:
            for x in a.indices+a.derivatives:occupied.add(find(x))
        roots={find(x) for x in parent};loops=len(roots-occupied)
        atoms=[]
        for a in other:
            aa=a.replace({x:find(x) for x in a.indices+a.derivatives})
            if aa.name=='epsilon' and len(set(aa.indices))<len(aa.indices):break
            atoms.append(aa)
        else:
            # Deterministic dummy names after delta elimination. Retains slot
            # order and does not assert any field permutation symmetry.
            labels={}
            canonical=[]
            for a in sorted(atoms):
                for x in a.indices+a.derivatives:
                    if x not in labels:labels[x]='i'+str(len(labels))
                canonical.append(a.replace(labels))
            out.append(Term(t.c*d**loops,tuple(canonical),t.gamma))
    return combine(out)

# An antisymmetrized gamma product is a tuple of its slots; an ordinary gamma
# is a single label. C_alt encodes the resulting entirely numerical tensor.
def gamma_flat(gamma):
    out=[];groups=[]
    for g in gamma:
        block=(g,) if isinstance(g,str) else tuple(g)
        out.extend(block);groups.append(len(block))
    return tuple(out),tuple(groups)

def antisym_clifford(gamma,d=11):
    options=[]
    for g in gamma:
        if isinstance(g,str):options.append([(F(1),(g,))]);continue
        g=tuple(g);norm=F(1,math.factorial(len(g)))
        options.append([(norm*sign(p),tuple(g[i] for i in p)) for p in permutations(range(len(g)))])
    out=[]
    for chosen in product(*options):
        c=F(1);ii=()
        for q,jj in chosen:c*=q;ii+=jj
        out.extend((c*q,a) for q,a in clifford(ii,d))
    return out

# Close an ordered spinor word, retaining normalized antisymmetric blocks.
def close_spinor(poly,d=11,expand=False):
    assert d%2==1
    dim=2**((d-1)//2);out=[]
    for t in poly:
        ii,groups=gamma_flat(t.gamma)
        if len(ii)%2 and len(ii)<d:continue
        if expand:
            out.extend(Term(t.c*dim*c,t.atoms+a) for c,a in antisym_clifford(t.gamma,d))
        else:
            name='C' if all(k==1 for k in groups) else 'C_alt_'+'_'.join(map(str,groups))
            out.append(Term(t.c*dim,t.atoms+((Atom(name,ii),) if ii else ())))
    return combine(out)
