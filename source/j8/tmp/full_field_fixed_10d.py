"""Exact horizontal/vertical reduction of fixed tensor contractions.

Physical field slots are already base10D. The only ambient11D indices here
belong to H/N embeddings and fixed delta/epsilon/Clifford/W tensors. Every
ambient sum is replaced by a finite choice of a base10D sum or the vertical
component. No field-dependent matrix trace or additional coefficient enters.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from math import factorial
from full_field_symbolic_trace import Atom,Term,QI,F

@dataclass(frozen=True)
class Projection:
    label:str|None=None
    native_base:bool=False
    @property
    def vertical(self):return self.label is None

VERTICAL=Projection()

def h(label):return Projection(label)
def native_base(label):return Projection(label,True)

def groups_from_name(name,n):
    if name=='C':return (1,)*n
    if name.startswith('C_alt_'):
        lengths=tuple(map(int,name[6:].split('_')))
        if sum(lengths)!=n:raise ValueError('Clifford group lengths do not match index slots')
        return lengths
    raise ValueError(name)

def split_gamma_word(groups):
    """Move verticalgammas right, without applying any trace-level zeros.

    Use this for individual factors of a later closed word. A partial factor
    with odd horizontal rank may have a nonzero trace after multiplication.
    """
    if any(sum(x.vertical for x in block)>1 for block in groups):return None
    flat=tuple(x for block in groups for x in block)
    inversions=sum(sum(not y.vertical for y in flat[i+1:]) for i,x in enumerate(flat) if x.vertical)
    chirality=sum(x.vertical for x in flat)%2
    horizontal=tuple(tuple(x.label for x in block if not x.vertical) for block in groups)
    horizontal=tuple(block for block in horizontal if block)
    return ((-1)**inversions,horizontal,chirality)

def reduce_clifford(groups):
    """Reduce a COMPLETE closed Cliffordword; zero rules apply only here."""
    result=split_gamma_word(groups)
    if result is None:return None
    s,horizontal,chirality=result
    n=sum(map(len,horizontal))
    if n%2 or (chirality and n<10):return None
    return s,horizontal,chirality

def project_fixed(atom,assignment):
    """Project one completely typed fixed atom; return Term or None (zero)."""
    n=atom.name;ii=atom.indices
    if n.startswith('P_') and n[2:].isdigit():
        rank=int(n[2:])
        if len(ii)!=2*rank:raise ValueError('P_n needsnambientandnbase slots')
        pp=tuple(assignment[x] for x in ii[:rank])
        if any(x.vertical for x in pp):return None
        if not rank:return Term(1)
        return Term(1,(Atom('P10_'+str(rank),tuple(x.label for x in pp)+ii[rank:]),))
    if n=='delta11':
        a,b=(assignment[x] for x in ii)
        if a.vertical!=b.vertical:return None
        return Term(1) if a.vertical else Term(1,(Atom('delta10',(a.label,b.label)),))
    if n=='H':
        a=assignment[ii[0]]
        return None if a.vertical else Term(1,(Atom('delta10',(a.label,ii[1])),))
    if n=='N':return Term(1) if assignment[ii[0]].vertical else None
    if n=='epsilon11':
        pp=tuple(assignment[x] for x in ii);vertical=[i for i,x in enumerate(pp) if x.vertical]
        if len(ii)!=11:raise ValueError('epsilon11 must have11slots')
        if len(vertical)!=1:return None
        k=vertical[0]
        return Term((-1)**(10-k),(Atom('epsilon10',tuple(x.label for x in pp if not x.vertical)),))
    if n=='C' or n.startswith('C_alt_'):
        lengths=groups_from_name(n,len(ii));groups=[];start=0
        for k in lengths:groups.append(tuple(assignment[x] for x in ii[start:start+k]));start+=k
        ans=reduce_clifford(tuple(groups))
        if ans is None:return None
        s,gg,chiral=ans
        if not gg:return Term(s) # ordinary trace of identity is normalized1
        name='C10_chiral' if chiral else 'C10'
        if any(len(g)!=1 for g in gg):name+='_alt_'+'_'.join(map(str,map(len,gg)))
        return Term(s,(Atom(name,tuple(x for g in gg for x in g)),))
    if n=='W':
        pp=tuple(assignment[x] for x in ii);vertical=sum(x.vertical for x in pp)
        if len(ii)%2:raise ValueError('W has even rank')
        if vertical not in (0,2):return None
        hh=tuple(x.label for x in pp if not x.vertical)
        coefficient=-1 if vertical==2 else 1
        return Term(coefficient,(Atom('Gaussian10',hh),)) if hh else Term(coefficient)
    if n in ('delta','delta10','epsilon10','Gaussian10') or n.startswith('C10'):
        return Term(1,(atom,))
    # Other atoms are ordinary10D physical fields. Ambient labels must not
    # occur in them; callers supply all physical fields after KK reduction.
    bad={x for x in atom.indices+atom.derivatives if x in assignment and not assignment[x].native_base}
    if bad:raise ValueError('Ambient labels occur in physical field '+n+': '+str(bad))
    return Term(1,(atom,))

FIXED_AMBIENT={'delta11','epsilon11','H','N','C','W'}
def ambient_slots(atom):
    if atom.name=='H':return atom.indices[:1]
    if atom.name.startswith('P_') and atom.name[2:].isdigit():return atom.indices[:int(atom.name[2:])]
    if atom.name in FIXED_AMBIENT or atom.name.startswith('C_alt_'):return atom.indices
    return ()

def reduction_plan(term,ambient_bound,base_bound=(),prefix='split'):
    """Compress exact projection constraints before finite choice expansion.

    Return serializable finite choice data and a projected_term callback data
    structure. No full-space free index or physical-field operation survives
    a completed choice. Unknown classes have exactly2alternatives: a fresh
    base10D bound index, or the vertical component.
    """
    ambient=set(ambient_bound);base_set=set(base_bound)
    if ambient&base_set:raise ValueError('Index declared bothambientandbase')
    parent={x:x for x in ambient|base_set}
    def root(x):
        if x not in parent:raise ValueError('Undeclared ambient index '+x)
        if parent[x]!=x:parent[x]=root(parent[x])
        return parent[x]
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for a in term.atoms:
        for x in ambient_slots(a):root(x)
        if a.name=='delta11':union(*a.indices)
    members={}
    for x in sorted(ambient):members.setdefault(root(x),[]).append(x)
    must_h={}
    for x in sorted(base_set):must_h.setdefault(root(x),x)
    must_v=set()
    for a in term.atoms:
        if a.name=='H':must_h.setdefault(root(a.indices[0]),a.indices[1])
        elif a.name=='N':must_v.add(root(a.indices[0]))
    if set(must_h)&must_v:return {'zero':True}
    fixed={x:native_base(x) for x in base_set};choices=[]
    for k,r in enumerate(sorted(members)):
        if r in must_h:p=h(must_h[r])
        elif r in must_v:p=VERTICAL
        else:
            choices.append({'class':members[r],'horizontal_label':prefix+'_'+str(k),'alternatives':['horizontal10D','vertical']});continue
        for x in members[r]:fixed[x]=p
    return {'zero':False,'coefficient':term.c.json(),'atoms':term.atoms,'fixed':fixed,'choices':choices,'base_bound':tuple(base_bound)}

def materialize_plan(plan,limit=65536):
    """Evaluate a finite projection plan. Designed for verification/streaming."""
    if plan.get('zero'):return []
    choices=plan['choices']
    if 2**len(choices)>limit:raise ValueError('Use factorized finite choice; explicit term count exceeds limit')
    coeff=plan['coefficient'];c=QI(F(*coeff[0]),F(*coeff[1]));out=[]
    for bits in product((0,1),repeat=len(choices)):
        assignment=dict(plan['fixed']);base=list(plan['base_bound'])
        for bit,ch in zip(bits,choices):
            p=VERTICAL if bit else h(ch['horizontal_label'])
            if not bit:base.append(ch['horizontal_label'])
            assignment.update({x:p for x in ch['class']})
        t=Term(c);ok=True
        for atom in plan['atoms']:
            q=project_fixed(atom,assignment)
            if q is None:ok=False;break
            t=t*q
        if ok:out.append((t,tuple(base)))
    return out

DEFINITIONS={
 'delta10':'Kronecker tensor on the ten-dimensional tangent space',
 'epsilon10':'Oriented volume tensor epsilon_0...9=+1',
 'C10':'Normalized ordinary10DDirac trace; even rank Pfaffian(delta), odd rank0',
 'C10_chiral':'Normalized10Dchirality trace: -i times sum over10unpaired slots of epsilon10 times remaining Pfaffian(delta)',
 'C10_alt':'Unit-weight antisymmetrization within recorded groups of C10 or C10_chiral',
 'Gaussian10':'Even rank2r: 2^-r sum overpairings ofdelta10 products; rank0=1',
 'vertical_gamma':'gamma_n=Gamma_*=i gamma0...gamma9; Gamma_*^2=1',
 'vertical_moments':'W[q^0]=1,W[q^2]=-1,W[q^(2r)]=0 forr>=2; odd0',
 'P10_n':'Unnormalized base symmetrizer sum_(pi in S_n) product_r delta(D_r,I_pi(r)); preservesactualderivative factorials',
 'finite_choice':'Each formerly11Ddummyindex is summed as one10Ddummyindex plus its singleverticalcomponent; every branch contains only10Dphysical indices.'}
