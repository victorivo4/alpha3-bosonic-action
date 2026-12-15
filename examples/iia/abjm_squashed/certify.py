"""Arithmetic bounds for exact finite-field reconstruction of diagonal-chart C10."""
import functools
from fractions import Fraction as Q
from math import lcm
import sympy as S

from sparse import tables

class Series:
    def __init__(self, point, n):
        self.point,self.n=point,n
        self.axes={s:v for v,s in enumerate(point.active)}
        self.orig=(0,)*len(self.axes)

    @functools.lru_cache(maxsize=None)
    def eval(self,e):
        n,orig=self.n,self.orig
        if e.is_Rational:
            return {orig:Q(int(e.p),int(e.q))} if e else {}
        if e.is_Symbol:
            a=self.eval(self.point.point[e]).copy()
            if e in self.axes:
                a[tuple(int(i==self.axes[e]) for i in range(len(orig)))]=Q(1)
            return a
        if e.is_Add:
            a={}
            for sub in e.args:
                for k,b in self.eval(sub).items():
                    a[k]=a.get(k,0)+b
            return {k:b for k,b in a.items() if b}
        if e.is_Mul:
            a={orig:Q(1)}
            for sub in e.args:
                a=self.mul(a,self.eval(sub))
            return a
        if e.is_Pow and e.exp.is_Integer:
            b=self.eval(e.base)
            power=int(e.exp)
            if power<0:
                b=self.inverse(b)
                power=-power
            a={orig:Q(1)}
            while power:
                if power&1:
                    a=self.mul(a,b)
                power//=2
                if power:
                    b=self.mul(b,b)
            return a
        raise ValueError(e)

    def mul(self,a,b):
        out={}
        rows=[(k,v,sum(k)) for k,v in b.items()]
        for k,u in a.items():
            limit=self.n-sum(k)
            for ell,v,m in rows:
                if m<=limit:
                    e=tuple(i+j for i,j in zip(k,ell))
                    out[e]=out.get(e,0)+u*v
        return {k:v for k,v in out.items() if v}

    def inverse(self,b):
        orig=self.orig
        b0=b[orig]
        unit={k:-v/b0 for k,v in b.items() if k!=orig}
        p={orig:Q(1)}
        acc=p.copy()
        for i in range(self.n):
            p=self.mul(p,unit)
            for k,v in p.items():
                acc[k]=acc.get(k,0)+v
        return {k:v/b0 for k,v in acc.items() if v}

    def bound(self,exprs):
        ds=[1]*(self.n+1)
        bs=[Q(0)]*(self.n+1)
        for e in exprs:
            row=[Q(0)]*(self.n+1)
            for k,v in self.eval(e).items():
                d=sum(k)
                ds[d]=lcm(ds[d],v.denominator)
                row[d]+=abs(v)
            bs=[max(x,y) for x,y in zip(bs,row)]
        return list(zip(ds,bs))

def combine(*args):
    return lcm(*(d for d,b in args)),sum(b for d,b in args)

def scale(k, ab):
    d,b=ab
    k=Q(k)
    return d*k.denominator,b*abs(k)

def product(a,b,n):
    return [combine(*[(a[i][0]*b[j-i][0],a[i][1]*b[j-i][1])
                       for i in range(j+1)]) for j in range(n+1)]

def derivative(a):
    return [(d,j*b) for j,(d,b) in enumerate(a) if j]

def bounds(point):
    assert all(not point.L[i][j] for i in range(10) for j in range(i))
    geo=Series(point,point.N)
    N=point.N
    h=geo.bound(point.bg.h)
    X0=point.D
    x0=(lcm(*(d.numerator for d in X0)),1/min(X0))
    inv=[x0]
    for k in range(1,N+1):
        d,b=combine(*[(x0[0]*h[i][0]*inv[k-i][0],h[i][1]*inv[k-i][1])
                      for i in range(1,k+1)])
        inv.append((d,x0[1]*10*b))
    gam=[scale(Q(3,2),(d,10*b)) for d,b in product(inv,derivative(h),N-1)]
    dgam=derivative(gam)
    ggam=product(gam,gam,N-2)
    rup=[combine((d,2*b),(D,20*B)) for (d,b),(D,B) in zip(dgam,ggam)]
    r=[(d,10*b) for d,b in product(h,rup,N-2)]
    fields=dict(R=r)
    for name in ("H","F2","F4"):
        fields[name]=geo.bound(point.bg.forms[name].values())
    # Covariant derivatives of each atom.
    atoms={}
    rank={"R":4,"H":3,"F2":2,"F4":4}
    for name,row in fields.items():
        for k in range(point.orders.get(name,0)+1):
            atoms[name,k]=row[0]
            if len(row)>1 and k<point.orders.get(name,0):
                partial=derivative(row)
                conn=product(gam,row,len(partial)-1)
                row=[combine((a,b),(c,10*(rank[name]+k)*d)) for (a,b),(c,d) in zip(partial,conn)]
    # Any Euclidean scalar tensor component in coordinate variables contracts by
    # diagonal inverse metric factors and, for odd monomials, one Levi-Civita
    # symbol divided by the (rational) volume determinant.
    # Group term denominators and abs bounds by atom multiset, # of epsilon
    # slots, and # of ordinary contracted pairs.
    d=1
    b=Q(0)
    measure=Q(int(point.measure0.p),int(point.measure0.q))
    for odd,nc,ls,weight,denominator in monomial_classes():
        if not all(a in atoms for a in ls):
            continue
        dm=denominator*x0[0]**nc*(measure.numerator if odd else 1)
        bm=weight*(x0[1]**nc)*Q(10)**nc*(3628800**odd)/(measure if odd else 1)
        for atom in ls:
            ad,ab=atoms[atom]
            dm*=ad
            bm*=ab
        if bm:
            d=lcm(d,dm)
            b+=bm
    return d,b

@functools.lru_cache(maxsize=1)
def monomial_classes():
    itabs,_=tables()
    group={}
    for name,table in itabs.items():
        odd=int(name.endswith('.odd'))
        ranks={"R":4,"P":0,"H":3,"F2":2,"F4":4}
        for term in table['terms']:
            ls=tuple(sorted((letter,len(d)) for letter,d,ix in term['m']))
            n=sum(ranks[letter]+k for letter,k in ls)
            if odd:
                assert len(term['eps'])==10
            pairs=(n-10*odd)//2
            assert pairs*2==n-10*odd
            key=odd,pairs,ls
            w,D=group.get(key,(Q(0),1))
            c,d=term['c']
            group[key]=(w+Q(abs(c),d),lcm(D,d))
    return tuple((*key,*v) for key,v in group.items())

def residue_pair(point,p):
    """One contraction with separate Gaussian real and imaginary components."""
    from sparse import background, engine, program, root_of_minus_one
    itabs,compiled=tables()
    root=int(root_of_minus_one(p))
    vals=program.run(compiled,point.leaves(p,root),p)
    by_table=program.table_values(compiled,vals,p)
    orient=point.eps_factor(p)*pow(background.residue(point.measure0,p),-1,p)%p
    components=[0,0]
    for name,value in by_table.items():
        counts=engine.core.parse_sector(itabs[name]['sector'])
        odd=name.endswith('.odd')
        phase=(counts.get('H',0)+counts.get('F4',0)-odd)%4
        res=value*(orient if odd else 1)
        if phase>=2:
            res=-res
        components[phase%2]=(components[phase%2]+res)%p
    return tuple(components)

def verify(s,x,y,q,t,candidate,*,evidence=None,prior=()):
    """Certify candidate as the exact real density and certify zero imaginary part."""
    from sparse import prepare
    return verify_point(prepare(s,x,y,q,t),candidate,evidence=evidence,prior=prior)

def verify_point(point,candidate,*,evidence=None,prior=()):
    from sparse import background
    v=Q(str(candidate))
    den,bound=bounds(point)
    if den%v.denominator:
        raise ValueError('Candidate denominator exceeds the proven denominator bound')
    target=int(den*(bound+abs(v)))
    modulus=1
    rows=[]
    checked=set()
    def record(p,res):
        nonlocal modulus
        if p in checked or not den%p:
            return
        if not background.is_prime(p):
            raise ValueError(f"Composite modulus {p}")
        expected=(v.numerator*pow(v.denominator,-1,p)%p,0)
        if res!=expected:
            raise ValueError(f'Modular mismatch at {p}: got {res}, expected {expected}')
        rows.append((p,*res))
        checked.add(p)
        modulus*=p

    # A C10 term without a dilaton letter always has even phase parity.
    # Check the frozen manifest as part of the certificate rather than assume it.
    assert all((sum(a[0] in ('H','F4') for a in ls)-odd)%2==0
               for odd,nc,ls,weight,d in monomial_classes()
               if all(a[0]!='P' for a in ls))
    for row in prior:
        p,re,*im=map(int,row)
        record(p,(re,im[0] if im else 0))
    for p in background.prime_stream(point):
        if modulus>target:
            if evidence is not None:
                evidence.update(den=str(den), int_bound=str(target),modulus=str(modulus),residues=rows)
            return len(rows)
        if p in checked or not den%p:
            continue
        try:
            res=residue_pair(point,p)
        except ZeroDivisionError:
            continue
        record(p,res)

if __name__=='__main__':
    import json,sys,time
    if sys.argv[1:]==['--batch']:
        for line in sys.stdin:
            data=json.loads(line)
            evidence={}
            coords=data['point']
            n=verify(*coords,data['value'],evidence=evidence,prior=data.get('residues',()))
            print(json.dumps({**data,**evidence,'certificate_primes':n}),flush=True)
    else:
        evidence={}
        started=time.monotonic()
        n=verify(*sys.argv[1:],evidence=evidence)
        print(json.dumps(evidence),flush=True)
        print('Certified with',n,'primes in',time.monotonic()-started,'seconds.',file=sys.stderr)
