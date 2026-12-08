"""Exact finite, field-only geometry jets for an isometric KK circle.

The leaves are R(h), F2_KK, F4_h, H3_KK, s=log(rho/rho0), their ordered base
covariant derivatives, and fixed Kronecker/embedding tensors.  All coordinates
are eliminated by jet().  This is geometry input, not a heat calculation.

The base chart is RNC and its frame is radially parallel.  rho0=1 after the
constant normalization of the circle coordinate.  Restore the physical
period rho0*L outside the coefficient.  H(A,a) embeds a base frame index into
the full frame/coordinate at the origin and N(A) selects the circle index.
"""
from __future__ import annotations
from fractions import Fraction as F
import math,json
import general_curvature_jets as gc

def memoized(fn):
    """Per-Geometry cache; does not retain dead Geometry instances globally."""
    def call(self,*args,**kwargs):
        key=(fn.__name__,args,tuple(sorted(kwargs.items())))
        if key not in self._method_cache:self._method_cache[key]=fn(self,*args,**kwargs)
        return self._method_cache[key]
    call.__name__=fn.__name__;call.__doc__=fn.__doc__
    return call

def scoped(fn):
    """Bind only private indices created by this component call.

    Nested calls already bind their own private indices. Public arguments,
    even when private in the caller, remain free until the caller binds them.
    """
    def call(self,*args,**kwargs):
        start=self.d.serial
        p=fn(self,*args,**kwargs)
        return tuple(self.d.bind(x,[i for i in self.d.free(x) if i in self.d.private and self.d.private[i][0]>=start]) for x in p)
    call.__name__=fn.__name__;call.__doc__=fn.__doc__
    return call


class DAG:
    """Hash-consed commutative scalar-component expression DAG."""
    def __init__(self):
        self.nodes=[];self.ids={};self.serial=0;self.private={};self._diff={};self._zero={};self._free={};self._counts={};self._split={};self._degree={};self._tensor={}
        self.zero=self.const(0);self.one=self.const(1)
    def intern(self,row):
        if row not in self.ids:self.ids[row]=len(self.nodes);self.nodes.append(row)
        return self.ids[row]
    def const(self,q):
        q=F(q);return self.intern(('q',q.numerator,q.denominator))
    def atom(self,name,I=(),D=()):return self.intern(('atom',name,tuple(I),tuple(D)))
    def x(self,i):return self.intern(('x',i))
    def add(self,*xs):
        kids=[];q=F(0)
        for x in xs:
            if x==self.zero:continue
            r=self.nodes[x]
            if r[0]=='q':q+=F(r[1],r[2])
            elif r[0]=='add':kids.extend(r[1])
            else:kids.append(x)
        if q:kids.append(self.const(q))
        if not kids:return self.zero
        if len(kids)==1:return kids[0]
        return self.intern(('add',tuple(sorted(kids))))
    def mul(self,*xs):
        kids=[];q=F(1)
        for x in xs:
            if x==self.zero:return self.zero
            r=self.nodes[x]
            if r[0]=='q':q*=F(r[1],r[2])
            elif r[0]=='mul':kids.extend(r[1])
            else:kids.append(x)
        if not q:return self.zero
        if q!=1:kids.append(self.const(q))
        if not kids:return self.one
        if len(kids)==1:return kids[0]
        return self.intern(('mul',tuple(sorted(kids))))
    def scale(self,x,q):return self.mul(self.const(q),x)
    def fresh(self,stem='j',domain='base'):
        label='_geo_'+stem+str(self.serial);self.private[label]=(self.serial,domain);self.serial+=1;return label
    def free(self,x):
        if x in self._free:return self._free[x]
        row=self.nodes[x];op=row[0]
        if op=='atom':out=set(row[2]+row[3])
        elif op=='x':out={row[1]}
        elif op=='q':out=set()
        elif op in ('add','mul'):out=set().union(*(self.free(y) for y in row[1]))
        elif op=='sum':out=self.free(row[2])-set(i for i,domain in row[1])
        else:raise ValueError(op)
        self._free[x]=frozenset(out);return self._free[x]
    def bind(self,x,indices):
        for i in sorted(indices):
            counts=self.occurrence_counts(x,i)
            if not counts.issubset({0,2}):raise ValueError(('Ill-formed private Einstein contraction',i,counts))
            x=self._bind_one(x,i,self.private[i][1])
        return x
    def occurrence_counts(self,x,i):
        key=x,i
        if key in self._counts:return self._counts[key]
        r=self.nodes[x];op=r[0]
        if op=='q':out={0}
        elif op=='x':out={int(r[1]==i)}
        elif op=='atom':out={(r[2]+r[3]).count(i)}
        elif op=='sum':out={0} if i in [j for j,domain in r[1]] else self.occurrence_counts(r[2],i)
        elif op=='add':out=set().union(*(self.occurrence_counts(y,i) for y in r[1]))
        elif op=='mul':
            out={0}
            for y in r[1]:out={a+b for a in out for b in self.occurrence_counts(y,i)}
        else:raise ValueError(op)
        self._counts[key]=frozenset(out);return self._counts[key]
    def split_presence(self,x,i):
        """Return (terms containing i, terms not containing i), without expansion."""
        key=x,i
        if key in self._split:return self._split[key]
        r=self.nodes[x];op=r[0]
        if i not in self.free(x):out=(self.zero,x)
        elif op in ('atom','x'):out=(x,self.zero)
        elif op=='add':
            rows=[self.split_presence(y,i) for y in r[1]]
            out=self.add(*(p for p,a in rows)),self.add(*(a for p,a in rows))
        elif op=='mul':
            p,a=self.zero,self.one
            for y in r[1]:
                py,ay=self.split_presence(y,i)
                p,a=self.add(self.mul(p,self.add(py,ay)),self.mul(a,py)),self.mul(a,ay)
            out=p,a
        elif op=='sum':
            p,a=self.split_presence(r[2],i)
            out=(self.intern(('sum',r[1],p)) if p!=self.zero else self.zero,
                 self.intern(('sum',r[1],a)) if a!=self.zero else self.zero)
        else:raise ValueError(op)
        self._split[key]=out;return out
    def _bind_one(self,x,i,domain):
        if x==self.zero or i not in self.free(x):return x
        row=self.nodes[x];op=row[0]
        # An independent additive branch must not acquire a spurious dimension
        # factor merely because a different branch uses this private index.
        if op=='add':return self.add(*(self._bind_one(y,i,domain) for y in row[1]))
        if op=='mul':
            deps=[k for k,y in enumerate(row[1]) if i in self.free(y)]
            if len(deps)==1:
                k=deps[0];kids=list(row[1]);kids[k]=self._bind_one(kids[k],i,domain)
                return self.mul(*kids)
            if 0 in self.occurrence_counts(x,i):
                present,absent=self.split_presence(x,i)
                return self.add(absent,self.intern(('sum',((i,domain),),present)))
        if op=='sum':
            return self.intern(('sum',row[1],self._bind_one(row[2],i,domain)))
        return self.intern(('sum',((i,domain),),x))
    free_indices=free
    def sum_indices(self,x,indices,domain='ambient'):
        """Literal finite sum, including dimension factors for absent indices."""
        ids=tuple(sorted((i,domain.get(i,'ambient') if isinstance(domain,dict) else domain) for i in indices))
        return self.intern(('sum',ids,x)) if ids and x!=self.zero else x
    explicit_sum_indices=sum_indices
    def degree(self,x):
        if x in self._degree:return self._degree[x]
        r=self.nodes[x];op=r[0]
        if op in ('q','atom'):n=0
        elif op=='x':n=1
        elif op=='sum':n=self.degree(r[2])
        elif op=='mul':n=sum(self.degree(y) for y in r[1])
        elif op=='add':
            degrees={self.degree(y) for y in r[1] if y!=self.zero}
            if len(degrees)>1:raise ValueError(('not homogeneous',degrees))
            n=next(iter(degrees),0)
        else:raise ValueError(op)
        self._degree[x]=n;return n
    def coefficient_tensor(self,x,slots):
        """A tensor T with p(x)=T_I x^I; no symmetrization is required here."""
        if x==self.zero:return x
        slots=tuple(slots);key=x,slots
        if key in self._tensor:return self._tensor[key]
        if len(slots)!=self.degree(x):raise ValueError(('wrong coefficient rank',slots,self.degree(x)))
        r=self.nodes[x];op=r[0]
        if op in ('q','atom'):out=x
        elif op=='x':out=self.atom('delta',(slots[0],r[1]))
        elif op=='add':out=self.add(*(self.coefficient_tensor(y,slots) for y in r[1]))
        elif op=='sum':out=self.intern(('sum',r[1],self.coefficient_tensor(r[2],slots)))
        elif op=='mul':
            factors=[];start=0
            for y in r[1]:
                n=self.degree(y);factors.append(self.coefficient_tensor(y,slots[start:start+n]));start+=n
            out=self.mul(*factors)
        else:raise ValueError(op)
        self._tensor[key]=out;return out
    def derivative(self,x,mu):
        """Coordinate derivative: field jets at the origin are constants."""
        key=(x,mu)
        if key in self._diff:return self._diff[key]
        row=self.nodes[x];op=row[0]
        if op=='x':z=self.atom('H',(mu,row[1]))
        elif op in ('q','atom'):z=self.zero
        elif op=='add':z=self.add(*(self.derivative(y,mu) for y in row[1]))
        elif op=='mul':
            kids=row[1]
            z=self.add(*(self.mul(*(kids[:i]+(self.derivative(y,mu),)+kids[i+1:])) for i,y in enumerate(kids)))
        elif op=='sum':
            child=self.derivative(row[2],mu)
            z=self.intern(('sum',row[1],child)) if child!=self.zero else self.zero
        else:raise ValueError(op)
        self._diff[key]=z;return z
    def origin(self,x):
        if x in self._zero:return self._zero[x]
        row=self.nodes[x];op=row[0]
        if op=='x':z=self.zero
        elif op in ('q','atom'):z=x
        elif op=='add':z=self.add(*(self.origin(y) for y in row[1]))
        elif op=='mul':z=self.mul(*(self.origin(y) for y in row[1]))
        elif op=='sum':
            child=self.origin(row[2]);z=self.intern(('sum',row[1],child)) if child!=self.zero else self.zero
        else:raise ValueError(op)
        self._zero[x]=z;return z
    def reachable(self,roots):
        seen=set()
        def visit(x):
            if x in seen:return
            seen.add(x);r=self.nodes[x]
            if r[0] in ('mul','add'):
                for y in r[1]:visit(y)
            elif r[0]=='sum':visit(r[2])
        for x in roots:visit(x)
        return seen
    def export(self,roots):
        order=sorted(self.reachable(roots));mp={x:i for i,x in enumerate(order)};out=[]
        for x in order:
            row=self.nodes[x]
            if row[0] in ('add','mul'):out.append([row[0],[mp[y] for y in row[1]]])
            elif row[0]=='sum':out.append(['sum',row[1],mp[row[2]]])
            else:out.append(list(row))
        return {'schema':'scalar_field_dag_v1','roots':[mp[x] for x in roots],'nodes':out,
                'fixed_tensors':{'delta':'base Kronecker delta','H':'H(A,a)=delta_Aa for A,a horizontal; 0 otherwise','N':'N(A)=delta_A,circle','P_n':'Unnormalized sum over permutations of products H(D_r,I_perm(r)); n<=8'},
                'coordinate_nodes_remaining':sum(r[0]=='x' for r in out)}


class Geometry:
    def __init__(self,order=8):
        if order>8:raise ValueError('curvature geometry table is certified only through degree eight')
        self.order=order;self.d=DAG();self.Z=(self.d.zero,)*(order+1);self._method_cache={}
    def constant(self,x):return (x,)+(self.d.zero,)*self.order
    def add(self,*ps):return tuple(self.d.add(*(p[k] for p in ps)) for k in range(self.order+1))
    def scale(self,p,q):return tuple(self.d.scale(x,q) for x in p)
    def mul(self,*ps):
        z=self.constant(self.d.one)
        for p in ps:z=tuple(self.d.add(*(self.d.mul(z[j],p[k-j]) for j in range(k+1))) for k in range(self.order+1))
        return z
    def A(self,name,I=(),D=()):return self.constant(self.d.atom(name,I,D))
    def X(self,i):return (self.d.zero,self.d.x(i))+(self.d.zero,)*(self.order-1)
    def dx(self,p,mu):
        return tuple(self.d.derivative(p[k+1],mu) if k<self.order else self.d.zero for k in range(self.order+1))
    def jet(self,p,derivatives=()):
        n=len(derivatives)
        if n>self.order:return self.d.zero
        x=p[n]
        for mu in derivatives:x=self.d.derivative(x,mu)
        return self.d.origin(x)
    def jet_fixed(self,p,derivatives=()):
        """Actual derivative via a fixed unnormalized permutation-delta tensor.

        P_n(D;I)=sum_{pi in S_n} product_r H(D_r,I_pi(r)).  This is a
        numerical tensor, not a derivative instruction or a heat coefficient.
        """
        n=len(derivatives)
        if n>self.order:return self.d.zero
        if not n:return self.d.origin(p[0])
        if p[n]==self.d.zero:return self.d.zero
        I=tuple(self.d.fresh('jet') for _ in range(n))
        T=self.d.coefficient_tensor(p[n],I)
        out=self.d.mul(self.d.atom('P_'+str(n),tuple(derivatives)+I),T)
        return self.d.sum_indices(out,I,domain='base')
    @scoped
    def field(self,name,I=(),zero_constant=False,derivatives=()):
        out=[]
        for n in range(self.order+1):
            if zero_constant and n==0:out.append(self.d.zero);continue
            D=tuple(self.d.fresh('d') for _ in range(n))
            out.append(self.d.scale(self.d.mul(self.d.atom(name,I,D+tuple(derivatives)),*(self.d.x(i) for i in D)),F(1,math.factorial(n))))
        return tuple(out)
    @scoped
    def K(self,r,a,b):
        degree=r+2
        if degree>self.order:return self.Z
        c,d=self.d.fresh('k'),self.d.fresh('k');D=tuple(self.d.fresh('d') for _ in range(r))
        x=self.d.scale(self.d.mul(self.d.atom('R_h',(a,c,b,d),D),self.d.x(c),self.d.x(d),*(self.d.x(i) for i in D)),F(1,math.factorial(r)))
        return tuple(x if n==degree else self.d.zero for n in range(self.order+1))
    @scoped
    def word(self,w,a,b):
        if not w:return self.A('delta',(a,b))
        middle=tuple(self.d.fresh('m') for _ in range(len(w)-1));idx=(a,)+middle+(b,)
        return self.mul(*(self.K(r,idx[k],idx[k+1]) for k,r in enumerate(w)))
    def matrix_table(self,table,a,b):return self.add(*(self.scale(self.word(w,a,b),q) for w,q in table.items() if gc.deg(w)<=self.order))
    @memoized
    def e(self,a,i):return self.matrix_table(gc.e,a,i)
    @memoized
    def ei(self,i,a):return self.matrix_table(gc.ei,i,a)
    @memoized
    def hi(self,i,j):return self.matrix_table(gc.gi,i,j)
    @memoized
    @scoped
    def log_volume(self):
        ps=[]
        for w,q in gc.l.items():
            if not w or gc.deg(w)>self.order:continue
            a=self.d.fresh('t');ps.append(self.scale(self.word(w,a,a),q))
        return self.add(*ps) if ps else self.Z
    @memoized
    def s(self):return self.field('s',(),True)
    @memoized
    def rho(self,power=1):
        out=self.constant(self.d.one);term=out
        for n in range(1,self.order+1):
            term=self.mul(term,self.s());out=self.add(out,self.scale(term,F(power)**n/F(math.factorial(n))))
        return out
    @memoized
    @scoped
    def omega_base(self,i,a,b):
        ps=[]
        for row in gc.connection_rows():
            n=row['degree']
            if n>self.order:continue
            r=row['curvature_derivative_order'];w=tuple(row['coframe_word']);q=F(*row['coefficient'])/math.factorial(r)
            c,d=self.d.fresh('c'),self.d.fresh('d');I=tuple(self.d.fresh('r') for _ in range(r))
            p=self.mul(self.A('R_h',(a,b,c,d),I),self.X(c),*(self.X(j) for j in I),self.word(w,d,i))
            ps.append(self.scale(p,q))
        return self.add(*ps) if ps else self.Z
    @memoized
    @scoped
    def Fcoord(self,i,j):
        a,b=self.d.fresh('a'),self.d.fresh('b')
        return self.mul(self.e(a,i),self.e(b,j),self.field('F2_KK',(a,b)))
    @memoized
    @scoped
    def C(self,i):
        j=self.d.fresh('c');p=self.Fcoord(j,i)
        return tuple(self.d.scale(self.d.mul(self.d.x(j),p[n-1]),F(1,n+1)) if n else self.d.zero for n in range(self.order+1))
    @memoized
    @scoped
    def eta(self,mu):
        i=self.d.fresh('i');return self.add(self.A('N',(mu,)),self.mul(self.A('H',(mu,i)),self.C(i)))
    @memoized
    @scoped
    def frame(self,mu,A):
        i,a=self.d.fresh('i'),self.d.fresh('a')
        return self.add(self.mul(self.A('H',(mu,i)),self.ei(i,a),self.A('H',(A,a))),
                        self.scale(self.mul(self.A('N',(mu,)),self.C(i),self.ei(i,a),self.A('H',(A,a))),-1),
                        self.mul(self.A('N',(mu,)),self.A('N',(A,)),self.rho(-1)))
    @memoized
    @scoped
    def inverse_metric(self,mu,nu):
        i,j=self.d.fresh('i'),self.d.fresh('j')
        horizontal=self.mul(self.A('H',(mu,i)),self.A('H',(nu,j)),self.hi(i,j))
        mixed=self.scale(self.mul(self.add(self.mul(self.A('H',(mu,i)),self.A('N',(nu,))),self.mul(self.A('N',(mu,)),self.A('H',(nu,i)))),self.hi(i,j),self.C(j)),-1)
        vertical=self.mul(self.A('N',(mu,)),self.A('N',(nu,)),self.add(self.rho(-2),self.mul(self.C(i),self.hi(i,j),self.C(j))))
        return self.add(horizontal,mixed,vertical)
    @memoized
    def M(self,mu,nu):
        return self.add(self.inverse_metric(mu,nu),self.scale(self.A('delta11',(mu,nu)),-1))
    @memoized
    def beta(self,mu):return self.scale(self.dx(self.add(self.log_volume(),self.s()),mu),F(1,2))
    @memoized
    @scoped
    def omega(self,mu,A,B):
        i,a,b,j=self.d.fresh('i'),self.d.fresh('a'),self.d.fresh('b'),self.d.fresh('j')
        base=self.mul(self.A('H',(mu,i)),self.A('H',(A,a)),self.A('H',(B,b)),self.omega_base(i,a,b))
        hh=self.scale(self.mul(self.eta(mu),self.rho(2),self.field('F2_KK',(a,b)),self.A('H',(A,a)),self.A('H',(B,b))),-F(1,2))
        u=self.mul(self.ei(j,a),self.dx(self.s(),j))
        an=self.add(self.scale(self.mul(self.rho(1),self.A('H',(mu,i)),self.e(b,i),self.field('F2_KK',(b,a))),F(1,2)),self.scale(self.mul(self.rho(1),self.eta(mu),u),-1))
        mixed=self.mul(an,self.add(self.mul(self.A('H',(A,a)),self.A('N',(B,))),self.scale(self.mul(self.A('N',(A,)),self.A('H',(B,a))),-1)))
        return self.add(base,hh,mixed)
    @memoized
    @scoped
    def R11_connection(self,A,B,C,D):
        mu,nu,E=self.d.fresh('mu','ambient'),self.d.fresh('nu','ambient'),self.d.fresh('E','ambient')
        curvature=self.add(self.dx(self.omega(nu,A,B),mu),self.scale(self.dx(self.omega(mu,A,B),nu),-1),
                           self.mul(self.omega(mu,A,E),self.omega(nu,E,B)),self.scale(self.mul(self.omega(nu,A,E),self.omega(mu,E,B)),-1))
        return self.mul(self.frame(mu,C),self.frame(nu,D),curvature)
    @memoized
    @scoped
    def R11(self,A,B,C,D):
        """Closed KK curvature; independently audited against Christoffel jets.

        All seeds below are base-covariant tensors in the radial parallel
        frame. Their Taylor expansion is therefore the ordinary covariant
        Taylor series already used by field().
        """
        i,j,k,l=[self.d.fresh('r') for _ in range(4)]
        Bij=lambda a,b:self.scale(self.mul(self.rho(),self.field('F2_KK',(a,b))),F(1,2))
        ui=lambda a:self.field('s',(),False,(a,))
        h=self.add(self.field('R_h',(i,j,k,l)),self.scale(self.mul(Bij(i,j),Bij(k,l)),-2),
                   self.scale(self.mul(Bij(i,k),Bij(j,l)),-1),self.mul(Bij(i,l),Bij(j,k)))
        horizontal=self.mul(self.A('H',(A,i)),self.A('H',(B,j)),self.A('H',(C,k)),self.A('H',(D,l)),h)
        mixed=self.scale(self.mul(self.rho(),self.add(
            self.field('F2_KK',(i,j),False,(k,)),
            self.scale(self.mul(ui(k),self.field('F2_KK',(i,j))),2),
            self.mul(ui(j),self.field('F2_KK',(i,k))),
            self.scale(self.mul(ui(i),self.field('F2_KK',(j,k))),-1))),-F(1,2))
        wedge=lambda X,Y,a:self.add(self.mul(self.A('H',(X,a)),self.A('N',(Y,))),
                                   self.scale(self.mul(self.A('N',(X,)),self.A('H',(Y,a))),-1))
        mixed_embeddings=self.add(
            self.mul(self.A('H',(A,i)),self.A('H',(B,j)),wedge(C,D,k)),
            self.mul(wedge(A,B,k),self.A('H',(C,i)),self.A('H',(D,j))))
        mixed=self.mul(mixed,mixed_embeddings)
        normal=self.add(self.scale(self.field('s',(),False,(i,j)),-1),self.scale(self.mul(ui(i),ui(j)),-1),
                        self.mul(Bij(i,k),Bij(j,k)))
        return self.add(horizontal,mixed,self.mul(wedge(A,B,i),wedge(C,D,j),normal))
    @memoized
    @scoped
    def G11(self,A,B,C,D):
        full=(A,B,C,D);a,b,c,d=[self.d.fresh('g') for _ in range(4)]
        out=self.mul(*(self.A('H',(x,y)) for x,y in zip(full,(a,b,c,d))),self.field('F4_h',(a,b,c,d)))
        for k in range(4):
            others=full[:k]+full[k+1:];abc=(a,b,c)
            out=self.add(out,self.scale(self.mul(self.A('N',(full[k],)),*(self.A('H',(x,y)) for x,y in zip(others,abc)),self.rho(-1),self.field('H3_KK',abc)),(-1)**(3-k)))
        return out
    @scoped
    def covariant_tensor(self,base,indices,ders=()):
        """Full-frame covariant derivatives, retaining all vertical connection terms."""
        if not ders:return base(*indices)
        E=ders[0];tail=ders[1:];mu=self.d.fresh('mu','ambient');q=self.d.fresh('q','ambient')
        p=self.dx(self.covariant_tensor(base,indices,tail),mu)
        full=tail+indices
        for k,A in enumerate(full):
            new=full[:k]+(q,)+full[k+1:]
            p=self.add(p,self.scale(self.mul(self.omega(mu,q,A),self.covariant_tensor(base,new[len(tail):],new[:len(tail)])),-1))
        return self.mul(self.frame(mu,E),p)
    @memoized
    def atom(self,name,I,D=()):
        if name=='R':return self.covariant_tensor(self.R11,I,D)
        if name=='G':return self.covariant_tensor(self.G11,I,D)
        if name=='omega':
            if D:raise ValueError('omega coordinate coefficients require coordinate dx, not covariant derivatives')
            return self.omega(*I)
        return self.A(name,I,D)
    @scoped
    def geometry_scalar_a(self,mu):
        nu=self.d.fresh('nu','ambient');return self.scale(self.dx(self.inverse_metric(mu,nu),nu),-1)
    @scoped
    def geometry_scalar_b(self):
        mu,nu=self.d.fresh('mu','ambient'),self.d.fresh('nu','ambient')
        return self.add(self.dx(self.mul(self.inverse_metric(mu,nu),self.beta(nu)),mu),self.mul(self.inverse_metric(mu,nu),self.beta(mu),self.beta(nu)))


def schema():
    return {'schema':'scalar_field_dag_v1','node_types':['q','atom','add','mul','sum'],
            'q':['q','numerator','denominator'],'atom':['atom','name','indices','ordered_base_covariant_derivatives'],
            'add':['add','child_ids'],'mul':['mul','child_ids'],
            'sum':['sum','lexically_bound_[label,base_or_ambient]_pairs','child_id'],
            'geometry_input':'R_h,F2_KK=rho0*F2_h,H3_KK=H3_h/rho0,F4_h,s=log(rho/rho0) in a base radial parallel frame; rho0 fixed under jets; normalized rho has value1',
            'jet_convention':'jet() returns actual ordered coordinate partial derivatives at x=0, not Taylor coefficients',
            'scope':'Exact geometry input. Not by itself the completed field action.'}

if __name__=='__main__':
    from pathlib import Path
    Path('tmp/full_field_geometry_schema.json').write_text(json.dumps(schema(),indent=2)+'\n')
    print(json.dumps(schema(),indent=2))
