"""Index-domain projection of finite scalar expression DAGs.

Supports the scalar_field_dag_v1 tuple q/atom/add/mul/sum nodes. A custom-node
hook handles a composer's finite-choice/template nodes. Output has only base
summation domains and 10Dfixedtensors. Unassigned ambient slots are an error.
"""
from full_field_fixed_10d import *

class OutputDAG:
    def __init__(self):
        self.nodes=[];self.ids={};self.zero=self.q(0);self.one=self.q(1);self.serial=0;self.reserved=set()
    def intern(self,row):
        if row not in self.ids:self.ids[row]=len(self.nodes);self.nodes.append(row)
        return self.ids[row]
    def q(self,c):
        c=QI.of(c);return self.intern(('q',c.r.numerator,c.r.denominator,c.i.numerator,c.i.denominator))
    def atom(self,a):return self.intern(('atom',a.name,a.indices,a.derivatives))
    def mul(self,*xs):
        q=QI(1);args=[]
        for x in xs:
            row=self.nodes[x]
            if x==self.zero:return self.zero
            if row[0]=='q':q*=QI(F(row[1],row[2]),F(row[3],row[4]))
            elif row[0]=='mul':args.extend(row[1])
            else:args.append(x)
        if not q:return self.zero
        if q!=QI(1):args.append(self.q(q))
        if not args:return self.one
        if len(args)==1:return args[0]
        return self.intern(('mul',tuple(sorted(args))))
    def add(self,*xs):
        q=QI();args=[]
        for x in xs:
            row=self.nodes[x]
            if row[0]=='q':q+=QI(F(row[1],row[2]),F(row[3],row[4]))
            elif row[0]=='add':args.extend(row[1])
            else:args.append(x)
        if q:args.append(self.q(q))
        if not args:return self.zero
        if len(args)==1:return args[0]
        return self.intern(('add',tuple(sorted(args))))
    def sum(self,label,child):
        if child==self.zero:return self.zero
        return self.intern(('sum',((label,'base'),),child))
    def term(self,t):return self.mul(self.q(t.c),*(self.atom(a) for a in t.atoms))
    def fresh(self):
        while True:
            label='_split_base_'+str(self.serial);self.serial+=1
            if label not in self.reserved:
                self.reserved.add(label);return label

class Projector:
    def __init__(self,nodes,custom=None):
        self.source=nodes;self.out=OutputDAG();self.cache={};self.custom=custom;self._free={}
        for row in nodes:
            if row[0]=='atom':self.out.reserved.update(row[2]+row[3])
            elif row[0]=='sum':self.out.reserved.update(i for i,_ in row[1])
    def free(self,n):
        if n in self._free:return self._free[n]
        row=self.source[n];kind=row[0]
        if kind=='q':ans=set()
        elif kind=='atom':ans=set(row[2]+row[3])
        elif kind=='exp':ans=self.free(row[2])
        elif kind in ('add','mul'):
            children=[self.free(x) for x in row[1]]
            ans=None if any(x is None for x in children) else set().union(*children)
        elif kind=='sum':
            child=self.free(row[2]);ans=None if child is None else child-set(i for i,domain in row[1])
        else:
            # A hook may expose its free indices to improve memoization.
            ans=set(self.custom.free(row)) if self.custom and hasattr(self.custom,'free') else None
        self._free[n]=ans;return ans
    def project(self,n,assignment=None):
        assignment=assignment or {};free=self.free(n)
        key=(n,tuple(sorted((k,v.label,v.native_base) for k,v in assignment.items() if free is None or k in free)))
        if key in self.cache:return self.cache[key]
        row=self.source[n];kind=row[0]
        if kind=='q':
            c=QI(F(row[1],row[2]),F(row[3],row[4])) if len(row)==5 else QI(F(row[1],row[2]));ans=self.out.q(c)
        elif kind=='atom':
            a=Atom(row[1],tuple(row[2]),tuple(row[3]));missing=set(ambient_slots(a))-set(assignment)
            if missing:raise ValueError('Unbound/unassigned ambient indices '+str(missing))
            t=project_fixed(a,assignment);ans=self.out.zero if t is None else self.out.term(t)
        elif kind=='exp':ans=self.out.intern(('exp',tuple(row[1]),self.project(row[2],assignment)))
        elif kind in ('add','mul'):ans=getattr(self.out,kind)(*(self.project(x,assignment) for x in row[1]))
        elif kind=='sum':
            bindings=row[1]
            def bind(k,current):
                if k==len(bindings):return self.project(row[2],current)
                label,domain=bindings[k]
                if domain in ('base','base10'):
                    if label in current:raise ValueError('Base/ambient binder name collision')
                    return self.out.sum(label,bind(k+1,current|{label:native_base(label)}))
                if domain not in ('ambient','full11'):raise ValueError('Unknown index domain '+domain)
                # Introduce a fresh bound10D index to prevent capture by any
                # existing physical field index or template parameter.
                base=self.out.fresh()
                first=self.out.sum(base,bind(k+1,current|{label:h(base)}))
                second=bind(k+1,current|{label:VERTICAL})
                return self.out.add(first,second)
            ans=bind(0,assignment)
        elif self.custom is not None:ans=self.custom(row,assignment,self)
        else:raise ValueError('Unresolved custom/template node '+str(kind))
        self.cache[key]=ans;return ans

def project_factorized_clifford(factors,assignment,project_scalar,multiply_sign):
    """Project finite-choice spinor factors without expanding their choices.

    Each inputfactor is a list of alternatives {scalar_expr,numeric_C_slots}.
    Returns completely10Dalternatives and an explicit graded fixed tensor rule.
    The caller owns DAG storage; scalar projections are callback driven.
    """
    projected=[]
    for factor in factors:
        alts=[]
        for alt in factor:
            groups=tuple(tuple(assignment[x] for x in g) for g in alt['numeric_C_slots'])
            ans=split_gamma_word(groups)
            if ans is None:continue
            sign,gg,nu=ans
            expr=multiply_sign(project_scalar(alt['scalar_expr']),sign)
            alts.append({'scalar_expr':expr,'C10_slots':gg,'chirality_bit':nu,'horizontal_rank':sum(map(len,gg))})
        if not alts:return None
        projected.append(alts)
    return {'factors':projected,
            'fixed_tensor':{'name':'graded_C10',
               'rule':'(-1)^(sum_{j<k}nu_j*horizontal_rank_k) C10^(sum_jnu_j mod2)(concatenate selected C10_slots)',
               'C10_even':'Pfaffian(delta10)',
               'C10_chiral':'-i sum_{|S|=10}sign(S,Sc)epsilon10(S)Pfaffian(delta10 onSc)'},
            'spinor_factor':32}
