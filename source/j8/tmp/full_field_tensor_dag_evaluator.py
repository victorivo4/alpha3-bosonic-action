"""Numerical tensor contraction of scoped field DAGs for independent checks.

This evaluator performs only the explicit finite sums already present in a
field polynomial. It adds no field/heat approximation. Sum/product nodes are
contracted by NumPy einsum, preserving every index domain and scope.
"""
from itertools import product
import numpy as np

class TensorEvaluator:
    def __init__(self,scalar):
        self.scalar=scalar;self.g=scalar.g;self.memo={};self.types={};self.active={};self.max_elements=0;self.scanned=0
        self.refresh_domains()
    def refresh_domains(self):
        for row in self.g.d.nodes[self.scanned:]:
            if row[0]=='sum':
                for x,t in row[1]:
                    if x in self.types and self.types[x]!=t:raise ValueError('Domaincollision '+x)
                    self.types[x]=t
        self.scanned=len(self.g.d.nodes)
    def size(self,x):return self.scalar.d if self.types.get(x)=='base' else 11
    def remaining(self,n,env):return tuple(sorted(self.g.d.free(n)-set(env)))
    def tensor(self,n,env):
        free=self.remaining(n,env);key=(n,tuple((x,env[x]) for x in sorted(self.g.d.free(n)&set(env))))
        if key in self.memo:return self.memo[key]
        row=self.g.d.nodes[n];op=row[0]
        if op in ('q','atom'):
            arr=np.empty(tuple(self.size(x) for x in free))
            for vals in product(*(range(self.size(x)) for x in free)):
                arr[vals]=self.scalar.value(n,env|dict(zip(free,vals)))
        elif op=='add':
            arr=np.zeros(tuple(self.size(x) for x in free))
            for child in row[1]:
                axes,a=self.tensor(child,env)
                shape=tuple(self.size(x) if x in axes else 1 for x in free)
                arr+=a.reshape(shape)
        elif op=='mul':
            axes,arr=self.contract(row[1],(),env)
            assert axes==free
        elif op=='sum':
            bound=[];child=n
            while self.g.d.nodes[child][0]=='sum':
                rr=self.g.d.nodes[child];bound.extend(x for x,_ in rr[1]);child=rr[2]
            rr=self.g.d.nodes[child]
            if rr[0]=='add':
                arr=np.zeros(tuple(self.size(x) for x in free))
                for term in rr[1]:
                    r=self.g.d.nodes[term];factors=r[1] if r[0]=='mul' else (term,)
                    axes,a=self.contract(factors,bound,env)
                    arr+=a.reshape(tuple(self.size(x) if x in axes else 1 for x in free))
            else:
                factors=rr[1] if rr[0]=='mul' else (child,)
                axes,arr=self.contract(factors,bound,env)
                assert axes==free
        else:raise ValueError(op)
        self.max_elements=max(self.max_elements,arr.size)
        result=(free,arr);self.memo[key]=result;return result
    def contract(self,factors,bound,env):
        arrays=[];all_indices=set()
        for node in factors:
            axes,a=self.tensor(node,env);arrays.append((axes,a));all_indices.update(axes)
        output=tuple(sorted(all_indices-set(bound)));mapping={x:i for i,x in enumerate(sorted(all_indices))}
        args=[]
        for axes,a in arrays:args.extend((a,[mapping[x] for x in axes]))
        args.append([mapping[x] for x in output])
        arr=np.einsum(*args,optimize='greedy')
        # A specialization may remove an index from the child while the
        # original explicit sum remains; its finite dimension still counts.
        for x in set(bound)-all_indices:
            if x not in env:arr=arr*self.size(x)
        return output,np.asarray(arr)
    def value(self,n,env):
        self.refresh_domains()
        axes,a=self.tensor(n,env)
        if axes:raise ValueError('Freeindices '+str(axes))
        return float(a)
