"""Coordinate coefficient jets as explicit field-polynomial / Clifford branches.

J is the agreed bridge between universal M/a/b coefficient records and the
covariant field tensor DAG. It performs no heat-kernel operation. Geometry
owns capture-safe scalar polynomial/index scopes; this layer preserves ordered
Clifford slots and uses the explicit tensor-state projectors in matrix products.
Do not publish a full field action until Geometry's scope/curvature checks and
this layer's component checks pass.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict
from full_field_symbolic_trace import QI, State, Term, projector
import full_field_symbolic_kernels as K
from full_field_geometry_dag import Geometry

@dataclass(frozen=True)
class PolynomialBranch:
    coefficient: QI
    polynomial: tuple
    numeric_C_slots: tuple=()

@dataclass(frozen=True)
class JetBranch:
    coefficient: QI
    scalar_expression: int
    numeric_C_slots: tuple=()

class CoefficientKernels:
    def __init__(self,block,geometry=None,order=8,fixed_jets=True):
        if block not in K.BLOCKS:raise ValueError(block)
        self.block=block;self.g=geometry if geometry is not None else Geometry(order)
        self.states=tuple(K.BLOCKS[block]['states']);self.fixed_jets=fixed_jets
    def identity(self,out_state,in_state,out,inn):
        if out_state!=in_state:return []
        p=self.g.constant(self.g.d.one)
        for a,b in zip(out,inn):p=self.g.mul(p,self.g.A('delta11',(a,b)))
        return [PolynomialBranch(QI(1),p)]
    def scalar(self,p):return [PolynomialBranch(QI(1),p)]
    def times(self,branches,p,q=1):
        q=QI.of(q)
        return [PolynomialBranch(b.coefficient*q,self.g.mul(b.polynomial,p),b.numeric_C_slots) for b in branches]
    def compress(self,branches):
        # Group only equal ordered numeric-C slots. Real/imaginary component
        # scalar polynomials remain factored, avoiding Clifford expansion.
        real=defaultdict(list);imag=defaultdict(list)
        for b in branches:
            if b.coefficient.r:real[b.numeric_C_slots].append(self.g.scale(b.polynomial,b.coefficient.r))
            if b.coefficient.i:imag[b.numeric_C_slots].append(self.g.scale(b.polynomial,b.coefficient.i))
        out=[]
        for slots,ps in real.items():
            p=self.g.add(*ps)
            if any(x!=self.g.d.zero for x in p):out.append(PolynomialBranch(QI(1),p,slots))
        for slots,ps in imag.items():
            p=self.g.add(*ps)
            if any(x!=self.g.d.zero for x in p):out.append(PolynomialBranch(QI(0,1),p,slots))
        return out
    def raw_polynomials(self,terms):
        out=[]
        for t in terms:
            p=self.g.constant(self.g.d.one)
            for a in t.atoms:
                name='delta11' if a.name=='delta' else 'epsilon11' if a.name=='epsilon' else a.name
                p=self.g.mul(p,self.g.atom(name,a.indices,a.derivatives))
            out.append(PolynomialBranch(t.c,p,t.gamma))
        return self.compress(out)
    @lru_cache(None)
    def projector_polynomial(self,state,left,right):
        parts=self.raw_polynomials(projector(state,left,right))
        assert all(not b.numeric_C_slots and not b.coefficient.i for b in parts)
        return self.g.add(*(self.g.scale(b.polynomial,b.coefficient.r) for b in parts))
    def multiply(self,left,right,mid,left_mid,right_mid):
        P=self.projector_polynomial(mid,left_mid,right_mid)
        return self.compress([PolynomialBranch(a.coefficient*b.coefficient,
            self.g.mul(a.polynomial,P,b.polynomial),a.numeric_C_slots+b.numeric_C_slots)
            for a in left for b in right])
    @lru_cache(None)
    def raw_V(self,out_state,in_state,out,inn,prefix):
        return self.raw_polynomials(K.raw_kernel(self.block,'V',out_state,in_state,out,inn,prefix))
    @lru_cache(None)
    def omega(self,mu,out_state,in_state,out,inn,prefix):
        return self.raw_polynomials(K.connection_kernel(mu,out_state,in_state,out,inn,prefix))
    @lru_cache(None)
    def B_coordinate(self,mu,out_state,in_state,out,inn,prefix):
        A=prefix+'E'
        raw=self.raw_polynomials(K.raw_kernel(self.block,'B',out_state,in_state,out,inn,prefix+'raw_',P=A))
        return self.times(raw,self.g.frame(mu,A))
    @lru_cache(None)
    def coordinate_A(self,mu,out_state,in_state,out,inn,prefix):
        nu=prefix+'nu'
        terms=list(self.B_coordinate(mu,out_state,in_state,out,inn,prefix+'B_'))
        terms+=self.times(self.identity(out_state,in_state,out,inn),self.g.geometry_scalar_a(mu))
        terms+=self.times(self.omega(nu,out_state,in_state,out,inn,prefix+'O_'),self.g.inverse_metric(mu,nu),-2)
        return self.compress(terms)
    @lru_cache(None)
    def coordinate_B(self,out_state,in_state,out,inn,prefix):
        mu,nu=prefix+'mu',prefix+'nu';g=self.g
        terms=list(self.raw_V(out_state,in_state,out,inn,prefix+'V_'))
        # -g^{mu nu} partial_mu Omega_nu.
        O=self.omega(nu,out_state,in_state,out,inn,prefix+'dO_')
        terms += [PolynomialBranch(-b.coefficient,g.mul(g.inverse_metric(mu,nu),g.dx(b.polynomial,mu)),b.numeric_C_slots) for b in O]
        # -(partial_mu g^{mu nu}) Omega_nu.
        terms += self.times(self.omega(nu,out_state,in_state,out,inn,prefix+'divO_'),g.dx(g.inverse_metric(mu,nu),mu),-1)
        # -g^{mu nu} Omega_mu Omega_nu + B^mu Omega_mu.
        for k,mid in enumerate(self.states):
            left_mid=tuple(prefix+'L'+str(k)+'_'+str(j) for j in range(mid.arity))
            right_mid=tuple(prefix+'R'+str(k)+'_'+str(j) for j in range(mid.arity))
            OO=self.multiply(self.omega(mu,out_state,mid,out,left_mid,prefix+'OL'+str(k)+'_'),
                             self.omega(nu,mid,in_state,right_mid,inn,prefix+'OR'+str(k)+'_'),mid,left_mid,right_mid)
            terms+=self.times(OO,g.inverse_metric(mu,nu),-1)
            BO=self.multiply(self.B_coordinate(mu,out_state,mid,out,left_mid,prefix+'BL'+str(k)+'_'),
                             self.omega(mu,mid,in_state,right_mid,inn,prefix+'BR'+str(k)+'_'),mid,left_mid,right_mid)
            terms+=BO
        # -B^mu beta_mu plus the scalar half-density potential.
        terms+=self.times(self.B_coordinate(mu,out_state,in_state,out,inn,prefix+'Bbeta_'),g.beta(mu),-1)
        terms+=self.times(self.identity(out_state,in_state,out,inn),g.geometry_scalar_b())
        return self.compress(terms)
    def J(self,kind,derivative_slots,principal_slots=(),out_state=None,in_state=None,
          out_tensor_slots=(),in_tensor_slots=(),prefix='J_'):
        derivative_slots=tuple(derivative_slots);principal_slots=tuple(principal_slots)
        out_tensor_slots=tuple(out_tensor_slots);in_tensor_slots=tuple(in_tensor_slots)
        if kind=='M':
            if len(principal_slots)!=2:raise ValueError('M needs two principal slots')
            branches=self.scalar(self.g.M(*principal_slots))
        else:
            if out_state is None or in_state is None:raise ValueError('matrix coefficient requires tensor states')
            if kind=='A':
                if len(principal_slots)!=1:raise ValueError('A needs one principal slot')
                branches=self.coordinate_A(principal_slots[0],out_state,in_state,out_tensor_slots,in_tensor_slots,prefix)
            elif kind=='B':
                if principal_slots:raise ValueError('B has no principal slots')
                branches=self.coordinate_B(out_state,in_state,out_tensor_slots,in_tensor_slots,prefix)
            else:raise ValueError(kind)
        out=[]
        public=set(derivative_slots+principal_slots+out_tensor_slots+in_tensor_slots)
        for b in branches:
            expr=(self.g.jet_fixed if self.fixed_jets else self.g.jet)(b.polynomial,derivative_slots)
            # Coefficient-local dummy indices are inferred independently in
            # each additive monomial. Clifford indices stay free until the
            # explicit numerical C tensor closes the entire spinor word.
            clifford={i for group in b.numeric_C_slots for i in
                      (group if isinstance(group,tuple) else (group,))}
            for i in sorted(self.g.d.free_indices(expr)-public-clifford):
                expr=self.g.d._bind_one(expr,i,'ambient')
            if expr!=self.g.d.zero:out.append(JetBranch(b.coefficient,expr,b.numeric_C_slots))
        return out
