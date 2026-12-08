"""Nonzero vertical covariant flux jets despite exact circle invariance."""
from fractions import Fraction as F
from itertools import product
from math import factorial
from pathlib import Path
import json,time
from full_field_geometry_dag import Geometry
from full_field_geometry_independent_audit import LexicalEvaluator,jet_value,zeros
from base_rnc_kk_jets import Jet,eye,variable,assemble,antisymmetric_tensor

def main():
    start=time.time();Jet.configure(4,2);u=F(3,7);h=F(2,5);s=u*variable(3)
    rho=1+s+s*s/2;H=antisymmetric_tensor(4,{(0,1,2):h})
    data=assemble(eye(4),rho,{},H3=H,validate=True)
    fields={'R_h':zeros,'F2_KK':zeros,'F4_h':zeros,
            'H3_KK':lambda I,D:jet_value(H.get(I,Jet()),D),
            's':lambda I,D:jet_value(s,D)}
    g=Geometry(2);ev=LexicalEvaluator(g,4,fields)
    labels=('a','b','c','d');Dlabels=('m','n')
    first=g.jet(g.covariant_tensor(g.G11,labels,('m',)))
    got1=ev.value(first,dict(zip(('m',)+labels,(4,3,0,1,2))))
    target1=jet_value(data['DG'].get((4,3,0,1,2),Jet()),())
    assert got1==target1==u*h,(got1,target1,u*h)
    second=g.jet(g.covariant_tensor(g.G11,labels,Dlabels))
    got2=ev.value(second,dict(zip(Dlabels+labels,(4,4,0,1,2,4))))
    I=(4,0,1,2,4);q=(4,)+I
    # Independent derivative of the numeric DG tensor, connection acting on
    # the existing derivative slot as well as all four form slots.
    coordinate=Jet()
    for mu in range(5):
        z=data['DG'].get(I,Jet()).derivative(mu)
        for t,A in enumerate(I):
            for J in range(5):
                z-=data['omega'][mu,J,A]*data['DG'].get(I[:t]+(J,)+I[t+1:],Jet())
        coordinate+=data['frame'][mu][4]*z
    target2=jet_value(coordinate,())
    assert got2==target2==-2*u*u*h,(got2,target2,-2*u*u*h)
    assert all(g.d.nodes[n][0]!='x' for n in g.d.reachable([first,second]))
    out={'background':'flat base, F2=F4=0, H012=2/5, log(rho)=(3/7)x3',
         'first_vertical_covariant_derivative':str(got1),
         'second_vertical_covariant_derivative':str(got2),
         'first_formula':'(nabla_n G)_3012=u*h',
         'second_formula':'(nabla_n nabla_n G)_012n=-2*u^2*h',
         'numeric_coordinate_KK_assembler_agreement':True,
         'prior_derivative_slot_contribution_required':True,
         'circle_partial_derivatives_identically_zero':True,
         'seconds':time.time()-start}
    Path('tmp/full_field_geometry_vertical_flux_check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':main()
