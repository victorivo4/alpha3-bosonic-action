from pathlib import Path
_namespace={}
_source=Path('tmp/full_field_symbolic_kernels_checks.py').read_text().split('# Generic nonzero curvature')[0]
exec(_source,_namespace)
evaluate_kernel=_namespace['evaluate_kernel']
from full_field_symbolic_kernels import *
from abjm_direct_boson import generator_h,generator_form,S2,L2,L3
from full_covariant_fermion_hessian import GS
from pathlib import Path
import numpy as np
results={}
# Independent matrix representation for each tensor degree.
for state,basis,ref in [(VEC,[(i,) for i in range(11)],generator_form(0,1,1)),(FORM2,L2,generator_form(0,1,2)),(FORM3,L3,generator_form(0,1,3)),(SYM2,S2,generator_h(0,1))]:
    row,col=next(zip(*np.nonzero(ref)))
    outs,ins=basis[row],basis[col]
    o=tuple('o'+str(i) for i in range(len(outs)));inn=tuple('i'+str(i) for i in range(len(ins)))
    oo=tuple('u'+str(i) for i in range(len(outs)));jj=tuple('j'+str(i) for i in range(len(ins)))
    p=multiply(projector(state,o,oo),lorentz_generator('A','B',state,state,oo,jj),projector(state,jj,inn))
    val=evaluate_kernel(p,dict(zip(o,outs))|dict(zip(inn,ins))|{'A':0,'B':1},{})
    f=F(1,math.factorial(state.arity)) if state.symmetry=='antisymmetric' else F(1,2) if state.symmetry=='symmetric' and ins[0]!=ins[1] else F(1)
    expected=ref[row,col]*float(f)
    err=abs(val-expected);assert err<1e-12,(state,val,expected)
    results[state.name]=err
for state,o,i in [(SPIN,(),()),(VS,('m',),('n',))]:
    vals=[(0,0),(0,1)] if state is VS else [(None,None)]
    for a,b in vals:
        pp=lorentz_generator('A','B',state,state,o,i)
        free={'A':0,'B':1}
        if state is VS:free|={'m':a,'n':b}
        actual=evaluate_kernel(pp,free,{},True)
        expected=(GS[0]@GS[1]).toarray()/2
        if state is VS:expected=(expected if a==b else 0)+np.eye(32)*(int(a==0 and b==1)-int(a==1 and b==0))
        err=np.max(abs(actual-expected));assert err<1e-12
        results[state.name+str((a,b))]=float(err)
Path('tmp/full_field_symbolic_generator_checks.json').write_text(json.dumps({'errors':results,'all_passed':True},indent=2)+'\n')
print(results)
