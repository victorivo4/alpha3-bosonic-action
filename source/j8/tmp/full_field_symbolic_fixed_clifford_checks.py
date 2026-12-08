from full_field_symbolic_trace import *
from full_covariant_fermion_hessian import GS
from pathlib import Path
import numpy as np
volume=np.eye(32,dtype=complex)
for g in GS:volume=volume@g.toarray()
assert np.max(abs(volume+1j*np.eye(32)))==0
assert eval_clifford_values(tuple(range(11)),11)==QI(0,-1)
count=0
for ii in product(range(3),repeat=3):
    left=(ii[:2],ii[2:]);actual=QI()
    for q,atoms in antisym_clifford(left,3):
        for a in atoms:q*=int(a.indices[0]==a.indices[1]) if a.name=='delta' else epsilon(a.indices)
        actual+=q
    expected=QI(0,-epsilon(ii))
    assert actual==expected,(ii,actual,expected)
    count+=1
p=[Term(1,(),(('a','b'),('c',)))]
z=close_spinor(p,d=3,expand=False)
assert len(z)==1 and z[0].atoms==(Atom('C_alt_2_1',('a','b','c')),)
assert not covariant_derivative(z,'x')
report={'volume_minus_i_exact':True,'antisymmetric_block_components_checked':count,'fixed_C_alt_serialization':True,'parallel_fixed_tensors':True}
Path('tmp/full_field_symbolic_fixed_clifford_checks.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
