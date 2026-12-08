from full_field_coefficient_b_mixed_check import FullAmbientEvaluator
from full_field_tensor_dag_evaluator import TensorEvaluator
from full_field_geometry_dag import Geometry
from pathlib import Path
import json

g=Geometry(2);old=FullAmbientEvaluator(g,2,{k:lambda I,D:0 for k in ('F2_KK','H3_KK','F4_h','s')})
fast=TensorEvaluator(old) # Deliberately instantiate before creatingthetestnodes.
d=g.d
A=d.atom('delta11',('A','A'));sA=d.intern(('sum',(('A','ambient'),),A))
i=d.atom('delta',('i','i'));si=d.intern(('sum',(('i','base'),),i))
N=d.atom('N',('A',));add=d.intern(('sum',(('A','ambient'),),d.add(A,N)))
prod=d.mul(d.atom('delta11',('A','B')),d.atom('H',('A','i')),d.atom('H',('B','i')))
closed=d.intern(('sum',(('A','ambient'),('B','ambient'),('i','base')),prod))
unused=d.intern(('sum',(('q','ambient'),),d.const(3)))
cases=[(sA,11),(si,2),(d.mul(sA,sA),121),(add,12),(closed,2),(unused,33)]
for root,want in cases:
 a=old.value(root,{});b=fast.value(root,{})
 assert a==b==want,(root,a,b,want)
report={'cases':len(cases),'all_passed':True,'dynamic_domain_refresh':True,'independent_reused_binders':True,'unused_bound_dimension':True,'max_dense_elements':fast.max_elements}
Path('tmp/full_field_tensor_dag_evaluator_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
