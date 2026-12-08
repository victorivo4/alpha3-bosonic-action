"""Identity traces after explicit horizontal/vertical splitting and literal sums."""
from pathlib import Path
from fractions import Fraction as F
import json
from full_field_symbolic_trace import projector,Term,Atom,eval_poly
from full_field_symbolic_kernels import SYM2,FORM3,FORM2,VEC,SPIN,VS,SCALAR,BLOCKS
from full_field_fixed_10d import reduction_plan,materialize_plan
from full_field_geometry_dag import Geometry
from full_field_geometry_independent_audit import LexicalEvaluator

def projected_trace(state):
 labels=tuple('i'+str(j) for j in range(state.arity));total=0
 for t in projector(state,labels,labels):
  t=Term(t.c,tuple(Atom('delta11',a.indices) for a in t.atoms))
  plan=reduction_plan(t,labels)
  for u,base in materialize_plan(plan):
   # No implicit assumption that an unused explicit bound index disappears.
   appearing={i for a in u.atoms for i in a.indices};missing=len(set(base)-appearing)
   u=Term(u.c,tuple(Atom('delta' if a.name=='delta10' else a.name,a.indices) for a in u.atoms))
   value=eval_poly([u],10)*(10**missing)
   assert value.i==0;total+=value.r
 return total*(32 if state.spinor else 1)

def main():
 expected={SYM2:66,FORM3:165,FORM2:55,VEC:11,SPIN:32,VS:352,SCALAR:1}
 got={s.name:projected_trace(s) for s in expected}
 for s,v in expected.items():assert got[s.name]==v,(s,got[s.name],v)
 weighted=sum(info['weight']*sum(got[s.name] for s in info['states']) for info in BLOCKS.values())
 assert weighted==0,weighted
 g=Geometry(2);ev=LexicalEvaluator(g,10,{})
 one=g.d.one
 assert ev.value(g.d.sum_indices(one,['q'],'base'),{})==10
 assert ev.value(g.d.sum_indices(one,['q'],'ambient'),{})==11
 out={'identity_traces_after_fixed_10d_reduction':{k:int(v) for k,v in got.items()},'weighted_identity_trace':str(weighted),'literal_sum_of_one_base':10,'literal_sum_of_one_ambient':11,'passed':True}
 Path('tmp/full_field_identity_trace_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
