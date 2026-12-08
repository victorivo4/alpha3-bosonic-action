from fractions import Fraction as F
from pathlib import Path
import json
from full_field_polynomial_compile import Compiler
from full_field_symbolic_kernels import SCALAR
from full_field_geometry_independent_audit import LexicalEvaluator

def main():
 c=Compiler(2)
 for kind,n in [('A',0),('A',1),('B',0),('M',1),('M',2)]:c.template('form0',kind,n,SCALAR if kind!='M' else None,SCALAR if kind!='M' else None)
 fields={'R_h':lambda I,D:0,'F2_KK':lambda I,D:(F(1,5) if I==(0,1) else -F(1,5) if I==(1,0) else 0) if not D else 0,'H3_KK':lambda I,D:0,'F4_h':lambda I,D:0,'s':lambda I,D:F(1,3) if D==(0,) else F(1,7) if D==(1,) else 0}
 def values():
  ev=LexicalEvaluator(c.geometry,2,fields);out=[]
  for t in c.templates.values():
   for b in t['alternatives']:
    for values in __import__('itertools').product(range(3),repeat=len(t['public_indices'])):
     env=dict(zip(t['public_indices'],values))
     out.append(ev.value(b['scalar_root'],env))
  return out
 before=values();stats=c.compact();after=values();assert before==after,(before,after)
 # Further construction must not reuse old bound labels or stale node IDs.
 c.template('diff','A',0,__import__('full_field_symbolic_kernels').VEC,__import__('full_field_symbolic_kernels').VEC)
 assert values()[:len(before)]==before
 result={'before_after_roots_equal':True,'construction_after_compaction_preserves_prior_roots':True,'component_count':len(before),'nonzero_components':sum(bool(v) for v in before),**stats,'passed':True}
 Path('tmp/full_field_compaction_check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
