from pathlib import Path
import json,math
from full_field_polynomial_compile import normalize_hframe

def main():
 D={'schema':'scalar_field_dag_v1','nodes':[
  ['atom','F2_KK',['a','b'],['c']],['atom','H3_KK',['a','b','c'],['d']],
  ['atom','F4_h',['a','b','c','d'],['e']],['atom','s',[],['a','b']]],'roots':[0,1,2,3]}
 out,mp=normalize_hframe(D)
 def eval_node(j):
  n=out['nodes'][j]
  if n[0]=='q':return n[1]/n[2]
  if n[0]=='atom':return 1.5*math.log(2) if n[1]=='phi' and not n[3] else 3
  if n[0]=='exp':return math.exp(n[1][0]/n[1][1]*eval_node(n[2]))
  if n[0]=='mul':return math.prod(eval_node(k) for k in n[1])
  raise AssertionError(n)
 got=[eval_node(mp[j]) for j in range(4)];expected=[6,1.5,3,2]
 assert all(abs(a-b)<1e-12 for a,b in zip(got,expected)),got
 try:normalize_hframe(out)
 except ValueError:pass
 else:raise AssertionError('double-normalization accepted')
 atoms=[n for n in out['nodes'] if n[0]=='atom']
 assert ['atom','F2_h',['a','b'],['c']] in atoms
 assert ['atom','H3_h',['a','b','c'],['d']] in atoms
 assert ['atom','phi',[],['a','b']] in atoms
 result={'anchor_outside_ordered_covariant_derivatives':True,'rho_test_value':2,'actual_values':got,'expected_values':expected,'double_normalization_rejected':True,'passed':True}
 Path('tmp/full_field_hframe_export_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
