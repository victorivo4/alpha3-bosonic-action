"""Independent coverage and finite-contraction audit of compiled field tables."""
from pathlib import Path
from fractions import Fraction as F
import gzip,json,hashlib
from full_field_polynomial_compile import graph_indices,compact_graph_record,required_templates,template_key,graph_record,cycle_tables,kernel_tables

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
 source='tmp/nonflat_winding_order8_partial.json.gz'
 artifact='tmp/full_field_polynomial_templates.json.gz'
 S=json.load(gzip.open(source,'rt'));T=json.load(gzip.open(artifact,'rt'))
 assert T['complete'],'All 173 explicit fieldtemplates must be materialized first'
 templates={t['key']:t for t in T['templates']};requirements=required_templates(S['rows'])
 assert {template_key(*s) for s in requirements}==set(templates)
 nodes=T['scalar_dag']['nodes'];allowed={'R_h','F2_h','H3_h','F4_h','phi','delta','delta10','delta11','H','N','epsilon10','epsilon11','W'}
 forbidden=[]
 for i,node in enumerate(nodes):
  children=node[1] if node[0] in ('add','mul') else [node[2]] if node[0] in ('sum','exp') else []
  assert all(isinstance(k,int) and 0<=k<i for k in children),(i,node[:2])
  if node[0] not in ('q','atom','add','mul','sum','exp'):forbidden.append((i,node[0]))
  if node[0]=='atom' and node[1] not in allowed and not node[1].startswith(('P_','P10_','C10','C_alt_')):forbidden.append((i,node[1]))
 assert not forbidden,forbidden[:8]
 assert not any(n[0]=='x' for n in nodes)
 for t in templates.values():
  assert len(t['public_indices'])==len(set(t['public_indices']))
  for b in t['alternatives']:assert 0<=b['scalar_root']<len(nodes)
 assert all(not r.get('vertical_slots') for r in S['rows'])
 exported_rows=gzip.open('tmp/full_field_polynomial_terms.jsonl.gz','rt')
 kt=T['kernel_tables'];ct=T['cycle_tables'];count=0;discard=0;sampled=0;seen=[]
 for j,row in enumerate(S['rows']):
  if all(k=='M' for k in row['word']):discard+=1;continue
  rec=compact_graph_record(row,j);count+=1
  actual=json.loads(exported_rows.readline())
  # JSON converts tuple-valued binder rows to arrays. Compare canonical JSON.
  assert json.dumps(actual,separators=(',',':'))==json.dumps(rec,separators=(',',':')),(j,'exported contraction record mismatch')
  assert rec['coefficient']==row['coefficient']
  fac,_,_=graph_indices(row)
  weight=sum(len(f['D'])+{'M':0,'A':1,'B':2}[f['kind']] for f in fac)
  assert weight==8
  for f in rec['scalar_factors']:assert f['template'] in templates
  for f in rec['matrix_factors']:assert f['table'] in kt
  for cy in ct[rec['cycle_table']]:
   for f,interface in zip(rec['matrix_factors'],cy['interfaces']):assert interface['case'] in kt[f['table']]
  # Compare expanded and shared-table call definitions on one graph per
  # distinct word/derivative-order pattern, capped for a quick independent test.
  signature=tuple((f['kind'],len(f['D'])) for f in fac)
  if sampled<20 and signature not in seen:
   seen.append(signature);expanded=graph_record(row,j,templates);direct=[]
   for cy in ct[rec['cycle_table']]:
    calls=[];valid=True
    for f,interface in zip(rec['matrix_factors'],cy['interfaces']):
     key=kt[f['table']][interface['case']]
     if not templates[key]['alternatives']:valid=False;break
     calls.append((key,f['indices']+list(interface['output_indices'])+list(interface['input_indices']),f['scope']))
    if valid:direct.append((cy['coefficient'],cy['spinor_factor'],calls))
   old=[(cy['coefficient'],cy['spinor_factor'],[(a['template'],a['arguments'],a['scope']) for a in cy['factors']]) for cy in expanded['finite_state_choices']]
   assert direct==old,(j,direct[:1],old[:1]);sampled+=1
 assert not exported_rows.read().strip(),'unexpected extra exported rows'
 exported_rows.close()
 assert count==89966 and discard==36452,(count,discard)
 out={'complete':True,'normalization':'J8, without factor16 conversion to P8',
      'source_rows':len(S['rows']),'all_scalar_M_rows_cancelled_by_weighted_identity':discard,
      'fully_covered_nontrivial_rows':count,'explicit_field_templates':len(templates),
      'sampled_compact_vs_expanded_state_cycle_maps':sampled,'scalar_nodes':len(nodes),
      'no_coordinate_or_unknown_operator_leaves':True,'all_rows_weight8':True,
      'source_sha256':digest(source),'templates_sha256':digest(artifact),'exported_graph_rows_match_source_exactly':True,'terms_sha256':digest('tmp/full_field_polynomial_terms.jsonl.gz')}
 Path('tmp/full_field_polynomial_validation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
