"""Independent audit of the completed serialized field expression.

Does not invoke the compiler's graph mapper, geometry, or coefficient APIs.
"""
import gzip,json,hashlib,time
from pathlib import Path
from collections import Counter
from fractions import Fraction as F

t0=time.time()
TP=Path('tmp/full_field_polynomial_templates.json.gz');GP=Path('tmp/full_field_polynomial_terms.jsonl.gz');SP=Path('tmp/nonflat_winding_order8_partial.json.gz')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb')as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
T=json.load(gzip.open(TP,'rt'));assert T['complete']
N=T['scalar_dag']['nodes'];templates={t['key']:t for t in T['templates']};assert len(templates)==173
print('loaded',len(N),'nodes',flush=True)
allowed={'R_h':2,'F2_h':1,'H3_h':1,'F4_h':1,'phi':0}
fixed={'delta','delta10','delta11','H','N','epsilon10','epsilon11','W'}
ops=Counter();leaves=Counter();fs=[];weights=[];intern={frozenset():frozenset()};empty=frozenset()
def intern_set(s):
 if not s:return empty
 z=frozenset(s)
 return intern.setdefault(z,z)
def prod_weight(x,y):
 if not x or not y:return 0
 out=0;i=0
 while x:
  if x&1:out|=y<<i
  x>>=1;i+=1
 return out
for k,node in enumerate(N):
 op=node[0];ops[op]+=1
 assert op in ('q','atom','add','mul','sum','exp'),(k,op)
 if op=='q':
  assert len(node)==3 and node[2]>0
  fr=empty;ww=0 if node[1]==0 else 1
 elif op=='atom':
  _,name,I,D=node;leaves[name]+=1
  assert name in allowed or name in fixed or name.startswith(('P_','P10_','C10','C_alt_')),(k,name)
  assert all(isinstance(s,str)for s in I+D)
  fr=intern_set(I+D);ww=1<<(allowed[name]+len(D))if name in allowed else 1
 elif op in ('add','mul'):
  kids=node[1];assert all(isinstance(j,int)and 0<=j<k for j in kids),(k,kids)
  fr=intern_set().union() if False else intern_set(s for j in kids for s in fs[j])
  if op=='add':
   ww=0
   for j in kids:ww|=weights[j]
  else:
   ww=1
   for j in kids:ww=prod_weight(ww,weights[j])
 elif op=='sum':
  pairs,kid=node[1:];assert 0<=kid<k
  assert len(pairs)==len({p[0]for p in pairs})
  assert all(domain in ('base','ambient')for _,domain in pairs)
  fr=intern_set(fs[kid]-{i for i,_ in pairs});ww=weights[kid]
 else:
  exponent,kid=node[1:];assert len(exponent)==2 and exponent[1]>0 and 0<=kid<k
  assert N[kid][0:2]==['atom','phi']and not N[kid][2]and not N[kid][3]
  fr=fs[kid];ww=1
 fs.append(fr);weights.append(ww)
 if k and k%500000==0:print('nodeschecked',k,'free_sets',len(intern),flush=True)
assert 'x' not in ops
rootcount=0;branchcount=0
for key,t in templates.items():
 assert key==t['key'];pub=t['public_indices'];assert len(pub)==len(set(pub))
 assert pub==t['derivative_slots']+t['value_slots']+t['output_slots']+t['input_slots']
 expected=len(t['derivative_slots'])+{'M':0,'A':1,'B':2}[t['kind']]
 assert t['engineering_weight']==expected
 for b in t['alternatives']:
  r=b['scalar_root'];assert isinstance(r,int)and 0<=r<len(N)
  for frac in b['coefficient']:assert len(frac)==2 and frac[1]>0
  cliff={i for g in b['numeric_C_slots']for i in(g if isinstance(g,list)else[g])}
  local=b['shared_clifford_bound'];assert len(local)==len(set(local)) and not(set(local)&set(pub))
  assert fs[r]<=set(pub)|set(local),(key,fs[r]-(set(pub)|set(local)))
  assert (fs[r]|cliff)-set(pub)==set(local),(key,'bound mismatch')
  assert weights[r]in(0,1<<expected),(key,weights[r],expected)
  rootcount+=1;branchcount+=1
assert all(0<=r<len(N)for r in T['scalar_dag']['roots'])
print('templateclosure',len(templates),branchcount,flush=True)
KT=T['kernel_tables'];CT=T['cycle_tables']
for table,cases in KT.items():
 kind,n=table.split(':');n=int(n)
 for case,key in cases.items():
  assert key in templates
  b,o,i=case.split(':');t=templates[key]
  assert(t['block'],t['kind'],t['derivative_order'])==(b,kind,n)
  assert key==':'.join((b,kind,str(n),o,i))
for rs,cycles in CT.items():
 r=int(rs)
 for cy in cycles:
  assert len(cy['interfaces'])==len(cy['projectors'])==r
  bd={x for x,domain in cy['summed_tensor_indices']};assert all(d=='ambient'for _,d in cy['summed_tensor_indices'])
  occ=Counter()
  for j,(proj,interface)in enumerate(zip(cy['projectors'],cy['interfaces'])):
   assert len(proj['left'])==len(proj['right'])==proj['arity']
   assert proj['symmetry']in('none','symmetric','antisymmetric')
   occ.update(proj['left']+proj['right']);occ.update(interface['output_indices']+interface['input_indices'])
   assert interface['output_indices']==proj['right']
   assert interface['input_indices']==cy['projectors'][(j+1)%r]['left']
  assert set(occ)==bd and set(occ.values())==({2}if bd else set())
# Independent source->serialized-row comparison, without calling compiler code.
S=json.load(gzip.open(SP,'rt'));assert S['complete']and S['normalization'].startswith('J8')
count=0;skip=0;maxmom=0
with gzip.open(GP,'rt')as out:
 for j,src in enumerate(S['rows']):
  assert not src.get('vertical_slots')
  if all(w=='M'for w in src['word']):skip+=1;continue
  row=json.loads(next(out));assert row['source_graph']==j and row['coefficient']==src['coefficient']
  factors=[{'D':[],'V':[],'kind':w}for w in src['word']];bound=[];mom=[]
  for k,edge in enumerate(src['edges']):
   lab='e'+str(k);domain='base'if any(f>=0 and typ==1 for f,typ in edge)else'ambient';bound.append([lab,domain])
   for f,typ in edge:
    if f<0:mom.append(lab)
    else:factors[f]['D'if typ==1 else'V'].append(lab)
  scalar=[];matrix=[];degree=0
  for k,f in enumerate(factors):
   n=len(f['D']);degree+=n+{'M':0,'A':1,'B':2}[f['kind']]
   if f['kind']=='M':scalar.append({'template':f'form0:M:{n}:-:-','indices':f['D']+f['V'],'scope':'M'+str(k)})
   else:matrix.append({'table':f'{f["kind"]}:{n}','indices':f['D']+f['V'],'scope':'K'+str(len(matrix))})
  assert degree==8
  assert row['summed_indices']==bound and row['W']==mom and row['scalar_factors']==scalar and row['matrix_factors']==matrix
  assert row['cycle_table']==str(len(matrix))and row['cycle_table']in CT
  maxmom=max(maxmom,len(mom))
  occ=Counter(mom)
  for f in factors:occ.update(f['D']+f['V'])
  assert set(occ.values())<={2}
  for f in scalar:
   assert f['template']in templates and len(f['indices'])==len(templates[f['template']]['public_indices'])
  for f in matrix:
   assert f['table']in KT
  # Templates have one case for every compatible interface. Cases and slot
  # arities depend only on the table, so cache the check once per table/r.
  count+=1
 assert not out.read().strip()
assert count==89966 and skip==36452
for table,cases in KT.items():
 if table.startswith('M:'):continue
 for rs,cycles in CT.items():
  for cy in cycles:
   for interface in cy['interfaces']:
    if interface['case']not in cases:raise AssertionError((table,interface['case']))
    t=templates[cases[interface['case']]]
    n=len(t['derivative_slots'])+len(t['value_slots'])+len(interface['output_indices'])+len(interface['input_indices'])
    assert n==len(t['public_indices'])
# Dimension/rank cancellation is checked independently in sibling audit.
normalization='J8, constant single-bundle endomorphism gives trace(E^4); no factor16 in rows'
result={'passed':True,'scope':'Completed factored local ten-dimensional h-frame scalar expression of the specified squared-determinant Gaussian; not minimal-basis/E-frame/string-invariant proof',
 'explicit_templates':len(templates),'template_alternatives':branchcount,'scalar_nodes':len(N),
 'source_graphs':len(S['rows']),'exported_field_graphs':count,'M_only_cancelled_graphs':skip,
 'allowed_operations':sorted(ops),'physical_leaves':sorted(name for name in leaves if name in allowed),
 'fixed_numeric_leaves':sorted(name for name in leaves if name not in allowed),
 'all_template_roots_exist':True,'all_template_free_indices_closed_by_public_or_selected_local_scopes':True,
 'all_graph_references_and_arities_resolve':True,'all_written_rows_independently_match_source':True,
 'all_written_rows_weight_eight':True,'source_vertical_slots_all_empty':True,'max_momentum_slots':maxmom,
 'normalization':normalization,'frame':'h=e^(-phi/6)g_E, circle-anchor factors restored outside derivatives',
 'templates_sha256':sha(TP),'terms_sha256':sha(GP),'source_sha256':sha(SP),
 'limits':['No minimal basis reduction or full Einstein-frame expansion is asserted.','Finite Clifford/projector/state sums are explicit numeric contractions, not field-dependent traces.','Global fermion phase and supersymmetric/string-theory completion are outside the supplied squared determinant.'],
 'seconds':time.time()-t0}
Path('tmp/full_field_final_export_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items()if k not in('fixed_numeric_leaves',)},indent=2),flush=True)
