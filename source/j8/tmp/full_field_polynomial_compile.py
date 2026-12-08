"""Finite factored covariant field-polynomial compiler, without a heat operation.

All coefficient definitions are explicit scalar-field DAG roots and finite
Clifford-slot alternatives. A graph record invokes those polynomial templates
by capture-avoiding index substitution. No M,a,b function, matrix trace or
coordinate differentiation occurs in a COMPLETED exported polynomial.

Until all required template roots exist, a checkpoint is explicitly PARTIAL.
"""
from __future__ import annotations
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import gzip,json,pickle,time,hashlib,argparse
from full_field_coefficient_kernels import CoefficientKernels
from full_field_geometry_dag import Geometry
from full_field_symbolic_kernels import BLOCKS

WEIGHTS={'R_h':2,'F2_h':1,'H3_h':1,'F2_KK':1,'H3_KK':1,'F4_h':1,'s':0}
FIXED={'delta','delta10','delta11','H','N','epsilon10','epsilon11','W'}

def scalar_weights(dag,root,memo=None):
 """Engineering weights of every nonzero monomial in a scalar DAG."""
 memo={} if memo is None else memo
 if root in memo:return memo[root]
 x=dag.nodes[root];op=x[0]
 if op=='q':w=frozenset() if not x[1] else frozenset({0})
 elif op=='atom':
  name=x[1]
  if name in WEIGHTS:w=frozenset({WEIGHTS[name]+len(x[3])})
  elif name in FIXED or name.startswith(('P_','P10_','C10','C_alt_')):w=frozenset({0})
  else:raise AssertionError(('unknown/nonfield leaf',name))
 elif op=='sum':w=scalar_weights(dag,x[2],memo)
 elif op=='add':w=frozenset().union(*(scalar_weights(dag,k,memo) for k in x[1]))
 elif op=='mul':
  w={0}
  for k in x[1]:w={a+b for a in w for b in scalar_weights(dag,k,memo)}
  w=frozenset(w)
 else:raise AssertionError(('coordinate/unknown node remains',op))
 memo[root]=w;return w

def template_key(block,kind,n,out=None,inn=None):
 return ':'.join((block,kind,str(n),out.name if out else '-',inn.name if inn else '-'))

class Compiler:
 def __init__(self,order=8):
  self.geometry=Geometry(order);self.kernels={};self.templates={};self.completed=[]
 def kernel(self,block):
  if block not in self.kernels:self.kernels[block]=CoefficientKernels(block,self.geometry,fixed_jets=True)
  return self.kernels[block]
 def template(self,block,kind,n,out=None,inn=None):
  key=template_key(block,kind,n,out,inn)
  if key in self.templates:return key
  K=self.kernel(block);D=tuple('d'+str(i) for i in range(n));V=tuple('v'+str(i) for i in range(2 if kind=='M' else 1 if kind=='A' else 0))
  O=tuple('o'+str(i) for i in range(out.arity)) if out else ()
  I=tuple('i'+str(i) for i in range(inn.arity)) if inn else ()
  # A/B polynomial is shared over derivative orders. Its internal names are
  # bound inside the template or at its numerical-Clifford choice closure.
  prefix=block+'_'+kind+'_'+(out.name if out else '')+'_'+(inn.name if inn else '')+'_'
  branches=K.J(kind,D,V,out,inn,O,I,prefix)
  expected=n+{'M':0,'A':1,'B':2}[kind];public=set(D+V+O+I)
  rows=[]
  for b in branches:
   weight=scalar_weights(self.geometry.d,b.scalar_expression)
   assert weight in (frozenset(),frozenset({expected})),(key,weight,expected)
   clifford={i for group in b.numeric_C_slots for i in (group if isinstance(group,tuple) else (group,))}
   local=sorted((self.geometry.d.free_indices(b.scalar_expression)|clifford)-public)
   rows.append({'coefficient':b.coefficient.json(),'scalar_root':b.scalar_expression,
                'numeric_C_slots':b.numeric_C_slots,'shared_clifford_bound':local})
  self.templates[key]={'key':key,'public_indices':D+V+O+I,'derivative_slots':D,'value_slots':V,
    'output_slots':O,'input_slots':I,'block':block,'kind':kind,'derivative_order':n,
    'engineering_weight':expected,'alternatives':rows,'fully_substituted_field_polynomial':True}
  self.completed.append(key);return key
 def clear_construction_caches(self):
  self.geometry._method_cache.clear()
  for name in ('ids','_diff','_zero','_free','_counts','_split','_degree','_tensor'):
   if hasattr(self.geometry.d,name):getattr(self.geometry.d,name).clear()
  for name in ('projector_polynomial','raw_V','omega','B_coordinate','coordinate_A','coordinate_B'):
   fn=getattr(CoefficientKernels,name)
   if hasattr(fn,'cache_clear'):fn.cache_clear()
 def compact(self):
  """Retain exactly completed scalar-field roots; discard construction jets."""
  d=self.geometry.d;oldzero=d.zero;oldone=d.one;serial=d.serial;before=len(d.nodes)
  self.clear_construction_caches()
  order=sorted(d.reachable(self.roots()+[oldzero,oldone]));mp={x:i for i,x in enumerate(order)};new=[]
  for x in order:
   row=d.nodes[x]
   if row[0] in ('add','mul'):new.append((row[0],tuple(mp[y] for y in row[1])))
   elif row[0]=='sum':new.append(('sum',row[1],mp[row[2]]))
   else:new.append(row)
  d.nodes=new;d.ids={row:i for i,row in enumerate(new)};d.zero=mp[oldzero];d.one=mp[oldone];d.serial=serial
  self.geometry.Z=(d.zero,)*(self.geometry.order+1);self.kernels={}
  for t in self.templates.values():
   for b in t['alternatives']:b['scalar_root']=mp[b['scalar_root']]
  return {'before_nodes':before,'after_nodes':len(new),'templates':len(self.templates)}
 def checkpoint(self,path):
  path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
  with gzip.open(tmp,'wb',compresslevel=3) as f:pickle.dump(self,f,pickle.HIGHEST_PROTOCOL)
  tmp.replace(path)
 def roots(self):return [b['scalar_root'] for t in self.templates.values() for b in t['alternatives']]
 def export_templates(self):
  # The atomic complete checkpoint is already on disk. Drop construction-only
  # caches before allocating the reachable field-only export.
  self.clear_construction_caches()
  data=self.geometry.d.export(self.roots());old=sorted(self.geometry.d.reachable(self.roots()));mp={x:i for i,x in enumerate(old)}
  # Older in-run checkpoints used _h aliases for these normalized KK inputs.
  # Canonicalize that source-only naming once, before the physical export.
  data['nodes']=[(['atom',{'F2_h':'F2_KK','H3_h':'H3_KK'}.get(row[1],row[1]),*row[2:]] if row[0]=='atom' else row) for row in data['nodes']]
  data,hmap=normalize_hframe(data)
  mp={k:hmap[v] for k,v in mp.items()}
  rows=[]
  for t in self.templates.values():
   tt=dict(t);tt['alternatives']=[dict(b,scalar_root=mp[b['scalar_root']]) for b in t['alternatives']];rows.append(tt)
  return {'schema':'explicit_covariant_field_templates_v1','scalar_dag':data,'templates':rows,
   'template_call_semantics':'Capture-avoiding simultaneous substitution of public_indices; every lexical binder and shared_clifford_bound is renamed freshly for each call. This invokes the displayed finite polynomial, not an unknown coefficient function.',
   'finite_clifford_semantics':'Select one displayed alternative per factor, multiply its exact Gaussian rational coefficient and scalar_root, concatenate numeric_C_slots in word order, contract with 32 C_alt. For each selected tuple of alternatives, only the selected shared_clifford_bound indices are literally summed around the scalar product and C tensor; unselected alternatives introduce no bound indices. C_alt is the explicit normalized numerical Clifford trace tensor.'}

def normalize_hframe(data):
 """Apply the constant-circle normalization exactly, outside derivatives."""
 if data.get('schema')!='scalar_field_dag_v1':raise ValueError('h-frame normalization requires raw KK geometry and may only run once')
 nodes=[];intern={};mapping={}
 def add(row):
  key=json.dumps(row,separators=(',',':'))
  if key not in intern:intern[key]=len(nodes);nodes.append(row)
  return intern[key]
 phi=add(['atom','phi',[],[]]);rho=add(['exp',[2,3],phi]);invrho=add(['exp',[-2,3],phi]);two3=add(['q',2,3])
 for j,row in enumerate(data['nodes']):
  op=row[0]
  if op in ('add','mul'):new=[op,[mapping[k] for k in row[1]]]
  elif op=='sum':new=['sum',row[1],mapping[row[2]]]
  elif op=='atom':
   name,I,D=row[1:]
   if name=='F2_KK':
    new=['mul',[rho,add(['atom','F2_h',I,D])]]
   elif name=='H3_KK':
    new=['mul',[invrho,add(['atom','H3_h',I,D])]]
   elif name=='s':new=['mul',[two3,add(['atom','phi',I,D])]]
   else:new=row
  else:new=row
  mapping[j]=add(new)
 out=dict(data);out['nodes']=nodes;out['roots']=[mapping[x] for x in data['roots']]
 out['schema']='scalar_hframe_field_dag_v2';out['circle_normalization']='At each point zprime=rho0*z. F2_KK=rho0 F2_h and H3_KK=rho0^-1 H3_h, with rho0 factors OUTSIDE every displayed covariant derivative. rho0=exp(2phi/3).'
 return out,mapping

def graph_indices(row):
 """Assign one actual contraction label to each graph edge."""
 factors=[{'kind':k,'D':[],'V':[]} for k in row['word']];bound=[];moment=[]
 for j,edge in enumerate(row['edges']):
  label='e'+str(j);domain='base' if any(a>=0 and s==1 for a,s in edge) else 'ambient'
  bound.append((label,domain))
  for a,s in edge:
   if a<0:moment.append(label)
   else:factors[a]['D' if s else 'V'].append(label)
 for j,f in enumerate(factors):
  assert len(f['V'])=={'M':2,'A':1,'B':0}[f['kind']],(j,f)
 return factors,bound,moment

def graph_record(row,index,templates):
 """Fully explicit finite state choices, each with tensor projectors."""
 fac,bound,moment=graph_indices(row);matrix=[j for j,f in enumerate(fac) if f['kind']!='M'];r=len(matrix)
 assert r,'M-only graphs cancel in the full ghost-weighted supertrace'
 scalars=[]
 for j,f in enumerate(fac):
  if f['kind']=='M':scalars.append({'template':template_key('form0','M',len(f['D'])),'arguments':f['D']+f['V'],'scope':'M'+str(j)})
 choices=[]
 for block,info in BLOCKS.items():
  for cycle in product(info['states'],repeat=r):
   calls=[];projectors=[];tensor_bound=[];valid=True
   L=[tuple('s'+str(j)+'L'+str(k) for k in range(st.arity)) for j,st in enumerate(cycle)]
   R=[tuple('s'+str(j)+'R'+str(k) for k in range(st.arity)) for j,st in enumerate(cycle)]
   for j,st in enumerate(cycle):
    tensor_bound.extend((a,'ambient') for a in L[j]+R[j])
    projectors.append({'state':st.name,'left':L[j],'right':R[j],
      'fixed_tensor':'P_sym' if st.symmetry=='symmetric' else 'P_alt' if st.symmetry=='antisymmetric' else 'P_identity',
      'normalization':[1,__import__('math').factorial(st.arity)] if st.symmetry!='none' else [1,1]})
    f=fac[matrix[j]];inn=cycle[(j+1)%r];key=template_key(block,f['kind'],len(f['D']),st,inn)
    if key not in templates:raise KeyError('missing explicit polynomial template '+key)
    if not templates[key]['alternatives']:valid=False;break
    calls.append({'template':key,'arguments':f['D']+f['V']+list(R[j])+list(L[(j+1)%r]),'scope':'K'+str(j)})
   if valid:choices.append({'block':block,'coefficient':[info['weight'].numerator,info['weight'].denominator],
      'summed_tensor_indices':tensor_bound,'projectors':projectors,'factors':calls,
      'spinor_factor':32 if cycle[0].spinor else 1,
      'numeric_closure':'C_alt_concatenate_selected_groups' if cycle[0].spinor else 'ordinary_scalar_product'})
 return {'coefficient':row['coefficient'],'summed_indices':bound,'fixed_momentum_tensor':{'tensor':'W','indices':moment},
  'scalar_factors':scalars,'finite_state_choices':choices,'source_graph':index}

def cycle_tables(max_length=8):
 """Numerical finite component cycles, shared by all coefficient graphs."""
 tables={}
 for r in range(1,max_length+1):
  entries=[]
  for block,info in BLOCKS.items():
   for cycle in product(info['states'],repeat=r):
    L=[tuple('s'+str(j)+'L'+str(k) for k in range(st.arity)) for j,st in enumerate(cycle)]
    R=[tuple('s'+str(j)+'R'+str(k) for k in range(st.arity)) for j,st in enumerate(cycle)]
    proj=[];interfaces=[];bound=[]
    for j,st in enumerate(cycle):
     bound.extend((a,'ambient') for a in L[j]+R[j])
     proj.append({'arity':st.arity,'symmetry':st.symmetry,'left':L[j],'right':R[j]})
     interfaces.append({'case':block+':'+st.name+':'+cycle[(j+1)%r].name,'output_indices':R[j],'input_indices':L[(j+1)%r]})
    entries.append({'coefficient':[info['weight'].numerator,info['weight'].denominator],
       'summed_tensor_indices':bound,'projectors':proj,'interfaces':interfaces,
       'spinor_factor':32 if cycle[0].spinor else 1,
       'numerical_closure':'C_alt_of_concatenated_selected_groups' if cycle[0].spinor else 'scalar_product'})
  tables[str(r)]=entries
 return tables

def kernel_tables(templates):
 tables={}
 for key,t in templates.items():
  table=t['kind']+':'+str(t['derivative_order']);parts=key.split(':')
  case=parts[0]+':'+parts[3]+':'+parts[4]
  tables.setdefault(table,{})[case]=key
 return tables

def compact_graph_record(row,index):
 fac,bound,moment=graph_indices(row);matrix=[];scalar=[]
 for j,f in enumerate(fac):
  if f['kind']=='M':scalar.append({'template':template_key('form0','M',len(f['D'])),
      'indices':f['D']+f['V'],'scope':'M'+str(j)})
  else:matrix.append({'table':f['kind']+':'+str(len(f['D'])),'indices':f['D']+f['V'],'scope':'K'+str(len(matrix))})
 assert matrix
 return {'coefficient':row['coefficient'],'summed_indices':bound,'W':moment,
      'scalar_factors':scalar,'matrix_factors':matrix,'cycle_table':str(len(matrix)),'source_graph':index}

def required_templates(rows):
 needs=set()
 for row in rows:
  for f in graph_indices(row)[0]:needs.add((f['kind'],len(f['D'])))
 specs=[]
 for kind,n in sorted(needs):
  if kind=='M':specs.append(('form0',kind,n,None,None));continue
  for block,info in BLOCKS.items():
   for out,inn in product(info['states'],repeat=2):specs.append((block,kind,n,out,inn))
 return specs

def compile_main():
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--limit',type=int);ap.add_argument('--templates-only',action='store_true');ap.add_argument('--block');ap.add_argument('--kind');ap.add_argument('--nmax',type=int,default=8)
 ap.add_argument('--prefix',default='tmp/full_field_polynomial');args=ap.parse_args();prefix=Path(args.prefix)
 source=json.load(gzip.open('tmp/nonflat_winding_order8_partial.json.gz','rt'));rows=source['rows'];specs=required_templates(rows)
 selected=[s for s in specs if (not args.block or s[0]==args.block) and (not args.kind or s[1]==args.kind) and s[2]<=args.nmax]
 checkpoint=Path(str(prefix)+'_checkpoint.pkl.gz');c=pickle.load(gzip.open(checkpoint,'rb')) if args.resume and checkpoint.exists() else Compiler()
 if not hasattr(c.geometry,'_method_cache'):c.geometry._method_cache={}
 for attr in ('_counts','_split','_degree','_tensor'):
  if not hasattr(c.geometry.d,attr):setattr(c.geometry.d,attr,{})
 if c.templates:
  print(json.dumps({'compaction':c.compact()}),flush=True);c.checkpoint(checkpoint)
 done=0
 for spec in selected:
  key=template_key(*spec)
  if key in c.templates:continue
  start=time.time();c.template(*spec);done+=1
  if done%10==0:
   print(json.dumps({'compaction':c.compact()}),flush=True);c.checkpoint(checkpoint)
  report={'key':key,'seconds':time.time()-start,'nodes':len(c.geometry.d.nodes),'templates':len(c.templates),'required':len(specs),'complete':False}
  Path(str(prefix)+'_progress.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
  if args.limit and done>=args.limit:break
 print(json.dumps({'compaction':c.compact()}),flush=True);c.checkpoint(checkpoint)
 complete=all(template_key(*s) in c.templates for s in specs)
 out=c.export_templates();out['kernel_tables']=kernel_tables(c.templates);out['cycle_tables']=cycle_tables();out.update(complete=complete,required_template_count=len(specs),completed_template_count=len(c.templates),
   scope=('Complete explicit h-frame field-polynomial templates; accompanying 89966-graph composition is complete' if not args.templates_only else 'Complete explicit h-frame field-polynomial templates; coefficient graph writing omitted by templates-only option') if complete else 'PARTIAL explicit field-polynomial templates; missing templates remain')
 with gzip.open(str(prefix)+'_templates.json.gz','wt',compresslevel=6) as f:json.dump(out,f,separators=(',',':'))
 print(json.dumps({'complete_templates':complete,'completed':len(c.templates),'required':len(specs)}),flush=True)
 if complete and not args.templates_only:
  total=0
  with gzip.open(str(prefix)+'_terms.jsonl.gz','wt',compresslevel=6) as f:
   for j,row in enumerate(rows):
    if all(k=='M' for k in row['word']):continue
    f.write(json.dumps(compact_graph_record(row,j),separators=(',',':'))+'\n');total+=1
  print(json.dumps({'completed_graphs':total}),flush=True)
if __name__=='__main__':compile_main()
