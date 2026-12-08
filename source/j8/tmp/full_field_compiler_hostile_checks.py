"""Independent structural audit of field-only composition and trace closure."""
from fractions import Fraction as F
from collections import Counter
from itertools import permutations
from math import factorial, comb
from pathlib import Path
import json,gzip
from full_field_polynomial_compile import graph_indices,graph_record,required_templates,template_key,compact_graph_record,cycle_tables,kernel_tables
from full_field_symbolic_kernels import BLOCKS

source=json.load(gzip.open('tmp/nonflat_winding_order8_partial.json.gz','rt'));rows=source['rows']
assert source['complete'] and source['normalization'].startswith('J8')
nonmetric=[];counts=Counter();maxmom=0
for j,row in enumerate(rows):
 fac,bound,mom=graph_indices(row)
 assert len(bound)==len({x for x,domain in bound})
 assert all(domain in ('base','ambient') for x,domain in bound)
 degree=sum(len(f['D'])+{'M':0,'A':1,'B':2}[f['kind']] for f in fac)
 assert degree==8,(j,degree)
 occ=Counter(mom)
 for f in fac:occ.update(f['D']+f['V'])
 assert set(occ)=={x for x,domain in bound}
 assert set(occ.values())<={2},(j,occ)
 for name,domain in bound:
  isder=any(name in f['D'] for f in fac)
  assert (domain=='base')==isder
 assert len(mom)%2==0
 maxmom=max(maxmom,len(mom))
 if any(f['kind']!='M' for f in fac):nonmetric.append(j)
 counts['all']+=1;counts['M_only']+=int(all(f['kind']=='M' for f in fac))
needs=required_templates(rows)
templates={template_key(*s):{'alternatives':[{}]}for s in needs}
# All graph routes can be determined before expensive scalar roots are built.
# Sample every field-word type and extremes of graph length.
samples={nonmetric[0],nonmetric[-1]};types={}
for j in nonmetric:
 k=tuple(rows[j]['word'])
 types.setdefault(k,j)
for j in list(types.values())[::max(1,len(types)//40)]:samples.add(j)
cycles=cycle_tables();ktables=kernel_tables({k:{"kind":k.split(":")[1],"derivative_order":int(k.split(":")[2])}for k in templates})
for j in sorted(samples):
 rec=graph_record(rows[j],j,templates)
 compact=compact_graph_record(rows[j],j)
 assert compact["coefficient"]==rec["coefficient"] and compact["summed_indices"]==rec["summed_indices"]
 assert compact["W"]==rec["fixed_momentum_tensor"]["indices"]
 exp=cycles[compact["cycle_table"]]
 assert len(exp)==len(rec["finite_state_choices"])
 for short,long in zip(exp,rec["finite_state_choices"]):
  assert short["coefficient"]==long["coefficient"] and short["spinor_factor"]==long["spinor_factor"]
  assert short["summed_tensor_indices"]==long["summed_tensor_indices"]
  for call,interface,want in zip(compact["matrix_factors"],short["interfaces"],long["factors"]):
   assert ktables[call["table"]][interface["case"]]==want["template"]
   assert call["indices"]+list(interface["output_indices"])+list(interface["input_indices"])==want["arguments"]
   assert call["scope"]==want["scope"]
 for choice in rec['finite_state_choices']:
  bound={i for i,domain in choice['summed_tensor_indices']};used=Counter()
  for proj in choice['projectors']:
   used.update(proj['left']+proj['right'])
   if proj['fixed_tensor']!='P_identity':
    assert F(*proj['normalization'])==F(1,factorial(len(proj['left'])))
  for call in choice['factors']:
   assert call['template'] in templates
   used.update(i for i in call['arguments'] if i in bound)
  assert set(used)==bound and set(used.values())<={2}
  assert choice['spinor_factor']==(32 if choice['block'] in ('VS','Q','D') else 1)
 # Scope names are unique for repeated insertions; their internals must be
 # alpha-renamed during evaluation even when template names agree.
 scopes=[c['scope'] for c in rec['scalar_factors']]
 assert len(scopes)==len(set(scopes))
 for choice in rec['finite_state_choices']:
  ss=[c['scope'] for c in choice['factors']]
  assert len(ss)==len(set(ss))
# Independent permutation formula for symmetric/antisymmetric projector rank.
proj=[]
for name,info in BLOCKS.items():
 for state in info['states']:
  p=state.arity
  if state.symmetry=='none':rank=F(11**p)
  else:
   rank=F(0)
   for pi in permutations(range(p)):
    seen=set();cycles=0
    for k in range(p):
     if k in seen:continue
     cycles+=1;t=k
     while t not in seen:seen.add(t);t=pi[t]
    sign=(-1)**sum(pi[a]>pi[b]for a in range(p)for b in range(a+1,p)) if state.symmetry=='antisymmetric'else 1
    rank+=F(sign*11**cycles,factorial(p))
  rank*=32 if state.spinor else 1
  assert rank==state.dimension(11)
  proj.append((name,state.name,str(rank),str(info['weight'])))
sdim=sum(info['weight']*sum(s.dimension(11)for s in info['states'])for info in BLOCKS.values())
assert sdim==0
const=[r for r in rows if r['word']==['B']*4 and not r['edges']]
assert len(const)==1 and const[0]['coefficient']==[1,1]
out={'source_complete':True,'source_rows':len(rows),'M_only_rows':counts['M_only'],
     'nonmetric_rows':len(nonmetric),'required_templates':len(needs),
     'all_graph_weights_are_eight':True,'all_graph_indices_have_two_incidents':True,
     'base_versus_ambient_domains_checked':True,'max_momentum_slots':maxmom,
     'sampled_full_state_compositions':len(samples),'compact_vs_expanded_state_compositions_equal':True,'projector_rank_checks':proj,
     'M_only_weighted_dimension':str(sdim),'normalization':'source constant-B^4 coefficient is1: J8, not16J8',
     'template_completeness_not_asserted_by_this_test':True}
Path('tmp/full_field_compiler_hostile_checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
