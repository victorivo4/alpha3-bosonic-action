"""Exact radial-geodesic geometry through degree eight.

No heat coefficients are evaluated here. The output supplies the nonlinear
geometric vertices that a general curved heat calculation must retain.
K_r=(nabla_x^r R)(.,x,.,x)/r! has coordinate degree r+2.
"""
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
import json
from math import factorial

ORDER=8

def clean(a): return {w:c for w,c in a.items() if c}
def add(*args):
 d=defaultdict(F)
 for a in args:
  for w,c in a.items():d[w]+=c
 return clean(d)
def scale(a,q):return clean({w:c*q for w,c in a.items()})
def deg(w):return sum(r+2 for r in w)
def mul(a,b):
 d=defaultdict(F)
 for u,x in a.items():
  for v,y in b.items():
   if deg(u+v)<=ORDER:d[u+v]+=x*y
 return clean(d)
def transpose(a):return clean({w[::-1]:c for w,c in a.items()})
def cyclic(a):
 d=defaultdict(F)
 for w,c in a.items():
  v=min(w[i:]+w[:i] for i in range(len(w))) if w else w
  d[v]+=c
 return clean(d)
def inverse(a):
 # a=I+b, with b positive degree.
 b=add(a,{():F(-1)});d={():F(1)};power={():F(1)}
 for k in range(1,ORDER//2+1):
  power=mul(power,b);d=add(d,scale(power,F((-1)**k)))
 return d
def logdet(a):
 b=add(a,{():F(-1)});d={};power={():F(1)}
 for k in range(1,ORDER//2+1):
  power=mul(power,b);d=add(d,scale(power,F((-1)**(k+1),k)))
 return cyclic(d)

e_parts={0:{():F(1)},1:{}}
for n in range(2,ORDER+1):
 total={}
 for r in range(n-1):
  total=add(total,mul({(r,):F(1)},e_parts[n-r-2]))
 e_parts[n]=scale(total,-F(1,n*(n+1)))
e=add(*e_parts.values())
ei=inverse(e)
g=mul(transpose(e),e)
gi=mul(ei,transpose(ei))
l=logdet(e)

def encode(a):
 return [{'word':list(w),'degree':deg(w),'coefficient':[c.numerator,c.denominator]} for w,c in sorted(a.items(),key=lambda wc:(deg(wc[0]),wc[0]))]

def nc_string(a,trace=False):
 terms=[]
 for w,c in sorted(a.items(),key=lambda wc:(deg(wc[0]),wc[0])):
  factors=' '.join('K_'+str(r) for r in w) or 'I'
  if trace:factors='tr('+factors+')'
  terms.append(str(c)+' '+factors)
 return ' + '.join(terms)

def connection_rows():
 rows=[]
 for r in range(7):
  for w,c in e.items():
   degree=r+1+deg(w)
   if degree<=7:
    q=c/F(degree+1)
    rows.append({'curvature_derivative_order':r,'coframe_word':list(w),'degree':degree,'coefficient':[q.numerator,q.denominator]})
 return sorted(rows,key=lambda row:(row['degree'],row['curvature_derivative_order'],row['coframe_word']))

def verify():
 assert mul(e,ei)=={():F(1)}
 assert mul(g,gi)=={():F(1)}
 assert transpose(g)==g
 assert transpose(gi)==gi
 # Covariantly constant sectional curvature: K0=k P, P^2=r²P;
 # on every transverse eigenline e=sin(sqrt(k)r)/(sqrt(k)r).
 for n in range(1,ORDER//2+1):
  w=(0,)*n
  assert e.get(w,F(0)) == F((-1)**n,factorial(2*n+1))
 # The metric is the square of that S, so these checks cover all R powers.
 expected=[F(1),-F(1,3),F(2,45),-F(1,315),F(2,14175)]
 for n,c in enumerate(expected):assert g.get((0,)*n,F(0))==c
 # Test all word coefficients in the exact Jacobi identity.
 for n in range(2,ORDER+1):
  rhs={}
  for r in range(n-1):rhs=add(rhs,mul({(r,):F(1)},e_parts[n-r-2]))
  assert add(scale(e_parts[n],F(n*(n+1))),rhs)=={}
 # Independent closed word formula, equivalent to the nested Jacobi integrals.
 from itertools import product
 for length in range(1,ORDER//2+1):
  for w in product(range(ORDER-1),repeat=length):
   if deg(w)>ORDER:continue
   expected=F((-1)**length)
   for i in range(length):
    tail=deg(w[i:]);expected/=tail*(tail+1)
   assert e[w]==expected
 # Full constant-sectional-curvature spin connection expansion.
 for j in range(4):
  row=[v for v in connection_rows() if v['curvature_derivative_order']==0 and v['coframe_word']==[0]*j][0]
  assert F(*row['coefficient'])==F((-1)**j,factorial(2*j+2))
 # First known RNC metric terms, allowing noncommuting derivative jets.
 assert {w:c for w,c in g.items() if deg(w)<=4}=={():F(1),(0,):-F(1,3),(1,):-F(1,6),(2,):-F(1,10),(0,0):F(2,45)}
 return {'jacobi_identity':True,'inverse_metric_identity':True,'transpose_symmetry':True,'all_sectional_curvature_powers_through_R4':True,'closed_word_formula_all_33_curvature_words':True,'sectional_spin_connection_through_R4':True,'standard_RNC_first_four_degrees':True}

if __name__=='__main__':
 data={'scope':'Universal radial-geodesic coframe, metric, inverse and measure polynomials through coordinate degree eight; actual covariant curvature jets, no assumption of commuting curvature matrices. Not an evaluated heat kernel or effective action.',
       'definitions':{'K_r':'K_r^a_b=(x.e)^r nabla_(e1...er) R^a_c b_d x^c x^d/r! in the radially parallel frame; degree r+2',
                      'coframe':'e=I+sum e_n, with e_n=-sum_(r=0..n-2) K_r e_(n-r-2)/(n(n+1))',
                      'metric':'g=e^T e','inverse_metric':'g^-1=e^-1 e^-T','log_volume':'log sqrt(det g)=tr log e'},
       'order':ORDER,'coframe':encode(e),'inverse_coframe':encode(ei),'metric':encode(g),'inverse_metric':encode(gi),'log_volume':encode(l),'bundle_connection':connection_rows(),'checks':verify()}
 Path('tmp/general_curvature_jets.json').write_text(json.dumps(data,indent=2)+'\n')
 print(json.dumps({'counts':{k:len(data[k]) for k in ['coframe','inverse_coframe','metric','inverse_metric','log_volume']},'checks':data['checks']},indent=2))
 for name,a in [('coframe',e),('inverse_metric',gi),('log_volume',l)]:
  print(name)
  for n in range(2,ORDER+1):print(n,nc_string({w:c for w,c in a.items() if deg(w)==n},name=='log_volume'))
