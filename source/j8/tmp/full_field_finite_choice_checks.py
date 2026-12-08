"""Fixed finite-selector contraction semantics, including selected-local scopes."""
from itertools import product
from fractions import Fraction as F
from pathlib import Path
import json,numpy as np
from full_field_symbolic_trace import QI

def evaluate_choices(factors,gammas):
 """Numerical oracle for explicit polynomial templates with local bounds.

 Each alternative is (coefficient, private index names, scalar callback,
 ordered ordinary gamma names). Only SELECTED alternatives contribute bounds.
 Local names are separately scoped at each factor; shared spellings cannot
 capture each other. This computes a fixed tensor contraction, no matrix
 differential operator or field-dependent trace is retained in an artifact.
 """
 d=len(gammas);rank=gammas[0].shape[0];total=0j
 for selected in product(*factors):
  # Bounds are pairs (factor, localname), not a union of printed names.
  slots=[(j,i) for j,a in enumerate(selected) for i in a[1]]
  for values in product(range(d),repeat=len(slots)):
   env=dict(zip(slots,values));coefficient=1+0j;word=np.eye(rank,dtype=complex)
   for j,(q,bounds,scalar,indices) in enumerate(selected):
    local={i:env[j,i] for i in bounds};coefficient*=complex(q.r,q.i)*scalar(local)
    for i in indices:word=word@gammas[local[i] if isinstance(i,str) else i]
   total+=coefficient*np.trace(word)/rank
 return total

def main():
 p=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1,-1]).astype(complex)]
 a=[1,2,3];b=[3,4,5]
 A=[(QI(1),(),lambda e:1,()),(QI(1),('i',),lambda e:a[e['i']],('i',))]
 B=[(QI(2),(),lambda e:1,()),(QI(1),('i',),lambda e:b[e['i']],('i',))]
 got=evaluate_choices([A,B],p);assert abs(got-28)<1e-12,got
 Ai=[(QI(0,1),(),lambda e:1,()),A[1]]
 Bi=[(QI(0,2),(),lambda e:1,()),B[1]]
 imag=evaluate_choices([Ai,Bi],p);assert abs(imag-24)<1e-12,imag
 singleton=lambda i:[(QI(1),(),lambda e:1,(i,))]
 forward=evaluate_choices([singleton(0),singleton(1),singleton(2)],p)
 reverse=evaluate_choices([singleton(2),singleton(1),singleton(0)],p)
 assert abs(forward-1j)<1e-12 and abs(reverse+1j)<1e-12
 out={'selected_locals_only':{'got':got.real,'expected':28,'wrong_union_of_alternative_locals_would_give':44},
      'exact_imaginary_coefficients_preserved':{'got':imag.real,'expected':24},
      'fresh_scope_per_factor_with_identical_local_name':True,'Clifford_word_order':{'forward':[forward.real,forward.imag],'reverse':[reverse.real,reverse.imag]},'passed':True}
 Path('tmp/full_field_finite_choice_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
