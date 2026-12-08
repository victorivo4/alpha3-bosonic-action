from pathlib import Path
import json,hashlib

def make():
 validation=json.loads(Path('tmp/full_field_polynomial_validation.json').read_text())
 files=[
  'full_field_polynomial_templates.json.gz','full_field_polynomial_terms.jsonl.gz',
  'full_field_polynomial_compile.py','full_field_polynomial_validate.py','full_field_coefficient_kernels.py',
  'full_field_polynomial_format.md','full_field_geometry_dag.py','general_curvature_jets.py',
  'full_field_symbolic_kernels.py','full_field_symbolic_trace.py',
  'full_field_fixed_10d.py','full_field_fixed_10d_dag.py',
  'full_field_coefficient_kernels_checks.py','full_field_coefficient_kernels_checks.json',
  'full_field_coefficient_q_mixed_check.py','full_field_coefficient_q_mixed_check.json',
  'full_field_coefficient_q_fixed_jet_check.json',
  'full_field_identity_trace_checks.py','full_field_identity_trace_checks.json',
  'full_field_finite_choice_checks.py','full_field_finite_choice_checks.json',
  'full_field_hframe_export_checks.py','full_field_hframe_export_checks.json',
  'full_field_compaction_check.py','full_field_compaction_check.json',
  'full_field_polynomial_validation.json','full_field_coefficient_b_mixed_check.py',
  'full_field_coefficient_b_mixed_check.json',
  'full_field_compiler_hostile_checks.py','full_field_compiler_hostile_checks.json',
  'nonflat_winding_order8_partial.json.gz']
 out={'scope':'Complete explicit covariant h-frame order-eight field polynomial of the one-loop determinant on a circle, summed over the nonzero windings.',
  'mathematical_field_polynomial_complete':True,
  'normalization':'J8; P8=16*J8 is a separate convention change, not applied to coefficient rows',
  'physical_fields':['h_ij','phi','F2_h','H3_h','F4_h'],
  'geometry':'ds11^2=h+rho^2(dz+C1)^2; rho=exp(2phi/3); derivatives are ordered h-covariant derivatives',
  'density_factor':'sqrt(det h)*rho^(-2)',
  'fixed_tensor_basis':'Explicit numerical delta/epsilon, horizontal/vertical H,N, P_n symmetrizers, W momentum tensor and C_alt Clifford tensors. Auxiliary11D fixed indices can be split into ten horizontal values and one vertical value; all physical field leaves are10D.',
  'source_rows':validation['source_rows'],'retained_coefficient_graphs':validation['fully_covered_nontrivial_rows'],
  'cancelled_identity_graphs':validation['all_scalar_M_rows_cancelled_by_weighted_identity'],
  'explicit_field_templates':validation['explicit_field_templates'],'scalar_field_DAG_nodes':validation['scalar_nodes'],
  'full_coverage_and_structural_validation':validation,
  'files':{}}
 for name in files:
  p=Path('tmp')/name
  if p.exists():out['files'][name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 Path('tmp/full_field_polynomial_manifest.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:out[k] for k in ('mathematical_field_polynomial_complete','retained_coefficient_graphs','explicit_field_templates','scalar_field_DAG_nodes')}))
if __name__=='__main__':make()
