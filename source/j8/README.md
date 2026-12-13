# J8: the eleven-dimensional one-loop density from which the IIA action is written

J8 is the order-eight local density given by the one-loop determinant of eleven-dimensional supergravity on a circle,
summed over the nonzero windings, in a general background with all fluxes, written in ten-dimensional fields:

    Delta S8 = zeta(3) alpha'^3 / [384 (2 kappa_10^2)] Int d^10x sqrt|h| rho^-2 J8,
    h = e^{-2 phi/3} g_str,   rho = e^{2 phi/3},   H3 = dB2,  F2 = dC1,  F4 = dC3 + B2 ^ F2

(P8 = 16 J8 is the same density in the normalisation with prefactor 1/6144). The IIA tables `action/iia/c7` are J8
written exactly in a basis of local terms: every C7 value is a value of J8. Conventions: `conventions/CONVENTIONS.md`.

* **The data** are the pair `tmp/full_field_polynomial_templates.json.gz` (173 field-polynomial templates, 854
  alternatives) and `tmp/full_field_polynomial_terms.jsonl.gz` (89,966 field graphs with exact rational
  coefficients). Format: `tmp/full_field_polynomial_format.md`. `READABLE_FIRST_THREE_TERMS.jsonl` shows three terms
  as a sample.
* **The programs** in `tmp/` (`*.py`) build the density from the one-loop operators (boson and fermion Hessians, ghost
  blocks, curvature and Kaluza-Klein jets, conformal conversion) and check it; their stored outputs are the
  `*.json` files next to them. `tmp/full_field_final_export_audit.json` is the all-entry check of the exported data.
* **Integrity.** `MANIFEST.json` records the computation of 24 Oct 2026 (its header and the audit block of the
  exported data) and the sha256 of the 77 files in this folder that belong to it (the data, the stage programs and
  their outputs; the eight programs `tmp/abjm_direct_*.py`, `tmp/base_rnc_*.py`, `tmp/full_covariant_*_hessian.py`,
  `tmp/general_curvature_jets.py` and `tmp/kk_matrix_symbol_jets.py`, and the three files at the top of the folder,
  are not in it). It was last updated on 8 Dec 2026:
  the entries of the computation's working notes, which are not part of this release, were removed; two descriptive
  `scope` strings were reworded; and the checksums of the files edited for that (`tmp/full_field_polynomial_manifest.json`
  and `.py`, and the stage manifests `tmp/*_manifest.json`, from which the same notes were removed) were updated. The
  stage manifests in `tmp/` record each stage of the computation when it was run; a few files were updated after
  their stage, and their current sums are those in `MANIFEST.json`. Check (it reports missing files as well as
  mismatches, and fails if there is any):

      python3 -c "import json,hashlib,os,sys; d=json.load(open('MANIFEST.json')); bad=[f['path'] for f in d['files'] if not os.path.exists(f['path']) or hashlib.sha256(open(f['path'],'rb').read()).hexdigest()!=f['sha256']]; print(bad or 'all %d files present and matching' % len(d['files'])); sys.exit(1 if bad else 0)"

The templates file is stored here as one file (13.7 MB), as the manifest names it.
