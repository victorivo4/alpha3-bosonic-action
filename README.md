# alpha3-bosonic-action

Companion material for the paper *Completing the Leading Stringy Corrections to Type II Supergravity*, by Aidan
Herderschee, Victor Ivo, Henry W. Lin and Yifan Wang, [arXiv:2612.25096](https://arxiv.org/abs/2612.25096), on the complete tree-level bosonic alpha'^3 action of type
II string theory:
both actions as exact machine-readable tables, the evaluators that compute them on any background, the comparison of
the two independent determinations of the IIB action, the comparison of the IIA action with the IIA string amplitudes
at 4 to 8 points, and scripts and stored results that reproduce the paper's results for ABJM on S^3, the ABJM and AdS5
black branes, the black D0 brane, the AdS5 vacua, N=2* super Yang-Mills on S^4 (order m^6) and thermal BMN (order mu^2).

## The results

* **Type IIA, 1 to 8 fields.** The action is obtained from the one-loop determinant of eleven-dimensional supergravity
  on a circle (the sum over nonzero windings), computed in a general background with all fluxes (the density J8,
  `source/j8/`), and written exactly in two complete forms: **C7** (off shell, a complete basis of 450,567 local terms, every coefficient listed, 422,771 of them nonzero) and **C10** (a complete minimal
  on-shell basis of 108,855 terms, every coefficient listed, 105,559 of them nonzero). Every C7 value equals the J8 density.
  Both forms are written with the metric h = e^{-2 phi/3} g_str = e^{-phi/6} g_E, the ten-dimensional part of the
  eleven-dimensional metric: curvatures, covariant derivatives and index contractions are those of h, not of the
  Einstein-frame or string-frame metric (see `action/iia/README.md`).
* **Type IIB, 4 to 8 fields, determined by two independent methods, which agree.** The fields are the Einstein-frame
  curvature h, the axio-dilaton gradient P, the complex three-form G, their conjugates Pb and Gb, and the self-dual
  five-form F5 (`conventions/CONVENTIONS.md` §3.1). A *sector* is a set of fields with their multiplicities (for example
  hhhh, four gravitons); a *class* is a sector together with its conjugate under P <-> Pb, G <-> Gb, which has the same
  coefficients up to complex conjugation.
  1. *T-duality from the IIA action.* The T-duality equations (16 x the T-dualised IIA amplitude minus the exchange
     diagrams of the lower-field IIB terms) are imposed at 4 to 8 fields, one equation ("row") per choice of momenta and
     polarisations, on rows that together see every independent on-shell
     direction (the number of directions is counted by group theory, `action/basis/`). The complete set of these
     equations, 4 to 8 fields, has a unique solution: the IIB coefficients.
  2. *Scattering amplitudes.* The coefficients fixed directly by the IIB tree-level scattering amplitudes, which also
     give a unique solution.

  The two solutions agree in every class, 4 to 8 fields; no difference was found (`checks/README.md`). 164 classes
  were compared term by term as exact rationals and 170 through the uniqueness of the solution (rows computed in exact
  modular arithmetic at 4-6 fields, over Q at 7 fields), and 33 eight-field classes in exact modular arithmetic; 29 classes are zero in both. The coefficient of the Lovelock density (the four-Riemann part of
  eps10 eps10 R^4), which has no four-point amplitude, is fixed by the five-field equations, and agrees
  (`checks/lovelock_five_graviton/`); the five-graviton string amplitude confirms it directly
  (`checks/five_graviton_string_amplitude/`).

| folder | what |
|---|---|
| `conventions/` | `CONVENTIONS.md`: fields, normalisations, signs, epsilon, frames, and translations from other conventions. Read this first. |
| `amplitudes/` | the generator of the tree-level type IIA and IIB closed-string amplitudes at order zeta(3), 4-8 points, all bosonic states (Appendix B of the paper): KLT double copy of SYM amplitudes with the zeta(3) disk matrix; the string side of `checks/iia_string_amplitudes/` |
| `action/iia/` | the IIA action, exact rationals, one file per sector: **C10** and **C7** (`action/iia/FORMAT.md`) |
| `action/iib/` | the IIB action, 4-8 fields, scheme U: 656 sector files, 266,301 terms, exact rationals, plus the F5^8 part of W(C,T), the Weyl^4 invariant with the five-form tensor T added to the Weyl tensor C (`action/iib/FORMAT.md`, `conventions/CONVENTIONS.md` §3.6); at 7-8 fields every basis coefficient is listed, zeros included (F5^8 aside: a term list plus the F5^8 part of W(C,T)), those equal to 0 that the sector files do not list being in `action/iib/zero_terms/` (407 coefficients) |
| `action/pdf/` | both actions printed term by term, every nonzero coefficient, as PDFs to read (IIA in both forms; IIB in four files by number of fields) |
| `action/basis/` | the minimal on-shell basis of the IIB action: the number of independent terms of every class (group-theory count) and the classes with no term, with reasons |
| `checks/` | the agreement of the two IIB determinations, per number of fields and per class; the eps10 eps10 R^4 coefficient from five gravitons; the IIA action against the IIA string amplitudes at 4-8 points (`checks/iia_string_amplitudes/`) |
| `source/j8/` | the J8 density (89,966 terms, 173 field-polynomial templates, format, manifest with sha256 sums) from which the IIA tables are written |
| `tools/` | the evaluators: `C7/J` (IIA) and `iibj` (IIB), with their manuals and tests; `action_pdf/`, the scripts that print `action/pdf/` |
| `examples/` | example scripts, with expected output and time (`examples/EXPECTED.md`); stored results and checks for N=2* on S^4 (`examples/iib/n2star/`) thermal BMN (`examples/iia/bmn_thermal/`) and ABJM on the squashed sphere (`examples/iia/abjm_squashed/`) |
| `checking-kit/` | the stored rows of two eight-field IIB sectors (1201 and 2798 columns) and a script that re-solves the T-duality equations on them and recovers the coefficients |

Normalisations in one line each (full statement and signs: `conventions/CONVENTIONS.md`):
IIA, Delta S = zeta(3) alpha'^3/(384 * 2 kappa_10^2) Int d^10x sqrt|h| rho^-2 J8, with h = e^{-2 phi/3} g_str,
rho = e^{2 phi/3}, H3 = dB2, F2 = dC1, F4 = dC3 + B2 ^ F2.
IIB, S = (1/2 kappa^2) Int d^10x sqrt(-g_E) [R + ... + (gamma/768) e^{-3 phi/2} L], gamma = zeta(3) alpha'^3/8, with
g_E = e^{-phi/2} g_str the Einstein-frame metric (Lorentzian), R its scalar curvature, the Weyl^4 part of L equal
to 768 W, in the field-redefinition scheme U (a fixed choice of the terms that field redefinitions can change).
Supersymmetry fixes each supersymmetric invariant up to one overall constant c_w; these constants are kept free (the
stored values are those of tree level), and no SL(2,Z) relation is imposed.

## Requirements

Python 3 (tested with 3.13), numpy, sympy, mpmath, and a C/C++ compiler (`cc`, `c++`; the evaluators compile their
kernels on first use). Nothing else; nothing to install. Memory (peak, measured on 13 Dec 2026): 0.6-0.8 GB for the
examples except `black_d0.py` (2.0 GB); 2.0 GB for the C7/J gates, 2.5 GB for `check_program --quick`, 2.8 GB for
`gates_c10` and 3.6 GB for `tests_fixes --quick`.

## How to reproduce each number

From the top of the repository (times on 2 cores; details and expected outputs in `examples/EXPECTED.md`):

| number | command | expected | time |
|---|---|---|---|
| evaluator checks (IIA) | `cd tools && python3 -B -m C7.J.gates c7 --black-d0` | ALL PASS | 1.5 min |
| evaluator check (IIB) | `cd tools && python3 -B tests_iibj/blackbrane.py 1/2` | 8640.000000001863 (= 768 x 180 x a^4) | 25 s |
| ABJM, delta F_S3 | `cd examples/iia && python3 -B abjm_s3.py c10 3 2` | zeta(3) k^2/(8 pi^2), exact | 13 s |
| ABJM black brane, delta f | `cd examples/iia && python3 -B abjm_black_brane.py c10 16` | +11 zeta(3) k^2 T^3/(324 pi) | 1 min |
| black D0, a1 | `cd examples/iia && python3 -B black_d0.py 6` | -12.3753811156665 | 3.6 min |
| AdS5 x S5, AdS5 x T^{1,1} vacua | `cd examples/iib && python3 -B vacuum_check.py S5` (and `T11`) | 0 (pieces cancel to 1e-15) | 20 s each |
| D3 black brane x S5, c | `cd examples/iib && python3 -B run_free_energy.py S5 1/2 6 0 6 out.json 4` | 15/8 (1.8750000000118) | 20 s |
| black brane x T^{1,1}, c | `cd examples/iib && python3 -B run_free_energy.py T11 1/2 6 0 6 out.json 4` | 15/8 (1.875000000012) | 20 s |
| Lunin-Maldacena, Pilch-Warner | stored: `examples/iib/lm_pw/README.md`; `cd examples/iib/lm_pw && python3 -B pw_one_point.py` | integrals vanish to 1e-9..1e-12 of their pieces; one node to 3.9e-8 | 2.5 min |
| eight-field IIB coefficients from the T-duality equations | `cd checking-kit && python3 -B check_kit.py` | ALL PASS (1201 and 2798) | 6.5 min |
| the two IIB determinations agree | `checks/README.md` | 396 classes, no difference found (status: first lines of `checks/README.md`) | (tables) |
| eps10 eps10 R^4 coefficient from the five-graviton T-duality equations | `cd checks/lovelock_five_graviton && python3 -B verify.py` | PASS (rank 6, then 7, at 4 primes; 0 equations violated) | 1 s |
| eps10 eps10 R^4 coefficient against the five-graviton string amplitude | `cd checks/five_graviton_string_amplitude && python3 -B run.py 1 1` | ratio_action 1 to 1e-15; ratio_t8t8_only 1.00056 | 90 s |
| IIA action against the IIA string amplitudes, 4-8 points | `cd checks/iia_string_amplitudes && python3 -B verify.py` | PASS (stored comparisons; largest deviation 7.3e-5, at 8 points) | 1 s |
| IIA string amplitudes recomputed from (states, seed) | `cd amplitudes && python3 -B verify.py` | PASS (stored values at 4-7 points; `amplitudes/README.md`) | 10 s |
| N=2* on S^4: Ktilde_6 = 55296 pi, X6 = -2160 | `cd examples/iib/n2star/exact && python3 -B check_j6.py` | ALL PASS (exact) | 1 s |
| N=2* on S^4: numerical bulk integral | `cd examples/iib/n2star && python3 -B verify.py` | ALL PASS (Ktilde_6 = 173717.529 +- 0.107, agrees with 55296 pi) | 2 s |
| N=2* on S^4: X6 from localization | `cd examples/iib/n2star/localization && python3 -B verify.py` | ALL PASS (X6 = -2160 to 5.3e-10 in all 70 fits) | 15 s |
| N=2* on S^4: X8, X10 from localization | `cd examples/iib/n2star/localization/higher_orders && python3 -B verify.py` | ALL PASS (X8 = 100799.96, X10 = -7937990) | 1 s |
| thermal BMN, b2 | `cd examples/iia/bmn_thermal && python3 -B verify.py` | ALL PASS (b2 = -0.00120997657642068) | 10 s |
| ABJM on the squashed sphere: j2 = 294912 f^2, c1..c4, a1 = a2 = a3 = 0 | `cd examples/iia/abjm_squashed && python3 integrate.py && python3 integrate_ball.py` | the values in `RESULTS.txt` | 1 min |

## What was verified for this version

* IIA tables: loaded by the evaluator from `action/iia/`; every nonzero coefficient identical to the tables of the
  computation, and every basis term listed, with coefficient 0 where the computation has none (C7: 382 tables,
  450,567 basis terms, 422,771 with nonzero coefficient; C10: 790 tables, 108,855 basis terms, 105,559 with nonzero
  coefficient).
* IIB tables: the counts of every seven- and eight-field class in `action/basis/minimal_basis_table.tsv` checked
  against the files; every seven- and eight-field class with count > 0 lists count coefficients (sector files and
  `action/iib/zero_terms/`; F5^8 is a term list plus the F5^8 part of W(C,T)); the basis terms of `zero_terms/` were
  checked on the stored T-duality rows: with the terms of the sector files they have rank = count, and the solve gives
  0 on each of them. How the files were written and compared with the evaluator's action: `action/iib/README.md`.
* J8: all 77 files listed in its manifest are present and match their sha256 sums (`source/j8/README.md`).
* Evaluators, from a clean clone (kernels compiled from scratch): C7/J gates ALL PASS, iibj black brane
  8640.000000001863, ABJM S^3 exact (zeta(3) k^2/(8 pi^2)); C7/J `check_program --quick` ALL EQUAL (all 422,771
  terms with nonzero coefficient); iibj unit tests `unit_letters`, `unit_eps`, `selfdual_f5`, `b48_sparse`, `precision_t11` pass.
* Every example run once; outputs and times in `examples/EXPECTED.md`. Checking kit: both sectors PASS.

`MD5SUMS` lists the md5 of every other file of the repository (`md5sum -c MD5SUMS`).

## License and citation

Code: MIT (`LICENSE`). Data and notes: CC BY 4.0 (`LICENSE-DATA.md`). Please cite the paper, [arXiv:2612.25096](https://arxiv.org/abs/2612.25096) (details in `CITATION.cff`).
