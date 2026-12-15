# N=2* super Yang-Mills on S^4: the order-m^6 coefficient

Stored results and checks for the type IIB example of the paper (section "Leading alpha' correction to N=2* super
Yang-Mills on S^4" and its appendix): the bulk integral Ktilde_6 of the alpha'^3 correction on the ten-dimensional
N=2* solution, its contributions per number of fields, the bulk value of X6, and the localization fit that gives
X6 = -2160.

    python3 -B verify.py                                   # bulk numbers from the stored results: ALL PASS, 2 s
    cd localization && python3 -B scripts/fit_higher.py    # localization fits, reproduces out/fit_higher.txt, 3 s

`verify.py` also checks the term counts against `action/iib/sectors/` when those files are present.

## Where each number of the paper is

| paper | value | file, key or line | check |
|---|---|---|---|
| eq. (N2star-K6-result), u1 = 0.3 | 173,717.529 | `results/k6.json`: `runA.total` = 173717.52900200702 | `verify.py` |
| same, u1 = 0.6 | 173,717.422 | `results/k6.json`: `runB.total` = 173717.42227081262 | `verify.py` |
| eq. (N2star-K6-result), uncertainty | 0.107 = A - B | `results/k6.json`: `uncertainty`; it is the largest of `uncertainty_candidates` (the error estimate of run A, 0.030, and the quadrature sum of its error budget, 0.024) | `verify.py` |
| eq. (N2star-X6-bulk) | X6 = -2160.0003 +- 0.0013, relative 6e-7 | X6 = -5 Ktilde_6/(128 pi), eq. (N2star-X6-K6) | `verify.py` |
| Table (N2star-fields), contributions | -1.899e7, +1.315e9, -3.918e14, +1.0507e16, -1.0115e16; total +1.737e5 | `results/k6.json`: `groups_runA` (run A per group of terms, with the number of fields of each group) | `verify.py` sums the groups per number of fields and checks that they add up to the total |
| Table (N2star-fields), monomials | 796, 9,784, 69,886, 124,341, 61,494; 266,301 | `results/term_counts.tsv`: the terms of each sector file of `action/iib/sectors/` | `verify.py` (and against the files) |
| 2144 pointwise evaluations | 960 (run A) + 1184 (run B) | `results/k6.json`: `evaluations_computed` + `evaluations_reused` of each run | `verify.py` |
| half a minute, one gigabyte per evaluation | median 34 s on one core, peak memory 1.0 GB | `results/evaluation_costs.tsv` (the 1876 evaluations computed in the two runs) | `verify.py` |
| eq. (N2star-X6-localization), X6 = -2160 | fits of a_3/zeta(3) for f_6 | `localization/out/fit_higher.txt`, blocks "(F) blind fits for f_6" and "(C) semi-constrained fits" | `scripts/fit_higher.py` |
| m^4 check, 96 | fits of a_3/zeta(3) for f_4 | `localization/out/fit_higher.txt`, block "(F) blind fits for f_4" | `scripts/fit_higher.py` |

Of the 266,301 terms, 94,862 can contribute at order m^6 on this background (795, 7,277, 33,992, 40,118 and 12,680 with
4 to 8 fields; column `terms_m6` of `results/term_counts.tsv`); all 266,301 were evaluated.

## The bulk computation

The density j_6(u) (the coefficient of (ma)^6 of the alpha'^3 action on the solution, integrated over the four-sphere
and the internal space) was evaluated in complex double-double arithmetic (about 32 digits) by an evaluator compiled
from the IIB action of this repository, with the expansion in m done exactly as a series. The internal angles were
integrated with a 4 x 2 Gauss-Legendre rule. The radial integral was split at u1 as in eq. (N2star-split): on
[0, u1], the Laurent coefficients from Cauchy's formula on a circle of radius u1 (N nodes, odd modes only, by the
parity of j_6), integrated term by term; on [u1, infinity), Gauss-Legendre quadrature in e^-u (20 nodes, with a
16-node check rule). Two runs:

| run | u1 | N (circle) | evaluations | Ktilde_6 | error estimate |
|---|---|---|---|---|---|
| A | 0.3 | 48 | 840 computed + 120 reused | 173,717.5290020 | 0.030 |
| B | 0.6 | 64 | 1036 computed + 148 reused | 173,717.4222708 | 0.21 |

"Reused" evaluations are byte-identical inputs evaluated earlier (the angular node shared with a preliminary run) and
copied. The rule for the final value was fixed before the totals were known: the value of the run with the smaller
error estimate (A), with uncertainty the largest of |A - B|, the error estimate of A and the quadrature sum of its
error budget (`results/k6.json`, `rule`). No negative powers of u appear in the Laurent coefficients (the pole norm of
run A is 1.5e-21), so the integral needs no subtraction at the boundary.

The contributions per group of terms (`groups_runA`) cancel to 11 orders of magnitude: the 7- and 8-field terms give
+1.0507e16 and -1.0115e16.

Source of the stored results: the bulk computation in the repository alpha3-string-corrections, branch
`aidan/AIDAN_RES`, commit 73ff79bff (8 Dec 2026), folder `AIDAN_RES/ZETA3_APPS/N2STAR/cseries`: the frozen result
`run/RESULT_K6.frozen.json`, the two runs `run/work/prodA03` (7 Dec, 20:17-22:48) and `run/work/prodB06` (7 Dec 22:48
to 8 Dec 00:49), the per-group diagnostics `run/work/prodA03/diagnostics_m4.json` and the term census
`engine/data/census.json`. The evaluator (`engine/`, md5s in `results/k6.json`, `evaluator_md5`), the driver and the
assembly (`run/`) are there; they are not repeated here. `results/` holds the numbers taken from these files, unchanged.

## The localization fit (appendix "Localization computation")

`localization/scripts/tbasis.py` solves the planar saddle-point equation of the matrix integral exactly in lambda,
order by order in M^2 = (ma)^2 (Chebyshev basis, float64), and gives f_2p = d^2p/dM^2p (N^-2 log Z) at M = 0,
p = 1..4. `run_tbasis.py` computed it twice per lambda (base and refined settings) for 34 values of lambda from 300 to
10^6 (`out/tbasis_results.txt`; the last four columns are the refined minus base differences, at most 2.2e-13 for
f_6). `numeric_xy.py` and `numeric_omega.py` compute f_2 to 40 digits by two other methods (`out/xy_results.txt`,
`out/omega_results.txt`); the float64 f_2 agrees with them to 2.5e-15 (block (A) of `out/fit_higher.txt`).

`fit_higher.py` fits f_2p = sum_j a_j lambda^(-j/2) (optionally with log lambda and log lambda/lambda) by weighted
least squares, with all powers free (blind fits), for several numbers of terms and lower limits of lambda (300, 1000,
3000), and then with a_0, a_1 = a_2 = 0 imposed (semi-constrained fits). For f_6, the two blind fits without log terms that have chi2/dof < 10 give a_3/zeta(3) = -2160 to 1.8e-8 (10 terms,
lambda >= 1000) and 1.2e-7 (8 terms, lambda >= 3000); the blind fit with free log terms that passes gives -2160 to
2.0e-6. The semi-constrained fits give -2160 to 2.3e-9 (10 terms, lambda >= 1000, a_4 free) and to 1.3e-10 (a_4 = 0).
For f_4, the blind fits without log terms give 96 to 3.4e-9 (best chi2/dof) and to 4.4e-8 (all four with
chi2/dof < 10). The same fits give a_0 = -60 and 6, a_1 and a_2 consistent with zero, and for f_8 a_0 = 1680,
a_3/zeta(3) = 100800.

Scripts: Python 3 with mpmath (`fit_higher.py`, `numeric_*.py`); `tbasis.py` also needs numpy, scipy and sympy.
Source: the same branch and commit, folder `AIDAN_RES/ZETA3_APPS/N2STAR`, localization subfolder (scripts and `out/`).
The files here are those files with comments and printed labels that referred to notes not included here replaced
(original sha256 in `localization/ORIGINAL_SHA256`); the data files are unchanged, and `out/fit_higher.txt`, rerun
here, differs from the original output only in those two printed labels.
