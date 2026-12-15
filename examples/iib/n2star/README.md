# N=2* super Yang-Mills on S^4: the order-m^6 coefficient

Stored results and checks for the type IIB example of the paper (section "Leading alpha' correction to N=2* super
Yang-Mills on S^4" and its appendix): the bulk integral Ktilde_6 of the alpha'^3 correction on the ten-dimensional
N=2* solution, its contributions per number of fields, and the bulk value of X6.

    python3 -B verify.py                                   # bulk numbers from the stored results: ALL PASS, 2 s

`verify.py` also checks the term counts against `action/iib/sectors/` when those files are present.

The localization value X6 = -2160 (appendix "Localization computation") has its data, scripts and checks in
`localization/` (`cd localization && python3 -B verify.py`).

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
