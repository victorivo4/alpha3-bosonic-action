# N=2* super Yang-Mills on S^4: the order-m^6 coefficient

Data and checks for the type IIB example of the paper (section "Leading alpha' correction to N=2* super Yang-Mills
on S^4" and its appendix).

    cd exact && python3 -B check_j6.py        # the exact radial integral, Ktilde_6 = 55296 pi: ALL PASS, 1 s
    python3 -B verify.py                      # the numerical evaluation of the bulk integral: ALL PASS, 2 s
    cd localization && python3 -B verify.py   # the localization value X6 = -2160: ALL PASS, 15 s

## Where each number of the paper is

| paper | value | file | check |
|---|---|---|---|
| eqs. (N2star-P), (N2star-Qint): the polynomials P and Q | 37 coefficients p_ik, 33 coefficients q_ik | `exact/j6.m` (the ancillary file of the paper) | `exact/check_j6.py` |
| eq. (N2star-Q) | (x^2-1) dQ/dx + 2(1+xr) dQ/dr - 2xQ = P | `exact/j6.m` | `exact/check_j6.py`, exactly |
| boundary values | Q = dQ/dr = 0 and dQ/dx = -110592 at x = 1, rho = -1; Q(x, rho(x)) = O(x^-3) at large x | `exact/j6.m` | `exact/check_j6.py` |
| eq. (N2star-K6-result) | Ktilde_6 = 55296 pi, so X6 = -2160 by eq. (N2star-X6-K6) | `exact/j6.m` | `exact/check_j6.py` |
| section N2star: the monomials with 7 and 8 fields each contribute about 1e16, with opposite signs; the total is of order 1e5 | +1.0507e16 and -1.0115e16; the contributions with 4, 5, 6 fields are -1.899e7, +1.315e9, -3.918e14 | `results/k6.json`: `groups_runA` | `verify.py` |
| section 1: 266,301 monomials in the IIB action | 796, 9,784, 69,886, 124,341, 61,494 with 4 to 8 fields | `results/term_counts.tsv` | `verify.py` (and against `action/iib/sectors/`) |
| appendix "Localization computation" | X6 = -2160 from the matrix integral | `localization/` | `localization/verify.py` |

Of the 266,301 terms, 94,862 can contribute at order m^6 on this background (795, 7,277, 33,992, 40,118 and 12,680 with
4 to 8 fields; column `terms_m6` of `results/term_counts.tsv`).

The exact value was also checked by an independent numerical evaluation of the bulk integral (below), which gives
Ktilde_6 = 173,717.529 +- 0.107; 55296 pi = 173,717.507 lies within the uncertainty.

## The numerical evaluation

The density j_6(u) (the coefficient of (ma)^6 of the alpha'^3 action on the solution, integrated over the four-sphere
and the internal space) was evaluated in complex double-double arithmetic (about 32 digits) by an evaluator compiled
from the IIB action of this repository, with the expansion in m done exactly as a series. The internal angles were
integrated with a 4 x 2 Gauss-Legendre rule. The radial integral was split at a radius u1: on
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

Source of the stored results: the bulk computation in the authors' private working repository (alpha3-string-corrections), branch
`aidan/AIDAN_RES`, commit 73ff79bff (8 Dec 2026), folder `AIDAN_RES/ZETA3_APPS/N2STAR/cseries`: the frozen result
`run/RESULT_K6.frozen.json`, the two runs `run/work/prodA03` (7 Dec, 20:17-22:48) and `run/work/prodB06` (7 Dec 22:48
to 8 Dec 00:49), the per-group diagnostics `run/work/prodA03/diagnostics_m4.json` and the term census
`engine/data/census.json`. The evaluator (`engine/`, md5s in `results/k6.json`, `evaluator_md5`), the driver and the
assembly (`run/`) are there; they are not repeated here. `results/` holds the numbers taken from these files, unchanged.
