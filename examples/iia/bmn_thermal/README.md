# Thermal BMN: the order-mu^2 coefficient b2 of the alpha'^3 free energy

Stored results and scripts for the appendix "The planar stringy correction to thermal BMN": the C10 action
evaluated exactly on the thermal BMN background through order mu^2 (`tools/C7/J/backgrounds/bmn_thermal.py`), the
radial integral at fixed horizon radius, and the conversion to fixed temperature.

    python3 -B verify.py                         # the numbers of the appendix from the stored results: ALL PASS, 10 s

## Where each number of the paper is

| paper | value | where | check |
|---|---|---|---|
| eq. (thermal-bmn-regular), c | -0.3177 | the coefficient of u^-3 in Y; `results/q2.json`, `C_Y` | `verify.py` |
| integral I, closed form | (4099397801 - 7398073315 u^-7)/145210884, I = 0.2723 | I = Q2/Q0 + 16c/63, with Q2/Q0 = `results/q2.json`, `ratio` | `verify.py` integrates the closed form and finds the stored value to 1e-20 |
| eq. (thermal-bmn-free), b0 | 3.438 | `results/b2.txt`, f1(0) = 3.43760586546291 | `verify.py` (also b0 = -(5/18) a1 with a1 of `examples/iia/black_d0.py`) |
| eq. (thermal-bmn-free), b2 | -0.001210 | `results/b2.txt`, last line: b2 = -0.00120997657642068 | `verify.py` |
| footnote, -72 b2/5 | 0.01742 | from b2 | `verify.py` |
| fixed-T conversion, 32c/35 | -16c/63 + (23/2)(32c/315) | exact rationals | `verify.py` |

## How the result was computed

1. `scripts/bmn_coefficients.py`: at a point (u, zeta) the order-mu^2 part of L = sqrt|h| rho^-2 J8 (C10) is a
   quadratic form in the profile values (Y, Y', C) plus a linear form in (D, K, a); every higher jet follows from these
   values by the background's differential equations (`scripts/bmn_jets.py`, exact rationals). Nine test vectors of
   values give its coefficients and a tenth checks them. The evaluator gives the coefficient exactly
   (`tools/C7/J/parameter.py`, rational reconstruction from up to 24 primes). 290 rows (`results/points.jsonl`) at 12
   values of u from 9/4 to 144, zeta = 1/2 and 1/4, and five more zeta at u = 4 as a check; 2,638 s in all.
2. `scripts/bmn_shapes.py`: the zeta integral of each coefficient (the zeta dependence is zeta^2 (1 - zeta^2)^2 (A + B
   zeta^2), checked at the extra zeta), and its exact form u^beta P(u^7)/(u^7 - 1)^m in u, P a polynomial found from
   the 12 values of u and checked at the others (`results/shapes.json`, `results/shapes.txt`). Rerun here from
   `results/points.jsonl`: identical output, 2.4 min.
3. `scripts/bmn_q2.py`: Q2, the finite part of int_1^inf R2(u) du with R2 = sum of the coefficient functions times the
   profiles (45 digits; Gauss-Legendre on [1, U0] minus the powers of the large-u series at U0, for U0 = 20, 30, 40,
   which agree to 1e-16), and Q0, the same for the undeformed D0 (exact). The large-u series has only half-integer
   powers of u, so the finite part needs no choice. `results/q2.json`, `results/q2.txt`. The exact coefficient
   functions agree with a floating-point evaluation at u = 2, 4, 64 within its noise (`scripts/bmn_b2.py`,
   `results/bmn_radial.json`). Rerun here from `results/shapes.json`: `results/q2.json` reproduced exactly.
4. `scripts/bmn_b2_total.py`: b2 = b0 (7/(16 pi))^2 [Q2/Q0 - (23/5) tau2], tau2 = -16c/63 (`results/b2.txt`).

Steps 1-4 need `tools/` (found from the scripts' location), sympy and mpmath; run them from this folder, for example
`python3 -B scripts/bmn_b2_total.py`. Step 1 takes about 10 s per row.

The paper writes the result as the integral I of the closed form above. `verify.py` checks that this integral equals
the stored Q2/Q0 + 16c/63 (0.27230561924713542089) to 1e-20, the precision of Q2.

Source: the authors' private working repository (alpha3-string-corrections), branch `c7/background-eval-c10`, commit cd8f7668c (28 Nov 2026),
folder `research/compact-continuation/explicit_action/iia/J8compact/C7/J`: `physics/bmn_*.py` and
`results/physics/bmn/` (with `results/physics/bmn_radial.json`). The results are unchanged, except `results/b2.txt`,
rerun here, whose second line has a shorter label. The scripts are unchanged except for the paths (they now use
`tools/` of this repository, whose `C7/J/backgrounds/bmn_thermal.py` differs from the one used only in its
docstring), the docstrings, and in `bmn_b2_total.py` the function `f1_from_A` copied in instead of imported.
Original sha256 in `ORIGINAL_SHA256`.
