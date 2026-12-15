# N=2* on S^4: numerical X8 and X10

Data and scripts for the footnote of the appendix "Localization computation": the eighth and tenth mass derivatives
of the planar free energy, fitted as in eq. (N2star-fit), give X8 ≃ 100799.96 and X10 ≃ -7937990, within two parts
in 10^6 of the values 100800 and -7938000 of the closed form (N2star-closed-form).

    python3 -B verify.py            # reruns the fits on the stored derivatives (about 1 s): ALL PASS
    python3 -B verify.py --rebuild  # also recompiles the two C++ programs and recomputes the derivatives

## Data

`nodes.txt` lists f_2, ..., f_10, the zero-mass derivatives of log Z/N^2 with respect to ma, at 33 values of lambda
between 1000 and 100000 (Chebyshev-Lobatto points in lambda^(-1/2)), in double precision. Column `fine` is 0 or 1 for
two resolutions of the solver. `envelope.txt` gives the same derivatives by a second route, the mass derivative at
fixed eigenvalue density, at the same 33 values. `saddle.cpp` and `envelope.cpp` compute these files.

## Fits

`fit.py` fits each f_2k to sum_{j<J} c_j lambda^(-j/2) with all coefficients free (unweighted least squares,
75-digit decimal arithmetic) and prints c_3/zeta(3). `fits.txt` is its output: J = 9 to 12 and lower cuts of
lambda at 1000, 1500 and 2000, for both resolutions, and J = 10 on all points for the second route. The footnote
quotes the row `1 1000 33 10` (finer resolution, all 33 points, J = 10):

| route | X8 | X10 |
|---|---|---|
| saddle, base resolution | 100799.9571 | -7937989.924 |
| saddle, finer resolution (quoted) | 100799.9630 | -7937990.347 |
| mass derivative at fixed density | 100799.9550 | -7937990.556 |

`tbasis_results.txt` holds earlier values of f_2, ..., f_8; `fit.py` uses it only for two comparison lines in
`fits.txt`.

## Checks

* `verify.py` compares f_2, ..., f_8 of `nodes.txt` at lambda = 1000 and 100000 with the independent 34-digit
  table `../data/f2k_table.txt`: they agree to 1e-15, the precision of `nodes.txt`.
* A separate least-squares fit (QR factorization at 60 digits) of the stored f_8 and f_10 reproduces the quoted row.
* With `--rebuild`, the programs compiled with g++ on Linux give derivatives that agree with the stored ones to
  relative 1e-14, and X8 = 100799.963, X10 = -7937990.49.

## Source

The authors' private working repository (alpha3-string-corrections), branch `yifan/x8x10-fit`, commit 96e8dca, folder `research/x8x10-fit/`
(15 December 2026). The copy differs only in the first and third comment lines of `saddle.cpp` and the first comment
line of `tbasis_results.txt`.
