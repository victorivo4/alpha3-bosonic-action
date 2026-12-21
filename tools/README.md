# tools: the two evaluators of the alpha'^3 action on a background

* **`C7/J`** (IIA): the J8 density of a ten-dimensional IIA background (string-frame metric, dilaton, H, F2, F4 or
  their potentials, as sympy functions of the coordinates) at a point, with its breakdown by sector, in floating point
  or exactly (modulo primes). Two actions: `c7` (off shell, the default) and `c10` (minimal on-shell basis, valid on
  solutions only), read from `../action/iia/`. Manual: `C7/J/README.md`.
* **`iibj`** (IIB): the IIB alpha'^3 Lagrangian (normalised with Weyl^4 part 768 W) of a background (Einstein metric, phi, chi, F3, H3,
  F5) at a point or integrated over coordinates, sector by sector; doubles or extended precision. It reads the action
  from `../action/iib/` and uses the series layer of `C7/J`. Manual: `iibj/README.md`.

Requirements: Python 3 (tested with 3.13), numpy, sympy, mpmath, and a C/C++ compiler (`cc` and `c++`; the
contraction kernels are compiled on first use into the system temporary folder). Nothing to install: run from this
folder.

## Quick checks (run here, in `tools/`)

    python3 -B -m C7.J.gates c7 --black-d0          # IIA: known exact answers, exact and floating point (1.5 min)
    python3 -B -m C7.J.check_program c7 --quick     # IIA: the contraction program against the reference evaluator, all 422,771 terms with nonzero coefficient (6 min)
    python3 -B tests_iibj/blackbrane.py 1/2         # IIB: AdS5 black brane x S5 must give 8640 (25 s)

Measured on 2 cores (Intel Xeon 2.1 GHz, 7 GiB), 30 Nov 2026 (gates and blackbrane also from a clean clone):
gates ALL PASS (screw 2835/2, AdS4 x CP3 -442368 with every sector equal to the stored values, extremal D0 0, black D0
-1633622445/512 x^4, two backgrounds without symmetry equal to an independent evaluator to 13-15 digits);
check_program ALL EQUAL; blackbrane 8640.000000001863 (the 1.9e-9 is the roundoff of the scheme-U cancellation, the same
number as in the original build). Further tests: `python3 -B -m C7.J.gates_c10` (C10 against C7 on solutions, 6 min),
`python3 -B -m C7.J.tests_fixes --quick`, and in `tests_iibj/`: `unit_letters.py` (Bianchi identities, commutators;
1e-15), `unit_eps.py`, `selfdual_f5.py`, `b48_sparse.py`, `d3_boundary.py`, `precision_t11.py`, `precision_dps.py`
(the error estimate in extended precision, 20 to 50 digits, near a coordinate pole), `bb_points.py`,
`integrate_restart.py`. Run for this version: `unit_letters`, `unit_eps` (2e-15), `selfdual_f5`, `b48_sparse` and
`precision_t11` pass.

In the C7/J manual, commands written with the table folder `C7/E/tables` take the action name here: `c7` (or `c10`).

## Notes on the code

* `C7/J/core.py` reads the actions `c7` and `c10` from `../action/iia/c7/tables` and `../action/iia/c10/tables`.
* `C7/A/` contains only what `C7/J` imports: `moneval` (with its C++ kernels), `sectors`, `sparse`, `primes.json`.
* `iibj/action.py` reads the action from `../action/iib/` through `iibj/repo_action.py` (exact coefficients, in the
  evaluator's order of sources). `iibj/export_bundle.py` and the loaders selected by the environment variable
  `IIBJ_NUMIIB` are used only to rebuild the tables from the build tree of the original computation (not part of this
  repository) and are not needed otherwise.
* `iibj/letters.py` uses the series layer of `C7/J` (`tools/C7`); no path needs to be set.
