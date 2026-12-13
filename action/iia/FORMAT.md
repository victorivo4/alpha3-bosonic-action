# Format of the IIA tables (`c7/tables/`, `c10/tables/`)

One file per sector and parity: `<sector>.<parity>.json.gz` (gzip of one JSON object). Fourteen small eight-field C7
tables are stored uncompressed, as `<sector>.<parity>.json` (for example `c7/tables/Hx8.even.json`); the evaluator reads
both.

* **sector**: the letters and their multiplicities in the order R, H, F2, F4, P, joined by `_`, with `x<k>` for k >= 2:
  `Hx2_F2_F4x3` is two H, one F2, three F4. Weight 8: R counts 2, H, F2, F4 count 1, plus one per derivative; P counts
  its number of derivatives (at least 1).
* **parity**: `even` (no epsilon) or `odd` (exactly one ten-dimensional epsilon).
* **terms**: a list of `{"col": k, "c": [numerator, denominator], "m": [[letter, [derivative labels], [slot labels]], ...],
  "eps": null | [10 labels]}`.
  - `letter` is `R` (4 slots), `H` (3), `F2` (2), `F4` (4) or `P` (0 slots).
  - The derivative labels are those of covariant derivatives acting on the letter, outermost first; for `P` they are
    the derivatives of the dilaton (P with derivative labels [a] is d_a phi, [a, b] is nabla_a nabla_b phi).
  - Every label occurs exactly twice in a term (counting `eps`) and is contracted.
  - The value of a term is `c` times the contraction. In the evaluator's Euclidean frame an epsilon term also carries
    the factor -i (the Wick factor relating that frame to the Lorentzian epsilon_{0...9} = +1); `tools/C7/J/core.py`.
  - `col` is the column of the term in the sector's basis (`C7.B`); it plays no role in the value.
  - The `terms` are the whole basis of the table, each with its coefficient; a coefficient 0 is written `[0, 1]`.
    In C10 they are in the order of `basis`. In C7 they are the columns kept as the basis (`splits[].kept`) of the
    sector's catalog of monomials (`C7.B.basis`, `inputs.columns_source`), in the order of `col`.
* **basis** (C10): the complete basis of independent on-shell terms of the table, `basis_dimension` of them, each
  `{"col", "m", "eps"}` as above.
* The other keys (`n_cols`, `rank_pointwise`, `basis_dimension`, `primes`, `points`, `inputs`, `splits`, `checks`,
  `stage`) record how the coefficients were computed: the column space, the primes, the number of solving and fresh check
  points, the sha256 of the inputs (the J8 data: `export_sha256`) and the checks the table passed. The coefficients
  are the exact solution on a set of linearly independent columns (its matrix is invertible at every prime used), and
  every held-out and fresh point is satisfied. In this metadata the word "fit" (`points.fit`, "fit primes") names the
  solving points and the primes at which the exact linear system was solved; the coefficients reproduce J8 exactly
  there, and nothing is approximated.

The sector's contribution to J8 is the sum of its terms, multiplied by rho^(n(F2) - n(H)) (README.md).
