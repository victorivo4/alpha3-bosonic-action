# The type IIA action at order alpha'^3 (bosonic, 1 to 8 fields)

Two complete forms of the same action, as exact rational tables, one file per sector and parity.

| folder | what | tables | nonzero coefficients, of the basis terms | valid on |
|---|---|--:|--:|---|
| `c7/tables/` | **C7**: the J8 density (`source/j8/`) written exactly in a complete basis of pointwise-independent local terms, off shell, every coefficient listed (zeros included); up to 6 derivatives on a letter | 382 | 422,771 of 450,567 | any background |
| `c10/tables/` | **C10**: the same action in a complete minimal on-shell basis, every coefficient listed (zeros included); at most 2 derivatives (one on R) | 790 | 105,559 of 108,855 | solutions of the two-derivative equations only |

Each C7 table is a complete basis of its sector and parity: of the sector's catalog of monomials (`n_cols`, from
`C7.B.basis`), the `basis_dimension` columns independent at a point on any background were kept (the others are
combinations of them by algebraic identities), and J8 was solved exactly for all of their coefficients. The number of independent monomials of every sector is also counted exactly by group theory, without
evaluating any monomial, in `basis_count/` (382 of 382 tables, 450,567 monomials). A coefficient
0 means J8 has no component along that monomial (27,796 of the 450,567).

C10 is C7 reduced with the two-derivative field equations and by partial integration. Each C10 table is a complete
basis of the independent on-shell terms of its sector and parity (the table's `basis`, `basis_dimension` terms), and its
`terms` list every basis term with its coefficient, so the table is the sum of c_i O_i over the whole basis. A
coefficient 0 is an exact result of the reduction (3,296 of the 108,855). On a solution the two
densities differ by a total derivative: they agree at a point only on homogeneous solutions, and otherwise after
integration (the gates of `tools/C7/J` check this on 8 homogeneous solutions, the screw background and the black D0).

Counts per number of fields (a table whose coefficients are all 0, or that has no basis term, adds nothing):

| fields | C7 tables with nonzero terms | C7 basis terms | C7 nonzero coefficients | C10 tables with nonzero terms | C10 basis terms | C10 nonzero coefficients |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 2 | 110 | 30 | 0 | 0 | 0 |
| 2 | 6 | 2,230 | 604 | 0 | 0 | 0 |
| 3 | 13 | 14,062 | 7,610 | 0 | 0 | 0 |
| 4 | 28 | 54,157 | 42,317 | 23 | 245 | 137 |
| 5 | 59 | 117,485 | 110,800 | 48 | 4,953 | 3,639 |
| 6 | 87 | 145,823 | 144,718 | 79 | 29,838 | 28,216 |
| 7 | 97 | 92,363 | 92,359 | 91 | 49,482 | 49,253 |
| 8 | 80 | 24,337 | 24,333 | 79 | 24,337 | 24,314 |
| all | 372 | 450,567 | 422,771 | 320 | 108,855 | 105,559 |

`term_counts.tsv` gives, for every table, the number of basis terms and of nonzero coefficients in both forms.

## Normalization and conventions (short; the full list is in `conventions/CONVENTIONS.md`)

    Delta S = zeta(3) alpha'^3 / (384 * 2 kappa^2) * Int d^10x sqrt|h| rho^-2 J8,
    J8 = sum over sectors of rho^(n(F2) - n(H)) * (the sector's table),

with h = exp(-2 phi/3) g_str, rho = exp(2 phi/3), F4 = dC3 + B ^ F2, epsilon_{0...9} = +1 in the order of the
coordinates (see `conventions/CONVENTIONS.md`). Letters: R (Riemann tensor of h), H, F2, F4, and P
(the dilaton: P with k derivatives is the k-th covariant derivative of phi).
In both C7 and C10, curvatures, covariant derivatives and all index contractions are those of h. This is neither
the Einstein frame (g_E = e^{-phi/2} g_str, used for the IIB action) nor the string frame; written in either of
those, the action has additional terms with derivatives of phi.

Why the powers of rho: J8 is computed in eleven-dimensional variables, ds_11^2 = h + rho^2 (dz + C1)^2, where
rho = e^{2 phi/3} is the radius of the M-theory circle (so rho = (e^{phi})^{2/3}, the string coupling to the power 2/3, for constant dilaton). In components
orthonormal along the circle, the Kaluza-Klein field strength appears as rho F2, and H3 (the part of G4 with one leg
on the circle) as H3/rho; the measure sqrt|g_11| = rho sqrt|h| and the winding sum give the overall rho^-2. Converted
to the string frame, these factors combine into the usual dilaton dependence; for example the two-derivative terms
rho sqrt|h| R(h) and rho^3 sqrt|h| |F2|_h^2 become e^{-2 phi} sqrt|g| R and sqrt|g| |F2|^2.

## Format

Native format of the evaluator, unchanged: one JSON file per table, `<sector>.<parity>.json.gz` (gzip; 14 small eight-field C7 tables are plain
`<sector>.<parity>.json`), with
`sector`, `parity`, `terms` and the metadata of the computation. Every term is `{"c": [num, den], "m": [[letter, [derivative labels,
outermost first], [slot labels]], ...], "eps": null | [10 labels]}`; each label occurs exactly twice and is
contracted. Details: `FORMAT.md`. Readable listing of any table:

    python3 list_terms.py c10 Rx4.even        # every basis term of one table, with its coefficient
    python3 list_terms.py c7 --counts         # all tables with their numbers of terms

`LISTING.md` shows the R^4 tables of both forms written out.

Checks: `tools/C7/J` gates (known exact answers on 6 backgrounds, both forms) and `check_program` (the contraction
program equals the reference monomial evaluator on all 422,771 terms with nonzero coefficient); results in the top-level README.
