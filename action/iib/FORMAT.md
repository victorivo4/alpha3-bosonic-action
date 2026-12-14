# Format of the IIB sector files (`sectors/<n>-fields/<sector>.tsv.gz`, and `zero_terms/<n>-fields/<sector>.tsv.gz`)

gzip of a tab-separated text file. Line 1: a comment (`#`). Line 2: the column names. Then one line per term:

| column | content |
|---|---|
| `source` | the source (term list) the term belongs to (`sources.json`; for example `low4:K(R^4)`, `eight:PPbGGGbGbF5`); the labels are explained below |
| `k` | the place of the term in its source (0, 1, ...): with `sources.json` this gives back the evaluator's list exactly |
| `re`, `im` | the coefficient re + i im, exact rationals (`-3/7`) |
| `monomial` | factors separated by spaces, each `Letter[derivative labels](slot labels)` |
| `eps` | `-`, or the ten labels of the epsilon tensor |

* Letters: `R` (Riemann, 4 slots), `C` (Weyl, 4 slots; only in W(C,T) pieces), `P`, `Pb` (1 slot), `G`, `Gb` (3),
  `F5` (5). Derivative labels are covariant derivatives D = nabla - i q Q, outermost first.
* Labels are integers; each occurs exactly twice in a term (counting the epsilon) and is contracted with the
  Einstein metric.
* The value of a term is (re + i im) times the contraction; the sector's Lagrangian is the sum of its lines, and the
  whole Lagrangian L is the sum over all files plus the F5^8 part of W(C,T) (README.md).
* Sector names: the letters in the order h, P, Pb, G, Gb, F5, with `h` for R or C (`hPPbGGF5F5`).
* The files in `zero_terms/` have the same format. They hold the basis terms at 7 and 8 fields whose coefficient is 0
  and which the sector files do not list, with re = im = 0 (`README.md`). The evaluator does not read them.

Source labels. They name the term lists in the order the evaluator iibj assembles them and say only how each list is
built; every coefficient, whatever its label, is part of the one unique solution (`README.md`).

| label | what the list is |
|---|---|
| `low4:<object>`, `low5:`, `low6:` | the named 4-, 5- and 6-field objects of scheme U (`K(R^4)`, the W(C,T) pieces with the Weyl tensor as `C`, the six-field vertices `U6_*`, ...) |
| `low7:W(C,T) intrinsic 7` | the seven-field piece of W(C,T) (class hF5^6) |
| `seven:<name>` | a seven-field sector stored as a complete term list (108 lists) |
| `sevenfit:<sector>[<rule>]` | a seven-field sector stored as a basis of terms times a coefficient vector solved from the T-duality equations (9 sectors); `<rule>` is how the conjugate terms were added (`add_cc`, `real_half`, `real_as_is`, `conventions/CONVENTIONS.md` §3.5) |
| `eight:<sector>` | an eight-field sector stored as a basis of terms times a coefficient vector solved from the T-duality equations (98 sectors) |
| `eight+:<sector>` | the same for 16 further eight-field sectors, which the evaluator loads as a second group (the `+` marks that group only) |
| `extra:F5x8` | the F5^8 term list (2 terms); with the F5^8 part of W(C,T) it makes the F5^8 sector (`README.md`) |
| `zero:<class>` | only in `zero_terms/`: the basis terms of a class (named as in `../basis/minimal_basis_table.tsv`) with coefficient 0 that the sector files do not list; not a term list of the evaluator and not in `sources.json` |

Reading in Python (standard library): `tools/iibj/repo_action.py` (`read_sector`, `sources`; `read_sector` also reads the
files of `zero_terms/`). In a shell:
`zcat sectors/4-fields/hhhh.tsv.gz | head`.

`F5x8_WCT_macros_degree4.json`: the 13 degree-4 W(C,T) macro rows, each `[row number, weight (exact rational as a
string), [[kind, labels], ...]]`, kind `C` (Weyl tensor) or `A` (the T tensor; in the F5^8 piece, the tensor B of
README.md), as iibj reads them.
