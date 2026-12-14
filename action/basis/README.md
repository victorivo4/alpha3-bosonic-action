# Minimal on-shell basis of the type IIB alpha'^3 bosonic action, 4-8 fields

For every class of fields, the number of independent on-shell terms (counted by group theory), whether the class has
nonzero terms, how the T-duality equations determine its coefficients, and the agreement of the two methods
(T-duality and scattering amplitudes).

| file | rows | content |
|---|--:|---|
| `minimal_basis_table.tsv` | 396 | every IIB class at 4-8 fields: count, status, how the T-duality equations determine it, agreement of the two methods, nonzero coefficients |
| `zero_sectors.tsv` | 29 | the classes whose coefficients all vanish, with the reason and the evidence |
| `totals.tsv` | 5 + total | per number of fields: classes, sum of counts, zero classes by reason, nonzero coefficients where defined |
| `excluded_by_symmetry.tsv` | 555 | the classes excluded by the two selection rules below, with count and rule |
| `totals_excluded.tsv` | 5 + total | totals for the excluded classes |
| `tools/hcount_all.tsv`, `tools/hcount_excluded.tsv` | 396, 555 | the output of the counting program on every class (class, count, run time); the program itself is not part of this repository |
| `tools/excl_classes.tsv` | 555 | the excluded classes as pairs (sector, conjugate sector), the input list of `hcount_excluded.tsv` |

## Words used

- **Letters**: h (Einstein-frame Riemann/Weyl tensor), P and Pb (axio-dilaton gradient and its conjugate), G and Gb
  (complex three-form and its conjugate), F5 (self-dual five-form).
- **Sector**: a multiset of letters at eight-derivative order, with n = 4 to 8 letters ("fields").
- **Conjugation** swaps P <-> Pb and G <-> Gb. A **class** is a sector together with its conjugate (one row of the table per class).
- **Count**: the number of independent on-shell terms of the sector, counted by group theory (Hilbert series,
  Henning-Lu-Melia-Murayama). It uses only the linearised field equations (equivalently, field redefinitions),
  integration by parts, Bianchi identities, F5 self-duality, ten-dimensional identities (Schouten, Gram) and Bose
  symmetry. Parity-even and parity-odd terms are counted together. It does not use reality, (-1)^F_L, supersymmetry,
  SL(2,Z) or string data.
- **Directions without an amplitude at their own number of fields.** Every on-shell term of a class gives an
  amplitude with that number of fields, except one: in hhhh (count 7) the Lovelock density (the four-Riemann part of
  eps10 eps10 R^4) vanishes on four-point kinematics, so the four-field amplitudes see only 6 of its 7 directions. The
  Lovelock density is still a physical term: it contributes from five points on, and its coefficient is fixed by the
  five-field equations (`../../checks/README.md`). Such a direction can occur only in classes with
  2(#G + #Gb) + 4 #F5 <= 2, i.e. made of h, P and Pb; in all of them except hhhh the rows reach rank = count.
- **T-duality equations**: for each sector, one linear equation per set of momenta and polarisations ("row"): the
  sector's terms evaluated on the states equal the target b = 16 x (IIA amplitude of the T-dual states) minus the
  exchange diagrams of the lower-field IIB terms. Each row is computed exactly, over Q or modulo a prime.
- **Unique solution**: the rows reach rank = count, so the equations have exactly one solution. The complete set of
  T-duality equations, 4 to 8 fields, has a unique solution; within one class this means rank = count on that class's
  rows, except for the Lovelock direction of hhhh, which is fixed by the five-field equations.

## Which classes are in the table

All 396 classes at 4-8 fields (16, 47, 90, 125, 118 per number of fields), including the 11 classes with count 0.
They are the letter multisets with h counting 2 derivatives and every other letter 1 that satisfy two selection rules:
- **#G + #Gb even.** The element -1 of SL(2,Z), equal to worldsheet parity x (-1)^F_L, sends (B, C2) -> -(B, C2), so
  G -> -G and Gb -> -Gb, and leaves h, P, Pb and F5 unchanged. Worldsheet parity and (-1)^F_L are each exact symmetries
  of string perturbation theory, so this holds at tree level without using SL(2,Z) itself.
- **|q| <= 2(n - 4)**, with U(1) charge q(P) = 2, q(G) = 1. This is not a symmetry (the alpha'^3 action is not U(1)
  invariant); it is the maximal U(1) violation of an n-point superamplitude allowed by supersymmetry (Boels,
  arXiv:1204.4208; 4(n - 4) in Boels' units, which are twice ours).

Without the two rules there are 951 classes (1,813 sectors); the other 555 classes are listed in
`excluded_by_symmetry.tsv`, with the count each would have. Neither rule is used in the count: the count says how many
on-shell terms could exist, the rules say their coefficients vanish. Conjugation keeps #G + #Gb and flips q, so both
members of a class are excluded together; none of the 555 is self-conjugate. Nine four-field excluded classes were also
checked by computation: the 4-point string amplitude and the action are both exactly 0 there.

| fields | classes | sum of counts | with nonzero terms | zero: no term (count 0) | zero: (-1)^F_L | zero: found by computation |
|--:|--:|--:|--:|--:|--:|--:|
| 4 | 16 | 146 | 13 | 2 | 1 | 0 |
| 5 | 47 | 5,391 | 41 | 2 | 2 | 2 |
| 6 | 90 | 36,354 | 83 | 1 | 1 | 5 |
| 7 | 125 | 62,463 | 116 | 4 | 1 | 4 |
| 8 | 118 | 30,810 | 114 | 2 | 0 | 2 |
| all | 396 | 135,164 | 367 | 11 | 5 | 13 |

## How the coefficients are determined

The complete set of T-duality equations, 4 to 8 fields, has a unique solution, and it is the same as the unique
solution of the scattering-amplitude method (column "agreement of the two methods"; summary and status in
`../../checks/README.md`).

**The T-duality equations.** In each sector, one equation ("row") per set of momenta and polarisations: the sector's
terms evaluated on those states, against the target b = 16 × (IIA amplitude of the T-dual states, from C10) minus the
exchange diagrams of the lower-field IIB terms (and, at 8 fields, minus the seven-field terms that feed into the sector).
Each row is exact over Q or taken modulo a prime p.

**When do the rows fix the coefficients uniquely?** Evaluating a term on a row gives a number, so each row is a linear
function on the space of on-shell terms of the sector, whose dimension is the count. The rows fix the solution uniquely
exactly when these functions are independent enough to separate every on-shell direction, that is, when **a complete set
of terms (one that spans every on-shell direction), evaluated on the same rows, has rank = count**. No set of on-shell
terms has a rank above the number of directions the amplitudes see, and the rank modulo a prime cannot exceed the rank
over Q, so a rank equal to the count modulo p proves this. Then any two solutions agree in every on-shell direction.

The complete set of terms was obtained in one of two ways:

- **The terms are complete by themselves.** The terms of the class (those with nonzero coefficient, together with any
  basis term whose coefficient came out 0) have rank = count on the rows. Then the rows have a single solution on
  these terms, and the coefficients in `../iib` are it: either they were obtained by solving the rows (a **full-rank
  solve**) or they were checked to satisfy every row. This is the case in all 116 eight-field classes with count > 0
  (full-rank solves; 16-22 hold-out rows, not used in the solve, are satisfied too), in 96 of the 116 seven-field
  classes with nonzero terms, and in 35 classes at 4-6 fields.
- **The terms with nonzero coefficient are not complete by themselves**: the 20 seven-field classes whose column
  "how the T-duality equations determine it" reads "full-rank solve on the terms with nonzero coefficient" or names
  "the direction(s) outside the terms with nonzero coefficient" (fewer such terms than the count), and 101 of the
  137 classes with nonzero terms at 4-6 fields (the remaining one is hhhh, below). The same rows were then also evaluated on a complete set made of **contractions of the sector's fields
  written out by an independent enumerator** (all of them, or enough of them, alone or together with the terms with
  nonzero coefficient), and that set's rank on the rows reaches the count. The coefficients in `../iib` (zero in every direction outside their terms) satisfy every
  row exactly, at every prime the row was computed at (exact over Q at 7 fields; 2 or 4 primes of 31 bits at 4-6
  fields). Since the rows fix the solution uniquely, these coefficients are the unique solution, and every direction
  outside their terms has coefficient 0.

At 7 and 8 fields every basis term whose coefficient is 0 is written out, in the sector files or in `../iib/zero_terms/`
(`../iib/README.md`). In the 20 seven-field classes of the second case these are the enumerator's contractions that
complete the terms with nonzero coefficient: together with them they have rank = count on the class's rows, and the
solve on this complete basis gives 0 on each of them.

Per class, the column "how the T-duality equations determine it" of `minimal_basis_table.tsv` says which case applies
and how many directions are 0 (at 4-6 fields the column does not separate the two cases).

hhhh (4 fields, count 7): the four-field rows have rank 6, the number of directions with a four-point amplitude. The
7th direction, the Lovelock density, has no four-point amplitude; its coefficient is fixed by the five-field
T-duality equations (`../../checks/README.md`).

The coefficients are in the field-redefinition scheme U (a fixed choice of the terms that field redefinitions can
change, `../../conventions/CONVENTIONS.md` §3.6). The counts do not depend on the scheme. At 4-6 fields the terms are
written in scheme U as complete expressions, not on a basis, so the column "nonzero coefficients" is not defined
there; what is fixed there is their on-shell content.

The column "nonzero coefficients" at 7 and 8 fields reads "X of Y": X nonzero coefficients among the Y basis
coefficients listed for the class, Y = the count, in the sector files (`../iib/sectors/`) and, for the coefficients
that are 0 and not in the sector files, in `../iib/zero_terms/` (`../iib/README.md`). It reads "0" in the classes with
count 0, "W(C,T) piece (116 terms) plus 0 of 8" in hF5^6, and "7 of 7" in F5^8, whose sector file holds the term list
`extra:F5x8` that, with the F5^8 part of W(C,T), makes the 7 coefficients (`../iib/README.md`).

## Zero classes (29)

- **No term, count 0 (11):** hPPbF5, hhhF5 (4 fields); P^2Pb^2F5, hPPb^2F5 (5); P^3Pb^2F5 (6); P^4Pb^2F5,
  hP^4PbF5, P^3Pb^3F5, hP^3Pb^2F5 (7); P^3Pb^4F5, P^2Pb^5F5 (8) (named up to conjugation).
- **(-1)^F_L (5):** only h and an odd number of F5: hF5^3, F5^5, hhF5^3, hF5^5, F5^7. Sphere amplitudes with an odd
  number of RR vertex operators vanish, and the exchange diagrams vanish too (every lower vertex has an even number of
  RR legs).
- **Found by computation (13):** hhPF5^2, PF5^4 (5 fields); hhP^2F5^2, hP^2F5^3, P^2F5^4, hPF5^4, hP^3PbF5 (6);
  PF5^6, P^3F5^4, hP^3F5^3, hP^2F5^4 (7); P^4F5^4, P^2F5^6 (8). The unique solution of the T-duality equations is zero:
  the target vanishes on rows that see every on-shell direction (5-7 fields, at 4 primes), or a full-rank solve gives
  all coefficients 0 (hPPF5^4 at 7 fields, and both eight-field classes). No symmetry reason is known for these.

The basis terms of the zero classes with count > 0, each with coefficient 0, are in the sector files of P^2F5^6 and in
`../iib/zero_terms/` for the other six at 7 and 8 fields (F5^7, PF5^6, P^3F5^4, hP^3F5^3, hP^2F5^4, P^4F5^4); at 4-6
fields the action is not written on a basis.

## Checks

| check | result |
|---|---|
| classes per number of fields | 16, 47, 90, 125, 118 = 396 |
| 8 fields: classes with count > 0, coefficients, nonzero | 116, 30,810, 30,738 |
| 8 fields: count vs rank of the solve | equal in all 116 classes |
| count vs the count of the scattering-amplitude method | equal in every class |
| zero classes | 29, zero in both determinations |
