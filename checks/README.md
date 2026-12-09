# The two determinations of the IIB action agree (4-8 fields)

The IIB alpha'^3 action is determined by two independent methods:

1. **T-duality from the IIA action.** The T-duality equations (16 x the T-dualised IIA amplitude minus the exchange
   diagrams of the lower-field IIB terms, on rows that together see every independent on-shell direction) are imposed at every
   number of fields from 4 to 8. The complete set of these equations has a unique solution.
2. **Scattering amplitudes:** the coefficients fixed directly by the IIB tree-level scattering amplitudes, which also
   give a unique solution.

**The two solutions agree in every class, 4 to 8 fields; no difference was found.** How each class was compared is
in the table below: exactly, through the uniqueness of the solution, in exact modular arithmetic, or (for the odd parts of two
eight-field classes) in floating point.

**The Lovelock direction of hhhh.** hhhh (four gravitons) has 7 independent on-shell terms. The four-field
T-duality rows have rank 6: the 7th direction, the Lovelock density (the four-Riemann part of eps10 eps10 R^4), has no
four-point amplitude. It contributes from five points on, so its coefficient is fixed by the five-field T-duality
equations: on 24 five-graviton rows (target 16 x the five-point IIA amplitude from C10, minus the five-point part of
the four-field terms), computed exactly at 4 primes of 31 bits, the four- and five-field rows together have rank 7 =
the count, the five-field rows add exactly the one missing direction (seen on 3 of the 24 rows), and the
scattering-amplitude coefficients of hhhh satisfy all 24 rows exactly. So all 7 coefficients of hhhh, the Lovelock
one included, are fixed by the T-duality equations and agree with the scattering-amplitude solution.

Unit: a conjugate class (a sector together with its P <-> Pb, G <-> Gb swap); 396 classes = 703 sectors at 4-8 fields.
The per-class record is the column "agreement of the two methods" of `../action/basis/minimal_basis_table.tsv`.

| fields | classes | equal, compared term by term | equal, through the uniqueness of the solution | equal in exact modular arithmetic | equal in floating point (odd parts) | zero in both, by symmetry or no term | zero in both, by computation |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 4 | 16 | 0 | 13 (a) | 0 | 0 | 3 | 0 |
| 5 | 47 | 0 | 41 | 0 | 0 | 4 | 2 |
| 6 | 90 | 0 | 83 | 0 | 0 | 2 | 5 |
| 7 | 125 | 83 | 33 | 0 | 0 | 5 | 4 |
| 8 | 118 | 81 | 0 | 31 | 2 | 2 | 2 |
| all | 396 | 164 | 170 | 31 | 2 | 16 | 13 |

(a) Including hhhh: 6 directions through the four-field rows, the Lovelock direction through the five-field rows (above).

How each kind of equality is established:

* **Compared term by term:** the two solutions are equal as exact rationals, coefficient by coefficient.
* **Through the uniqueness of the solution:** the T-duality equations of the class have a unique solution, because a
  complete set of terms reaches rank = count on the rows. The complete set is either the terms with nonzero
  coefficient themselves (when they already reach the count), or contractions of the sector's fields written out by
  an independent enumerator, alone or together with those terms. The scattering-amplitude solution satisfies every
  row exactly: over Q at 7 fields, and at 4-6 fields in exact modular arithmetic at every prime the rows were computed
  at (2 or 4 primes of 31 bits), the standard way of computing exactly with large rationals. A unique solution that
  both satisfy is one and the same solution (`../action/basis/README.md`, "How the coefficients are determined").
* **In exact modular arithmetic:** the scattering-amplitude equations, on their own rows, have a unique solution, and
  it equals the T-duality solution at every prime used: 2 to 102 primes depending on the class (the number for each class is in
  the column "agreement of the two methods"). For two of these classes (1201 and 2798 basis terms),
  `../checking-kit/` re-solves the stored T-duality equations and recovers the coefficients.
* **Floating point:** the two eight-field classes Pb^4 G^4 and Pb^4 G^3 Gb. Their parity-even parts are equal as
  exact rationals (9 of 9 and 13 of 13 coefficients). Their parity-odd parts (2 and 5 coefficients) were compared in
  floating point only: the scattering-amplitude values used in the comparison were decimals, and the T-duality
  rationals agree with them to 3.8e-11 and 1.7e-11 relative. For these 7 odd coefficients the agreement is therefore
  established to that precision, not exactly.

**F5^8:** the action in `../action/iib` writes the F5^8 sector as the term list `extra:F5x8` (2 terms) plus the F5^8
part of the full W(C,T) (`../action/iib/README.md`). The T-duality solution of the sector, on its basis of 7 terms,
equals this sum exactly, in all 7 coefficients.
