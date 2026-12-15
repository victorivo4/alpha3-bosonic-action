# The type IIB action at order alpha'^3 (bosonic, 4 to 8 fields, scheme U)

One file per sector, exact rationals: `sectors/<n>-fields/<sector>.tsv.gz` (656 sectors, 266,301 terms), plus the
F5^8 part of W(C,T) (`F5x8_WCT_macros_degree4.json`). This is exactly the action the IIB evaluator iibj
(`tools/iibj`) contracts, written out term by term. At 7 and 8 fields, the basis terms whose coefficient is 0 and which
the sector files do not list are in `zero_terms/<n>-fields/<sector>.tsv.gz` (407 coefficients, 800 terms, 64 files;
below), so that every basis coefficient at 7 and 8 fields is listed, zeros included (F5^8 aside, below).

**These coefficients are the unique solution of the complete set of T-duality equations from the IIA action, 4 to 8
fields, and equal the unique solution of the scattering-amplitude method** (`../../checks/README.md`, which also
shows how the Lovelock coefficient is fixed; per class: `../basis/minimal_basis_table.tsv`). At 4-6 fields the terms are
complete scheme-U expressions rather than a basis, so what the equations fix there is their on-shell content (their
amplitudes); at 7 and 8 fields they fix every basis coefficient.

| fields | sectors (files) | terms |
|--:|--:|--:|
| 4 | 15 | 796 |
| 5 | 67 | 9,784 |
| 6 | 145 | 69,886 |
| 7 | 214 | 124,341 |
| 8 | 215 | 61,494 |
| all | 656 | 266,301 |

plus, in the sector F5^8, the F5^8 part of W(C,T) (below), which iibj contracts from a tensor and not from a term list.

At 4-6 fields the terms are written as complete scheme-U expressions (named objects such as `K(R^4)` or the W(C,T)
pieces), not on a minimal basis. At 7 and 8 fields they are written on the basis of each class (count = the number of
independent on-shell terms, `../basis/`), and every basis coefficient is listed, zeros included, as follows:

* **All in the sector files** in 202 classes: every seven- and eight-field class with nonzero terms other than the
  27 classes and the two special cases below (for example PPbGGGbGbF5, 2610 nonzero of 2612, and PPPbPbGGbF5F5, 95 of
  96), and the eight-field class P^2 F5^6 (both of its files, PbPbF5^6 and its conjugate PPF5^6), whose 8 coefficients
  are all 0.
* **The nonzero coefficients in the sector files, the others (all 0) in `zero_terms/`** in 27 classes (352
  coefficients in `zero_terms/`, 299 at 7 fields and 53 at 8):
  - 21 seven-field classes: GGGGGGF5, PGGGGGGb, PPGGGGbF5, PPPGGGbGb, PPPGGbF5F5, PPPPGbGbF5, PPPPPbGGb, PPPPbGGF5,
    PPPPbGGbF5, PPPPbPbGG, PPPbGGGG, hGGGGGG, hPGGGGF5, hPPGGF5F5, hPPGGGGb, hPPGGGbGb, hPPPGGbF5, hPPPPGbGb,
    hPPPPbGG, hPPPbPbF5F5, hPPPbPbGGb;
  - 6 eight-field classes: PPPPPbGGF5, PGGGGGGF5, PPPGGGGbF5, PPbPbPbGbGbGbGb, PbPbGGbGbGbGbGb, PbPbPbPbGGGbGb.

  The column "nonzero coefficients" of `../basis/minimal_basis_table.tsv` gives the number of nonzero coefficients
  of each class out of its count.
* **All in `zero_terms/`** (all 0) in the six classes with count > 0 whose coefficients are all 0 and which have no
  sector file: F5^7, Pb F5^6, Pb^3 F5^4, hPP F5^4, hPb^3 F5^3 (7 fields) and Pb^4 F5^4 (8 fields), 47 coefficients
  (`../basis/zero_sectors.tsv`). The other zero classes at 7 and 8 fields, P^2 F5^6 aside (above), have count 0: no
  term exists.
* **Special cases:** hF5^6 (7 fields): its sector file holds the W(C,T) piece (`low7:W(C,T) intrinsic 7`, 116 terms,
  not on a basis), and its 8 basis coefficients, all 0, are in `zero_terms/`: the class is that piece plus 0 times each
  of its 8 basis terms. F5^8 is the term list `extra:F5x8` plus the F5^8 part of W(C,T) (below); this sum equals the
  T-duality solution on the 7-term basis of the class, whose 7 coefficients are not listed term by term.

The terms of a class are split between the files of its two members (a sector and its conjugate): the conjugate of
each term is in the other file, so each file holds one term per coefficient (in `sectors/` and in `zero_terms/`). A self-conjugate sector has one file,
which holds each basis term together with its conjugate, so it has twice as many terms as coefficients (except for a
term that is its own conjugate, as in hP^3Pb^3).

## Basis terms with coefficient 0 (`zero_terms/`)

`zero_terms/<n>-fields/<sector>.tsv.gz` (64 files, 800 terms, 407 coefficients: 350 at 7 fields, 57 at 8) have the
format of the sector files (`FORMAT.md`), with re = im = 0 on every line and the source label `zero:<class>` (the class
as named in `../basis/minimal_basis_table.tsv`; k numbers the terms of the class). `zero_terms/index.tsv` gives, per
class, the count, the number of coefficients in `sectors/` and in `zero_terms/` (they add up to the count), how the
basis was completed, and the terms per file. Conjugates follow the rule above: in the self-conjugate classes
hPPPbPbF5F5 and hPPPbPbGGb each term is listed with its conjugate; the terms of F5^7 and hF5^6 are their own
conjugates (one line each).

The evaluator does not read this folder (it reads `sectors/` and `sources.json`, which are unchanged). These terms add 0
to L, so no number computed from the action changes.

Each of these terms belongs to a complete basis of its class on which the T-duality equations of the class were
solved (column "how the basis was completed" of `zero_terms/index.tsv`):

* *solve* (10 classes: the six eight-field classes above, P^4 F5^4, hPPGGGbGb, hF5^6 and hPP F5^4): the class was
  solved on a complete basis of count terms (rank = count); these are the basis terms whose coefficient came out 0.
* *completion* (the other 20 seven-field classes above): the terms in the sector files span fewer directions than the
  count; these are contractions of the class's fields, written out by an independent enumerator, that complete them.
* *zero target* (F5^7, Pb F5^6, Pb^3 F5^4, hPb^3 F5^3): contractions of the class's fields from the same enumerator,
  count of them; the target of the T-duality equations vanishes on every row of the class, at 4 primes.

Checks, per class, on the stored T-duality rows (part of the computation's record, not of this repository), modulo the
prime 2147483629 (a rank modulo a prime is at most the rank over Q, so rank = count modulo the prime proves it):

1. the terms of the class in `sectors/` and `zero_terms/` together have rank = count on the rows: they are a complete
   basis. The terms in `sectors/` are, monomial for monomial, the terms the rows were computed with.
2. Solving the rows on this complete basis gives back the coefficients in `sectors/` and 0 on every term of
   `zero_terms/` (rank = count, no row left over). The coefficients in `sectors/` satisfy the rows exactly over Q
   (seven fields: checked over Q when the rows were stored; eight fields: exact solves), so this is the unique
   solution over Q. In the zero-target classes the target is 0 on every row at all 4 primes, so every coefficient is 0.
3. Recounted from the files: each of the 237 seven- and eight-field classes with count > 0, except F5^8 (above), lists
   count coefficients across `sectors/` and `zero_terms/` (hF5^6: the 8 of `zero_terms/`, besides its W(C,T) piece).

## Sources

`sources.json` lists the 371 term lists ("sources") in the evaluator's order, with their terms per sector. A source
name is a label of the evaluator, explained in `FORMAT.md`: `low4:...` to `low6:...` (the 4-6 field objects, including
the W(C,T) pieces with the Weyl tensor written as letter `C`), `low7:W(C,T) intrinsic 7`, `seven:...` and
`sevenfit:...` (7 fields), `eight:...` and `eight+:...` (8 fields), and `extra:F5x8` (F5^8); the F5^8 part of W(C,T),
which iibj computes from a tensor, is reported under `macro8:W(C,T)`. The labels say only how the evaluator assembles
its term lists; they have no bearing on the coefficients. The sector G^2 Gb^2 F5^3 (4183 coefficients) enters once.

**F5^8, counted once.** The F5^8 sector is the term list `extra:F5x8` (2 terms) plus the F5^8 part of the full
W(C,T) (`macro8:W(C,T)`). This sum equals the T-duality solution of the sector on its basis of 7 terms, exactly, in all
7 coefficients. `U_hhhF5F5`, `U6_hhF5F5F5F5` and `extra:F5x8` together convert K(R^4), written with the Riemann tensor, to K(C^4) with the Weyl tensor; the stored metric + F5 action therefore equals 768 Re W(C,T). P^4 F5^4 has all coefficients zero and is not loaded (its 4 basis terms, with coefficient 0, are in
`zero_terms/`).

**The F5^8 part of W(C,T).** From the frame components of F5, iibj builds the rank-6 tensor
B = 3 T0 - X, T0_{abc,def} = F_{abcmn} F_{def}^{mn}, X_{abcdef} = sum_{i,j} (-1)^(i+j) T0_{(abc without i, d_j),(def without j, a_i)},
and adds, over the rows of `F5x8_WCT_macros_degree4.json` whose four factors are all `A` (five rows), the weight
times the contraction of four copies of B with the row's labels, divided by 48^4 (`tools/iibj/action.py`, `b48` and
`_evaluate`). The file holds all 13 degree-4 macro rows of W(C,T).

## Normalization and conventions (short; the full list is in `conventions/CONVENTIONS.md`)

The Weyl^4 part of the Lagrangian is 768 W (W of Gross-Witten / Gubser-Klebanov-Tseytlin). The physical action is

    S = (1/2 kappa^2) Int d^10x sqrt(-g_E) [ R + ... + (gamma/768) e^{-3 phi/2} L ],   gamma = zeta(3) alpha'^3 / 8,

with g_E = e^{-phi/2} g_str the Einstein-frame metric (Lorentzian signature) and L the sum of all terms here (the tree weight e^{-3 phi/2} and sqrt|g_E| are not in the terms). Field-redefinition
scheme U. Supersymmetry fixes each supersymmetric invariant up to one overall constant c_w; these constants are kept
free (the stored values are those of tree level, `conventions/CONVENTIONS.md` §3.8), and no SL(2,Z) relation is
imposed. Letters: R the Riemann tensor of the Einstein metric (C its
Weyl tensor, only in W(C,T) pieces), P = (dphi + i e^phi dchi)/2 and its conjugate Pb,
G = e^{phi/2}(F3 - chi H3) - i e^{-phi/2} H3 and Gb, F5 self-dual; derivatives D = nabla - i q Q, q(P) = 2, q(G) = 1,
q(Pb) = -2, q(Gb) = -1, Q = -e^phi dchi/2. The terms are already expanded with their conjugates, so
L = sum over terms of (re + i im) x monomial is real. Epsilon terms use the lower epsilon with
epsilon_{0...9} = +sqrt|g|. Format: `FORMAT.md`.

## Checks of this folder

* Through the evaluator: `tools/tests_iibj/blackbrane.py` (AdS5 black brane x S5, a = 1/2) gives 8640.000000001863
  from these files (768 * 180 * a^4 = 8640; the 1.9e-9 is the roundoff of the scheme-U cancellation).
* Against an independent contraction code: `examples/iib/lm_pw/pw_one_point.py` (Pilch-Warner, all charge-0 terms,
  including the eight-field sectors) agrees with an independently computed value to 3.9e-8, within the evaluator's
  error estimate.
* The class-by-class counts of `../basis/minimal_basis_table.tsv` (column "nonzero coefficients") are those of the
  files in `sectors/` and `zero_terms/`.
* `zero_terms/`: the checks listed in its section above.

How the files were written: they were exported from the evaluator's action in the computation's own build tree, and
read back and compared source by source and term by term (371 sources, 266,301 terms, 0 differences). After that
comparison the source labels of the seven-field term lists were shortened (a prefix removed from 113,251 labels,
`seven:<prefix>:<name>` to `seven:<name>`) and a bookkeeping field was dropped from `sources.json`; this changed no
coefficient, monomial, epsilon or term order. The export and comparison scripts need that build tree and are not
part of this repository.
