# The type IIB action at order alpha'^3 (bosonic, 4 to 8 fields, scheme U)

One file per sector, exact rationals: `sectors/<n>-fields/<sector>.tsv.gz` (656 sectors, 266,301 terms), plus the
F5^8 part of W(C,T) (`F5x8_WCT_macros_degree4.json`). This is exactly the action the IIB evaluator iibj
(`tools/iibj`) contracts, written out term by term.

**These coefficients are the unique solution of the complete set of T-duality equations from the IIA action, 4 to 8
fields, and equal the unique solution of the scattering-amplitude method** (`../../checks/README.md`, which also
gives the status of the Lovelock coefficient; per class: `../basis/minimal_basis_table.tsv`). At 4-6 fields the terms are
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
independent on-shell terms, `../basis/`), and the files list the basis coefficients as follows:

* **Only the nonzero coefficients** (the other basis directions have coefficient 0 and are not listed) in 27 classes:
  - 21 seven-field classes: GGGGGGF5, PGGGGGGb, PPGGGGbF5, PPPGGGbGb, PPPGGbF5F5, PPPPGbGbF5, PPPPPbGGb, PPPPbGGF5,
    PPPPbGGbF5, PPPPbPbGG, PPPbGGGG, hGGGGGG, hPGGGGF5, hPPGGF5F5, hPPGGGGb, hPPGGGbGb, hPPPGGbF5, hPPPPGbGb,
    hPPPPbGG, hPPPbPbF5F5, hPPPbPbGGb;
  - 6 eight-field classes: PPPPPbGGF5, PGGGGGGF5, PPPGGGGbF5, PPbPbPbGbGbGbGb, PbPbGGbGbGbGbGb, PbPbPbPbGGGbGb.

  The number of omitted directions of each is in the column "nonzero coefficients" of
  `../basis/minimal_basis_table.tsv` ("X of Y; the other N directions are 0").
* **Every basis coefficient, zeros included,** in every other seven- and eight-field class with nonzero terms (for
  example PPbGGGbGbF5, 2610 nonzero of 2612, and PPPbPbGGbF5F5, 95 of 96), and in the eight-field class
  P^2 F5^6 (both of its files, PbPbF5^6 and its conjugate PPF5^6), whose 8 coefficients are all 0.
* **Special cases:** hF5^6 (7 fields) is the W(C,T) piece (`low7:W(C,T) intrinsic 7`, 116 terms, not on a basis), its
  basis coefficients being all 0; F5^8 is described below; the other classes whose coefficients are all 0 have no
  file (`../basis/zero_sectors.tsv`).

The terms of a class are split between the files of its two members (a sector and its conjugate): the conjugate of
each term is in the other file, so each file holds one term per coefficient. A self-conjugate sector has one file,
which holds each basis term together with its conjugate, so it has twice as many terms as coefficients (except for a
term that is its own conjugate, as in hP^3Pb^3).

## Sources

`sources.json` lists the 371 term lists ("sources") in the evaluator's order, with their terms per sector. A source
name is a label of the evaluator, explained in `FORMAT.md`: `low4:...` to `low6:...` (the 4-6 field objects, including
the W(C,T) pieces with the Weyl tensor written as letter `C`), `low7:W(C,T) intrinsic 7`, `seven:...` and
`sevenfit:...` (7 fields), `eight:...` and `eight+:...` (8 fields), and `extra:F5x8` (F5^8); the F5^8 part of W(C,T),
which iibj computes from a tensor, is reported under `macro8:W(C,T)`. The labels say only how the evaluator assembles
its term lists; they have no bearing on the coefficients. The sector G^2 Gb^2 F5^3 (4183 coefficients) enters once.

**F5^8, counted once.** The F5^8 sector is the term list `extra:F5x8` (2 terms) plus the F5^8 part of the full
W(C,T) (`macro8:W(C,T)`). This sum equals the T-duality solution of the sector on its basis of 7 terms, exactly, in all
7 coefficients. P^4 F5^4 has all coefficients zero and is not loaded.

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
* The class-by-class counts of `../basis/minimal_basis_table.tsv` (column "nonzero coefficients") are those of these
  files.

How the files were written: they were exported from the evaluator's action in the computation's own build tree, and
read back and compared source by source and term by term (371 sources, 266,301 terms, 0 differences). After that
comparison the source labels of the seven-field term lists were shortened (a prefix removed from 113,251 labels,
`seven:<prefix>:<name>` to `seven:<name>`) and a bookkeeping field was dropped from `sources.json`; this changed no
coefficient, monomial, epsilon or term order. The export and comparison scripts need that build tree and are not
part of this repository.
