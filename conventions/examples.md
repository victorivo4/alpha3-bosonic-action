# Examples for CONVENTIONS.md

## 1. Reading a C10 table term and checking the IIA Weyl⁴ normalisation

This script reads table terms in the C7/C10 format (`c`, `m`, `eps`; see CONVENTIONS.md section 2.4) and
evaluates them on a curvature tensor in a Euclidean orthonormal frame. The three terms are the terms with
nonzero coefficient of the C10 table `Rx4.even` (`action/iia/c10/tables/Rx4.even.json.gz`), which lists its 7 basis
terms; the other four have coefficient 0. It compares the result with 48·W₅(R, 0), where
W₅(C, 0) = −½ M₁ + M₂ is the pure-gravity Weyl⁴ invariant.

Only Python 3 and numpy are needed. Run it with `python3 -I check_rx4.py`.

```python
import numpy as np

# The three terms with nonzero coefficient of C10 Rx4.even, as stored: coefficient [num, den], letters with
# [derivative labels] and [slot labels]; every label appears twice.
TERMS = [
    {"c": [-24, 1], "m": [["R", [], [0, 1, 2, 3]], ["R", [], [0, 1, 4, 5]], ["R", [], [2, 4, 6, 7]], ["R", [], [3, 6, 5, 7]]], "eps": None},
    {"c": [24, 1],  "m": [["R", [], [0, 1, 2, 3]], ["R", [], [0, 1, 4, 5]], ["R", [], [2, 6, 4, 7]], ["R", [], [3, 6, 5, 7]]], "eps": None},
    {"c": [48, 1],  "m": [["R", [], [0, 1, 2, 3]], ["R", [], [0, 4, 2, 5]], ["R", [], [1, 6, 4, 7]], ["R", [], [3, 7, 5, 6]]], "eps": None},
]
LABELS = 'abcdefghijklmnopqrstuvwxyz'


def evaluate(terms, letters):
    """Sum of c * monomial. letters: {'R': array with 4 indices}. Undifferentiated letters and no epsilon only."""
    total = 0.0
    for t in terms:
        assert t["eps"] is None and all(not ders for _, ders, _ in t["m"])
        spec = ','.join(''.join(LABELS[i] for i in slots) for _, _, slots in t["m"]) + '->'
        total += t["c"][0] / t["c"][1] * np.einsum(spec, *[letters[name] for name, _, _ in t["m"]])
    return total


def random_curvature(n=10, seed=1):
    """A tensor with all Riemann symmetries (pair, antisymmetry, cyclic): sum of S∧S for symmetric S."""
    rng = np.random.default_rng(seed)
    R = np.zeros((n,) * 4)
    for _ in range(4):
        S = rng.normal(size=(n, n)); S = S + S.T
        R += np.einsum('ac,bd->abcd', S, S) - np.einsum('ad,bc->abcd', S, S)
    return R


def weyl(R):
    n = R.shape[0]; g = np.eye(n)
    Ric = np.einsum('abad->bd', R)                 # Ric_bd = R_abad (CONVENTIONS.md section 2.4)
    P = (Ric - np.trace(Ric) * g / (2 * (n - 1))) / (n - 2)
    return R - (np.einsum('ac,bd->abcd', g, P) + np.einsum('bd,ac->abcd', g, P)
                - np.einsum('ad,bc->abcd', g, P) - np.einsum('bc,ad->abcd', g, P))


def w5(C):
    M1 = np.einsum('abcd,abef,cegh,dgfh->', C, C, C, C)
    M2 = np.einsum('abcd,aecf,bgeh,dgfh->', C, C, C, C)
    return -0.5 * M1 + M2


for name, X in (('Weyl', weyl(random_curvature())), ('Riemann', random_curvature())):
    j8 = evaluate(TERMS, {'R': X})
    print(f'{name}: C10 Rx4.even = {j8:.12e}, 48 W5 = {48 * w5(X):.12e}, ratio {j8 / (48 * w5(X)):.15f}')
```

Output when this file was written (numpy 2, one run):

    Weyl: ratio 1.000000000000007
    Riemann: ratio 1.000000000000010

So the C10 four-Riemann table is 48 W₅ = 48 W in J8 units; ×16 gives the 768 W of the IIB normalisation. With the IIA prefactor
ζ(3)α′³/(384·2κ₁₀²) this is (ζ(3)α′³/8)/(2κ₁₀²) · W = γ W/(2κ₁₀²), the GKT normalisation (CONVENTIONS.md
sections 2.3, 3.4 and 6.1). This is a check of the stored table, not a new convention.

## 2. Assembling the IIB F5⁸ Lagrangian

Use exactly one of the two descriptions (CONVENTIONS.md section 3.6):

1. The term list `extra:F5x8` (`tools/iibj/data/F5x8_D0_U_exact_terms_filing.txt`; 2 nonzero coefficients, class real_as_is), plus the F5⁸ part of
   768 Re W₅(C, T₅): rows 16–20 of the W₅ table, each T replaced by
   B_{abc,def} = (1/16) Π(F_{abcmn}F_{def}^{mn} − 3 F_{abfmn}F_{dec}^{mn}). This is what iibj does
   (`extra:F5x8` and `macro8:W(C,T)`).
2. The T-duality solution of the F5⁸ sector on its 7-term basis, which already contains that four-T piece.

Then multiply by √(−g_E) e^{−3φ/2} and the prefactor (γ/768)/(2κ₁₀²), γ = ζ(3)α′³/8.
