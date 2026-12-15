# Conventions

Read this file before you use any coefficient or evaluator in this repository. It fixes the fields, frames,
signs, normalisations, conjugation rules and names of the published type IIA and type IIB α′³ bosonic actions.

**The reference notation:**
- IIA: the notation of the J8 density (`source/j8/`, section 2).
- IIB: the notation in which the T-duality computation is written, which is also the form in which the evaluator iibj
  holds the action and in which `action/iib/` stores it (section 3).

Other conventions (those of the scattering-amplitude computation, and other notations) appear only in section 7, as exact
translations into the reference. All published files are already in the reference notation; no
conversion is needed to use them.

Worked examples (one per theory) are in section 6; a script that checks the IIA four-Riemann normalisation is in
[examples.md](examples.md).

---

## 1. Reference notation at a glance

Notation: g_str is the string-frame metric and g_E the Einstein-frame metric; the string coupling is written e^φ
(e^{φ₀} for a constant dilaton), never g_s, to avoid confusion with the metric.

| | type IIA (reference: the J8 export) | type IIB (reference: the T-duality code / iibj, as stored in `action/iib/`) |
|---|---|---|
| metric | h = e^{−2φ/3} g_str, the base metric of the eleven-dimensional circle lift | Einstein metric g_E = e^{−φ/2} g_str |
| other fields | ρ = e^{2φ/3}; F₂ = dC₁, H₃ = dB₂, F₄ = dC₃ + B₂∧F₂, dF₄ = H₃∧F₂ | P = ½(dφ + i e^φ F₁), G = e^{φ/2} F₃ − i e^{−φ/2} H₃ (F₃ the Buscher-image RR three-form), Pb, Gb conjugates, F5 self-dual; charges q(P) = 2, q(G) = 1 |
| letters in the files | R (Riemann of h), H, F2, F4, P (= derivatives of φ) | R (Riemann of g_E), C (Weyl, only in W(C,T) pieces), P, Pb, G, Gb, F5 |
| derivatives | ordered Levi-Civita derivatives of h, outermost first | D = ∇ − iqQ, Q = −e^φ F₁/2, outermost first |
| curvature | [∇_a,∇_b]V^c = R^c_{dab}V^d, Ric_bd = R_abad | the same |
| ε in a monomial | Lorentzian ε_{0…9} = +1 in an oriented orthonormal frame, time first (= +√\|h\|); stored tables realise it in a Euclidean frame with a factor −i (§2.5) | ε_{0…9} = +√\|g\| (+1 in an oriented orthonormal frame, time first) — the same as IIA |
| correction | ΔS = ζ(3)α′³/(384·2κ₁₀²) ∫d¹⁰x √−h ρ^{−2} J8 | ΔS = (γ/768)(1/2κ₁₀²) ∫d¹⁰x √−g_E e^{−3φ/2} L, γ = ζ(3)α′³/8 |
| hidden factor per term | ρ^{n(F2)−n(H)} | none |
| units | J8 units (P8 = 16·J8) | P8 units: L ⊃ 768 W on Weyl⁴, = 16 × J8 units |
| coefficient | exact rational c = [num, den] | exact complex rational re + i·im; conjugate terms already written out, so L is real |
| files | `action/iia/c7/tables/`, `action/iia/c10/tables/` (`<sector>.<parity>.json.gz`; 14 C7 tables plain `.json`) | `action/iib/sectors/<n>-fields/<sector>.tsv.gz` + `F5x8_WCT_macros_degree4.json` |
| on/off shell | C7 off shell; C10 only on solutions (§2.7) | scheme U lower terms + 7–8-field on-shell bases; valid as one set only (§3.6) |

---

## 2. Type IIA — reference: the J8 export

### 2.1 Fields and frames

Reference:

    ds²₁₁ = h_ij dx^i dx^j + ρ² (dz + C₁)², ρ = e^{2φ/3}, h = e^{−φ/6} g_E = e^{−2φ/3} g_str,
    H₃ = dB₂, F₂ = dC₁, F₄ = dC₃ + B₂ ∧ F₂, dH₃ = 0, dF₂ = 0, dF₄ = H₃ ∧ F₂.

The eleven-dimensional fields are C₍₁₁₎ = C₃ + B₂ ∧ (dz + C₁), G₄ = F₄ + H₃ ∧ (dz + C₁); orientation
vol₁₁ = vol₁₀ ∧ dz; κ₁₀² = κ₁₁²/L with L = 2π√α′ and 2κ₁₀² = (2π)⁷α′⁴; periodic fermions on the circle.
A different C₃ convention must be translated together with these signs (section 7.2).

| frame | metric | relation to h |
|---|---|---|
| h frame (reference) | h | base metric of the circle lift |
| string | g_str | g_str = ρ h = e^{2φ/3} h |
| Einstein | g_E | g_E = e^{φ/6} h (so g_str = e^{φ/2} g_E) |
| eleven-dimensional | g₁₁ | h + ρ²(dz + C₁)² |

Form norms: |F_p|²_h = F_{i₁…i_p} F^{i₁…i_p}/p!.

### 2.2 Two-derivative action

Up to boundary terms:

    S₀ = (1/2κ₁₀²) ∫d¹⁰x √−h [ ρ R(h) − ½ ρ³ |F₂|² − ½ ρ |F₄|² − ½ ρ^{−1} |H₃|² ] + S_CS,
    S_CS = −(1/(6·2κ₁₀²)) ∫ ( B₂ ∧ F₄ ∧ F₄ + 2 C₃ ∧ F₄ ∧ H₃).

The dilaton kinetic term is inside ρR(h); in Einstein frame it is −½(∇φ)².

### 2.3 Normalisation of the α′³ correction

    ΔS₈ = ζ(3) α′³ / (384 · 2κ₁₀²) ∫ d¹⁰x √−h ρ^{−2} J₈[h, φ, F₂, H₃, F₄]

- **J8 units.** All IIA files are in J8 units. P8 = 16·J8, with prefactor ζ(3)α′³/(6144·2κ₁₀²), is the
  normalisation used on the IIB side, in which (t₈t₈ − ⅛ε₁₀ε₁₀)R⁴ (Euclidean ε) has coefficient 1. Convert at most once, outside the polynomial.
- **Hidden weight.** Each monomial O carries ρ^{n(F₂)−n(H)}; the tables are written as if ρ = 1 at the point:

      ΔS = ζ(3)α′³/(384·2κ₁₀²) ∫ d¹⁰x √|h| ρ^{−2} Σ_i c_i ρ^{n(F₂)−n(H)} O_i

  Derivatives act on the fields only, never on this factor. In the export the Kaluza–Klein factors stand
  outside the derivatives: (∇_h)ⁿF₂,KK ↦ ρ(∇_h)ⁿF₂, (∇_h)ⁿH₃,KK ↦ ρ^{−1}(∇_h)ⁿH₃, and an n > 0 derivative of the
  auxiliary s becomes (2/3)(∇_h)ⁿφ.
- **Einstein frame.** √g₁₁ = e^{−φ/6}√g_E, ρ^{−3} = e^{−2φ}, e^{8φ/12} = e^{2φ/3}: an overall e^{−3φ/2}; this
  factor alone fixes no dilaton-gradient term.
- **String frame.** Measure √|g_str| e^{−14φ/3}; with J8[h] = e^{8φ/3} J8[g_str] at constant φ the overall weight
  is e^{−2φ} (from the frame relations of §2.1).
- **Weyl⁴.** On a Weyl tensor J8 = (t₈t₈ − ⅛ε₁₀ε₁₀)R⁴/16 = 48 W (Euclidean ε) (W of Gubser–Klebanov–Tseytlin, GKT), so
  (ζ(3)α′³/384)·48 W = γ W, γ = ζ(3)α′³/8. The C10 four-Riemann table equals 48 W₅(R,0) (section 6.1).
- On a flat product background with vanishing connection and constant endomorphism, J8 = Tr(E⁴).

### 2.4 Curvature and covariant derivatives

- [∇_a, ∇_b] V^c = R^c_{dab} V^d, R_ab = R^c_{acb}, R > 0 on round spheres; in an orthonormal frame
  Ric_bd = R_abad, "as in the export". All derivatives are Levi-Civita of h, also on earlier derivative
  indices; all indices are contracted with h^{−1}.
- **Ordered derivatives.** A monomial is its exact written form, leftmost derivative outermost, no implicit
  symmetrisation. Order matters for the mixed-symmetry parts of ∇³φ and higher and for the
  antisymmetric part of ∇∇F₂. C7 uses these literal ordered covariant derivatives in every table, as the
  export writes them; no table is order-averaged and nothing has to be added to the tables.
- **Letter.k notation.** An atom is a letter with k ordered derivatives: `R.0`, `H.1`, `F2.2`, `F4.0`,
  `P.1` = ∇φ, `P.2` = ∇∇φ; a dilaton atom has k ≥ 1, and undifferentiated φ appears only in ρ.
- **Stored form**: `{"col": k, "c": [num, den], "m": [[letter, [derivative labels,
  outermost first], [slot labels]],...], "eps": null | [10 labels]}`; R 4 slots, H 3, F2 2, F4 4, P 0; each label
  occurs twice (counting `eps`) and is contracted.
- **Weights.** R counts 2, H, F₂, F₄ count 1, φ its number of derivatives, each further derivative 1; total 8.

### 2.5 ε, parity and Clifford tensors

- **The export.** Its numerical Clifford tensor C has C(∅) = 1, vanishes at odd length below eleven, obeys
  C_{a₁…a₂ₘ} = Σ_{j=2}^{2m} (−1)^j δ_{a₁a_j} C_{a₂…â_j…a₂ₘ}, and at odd length ≥ 11
  C_I = −i Σ_{S⊂I,|S|=11} sgn(S, S^c) ε_S C_{S^c}; the eleven-dimensional Clifford volume is −i; C_alt is C
  antisymmetrised with unit weight within each recorded gamma block; the spinor dimension 32 is separate.
  Orientation vol₁₁ = vol₁₀ ∧ dz.
- **In ten-dimensional monomials** this is the Lorentzian ε_{0…9} = +1 in an oriented h-orthonormal frame with time
  first, signature (−,+,…,+); the T-duality code reads the C10 tables with exactly this tensor, ε_{0…9} = +√|h|.
- **How the stored tables realise it.** The tables were determined in an oriented orthonormal *Euclidean* frame with
  ε_{0…9} = +1, so every ε term carries a factor −i (the Wick factor relating that frame to the Lorentzian ε).
  The sign is fixed by the AdS₄×CP³ gate: with the opposite
  Wick factor the odd tables change sign; the exact and floating-point evaluator paths apply
  it identically (§2.6, check 1 in [checks/](checks/)).
- **Parity rule.** J8 is nonzero in at most one parity per field content: n(F₂) + n(F₄) even, and ε present iff
  n(H) + n(F₂) is odd.

### 2.6 Lorentzian input to the evaluator

The C7/J evaluator (`tools/C7/J`) contracts in a Euclidean orthonormal frame of h:
- Lorentzian input has the time coordinate first; a frame component with n time indices is multiplied by (−i)ⁿ
  (`core.wick`: i³ = −i per time index for orientation +1, i for orientation −1).
- ε terms carry −i. Both evaluator paths apply it once, after the contraction, with the
  orientation (check 1 in [checks/](checks/)):
  - *exact* (`core.evaluate_with`): every leaf component carries (−i)ⁿ for n time indices (`core.wick`); the value of
    an odd term is then multiplied by −i × orientation (the factor `(p − r)·eps_factor`, r the root of −1 used for
    i; `background.Point.eps_factor` is the orientation times the product of the square roots chosen for the frame
    modulo p);
  - *floating point, real Lorentzian background* (`floating.Point.wick`, `exec.c` built with `REAL`): a component is
    stored as the real x of x(−i)ⁿ; the contraction lists carry −1 for each contracted pair of time indices and for
    an antisymmetric index set that contains 0; the ε is stored as 1. The run therefore returns an odd term's value
    divided by i; `program.run` multiplies odd terms by i, which gives back the value of the complex mode (without the
    ε factor), and `floating._totals` then multiplies odd terms by −i × orientation, exactly as the exact mode does.
    So "odd terms × i afterwards" only undoes the real storage; the −i of the ε term is applied once in both modes.
  - On AdS₄×CP³ (`backgrounds/ads4_cp3.py`, z = 1/2, C7, both orientations) the floating-point run (real
    arithmetic) and the exact run give the same odd total, −2,566,080 (+2,566,080 for orientation −1), and the same
    value in each of the 10 odd sectors to 4.5e-16 relative; the even part, 2,123,712, does not depend on the
    orientation.
- The reported J8 is the Lorentzian density; S = prefactor × ∫ d¹⁰x √|h| ρ^{−2} J8. For thermal
  quantities the Euclidean action is I_E = −i S_L and the free energy F = T·I_E, so δF = −(prefactor) ∫ d⁹x √|h| ρ^{−2} J8
  (static background, time integral taken out).

### 2.7 The two published IIA forms: C7 and C10

| | C7 (`action/iia/c7/tables/`) | C10 (`action/iia/c10/tables/`) |
|---|---|---|
| what | J8 exactly, off shell: 382 tables, a complete basis of 450,567 local terms (every coefficient listed, 422,771 nonzero), up to 6 derivatives on a letter | J8 reduced with the two-derivative equations and integration by parts: 790 tables, a complete on-shell basis of 108,855 terms (every coefficient listed, 105,559 nonzero), at most 2 derivatives on a letter (one on R) |
| `stage` | `native` | `onshell` |
| valid on | any background | **solutions of the two-derivative equations only** |
| density at a point | J8 | differs from C7 by a total derivative; equal only on homogeneous solutions |
| integrated action | yes | yes, equal to C7 on solutions (boundary terms aside) |

Black D0 at r = 1: C7 J8 = −116894.47,
C10 J8 = 431320199.29, same free-energy coefficient A = −544540815/2816. Never add C7 and C10, and never
append raw flux terms to a metric polynomial simplified with zero-flux equations. C7 sums to J8 exactly with
no identity applied.

**How C10's basis was chosen** (check 2 in [checks/](checks/); the reduction code is not part of this repository). C10 was built field count by
field count; each count is a set of joint solves over groups of sectors coupled by the field equations,
with the native C7 terms plus all terms handed up from lower field counts as the target.
The solver eliminates the least preferred columns first, so the basis kept is the earliest independent set in this
order of the columns:
1. at four fields only, a declared list of monomials first: the four-field
   reference monomials of the NS–NS and RR sectors (monomials only; their coefficients are not used to choose
   pivots), one extra monomial completing the seven-dimensional R⁴ basis, and four HF₄²P scalar monomials.
   At one to three fields everything reduces to zero; at five to eight fields there
   is no such list;
2. then the following criteria, in this order, smaller first:
   (i) 1 if a letter carries a contracted derivative pair (a repeated derivative label, e.g. ∇^a∇_a on one
   letter, which includes ∇²φ), an R has an index shared between its two pairs (Ricci tensor or scalar), or an H, F₂
   or F₄ has its innermost derivative contracted into its own slots (a divergence), else 0; (ii) the largest number of
   derivatives on one letter; (iii) the total number of derivatives on R, H, F₂, F₄ letters (P letters not counted);
   (iv) the string `json.dumps((m, eps), separators=(",", ":"))` of the canonical monomial.

The one- to four-field tables of C10 were built this way in a first stage, and the five- to eight-field tables in a
second stage with the same rule. Consistency on the published
tables: no basis column and no nonzero term of C10 has criterion (i) = 1, at most 2 derivatives sit on one letter
and at most 1 on R.

### 2.8 Two-derivative field equations (h frame): the equations on whose solutions C10 is valid

C10 is the α′³ action only on solutions of the field equations of S₀ (§2.2). In the reference notation (X·X is the
full contraction without 1/p!, |F_p|² = F_p·F_p/p!, ε_{0…9} = +√|h|, Ric_ab = R^c_{acb}), these are the equations
the C10 reduction substitutes (`C7/C/eom.py` and the `eom_rewrite.py` it imports, in the reduction code, which is not part
of this repository), and they follow from S₀
(check 3 in [checks/](checks/)):

    Ricci: R_ab = (2/3)∇_a∇_bφ + (4/9)∇_aφ∇_bφ + ½ρ² F₂_ax F₂_b^x + ¼ρ^{−2} H_axy H_b^xy + (1/12) F₄_axyz F₄_b^xyz
                    − (1/6) h_ab (ρ^{−2}|H|² + |F₄|²)
    scalar: R = (3/2)ρ²|F₂|² + ½|F₄|² − ½ρ^{−2}|H|²
    φ: ∇²φ = −(2/3)(∇φ)² + (3/4)ρ²|F₂|² + ¼|F₄|² − ½ρ^{−2}|H|²
    C₁: ∇^x F₂_xa = −2 ∇^xφ F₂_xa + (1/6) ρ^{−2} F₄_axyz H^xyz
    B: ∇^x H_xab = (2/3) ∇^xφ H_xab + ½ ρ² F₄_abxy F₂^xy − (1/1152) ρ ε_{c₁…c₈ab} F₄^{c₁…c₄} F₄^{c₅…c₈}
    C₃: ∇^x F₄_xabc = −(2/3) ∇^xφ F₄_xabc + (1/144) ρ^{−1} ε_{c₁…c₇abc} H^{c₁c₂c₃} F₄^{c₄…c₇}

together with the Bianchi identities dF₂ = 0, dH = 0, dF₄ = H∧F₂. When the reduction substitutes a line into a
monomial, the right side carries the power of ρ shown (it is the change of the hidden weight ρ^{n(F₂)−n(H)}), and
outer derivatives act on that power by the Leibniz rule, ∇ρ^k = (2k/3)ρ^k∇φ.

Derivation from S₀. The metric variation gives
ρ(R_ab − ½h_abR) + h_ab∇²ρ − ∇_a∇_bρ − ½Σ_p f_p [(F_p·F_p)_ab/(p−1)! − ½h_ab|F_p|²] = 0 with f = ρ³, ρ^{−1}, ρ for
F₂, H, F₄; S₀ has no derivative of φ in the h frame, so the φ variation is the scalar line; the trace of the metric
equation with the scalar line gives ∇²ρ = ½ρ³|F₂|² + (1/6)ρ|F₄|² − (1/3)ρ^{−1}|H|², which is the φ line
(ρ = e^{2φ/3}); putting both back gives the Ricci line. The C₃ variation of S_CS is −∫δC₃∧F₄∧H (gauge covariant);
the C₁, B, C₃ lines are the Euler–Lagrange equations of C₁, B, C₃ at a point where the potentials vanish (a gauge
choice; the lines themselves are gauge invariant).

Check (numerical, `checks/item3_iia_field_equations.py`): random polynomial fields in ten dimensions (Lorentzian metric,
time first, all fields nonzero), the Euler–Lagrange expressions of S₀ at a point computed from S₀ itself
(complex-step derivatives in the jet variables, fourth-order finite differences in x, the Chern–Simons term as
∫ω = ∫d¹⁰x ω_{0…9}). On two jets the C₁, B and C₃ lines equal the
Euler–Lagrange expressions divided by √|h|ρ^k (k = 3, −1, 1) with ratio exactly 1, to at most 6e-10 relative, the
source terms (F₄·H, εF₄F₄, εHF₄) being 20–54% of the divergence terms, so their coefficients and signs are tested
(including ε_{0…9} = +√|h| together with the orientation of the Chern–Simons integral); the Ricci, scalar and φ lines
equal the combinations the derivation predicts, −E_ab + h_ab(trE/9 + E_φ/12), (3/2)E_φ and −trE/6 + E_φ (E_ab and E_φ
the metric and dilaton Euler–Lagrange expressions divided by √|h|ρ, indices lowered), to at most 2e-8 relative
(finite-difference precision).

Other checks of these equations: the T-duality code's core tests check the φ and Ricci lines on its eleven-dimensional
perturbiner ("dilaton EOM × X = 0 and Ricci EOM × X = 0 (nonzero parts cancel, n = 6)"); the
C7/J evaluator checks a background against eleven-dimensional supergravity (`onshell.py`; it accepts either sign of
the G∧G term, so it does not test the sign of the ε terms).

---

## 3. Type IIB — reference: the T-duality computation and the stored action

### 3.1 Fields and letters as the T-duality code builds them

The T-duality code produces every IIB field as the exact nonlinear Buscher image of the IIA (h-frame) perturbiner along the
circle y = x⁹ with σ = −1:

    g^B_S = base + r₂^{−1}(dy + k_B)², B^B = B^A_hor + k_A ∧ k_B + k_A ∧ dy, φ_B = φ_A − ½ log r₂,
    f₁ = −F₂ᵛ, f₃ = h₃ + v₂ ∧ (dy + k_B), f₅ = h₅ + v₄ ∧ (dy + k_B),

with F₂^A = v₂ − f₁∧(dy + k_A), F₄^A = v₄ − h₃∧(dy + k_A), k_A = g^A_{my}/g^A_{yy}, k_B = B^A_{my},
r₂ = g^A_{S,yy}, and h₅ built from v₄ so that F5 is self-dual. Then:

| letter | as built in the T-duality code | U(1) charge q |
|---|---|---|
| metric | g_E = e^{−φ/2} g_str (Einstein) | |
| P | ½(dφ + i e^φ f₁) | +2 |
| Pb | ½(dφ − i e^φ f₁) | −2 |
| G | e^{φ/2} f₃ − i e^{−φ/2} H, H = dB^B | +1 |
| Gb | e^{φ/2} f₃ + i e^{−φ/2} H | −1 |
| F5 | f₅ (the full self-dual five-form, not halved) | 0 |
| R | Riemann tensor of g_E | 0 |
| C | Weyl tensor of g_E, C = R − (η∧Ric)/8 + R(η∧η)/72 (only in W(C,T) pieces) | 0 |
| Q | −e^φ f₁/2 (internal) | |

- Covariant derivative on a charged letter: D = ∇ − iqQ (the code adds −iq Q ⊗ T to ∇T);
  derivative labels outermost first.
- Curvature sign as in IIA: [∇_a,∇_b]V^c = R^c_{dab}V^d; Ricci R_mn = R^a_{man}.
- Tree weight √|g_E| e^{−3φ/2}, provided by the evaluator, not part of a term.
- At linear order (plane waves on τ = i) these are P = (dφ + i dC₀)/2, G = dC₂ − i dB, F5 = ⋆F5.
- f₃ is the RR three-form of the Buscher image, and it is the gauge-invariant F̃₃ = F₃ − χH₃ (F₃ = dC₂), not a
  closed F₃ (check 4 in [checks/](checks/)). With e = dy + k_A, e′ = dy + k_B and the horizontal part H
  of both B-fields' strengths, the maps above give H^A = H + dk_B∧e and H^B = H + dk_A∧e′; the IIA identities
  dF₂ = 0, dF₄ = H^A∧F₂ split into df₁ = 0, dv₂ = −f₁∧dk_A and dh₃ = H∧f₁ − dk_B∧v₂. Hence
  df₃ = dh₃ + dv₂∧e′ + v₂∧dk_B = H∧f₁ − f₁∧dk_A∧e′ = H^B∧f₁. With f₁ = dχ (P = ½(dφ + i e^φ f₁) is iibj's
  ½(dφ + i e^φ dχ)) this is df₃ = −dχ∧H₃ = d(dC₂ − χH₃). Checked exactly (sympy, random polynomial potentials,
  the T-duality code's maps). It is also the condition for DG = P∧Gb, which iibj's tests check to 1e-15:
  from the letters, DG − P∧Gb = e^{φ/2}(df₃ + f₁∧H₃).

The evaluator iibj (copied in `tools/iibj`) builds the same letters from coordinates:
P = (dφ + i e^φ dχ)/2, Q = −e^φ dχ/2, G = e^{φ/2}(F₃ − χH₃) − i e^{−φ/2} H₃, F5 the complete self-dual
five-form, R the Riemann tensor of the Einstein metric ("positive on spheres"), D = ∇ − iqQ.
Its unit tests check D_[aP_b] = 0, DG = P∧Gb, the commutator [D_a,D_b]P with Riemann and U(1) terms and both
Bianchi identities to 1e-15. iibj's letters and contraction agree with an independent code on PW,
sector by sector, to 1e-11 or better (one sector 3e-8), and iibj's reading of the seven-field sector GGGbGbF5F5F5 (4183 coefficients)
reproduces the normalisation of the T-duality code's seven-field solve (ratio 1.0000 at two seeds).

### 3.2 ε, orientation and self-duality

- **ε in monomials (reference).** The Levi-Civita tensor with lower ε_{0…9} = +√|g| (Lorentzian, time first),
  the same tensor as for IIA. iibj contracts with
  lower ε_{0…9} = +1 in an oriented orthonormal frame. The stored files use this ε: "Epsilon
  terms use the lower epsilon with epsilon_{0...9} = +sqrt|g|".
- **Self-duality of F5.** The T-duality code constructs F5 = ⋆F5 with the Hodge star "contracted indices first,
  ε_{0…9} = −1 (flat)", i.e. built from ε_{0…9} = −√−g. iibj's helper is the same: Lorentzian (⋆X)_J = −√|g| Σ_M sign(M J) X^M
  (M, J complementary sorted five-sets). **So the star used for self-duality is built from the
  opposite sign of ε from the one in the monomials:** with ⋆₊ the star built from the monomial ε (+√|g|),
  F5 = −⋆₊F5. Use the first form (⋆ from −√−g) when you construct F5 for a background.
- **Euclidean input (iibj).** (⋆X)_J = +i√|g| Σ_M sign(M J) X^M, the Wick rotation of the Lorentzian form; F5 is
  complex and self-dual for i⋆. iibj reproduces the Lorentzian D3 black-brane value this way.
  iibj frames: orthonormal real frame from g = LDLᵀ, index 0 timelike if Lorentzian; time signs are applied in
  the contraction. A complex metric is allowed for continuation in a parameter.

### 3.3 Two-derivative action and the field equations the T-duality computation assumes

The equations that the T-duality code's perturbiner (the one used for the 7- and 8-field solves) satisfies exactly
were determined numerically, with the T-duality code's own evaluator and letters (a perturbiner is the solution of
the field equations generated by a set of plane waves, order by order in their amplitudes):

    G: D^m G_mnp = a P^m Gb_mnp + b F5_npqrs G^qrs a = −1, b = −i/6
    dF5: dF5 = β G ∧ Gb β = i/2
    P: D^m P_m = c G_mnp G^mnp c = 1/24
    Einstein: R_mn = e1 (P_m Pb_n + Pb_m P_n) + e2 (G_mpq Gb_n^pq + Gb_mpq G_n^pq)
                      + e3 g_mn G_pqr Gb^pqr + e4 F5_mpqrs F5_n^pqrs e1 = 1, e2 = 1/8, e3 = −1/48, e4 = 1/96

(R_mn = R^a_{man}.) The same coefficients hold on the PW and LM backgrounds to 1e-11 or better. They are the
equations of

    S₀ = (1/2κ₁₀²) { ∫ [R − 2 P_μ Pb^μ − (1/12) G_μνρ Gb^μνρ] ⋆1 − ¼ ∫ F₅ ∧ ⋆F₅ − ½ ∫ C₄ ∧ H₃ ∧ F₃ },

varied before self-duality is imposed: β = i/2 is dF₅ = (i/2)G∧Gb, i.e.
dF₅ = H₃∧F₃; e4 = 1/96 is the five-form term of this S₀; c = 1/24 and e1 = 1 follow from this S₀ by hand.

**a, b, e2, e3 derived by hand from S₀**, with G = e^{φ/2}F̃₃ − i e^{−φ/2}H₃,
F̃₃ = dC₂ − χH₃ (§3.1), P = ½(dφ + i e^φ dχ), D = ∇ − iqQ, Q = −e^φ dχ/2, and the kinetic terms read in components
as √−g[R − 2P·Pb − (1/12)G·Gb − (1/480)F5·F5]:
- *Einstein.* δ/δg^{mn}: R_mn − ½g_mnR = (P_mPb_n + Pb_mP_n) + (1/8)(G_mpqGb_n^pq + Gb_mpqG_n^pq)
  + (1/96)F5_m····F5_n···· + ½g_mn L_m, L_m = −2P·Pb − (1/12)G·Gb − (1/480)F5·F5. The trace gives
  R = 2P·Pb + (1/24)G·Gb (F5·F5 = 0 for self-dual F5), so ½g_mn(R + L_m) = −(1/48)g_mn G·Gb: **e1 = 1, e2 = 1/8,
  e3 = −1/48**, e4 = 1/96, as determined.
- *G.* The C₂ equation and (B equation) + χ × (C₂ equation) are
  ∇_m(e^φ F̃^{mnp}) = −(1/6) F5^{npqrs}H_qrs and ∇_m(e^{−φ}H^{mnp}) = e^φ ∂_mχ F̃^{mnp} + (1/6) F5^{npqrs}F̃_qrs.
  Each F5 term is half from the F5 kinetic term (through F₅ ⊃ ½(B∧F₃ − C₂∧H₃)) and half from the Chern–Simons term
  once F5 is self-dual. The relative sign of the halves is fixed by requiring the C₄ equation to agree with
  dF₅ = H₃∧F₃ and the self-duality of §3.2: with F5 = ⋆F5 for the star from ε_{0…9} = −√−g, the C₄ equation
  ½∇_mF5^{mabcd} = −(o/72)ε^{abcdefghij}H_efgF₃_hij holds only if the Chern–Simons integral is taken with o = −1,
  ∫ω = −∫d¹⁰x ω_{0…9} for ε_{0…9} = +√|g| (the orientation of the scattering-amplitude term lists); with the other self-duality sign the
  orientation flips too, and in both cases the two halves add. So b does not depend on the orientation convention.
  Then D^mG_mnp = e^{−φ/2}∇^m(e^φF̃_mnp) − ½e^{φ/2}∂^mφF̃_mnp − i e^{φ/2}∇^m(e^{−φ}H_mnp) − (i/2)e^{−φ/2}∂^mφH_mnp
  + (i/2)e^φ ∂^mχ G_mnp = −P^mGb_mnp − (i/6) F5_npqrs G^qrs: **a = −1, b = −i/6**, as determined.
- dF₅ = H₃∧F₃ = (i/2)G∧Gb gives β = i/2 (since G∧Gb = −2i H₃∧F̃₃); all eight coefficients a, b, β, c, e1, e2, e3, e4 follow from S₀.

**F5 normalisation of the published coefficients.** The F5 letter in every published IIB term is this field
strength: the one with dF₅ = (i/2) G∧Gb and Einstein term F5_m····F5_n····/96, i.e.
F₅ = dC₄ + ½(B₂∧F₃ − C₂∧H₃) in the normalisation of S₀ above. Evidence: β and e4 above were determined on the letters of the
T-duality computation, which builds F5 as the full f₅; and the IIB coefficients in F5 sectors equal those of the
scattering-amplitude method with no factor (e.g. `PbPbGGbF5F5F5F5`, 119 columns).

### 3.4 Overall normalisation and relation to IIA

- **Operator normalisation.** The pure-Weyl four-field term is 768 W (W of Gubser-Klebanov-Tseytlin, GKT).
- **Action**, from the GKT match:

      S = (1/2κ₁₀²) ∫ d¹⁰x √−g_E [ R + … + (γ/768) e^{−3φ/2} L ], γ = ζ(3)α′³/8, γ/768 = ζ(3)α′³/6144,

  with L the sum of all stored terms; √|g_E| and e^{−3φ/2} are not in the terms;
  `iibj/integrate.py` multiplies by √|g| e^{−3φ/2} by default.
- **Map to IIA.** ζ(3)α′³/6144 is the IIA P8 prefactor (§2.3), and P8 = 16·J8. The T-duality code solves
  Σ_c x_c M_c = b with b = 16·S₃^IIA[φ₀^IIA] − Σ(lower IIB terms)[φ₀^IIB]: the IIB amplitude equals 16 × the IIA
  (J8-unit) amplitude of the T-dual states. All 13 four-field objects are
  reproduced with factor exactly 1. Consistency: J8 = 48 W and L = 768 W = 16·48 W on Weyl⁴.
- **T-duality conventions** (the T-duality code): y = x⁹, all momenta k₉ = 0, background τ = i, unit radius;
  g^S_B = g + (b/2)η at linear order; C₁^A_a = C₂^B_{a9}, C₁^A_9 = −C₀, C₃^A_{abc} = C₄^B_{abc9},
  C₃^A_{ab9} = −C₂^B_{ab}; field strengths F2_ab = F3_ab9, F2_a9 = −(dC₀)_a, F4_abcd = F5_abcd9, F4_abc9 = −F3_abc; F5 rebuilt from V + ⋆V,
  V = F₄^A∧dy (the Hodge star of §3.2). The α′³ correction to the map is a field redefinition and does not change the on-shell
  action.

### 3.5 Phases, conjugation and how the stored terms were expanded

The stored files contain the real Lagrangian term by term: every coefficient is an exact re + i·im, and the
conjugate of every non-self-conjugate term is written out, so L = Σ (re + i·im) × monomial is real.
You do not need any of the rules below to use them; they say how the files were made.

- **Conjugation** swaps P ↔ Pb, G ↔ Gb and conjugates the coefficient; F5, R, ε are real.
- **Phase rule.** c* = (−1)ⁿ c with n = #G + #Gb + #F5: c real for n even, i × real for n odd.
- **Column directions** (the 7–8-field unknowns of the T-duality solve; one unknown x_j per basis term M_j): with x_j real,

      L_j = w ( phase · M_j + conj(phase) · swap(M_j)), phase = 1 (n even) or i (n odd),

  w = ½ for a self-conjugate sector, else 1. Published r_j give c_j = phase·r_j;
  the phase is fixed by the rule above.
- **Texts with fixed coefficients** were expanded by class:
  `add_cc` → K + K*; `real_half` → (K + K*)/2; `real_as_is` → K. iibj's choices: eight-field column
  texts real_half if self-conjugate, else add_cc; seven-field texts with their stated class, `GGbF5F5F5F5F5`
  real_half; the four six-field U vertices with U6_GGGbGbF5F5 real_half, U6_GGbF5F5F5F5 real_half,
  U6_PbGGF5F5F5 add_cc, U6_hGGbF5F5F5 real_half; the F5⁸ term list real_as_is. The
  lower-object packet is "already conjugation-expanded".

### 3.6 Scheme U

- **What is stored.** The 4–6 field terms in the field-redefinition scheme U (a fixed choice of the terms that field
  redefinitions can change): 138 objects (13 four-field, 42 five-field, 83 six-field) and the seven-field W(C,T)
  piece, 139 in all, including the W(C,T) macro rows expanded into terms (Weyl tensor as letter `C`) at 4–7
  fields and the four six-field vertices `U6_*`; then the seven- and eight-field terms. In the stored action these
  are the sources `low4:`…`low6:`, `low7:W(C,T) intrinsic 7`, `seven:`, `sevenfit:`, `eight:`, `eight+:` and
  `extra:F5x8` (371 sources, 266,301 terms; labels explained in `action/iib/FORMAT.md`), plus `macro8:W(C,T)`.
- **Why it matters.** The 7- and 8-field coefficients are defined only together with these lower terms: changing
  a lower term by something that vanishes on shell changes them. Never combine them with lower terms
  in another scheme.
- **W(C,T).** U = 768 Re W₅(C, T₅), T₅ = B + iA, A = Π(∇F5), B_{abc,def} = (1/16)Π(F_{abcmn}F_{def}^{mn} −
  3F_{abfmn}F_{dec}^{mn}), W₅ = (1/86016) Σ_{i=1}^{20} n_i M_i with the 20 contractions M_i and weights n_i of
  Melo and Santos (correcting Paulos); W₅(C,0) = −½ C_abcd C_abef C_cegh C_dgfh + C_abcd C_aecf C_bgeh C_dgfh. Re is expanded by
  putting A on even-size subsets of the T slots with weight (−1)^{#A/2}. In mixed sectors K(R⁴) is kept in
  Riemann form and rows 3–20 are added; U_hhhF5F5 = K(C⁴) − K(R⁴) at (h,h,h,F5,F5).
- **F5⁸: exactly one description.** The stored action has the F5⁸ term list `extra:F5x8` (2 terms) **plus** the
  F5⁸ part of W(C,T) (`macro8:W(C,T)`): iibj builds B = 3T₀ − X from F5 and contracts four copies over the five
  all-`A` rows of `F5x8_WCT_macros_degree4.json`, divided by 48⁴. The T-duality solution of the
  F5⁸ sector on its 7-term basis already contains the four-T piece of W(C,T) (it equals the term list plus the
  four-T piece, exactly, in all 7 coefficients); it is therefore **not** added to the stored action, which would count that piece
  twice. `U_hhhF5F5`, `U6_hhF5F5F5F5` and `extra:F5x8` together convert K(R⁴), written with the Riemann tensor, to K(C⁴) with the Weyl tensor; the stored metric + F5 action therefore equals 768 Re W(C,T).
- "Absorbed in U": content carried by U; a scheme choice, not a computed or symmetry zero.

### 3.7 Discrete symmetries, zeros and excluded classes

- **(−1)^{F_L}** flips C₀, C₂, C₄; **Ω** flips B₂, C₀, C₄. In letters (worked out here from the definitions
  of §3.1): (−1)^{F_L}: P → Pb, G → −Gb, F5 → −F5; Ω: P → Pb, G → Gb, F5 → −F5; −1 ∈ SL(2,ℤ): G → −G, P and F5
  fixed. Each is the product of the other two.
- **Zeros by (−1)^{F_L}**: sectors of only h and an odd number of F5 (hF5³, F5⁵, hhF5³, hF5⁵, F5⁷) vanish; with
  reality (c* = c) and the phase rule (c* = −c for odd #F5) this forces c = 0.
- **Excluded classes**: a sector is kept only if (1) #G + #Gb is even (−1 ∈ SL(2,ℤ) = Ω × (−1)^{F_L} sends
  G → −G; Ω and (−1)^{F_L} are each exact in string perturbation theory, so this holds at tree level without using
  SL(2,ℤ)), and (2) |q| ≤ 2(n − 4), q(P) = 2, q(G) = 1 (not a symmetry: the supersymmetry bound on U(1) violation,
  Boels arXiv:1204.4208, 4(n−4) in Boels' units). 951 classes without the rules, 396 with; the 555 excluded classes
  have every coefficient 0; neither rule enters the basis count. Sectors with |q| = 2(n − 4) are called
  maximally U(1)-violating ("MUV").
- **Kinds of zero**: "no operator" (count 0), "forbidden by (−1)^{F_L}", "found by computation" (scheme U; no
  symmetry reason is known).

### 3.8 Modular functions and the constants c_w

The stored IIB coefficients are **tree-level** coefficients: they multiply √(−g_E) e^{−3φ/2} and say nothing about
the modular completion. Supersymmetry fixes each supersymmetric invariant up to one overall constant c_w; these
constants are kept free and the modular functions symbolic; no SL(2,ℤ) relation is imposed. One constant c_w belongs to each separately supersymmetric
invariant I_w, seeded by its maximally U(1)-violating term with 4 + w fields; a coupling of U(1) charge 2w multiplies
c_w.

Written as L₈ = α{c₀ Σ_{q=0} c M + Σ_{w≥1}(c_w Σ_{q=+2w} c M + c̄_w Σ_{q=−2w} c̄ M̄)}, α = α′³/(3·2¹²), normalised so
that (t₈t₈ − ⅛ε₁₀ε₁₀)R⁴ has coefficient 1 (when τ is dynamical c_w → f_w(τ, τ̄), normalised so that f_w = f₀ for the tree-level
solution τ₂^{3/2}), tree-level string amplitudes have every c_w = c₀, and the tree part of f₀ = E_{3/2} is
2ζ(3)τ₂^{3/2} = 2ζ(3)e^{−3φ/2}. The stored action is this tree-level point:
- L is (t₈t₈ − ⅛ε₁₀ε₁₀)R⁴ + … with coefficient 1 (L = 768 W on Weyl⁴, and (t₈t₈ − ⅛ε₁₀ε₁₀)R⁴ = 16·J8 = 768 W, §3.4), and
  α·2ζ(3)e^{−3φ/2} = (ζ(3)α′³/6144)e^{−3φ/2} = (γ/768)e^{−3φ/2}, the prefactor of §3.4;
- the T-duality targets are tree level (16 × the IIA sphere-level J8 amplitude, §3.4).

So **the stored coefficients are those at c_w = c̄_w = c₀ = 2ζ(3)τ₂^{3/2} for all w**, the common factor being carried
by the prefactor (γ/768)e^{−3φ/2} = α·c₀. To keep the c_w free, multiply every stored term of U(1) charge q = +2w by
c_w/c₀ and every term of charge −2w by c̄_w/c₀; neutral terms stay as they are. Each sector of charge q belongs to the
single invariant I_{|q|/2}, and the exchange subtractions of a charge-2w sector carry only c_w, so this rescaling gives
the action for any values of the c_w.

### 3.9 Stored format

`action/iib/sectors/<n>-fields/<sector>.tsv.gz`, columns `source`, `k`, `re`, `im`, `monomial`, `eps`; a monomial is
`Letter[derivative labels](slot labels)`, labels are integers, each occurs twice (counting ε) and is contracted with
the Einstein metric; `eps` is `-` or ten labels. Reader: `tools/iibj/repo_action.py`
(`sources`, `read_sector`, `w5_macros`). For 7- and 8-field sectors the solver's raw output is one real r_k per basis column,
with c_k = phase·r_k (§3.5), before the conjugation expansion.

---

## 4. Sector names

### 4.1 IIA

Letters R, H, F2, F4, P in this order, joined by `_`, with `x<k>` for k ≥ 2 (`Rx3_Hx2`, `H_F2_F4_Px2`);
parity suffix `.even` / `.odd`. A split is the multiset of atoms (`H.0x2_F2.0_F2.1_F4.0x3`).
n = number of letters, 1 to 8.

### 4.2 IIB

Letters in the order h, P, Pb, G, Gb, F5, with `h` for R or C (`hPPbGGF5F5`, `PPbGGGGbGbGb`); in text, powers
are also written (`P^4Pb^4`). A class is a sector with its conjugate (P ↔ Pb, G ↔ Gb, q → −q);
one coefficient set fixes both; in the excluded list the canonical member has q > 0. Sectors are also
called by their number of basis terms (count): "643" = `PPbGGGGbGbGb`, "2166" = `GGGbGbGbGbF5F5`, "4183" = the seven-field
`GGGbGbF5F5F5`. Stored source names: `low<w>:<object>`, `seven:<name>`, `sevenfit:<sector>[<rule>]`,
`eight:<sector>`, `eight+:<sector>`, `extra:F5x8`, `macro8:W(C,T)` (`action/iib/FORMAT.md`).

### 4.3 Name clashes between the two theories

| symbol | IIA | IIB |
|---|---|---|
| `P` | dilaton letter; `P` with k derivative labels = k-th ordered derivative of φ (`P.1` = ∇φ) | axio-dilaton one-form ½(dφ + i e^φ dχ), charge +2, already one derivative; further derivative labels are D's |
| `h` | the h-frame metric | in sector names, R or C (Einstein-frame curvature) |
| `R` | Riemann of h | Riemann of g_E; `C` is its Weyl tensor |
| `H` | NS three-form dB₂ | only inside G |
| `G` | not used | complex three-form, charge +1 |

---

## 5. The two determinations of the IIB action

The IIB coefficients are the unique solution of the complete set of T-duality equations from the IIA action, 4 to 8
fields, and equal the unique solution of the scattering-amplitude method: `checks/README.md` (the comparison class by
class, and how the coefficient of the Lovelock density, which has no four-point amplitude, is fixed at five points).

## 6. Worked examples

### 6.1 IIA: the four-Riemann term of C10

`action/iia/c10/tables/Rx4.even.json.gz` (four fields, `"stage": "onshell"`, basis dimension 7) lists its 7 basis terms;
three have nonzero coefficient, the other four have coefficient 0. The three nonzero terms:

    {"c": [-24, 1], "m": [["R",[],[0,1,2,3]], ["R",[],[0,1,4,5]], ["R",[],[2,4,6,7]], ["R",[],[3,6,5,7]]], "eps": null}
    {"c": [ 24, 1], "m": [["R",[],[0,1,2,3]], ["R",[],[0,1,4,5]], ["R",[],[2,6,4,7]], ["R",[],[3,6,5,7]]], "eps": null}
    {"c": [ 48, 1], "m": [["R",[],[0,1,2,3]], ["R",[],[0,4,2,5]], ["R",[],[1,6,4,7]], ["R",[],[3,7,5,6]]], "eps": null}

With labels 0…7 = a…h, contracted with h^{−1}:

    J8 ⊃ −24 R_abcd R_abef R_cegh R_dgfh + 24 R_abcd R_abef R_cgeh R_dgfh + 48 R_abcd R_aecf R_bgeh R_dhfg.

No F2 or H, so ρ^{n(F₂)−n(H)} = 1; the action is ζ(3)α′³/(384·2κ₁₀²) ∫ √−h ρ^{−2} × (this). On random tensors with
the Riemann symmetries (with or without Ricci part) the sum equals 48·W₅(R,0) to 1e-14 relative
([examples.md](examples.md)), W₅(C,0) = −½M₁ + M₂. So
(ζ(3)α′³/384)·48 W = γ W, the GKT normalisation; 16 × 48 W = 768 W is the IIB operator normalisation (§3.4).
In Einstein frame the term carries e^{−3φ/2} (§2.3).

### 6.2 IIB: the F5⁸ sector

`action/iib/sectors/8-fields/F5F5F5F5F5F5F5F5.tsv.gz`:

    source k re im monomial eps
    extra:F5x8 0 1/10616832 0 F5[](1,2,3,4,5) F5[](6,7,8,9,10) F5[](6,7,8,9,11) F5[](12,13,14,15,16) F5[](10,17,18,19,20) F5[](1,2,3,11,12) F5[](13,17,18,19,20) F5[](4,5,14,15,16) -
    extra:F5x8 1 -59/331776 0 F5[](1,2,3,4,5) F5[](6,7,8,9,10) F5[](11,12,13,14,15) F5[](11,16,17,18,19) F5[](1,2,6,7,8) F5[](12,16,17,18,20) F5[](3,4,5,9,19) F5[](10,13,14,15,20) -

- n = #F5 = 8 is even: real coefficients (`im` = 0). Neutral (q = 0, w = 0) and self-conjugate; F5 is real, so
  the text is used as is (real_as_is) [§3.5].
- The complete F5⁸ Lagrangian is these two terms **plus** the F5⁸ part of W(C,T) (`macro8:W(C,T)`, from
  `F5x8_WCT_macros_degree4.json`): rows with four T's, each T replaced by B (the all-B assignment; its sign weight
  is (−1)⁰ = 1). Do not add the 7-term T-duality solution of F5⁸ on top (§3.6).
- Multiply by √(−g_E) e^{−3φ/2} and (γ/768)/(2κ₁₀²) (§3.4).
- Checks: on a Freund–Rubin F5 (AdS₅×S⁵) B ≡ 0, so only these two terms enter, and the full action vanishes on
  AdS₅×S⁵ only with them. On the D3 black brane × S⁵ the full L equals
  768 W = 768·180 a⁴/r¹⁶ (8640 at a = 1/2, r = 1), and the integrated coefficient is c = 15/8 (GKT).

For a charged example of the conjugate expansion: the seven-field term list `seven:hPb4G2` (class h Pb^4 G^2) is
stored as four terms, each
monomial together with its swap (P ↔ Pb, G ↔ Gb) and the same real coefficient (2520, 2520, −1260, −1260), as
add_cc prescribes for n = #G + #Gb = 2 even (sectors `hPbPbPbPbGG` and `hPPPPGbGb`).

---

## 7. Translations from other conventions into the reference

Each item gives the exact rule that turns the other convention into the reference.

### 7.1 The conventions of the scattering-amplitude computation → IIB reference

| scattering-amplitude convention | reference | rule |
|---|---|---|
| ε: its term lists write ε^{0…9} = +1/√−g, i.e. ε_{0…9} = −√−g | ε_{0…9} = +√\|g\| | multiply the coefficient of every ε term of such a list by −1. The stored files are already converted. |
| Hodge star: contracted indices first, from ε_{0…9} = −√−g; F5 = ⋆F5 | the same star is used for self-duality (§3.2) | no change for F5; but ⋆ built from the monomial ε is −⋆ |
| letters P, Pb, G, Gb, F5, R/h, Q, D, charges | identical definitions (§3.1) | none; `h` → `R` |
| S₀ and field-equation normalisation | identical (§3.3) | none |
| one member per conjugate pair, coefficient c with a class label (add_cc / real_half / self = real_as_is) | every term written out with its conjugate | K → K + K*, (K + K*)/2 or K (§3.5) |
| column texts with real unknowns r_j and a header phase | coefficient re + i·im per term | c_j = phase · r_j, then the L_j expansion of §3.5 |
| term line `coefficient monomial`, letters with letter indices, `nabla_{x}` before the field, `eps^{...}` | `Letter[ders](slots)` with integer labels, `eps` column | relabel; ε sign as above |
| sector named with D = number of derivatives beyond the field strengths, `(P^3,G,Gb,F5^2) D1` | letter string `PPPGGbF5F5` | D is not in the name; the derivatives are in each monomial |
| amplitude legs P = −k/2, Pb = +k/2, G = Gb = 2i k∧x∧y, F5 = i(f + ⋆f)/2, ∇ → ik | the T-duality code states: P = (dφ + i dC₀)/2 with (b, χ) = (1, −i) so P = i k; G = 2i k∧e₁∧e₂ for C₂ = e₁∧e₂, B = i e₁∧e₂; F5 = (U + ⋆U)/2, U = i k∧e₁∧…∧e₄ | leg normalisations matter only for amplitude-level comparisons and cancel in the coefficients |
| "(−1)^{F_L} kills terms with odd #G+#Gb" | odd #G + #Gb excluded by −1 ∈ SL(2,ℤ) = Ω × (−1)^{F_L} | same excluded set |

### 7.2 A common alternative IIA convention → IIA reference

The convention with F₄ = dC₃′ − C₁∧H₃′, and B flips sign between the two. Exactly:

    B₂′ = −B₂ (H₃′ = −H₃), C₃′ = C₃ + B₂ ∧ C₁,

since d(C₃ + B₂∧C₁) + C₁∧H₃ = dC₃ + B₂∧F₂ (using d(B₂∧C₁) = H₃∧C₁ + B₂∧F₂ and H₃∧C₁ = −C₁∧H₃). Without the B flip no potential shift can match. The
eleven-dimensional G₄ = F₄ + H₃∧(dz + C₁) must be translated together.

### 7.3 Other IIA notations

- **Euclidean evaluator frame.** Stored ε terms → Lorentzian reference: the factor −i (§2.5); the Lorentzian
  ε_{0…9} = +1 of the h-frame conventions file is the reference itself.
- **J8 vs P8 names.** Some notes use the reverse names ("J8 = 16 P8") or call the J8-unit polynomial "P₈(E,A)".
  Rule: prefactor 1/384 = J8 units, 1/6144 = P8 units.
- **√−h vs √|h|.** Same object in Lorentzian signature.

---
