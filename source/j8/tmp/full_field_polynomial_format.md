# Format of the explicit finite local field polynomial

The universal coefficient file and the field-template file have different roles. The universal file contains 126,418 rational-coefficient contraction graphs. The field-template file evaluates their coefficient slots in terms of ten-dimensional fields. After combining them, no Laplacian, heat kernel, functional determinant, covariant differential operator, or field-dependent matrix trace remains. The final polynomial is factored to avoid expanding fixed numerical permutation tensors and repeating identical field expressions.

## Fields and normalization

The ten-dimensional metric in this file is the circle-base metric `h`:

\[
ds_{11}^{2}=h_{ij}dx^{i}dx^{j}+\rho^{2}(dz+C_i dx^i)^2,
\qquad \rho=e^{2\phi/3}.
\]

The flux convention is `G4 = F4 + H3 wedge (dz+C1)`, with `F2=dC1`, `H3=dB2` and `dF4=H3 wedge F2`. A local potential convention realizing it is `F4=dC3+B2 wedge F2`. Other conventions for the three-form potential are related by the corresponding explicit potential redefinition.

All derivatives appearing on field leaves are ordered covariant derivatives for `h`. They are not ordinary derivatives. Intermediate normal-coordinate derivatives have already been evaluated by the geometry templates.

The physical field leaves are `R_h`, `F2_h`, `H3_h`, `F4_h`, and `phi`. The local circle-coordinate normalization has been undone in the field-template export. Explicitly,

\[
(\nabla_h^{,n} F_{2,\mathrm{KK}})(x)
 =\rho(x)(\nabla_h^{,n} F_2)(x),\qquad
(\nabla_h^{,n} H_{3,\mathrm{KK}})(x)
 =\rho(x)^{-1}(\nabla_h^{,n} H_3)(x).
\]

The factors of rho in these two formulas are constant normalization factors at the expansion point and stand **outside** the displayed derivatives. `F4_h` is unchanged, and a derivative of the auxiliary `s` becomes two thirds of the same ordered derivative of `phi`. The export rejects a second normalization pass.

The scalar polynomial is **J8**. Its coefficients have not been multiplied by sixteen. Any convention using P8=16 J8 must apply that conversion once, outside this polynomial. The h-frame density has the factor `sqrt(det h) rho^-2`.

## Scalar expression nodes

The scalar DAG has the following literal finite operations:

- `q(n,d)`: the exact rational number n/d.
- `atom(name, indices, derivatives)`: a physical field tensor or one of the fixed numerical tensors below.
- `add` and `mul`: ordinary finite scalar sums and products.
- `sum([(index,domain),...], child)`: a literal finite index sum. A base index has ten values. An ambient fixed-tensor index has eleven values and is equivalent to the sum of its ten horizontal values and its one vertical value.
- `exp([n,d], child)`: the scalar exponential of `(n/d) child`, used only for the explicit dilaton factors.

Lexically bound indices are local to their `sum` node. Reusing a cached subexpression does not identify its private indices with the private indices of another occurrence.

## Fixed numerical tensors

`H(A,a)` is the horizontal inclusion, and `N(A)` selects the last, vertical component. They contain no field dependence. `delta11` and `epsilon11` are the ordinary Kronecker and oriented alternating tensors in this fixed eleven-dimensional index space.

`P_n(D;I)` is the unnormalized permutation tensor

\[
P_n(D_1,\ldots,D_n;I_1,\ldots,I_n)
 =\sum_{\pi\in S_n}\prod_{r=1}^{n}H(D_r,I_{\pi(r)}).
\]

It evaluates the already known Taylor coefficients into actual derivative coefficients without storing n! repeated terms. All factors of n! from the original Taylor series remain in the field roots.

For p-index symmetric or antisymmetric tensor states the projector is respectively

\[
P^{\pm}(I;J)=\frac1{p!}\sum_{\pi\in S_p}(\pm1)^\pi
 \prod_r\delta_{I_rJ_{\pi(r)}}.
\]

The vector/scalar projectors have their usual p=1/p=0 values. No extra p-form factorial is to be inserted elsewhere.

The fixed momentum tensor W has even rank 2r. It is the sum of all horizontal pairings with coefficient 2^-r, minus the sum of all choices of two vertical slots and all horizontal pairings of the remainder with coefficient 2^{-(r-1)}. W0=1. It vanishes on components containing four or more vertical slots. It is an explicitly fixed numerical tensor, not a momentum integral.

The fixed Clifford tensor C for an ordinary gamma word is the signed perfect-pairing polynomial in deltas at even rank. At odd rank it is minus i times the signed sum of an eleven-index epsilon tensor and a perfect-pairing polynomial of the remaining indices. `C_alt` applies unit-weight antisymmetrization separately within the recorded gamma blocks. Thus C and C_alt are fixed delta/epsilon tensors. The factor 32 for the spinor dimension is supplied separately by the cycle table.

## Field templates and the finite component cycles

Each template contains its public argument indices and a finite list of alternatives. An alternative consists of an exact Gaussian rational coefficient, a scalar field-DAG root, and an ordered list of numerical Clifford blocks. Template calls mean simultaneous, capture-avoiding substitution into this **displayed finite polynomial**.

Each coefficient graph lists the derivative/value arguments of its scalar factors and matrix factors. A matrix factor selects its field template from the fully enumerated `kernel_tables`. The fully enumerated `cycle_tables` provide all field-type cycles, their rational ghost weights, their tensor projectors, and their component interfaces. These are finite tables; there is no implicit supertrace or component-space trace.

For a spinor cycle, select one alternative from each factor, multiply the scalar field expressions, concatenate their numerical Clifford blocks in the recorded order, and use 32 C_alt. For each such selected tuple, only the private Clifford indices of the **selected** alternatives are summed around that whole product. Indices belonging only to an unselected alternative introduce no sum or dimension factor. Each template occurrence has its own local scope, including when two templates happen to use the same printed private index name.

The 36,452 graphs involving only the scalar principal-symbol perturbation cancel by the explicitly checked ghost-weighted identity trace. All 89,966 remaining graphs are retained. No further connection, curvature, or field term is dropped.

This representation is a finite, generally large polynomial in covariant field tensors. Expanding it into a minimal basis modulo Bianchi identities, integrations by parts, or lowest-order equations of motion is a separate optional operation.
