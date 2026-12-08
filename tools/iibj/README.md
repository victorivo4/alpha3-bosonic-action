# iibj: the IIB alpha'^3 Lagrangian on a background given in coordinates

A background is ten sympy symbols (time first if Lorentzian) and the fields as sympy expressions:

    from iibj import letters as LT, action as AC
    bg = LT.Background(X, g_einstein, phi=..., chi=..., F3={(a, b, c): ...}, H3={...}, F5={(a, b, c, d, e): ...}, name='mine')
    srcs = AC.sources()                                   # the action of ../action/iib (about 15 s to read)
    pt = LT.Point(bg, {r: 1, ...}, AC.needed_orders(srcs, bg.present()))     # dps=k for extended precision
    res, stats = AC.evaluate(pt.letters(), srcs, lorentzian=pt.lorentzian)
    AC.total(res), AC.by_group(res), AC.error(stats), pt.sqrtg

`total` is the Lagrangian L at the point (normalised with Weyl^4 part 768 W; the physical density is
(1/2 kappa^2) sqrt|g_E| (gamma/768) e^{-3 phi/2} L, gamma = zeta(3) alpha'^3/8); `by_group` splits it by source kind
(`low4` ... `low7`, `seven`, `sevenfit`, `eight`, `eight+`, `extra`, `macro8`); `res` holds every source and sector;
`AC.error(stats)` estimates the roundoff of the total. F5 must be the complete self-dual form: `LT.selfdual(...)`
builds it from one half for any metric (`LT.selfdual_diag` for diagonal ones). `iibj/integrate.py` integrates over
chosen coordinates (Gauss-Legendre, measure sqrt|g| e^{-3 phi/2}, restartable, `dps='auto'` recomputes in extended
precision the points whose error estimate is too large). Several points at once: `LT.stack([...])`.

Letters: R the Riemann tensor of the Einstein metric ([D_a, D_b] V^c = R^c_dab V^d, positive on
spheres), P = (dphi + i e^phi dchi)/2, Pb, G = e^{phi/2}(F3 - chi H3) - i e^{-phi/2} H3, Gb, F5; D = nabla - i q Q with
q(P) = 2, q(G) = 1, q(Pb) = -2, q(Gb) = -1, Q = -e^phi dchi/2; components in a real orthonormal frame at the point.

Design: the fields are expanded in power series around the point with the series layer of C7/J (`../C7/J`, read
only); the letters are built with their covariant derivatives in an orthonormal frame; each monomial of the action
is contracted sparsely (`contract.py`, numpy; epsilon terms supported); the F5^8 part of W(C,T) is contracted from
the tensor B (`action.b48`). Floating point (doubles), or mpmath at `dps` digits with exact rational coefficients.

Tests: `../tests_iibj/` (see `../README.md`).
