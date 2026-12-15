"""Exact (rational) Taylor polynomials of the thermal-BMN profiles around u0 from given values (Y, Y', C, D, K, a): the
recursion of backgrounds/bmn_thermal.profiles in Fractions, so that test values give an exact background."""
import sympy as sp
from fractions import Fraction as Fr
from C7.J.backgrounds import bmn_thermal as M

DEG = M.DEGREE


class S:
    def __init__(self, c):
        self.c = (list(c) + [Fr(0)] * (DEG + 3))[:DEG + 3]
    def __add__(self, o):
        o = o if isinstance(o, S) else S([o]); return S([a + b for a, b in zip(self.c, o.c)])
    __radd__ = __add__
    def __neg__(self): return S([-a for a in self.c])
    def __sub__(self, o): return self + (-(o if isinstance(o, S) else S([o])))
    def __rsub__(self, o): return (-self) + o
    def __mul__(self, o):
        if not isinstance(o, S): return S([a * o for a in self.c])
        n = len(self.c); return S([sum(self.c[i] * o.c[k - i] for i in range(k + 1)) for k in range(n)])
    __rmul__ = __mul__
    def inv(self):
        n = len(self.c); out = [1 / self.c[0]] + [Fr(0)] * (n - 1)
        for k in range(1, n): out[k] = -sum(self.c[i] * out[k - i] for i in range(1, k + 1)) / self.c[0]
        return S(out)
    def deriv(self): return S([k * self.c[k] for k in range(1, len(self.c))])
    def integ(self, c0): return S([c0] + [self.c[k - 1] / k for k in range(1, len(self.c))])
    def poly(self, var, u0): return sum(sp.Rational(self.c[k].numerator, self.c[k].denominator) * (var - u0) ** k for k in range(DEG + 1))


def profiles(u0, v):
    u0 = Fr(u0); v = {k: Fr(x) for k, x in v.items()}
    U = S([u0, 1]); Ui = U.inv()
    def pw(n):
        out = S([1])
        for _ in range(abs(n)): out = out * (U if n > 0 else Ui)
        return out
    p = (pw(5) - pw(-2)).c; dp = (5 * pw(4) + 2 * pw(-3)).c; u3 = pw(3).c
    ys = [v['Y'], v['dY']]
    for k in range(DEG + 1):
        rest = sum(p[i] * (k - i + 2) * (k - i + 1) * ys[k - i + 2] for i in range(1, k + 1))
        rest += sum(dp[i] * (k - i + 1) * ys[k - i + 1] for i in range(0, k + 1))
        rest += 3 * sum(u3[i] * ys[k - i] for i in range(0, k + 1))
        ys.append(-rest / (p[0] * (k + 2) * (k + 1)))
    Ys = S(ys); dYs = Ys.deriv()
    Cs = (2 * pw(3) * Ys).integ(v['C']); Ds = (4 * pw(3) * Ys * Ys).integ(v['D'])
    Ks = (Fr(2, 9) * (pw(7) - 1) * pw(-2) * dYs * dYs - Fr(2, 3) * pw(3) * Ys * Ys).integ(v['K'])
    zs = Ks * (pw(7) - 1).inv()
    as_ = (-zs.deriv() + Fr(4, 9) * pw(-2) * dYs * dYs).integ(v['a'])
    return {n: s.poly(M.u, sp.Rational(u0.numerator, u0.denominator)) for n, s in (('Y', Ys), ('C', Cs), ('D', Ds), ('z', zs), ('a', as_))}
