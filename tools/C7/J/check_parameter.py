"""Check of parameter.py: the black D0 (backgrounds/d0.py) with x = (r0/r)^7 as the parameter, at r = 1.

With C10 the exact density is a polynomial of degree 4 in x (seven exact points at x = k/16 fix it and check it):
    J8 = 121092386947/256 - 1522764621/16 x + 3975659835/32 x^2 - 18333774291/64 x^3 + 2091120885/512 x^4.
parameter.evaluate with x as a series variable must give the first three coefficients.

    python3 -B -m C7.J.check_parameter [order]
"""
import sys
import time

import sympy as sp

from . import background as G, core, program, parameter
from .backgrounds import d0

WANT = [sp.Rational(121092386947, 256), sp.Rational(-1522764621, 16), sp.Rational(3975659835, 32),
        sp.Rational(-18333774291, 64), sp.Rational(2091120885, 512)]


def background():
    X = sp.Symbol('X')
    r = d0.r
    H, f = r ** -7, 1 - X / r ** 7
    g = sp.zeros(10, 10)
    g[0, 0], g[1, 1] = -f / sp.sqrt(H), sp.sqrt(H) / f
    w = sp.sqrt(H) * r ** 2
    for k in range(8):
        g[2 + k, 2 + k] = w
        w = w * sp.sin(d0.angles[k]) ** 2
    return G.Background(d0.coordinates, g, dilaton=sp.Rational(3, 4) * sp.log(H), C1={d0.t: -1 / H}, name='d0 in x'), X


def main():
    order = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    bg, X = background()
    tables = core.load_tables('c10')
    t0 = time.time()
    rep = parameter.evaluate(bg, d0.points[0], tables, program.cached(tables), X, order)
    ok = all(rep['J8'][b] == WANT[b] for b in range(order + 1))
    for b in range(order + 1):
        print(f'x^{b}: {rep["J8"][b]}  (want {WANT[b]})')
    print(f'{"PASS" if ok else "FAIL"}: {rep["runs"]} program runs at {rep["values"]} values, {len(rep["primes"])} primes, '
          f'{time.time() - t0:.1f} s wall')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
