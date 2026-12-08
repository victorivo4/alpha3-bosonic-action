"""Test backgrounds without any symmetry: polynomial fields in the first k coordinates.

They do not solve the equations of motion.  They are there to time the evaluator and to compare it with
other codes: iia/evaluate.py (method="normal", heat-kernel traces in normal coordinates) gives the same
numbers on warped(1, 'geo') and warped(1, 'all') to 13-15 digits (C7/J/gates.py).

    warped(k, kind)   a frame that is diagonal apart from one rotation term, every entry a different polynomial
    fields(k, kind)   every metric component a different polynomial
    kind 'geo': metric, dilaton and C1;  'all': also B and C3 (all five letters)
"""
import random
import sympy as sp

def fields(k, kind, seed=7):
    R = random.Random(seed)
    x = sp.symbols('x0:10', real=True)
    act = x[:k]
    def poly(scale=1):
        e = sum(sp.Rational(R.randint(-3, 3), 17 * scale) * a for a in act)
        return e + sum(sp.Rational(R.randint(-2, 2), 19 * scale) * a * b for i, a in enumerate(act) for b in act[i:])
    g = sp.diag(-1, *([1] * 9))
    for a in range(10):
        for b in range(a, 10):
            p = poly(3)
            g[a, b] += p
            if a != b:
                g[b, a] += p
    out = dict(coordinates=list(x), metric=g, dilaton=poly(), C1={(a,): poly() for a in range(10)})
    if kind == 'all':
        out['B'] = {(a, b): poly() for a in range(10) for b in range(a + 1, 10)}
        out['C3'] = {(a, b, c): poly() for a in range(10) for b in range(a + 1, 10) for c in range(b + 1, 10) if R.random() < 0.25}
    return out


def warped(k, kind, seed=11):
    """A frame that is diagonal apart from one rotation term, every entry a polynomial in the first k coordinates.
    Returns the same background in both input forms: 'coframe' (rows = frame one-forms) and 'metric'."""
    R = random.Random(seed)
    x = sp.symbols('x0:10', real=True)
    act = x[:k]
    def poly():
        e = sum(sp.Rational(R.randint(1, 3) * R.choice((-1, 1)), 17) * a for a in act)
        return e + sum(sp.Rational(R.randint(-2, 2), 19) * a * b for i, a in enumerate(act) for b in act[i:])
    E = sp.eye(10)
    for a in range(10):
        E[a, a] = 1 + poly()
    E[1, 0] = poly()                                        # e^1 = (1 + ..) dx1 + q dx0
    eta = sp.diag(-1, *([1] * 9))
    g = (E.T * eta * E).applyfunc(sp.expand)
    out = dict(coordinates=list(x), coframe=E, metric=g, dilaton=poly(), C1={(0,): poly(), (9,): poly()})
    if kind == 'all':
        out['B'] = {(1, 2): poly(), (0, 9): poly()}
        out['C3'] = {(0, 1, 2): poly(), (3, 4, 9): poly()}
    return out
