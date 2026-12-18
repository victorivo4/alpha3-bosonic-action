"""Working precision of an iibj evaluation: complex doubles (default, dps=None) or mpmath numbers with `dps` decimal
digits (letters, contractions and sums all in that precision; coefficients exact rationals turned into dps digits).

Why the extended mode exists: in scheme U the density on an AdS black brane is a sum of pieces of about 1e7 that
cancel to 768 W ~ r^-16. In doubles every point carries an absolute error of about 1e-9 to 1e-8 (more where the frame
is badly conditioned), so near the AdS boundary the computed value is noise. With dps digits the noise is about
10^-dps times the same pieces.

Thresholds: every 'this sum cancelled to roundoff, set it to zero' threshold of the double code (C7/J FL.TOL, the
contraction's ZERO_TOL and LEAF_NOISE, the Weyl and F5^8 cuts) is scaled by unit(dps) / unit(None), so it sits at
the same distance above the working roundoff.  Inside `working(dps)` these module constants are set; outside they
are the double values (nothing changes for dps=None).  The series layer of C7/J takes its threshold as an argument
whose default was fixed when C7/J was imported, so iibj.letters passes FL.TOL in every call.

Error estimate: inside `working(dps)` the contraction carries the letters' error allowance apart from the magnitudes
(contract.EXCESS), because 10^-dps times a magnitude cannot be added to that magnitude in doubles.
"""
import contextlib

import mpmath

U_DOUBLE = 2.0 ** -53


def unit(dps):
    """unit roundoff of the working precision"""
    return U_DOUBLE if dps is None else 10.0 ** (-dps)


def scale(dps):
    """factor applied to the double-precision cancellation thresholds"""
    return 1.0 if dps is None else unit(dps) / U_DOUBLE


_BASE = {}


def _modules():
    from . import contract, letters
    return letters.FL, contract


@contextlib.contextmanager
def working(dps):
    """set mpmath's precision and the zero thresholds for dps digits (no-op for dps=None)"""
    if dps is None:
        yield
        return
    FL, C = _modules()
    if not _BASE:
        _BASE.update(FL_TOL=FL.TOL, ZERO_TOL=C.ZERO_TOL, LEAF_NOISE=C.LEAF_NOISE, C_TOL=C.TOL)
    saved = (FL.TOL, C.ZERO_TOL, C.LEAF_NOISE, C.TOL, mpmath.mp.prec, C.EXCESS)
    s = scale(dps)
    FL.TOL = _BASE['FL_TOL'] * s
    C.ZERO_TOL = _BASE['ZERO_TOL'] * s
    C.LEAF_NOISE = _BASE['LEAF_NOISE'] * s
    C.TOL = _BASE['C_TOL'] * s
    C.EXCESS = True
    mpmath.mp.dps = dps
    try:
        yield
    finally:
        FL.TOL, C.ZERO_TOL, C.LEAF_NOISE, C.TOL, mpmath.mp.prec, C.EXCESS = saved


def number(e, dps):
    """sympy number -> mpf (real) or mpc at dps digits (exact rationals stay exact up to rounding at the end)"""
    import sympy as sp
    e = sp.sympify(e)
    bits = int(dps * 3.33) + 16
    v = e._to_mpmath(bits) if e.is_Rational else e.evalf(dps + 10)._to_mpmath(bits)
    v = mpmath.mpmathify(v)                   # never a Python int: int / int would give a double
    if isinstance(v, mpmath.mpc) and v.imag == 0:
        v = v.real
    return +v


def coefficient(c, dps):
    """an action coefficient (GQ with Fraction .re/.im, a pair of Fractions, Fraction or complex) as a working number"""
    if dps is None:
        if hasattr(c, 're'):
            return complex(float(c.re), float(c.im))
        if isinstance(c, tuple):
            return complex(float(c[0]), float(c[1]))
        return complex(c)
    if hasattr(c, 're'):
        re, im = c.re, c.im
    elif isinstance(c, tuple):
        re, im = c
    elif isinstance(c, complex):
        raise TypeError('extended precision needs exact coefficients: this action has complex-double coefficients '
                        '(an old bundle?); write the bundle with python3 -m iibj.export_bundle (exact by default)')
    else:
        re, im = c, 0
    f = lambda q: mpmath.mpf(q.numerator) / q.denominator if hasattr(q, 'numerator') else mpmath.mpf(q)   # noqa: E731
    return mpmath.mpc(f(re), f(im)) if im else f(re)
