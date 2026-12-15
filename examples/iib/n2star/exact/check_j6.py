#!/usr/bin/env python3
"""Check the exact radial integral of appendix "The radial integral" from the coefficients in j6.m.

    python3 -B check_j6.py        # exact rational arithmetic, Python 3 standard library only: ALL PASS, about 1 s

Reads P(x, r) and Q(x, r) from j6.m (x = cosh u, r = rho(u)) and checks, exactly:
  * 37 coefficients p_ik, nonzero only for i + k even, i <= k + 6, k <= 6; 33 coefficients q_ik, i + k odd, i <= k + 5;
  * (x^2 - 1) dQ/dx + 2 (1 + x r) dQ/dr - 2 x Q = P   (eq. N2star-Q);
  * Q(1, -1) = 0, dQ/dr(1, -1) = 0 and dQ/dx(1, -1) = -110592, so Ktilde_6 = -(pi/2) dQ/dx(1, -1) = 55296 pi;
  * Q(x, rho(x)) falls off as x^-3 at large x, with rho = (x^2 - 1) arctanh(1/x) - x, so the interior gives nothing.
"""
import os
import re
import sys
from collections import defaultdict
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name)


text = open(os.path.join(HERE, 'j6.m')).read()


def poly(name):
    body = text.split(name + '[x_, r_] := Evaluate[')[1].split('];')[0]
    terms = re.findall(r'\((-?\d+)/(\d+)\)\*x\^(\d+)\*r\^(\d+)', body)
    assert len(terms) == body.count('*x^'), name
    p = defaultdict(F)
    for a, b, i, k in terms:
        p[(int(i), int(k))] += F(int(a), int(b))
    return dict(p)


def add(*ps):
    out = defaultdict(F)
    for c, p in ps:
        for key, v in p.items():
            out[key] += c * v
    return {k: v for k, v in out.items() if v}


def mul(p, q):
    out = defaultdict(F)
    for (i, k), a in p.items():
        for (j, l), b in q.items():
            out[(i + j, k + l)] += a * b
    return {k: v for k, v in out.items() if v}


def dx(p):
    return {(i - 1, k): i * v for (i, k), v in p.items() if i}


def dr(p):
    return {(i, k - 1): k * v for (i, k), v in p.items() if k}


def at(p, x, r):
    return sum(v * F(x) ** i * F(r) ** k for (i, k), v in p.items())


P, Q = poly('P'), poly('Q')
check('P has 37 coefficients, i + k even, i <= k + 6, k <= 6',
      len(P) == 37 and all((i + k) % 2 == 0 and i <= k + 6 and k <= 6 for i, k in P))
check('Q has 33 coefficients, i + k odd, i <= k + 5, k <= 6',
      len(Q) == 33 and all((i + k) % 2 == 1 and i <= k + 5 and k <= 6 for i, k in Q))

X2m1 = {(2, 0): F(1), (0, 0): F(-1)}
lhs = add((1, mul(X2m1, dx(Q))), (2, mul({(0, 0): F(1), (1, 1): F(1)}, dr(Q))), (-2, mul({(1, 0): F(1)}, Q)), (-1, P))
check('(x^2 - 1) dQ/dx + 2 (1 + x r) dQ/dr - 2 x Q - P = 0 exactly (eq. N2star-Q)', lhs == {})

q0, qr, qx = at(Q, 1, -1), at(dr(Q), 1, -1), at(dx(Q), 1, -1)
print('Q(1,-1) = %s, dQ/dr(1,-1) = %s, dQ/dx(1,-1) = %s' % (q0, qr, qx))
check('Q and dQ/dr vanish at the boundary x = 1, rho = -1', q0 == 0 and qr == 0)
check('dQ/dx(1,-1) = -110592, so Ktilde_6 = -(pi/2) dQ/dx(1,-1) = 55296 pi (eq. N2star-endpoints)',
      qx == -110592 and -qx / 2 == 55296)

# Large x: with t = 1/x, rho = (x^2 - 1) arctanh(t) - x is a power series in t starting at t^1.
N = 40                                                     # number of powers of t kept


def series_mul(a, b):
    out = [F(0)] * N
    for i, u in enumerate(a):
        if u:
            for j, v in enumerate(b[:N - i]):
                out[i + j] += u * v
    return out


atanh = [F(1, n) if n % 2 else F(0) for n in range(N + 2)]          # arctanh(t) = sum t^n / n, n odd
# (x^2 - 1) arctanh(t) - x = t^-2 atanh - atanh - t^-1: shift by 2 powers of t.
rho = [atanh[n + 2] - (atanh[n] if n < len(atanh) else 0) for n in range(N)]
rho[0] -= 0                                                         # t^0 term
lead = atanh[1] - 1                                                 # coefficient of t^-1: 1 - 1 = 0
check('rho = O(1/x) at large x', lead == 0 and rho[0] == 0)
# Q(x, rho) = sum q_ik x^i rho^k = sum q_ik t^-i rho^k, with x^i at most t^-11; collect t^n for n from -11 to N - 12.
SH = 12
total = [F(0)] * (N + SH)
powers = [[F(1)] + [F(0)] * (N - 1)]
for k in range(1, 7):
    powers.append(series_mul(powers[-1], rho))
for (i, k), v in Q.items():
    for n, c in enumerate(powers[k]):
        if c and n - i + SH < len(total):
            total[n - i + SH] += v * c
first = next(n - SH for n, c in enumerate(total) if c)
print('Q(x, rho(x)) at large x starts at x^%d (coefficient %s)' % (-first, float(total[first + SH])))
check('Q(x, rho(x)) = O(x^-3) at large x, so the interior contributes nothing', first == 3)

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
