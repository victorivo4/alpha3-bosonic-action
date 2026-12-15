"""The thermal BMN alpha'^3 mass coefficient b2 from the bulk finite parts (bmn_q2.py) and the conversion to fixed
temperature (paper, appendix on thermal BMN):  b2 = f1(0) (7/(16 pi))^2 [Q2/Q0 - (23/5) tau2],  tau2 = -16 c/63.
f1(0) = b0 is the D0 coefficient: the same prescription on the D0 gives A = (105/8) Q0 = 2Q/33, Q = -1633622445/512.
Only pure powers of the cut-off are dropped from the bulk integrals; the boundary terms are discussed in the paper.

    python3 -B scripts/bmn_b2_total.py [Q2/Q0]      (from examples/iia/bmn_thermal)
"""
import sys

import mpmath as mp
import sympy as s

mp.mp.dps = 30
RATIO = '0.35298759503760193829'           # results/q2.txt (bmn_q2.py at 45 digits, cut-offs 30 and 40 agree to 1e-16)
Q0 = s.Rational(-5186103, 352)             # exact (bmn_shapes.py, L0)


def f1_from_A(A):
    """the D0 free-energy coefficient for the D0 integral A (c = -16 (33/2) A)."""
    d0 = 240 * s.pi ** 5
    omega8 = 32 * s.pi ** 4 / 105
    c = -16 * s.Rational(33, 2) * A
    return s.zeta(3) * c * omega8 / (6144 * (2 * s.pi) ** 11 * d0 ** s.Rational(3, 2)) * s.Rational(2, 33) * (4 * s.pi * s.sqrt(d0) / 7) ** s.Rational(23, 5)


def main():
    ratio = mp.mpf(sys.argv[1] if len(sys.argv) > 1 else RATIO)
    c = -mp.gamma(mp.mpf(5) / 7) * mp.gamma(mp.mpf(3) / 7) * mp.gamma(mp.mpf(6) / 7) / (
        mp.gamma(mp.mpf(1) / 7) * mp.gamma(mp.mpf(4) / 7) * mp.gamma(mp.mpf(9) / 7))
    tau2 = -16 * c / 63
    A = Q0 * s.Rational(105, 8)
    print(f'D0 check: A = (105/8) Q0 = {A}; equal to 2Q/33, Q = -1633622445/512: {A == 2 * s.Rational(-1633622445, 512) / 33}')
    f10 = mp.mpf(str(s.N(f1_from_A(A), 40)))
    print(f'f1(0) = {mp.nstr(f10, 20)} (the D0 free-energy coefficient b0)')
    k = (7 / (16 * mp.pi)) ** 2
    bracket = ratio - mp.mpf(23) / 5 * tau2
    print(f'tau2 = -16 c/63 = {mp.nstr(tau2, 20)};  Q2/Q0 = {mp.nstr(ratio, 18)};  Q2/Q0 - (23/5) tau2 = {mp.nstr(bracket, 15)}')
    print(f'b2 / f1(0) = {mp.nstr(k * bracket, 15)}  (bulk part {mp.nstr(k * ratio, 15)}, conversion {mp.nstr(-k * 23 * tau2 / 5, 15)})')
    print(f'b2 = {mp.nstr(f10 * k * bracket, 15)}')


if __name__ == '__main__':
    main()
