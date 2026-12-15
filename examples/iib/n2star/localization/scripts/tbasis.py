#!/usr/bin/env python
"""
EXACT finite-lambda planar perturbation theory in eps = M^2 for N=2* on S^4 (no strong-coupling input).

Planar action (x = mu xi, mu = sqrt(lambda)/(2 pi); see README):
    S[rho] = 2 int rho xi^2 - int int rho rho log|xi-eta| + int_0^oo (dt/t) [dk_M(t/mu) |rhot(t)|^2 - M^2 k1(t/mu)]
    dk_M(w) = (1 - cos M w)/(2 sinh^2(w/2)) = sum_j eps^j kap_j(w),  kap_j(w) = (-1)^{j+1} w^{2j}/((2j)! 2 sinh^2(w/2)),
    k1(w) = w^2/(4 sinh^2(w/2)),   rhot(t) = int rho(xi) cos(t xi) d xi,
    planar log Z / N^2 = -min S  (+ M-independent constants).

One-cut soft-edge solution on [-beta, beta] in the Chebyshev basis (rho_k = int rho T_k(xi/beta), rho_0 = 1):
    (4/k) rho_k + [beta^2 delta_{k2} + 2 sum_l V_kl rho_l] = 0      (k = 2,4,...)
    1 + 2 sum_k rho_k = 0                                            (soft edges)
    V_kl = int_0^oo (ds/s) dk_M(s/(beta mu)) a_k(s) a_l(s),  a_0 = J_0, a_{2n} = 2(-1)^n J_{2n}
    S*   = beta^2 (1 + rho_2) + log 2 - log beta + sum_k (2/k) rho_k^2 + sum_{k,l>=0} rho_k V_kl rho_l   (V_00 regularised)
Expansion: beta = exp(tau), V(eps) = sum_{j,n} eps^j tau^n/n! A^{(j,n)},  A^{(j,n)}_kl = int (ds/s) h_{jn}(s/mu) a_k a_l,
    h_{jn} = (-w d/dw)^n kap_j ;  the (j,n)=(1,0) 00-entry uses J_0^2 - 1 (IR subtraction).
The equations are solved as truncated power series in eps to order P=4 (explicit fixed-point iteration: one order per sweep).

Output: f_{2p} = d^{2p}/dM^{2p} (N^-2 log Z) at M=0, p = 1..4.
Arithmetic: float64 (numpy/scipy); quadrature: composite Gauss-Legendre on s in [0, wmax*mu].

Usage: python scripts/tbasis.py lambda [Nmodes] [ng] [panel]      (prints one result line)
"""
import os, sys, time, math
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import scipy.special as sp
import mpmath as mp
import sympy as sy

P = 4
JN = [(j, n) for j in range(1, P + 1) for n in range(0, P - j + 1)]


def h_lambdas():
    w = sy.symbols('w', positive=True)
    u = 1 / (2 * sy.sinh(w / 2) ** 2)
    out_mp, out_np = {}, {}
    for j in range(1, P + 1):
        f = (-1) ** (j + 1) * w ** (2 * j) * u / sy.factorial(2 * j)
        for n in range(0, P - j + 1):
            out_mp[(j, n)] = sy.lambdify(w, f, 'mpmath')
            out_np[(j, n)] = sy.lambdify(w, f, 'numpy')
            f = sy.expand(-w * sy.diff(f, w))
    return out_mp, out_np


_H = None


def h_values(wv, dps=30, wsplit=2.0):
    """h_{jn}(w) = (-w d/dw)^n kap_j(w).  mpmath (dps=30) for w < wsplit where the closed forms
    cancel; float64 closed forms for w >= wsplit (no cancellation there: w coth(w/2) - 2 >= 0.3)."""
    global _H
    if _H is None:
        _H = h_lambdas()
    hmp, hnp = _H
    mp.mp.dps = dps
    small = wv < wsplit
    res = {}
    with np.errstate(over='ignore', under='ignore'):
        for key in hmp:
            r = np.empty_like(wv)
            r[small] = [float(hmp[key](mp.mpf(float(x)))) for x in wv[small]]
            big = wv[~small]
            vals = hnp[key](big)
            r[~small] = np.where(big > 700.0, 0.0, vals)
            res[key] = r
    return res


def nodes(mu, ng=16, panel=1.0, wmax=75.0):
    smax = wmax * mu
    L = min(panel, mu / 2.0)
    npan = int(math.ceil(smax / L))
    x, wt = np.polynomial.legendre.leggauss(ng)
    edges = np.linspace(0.0, smax, npan + 1)
    a, b = edges[:-1], edges[1:]
    s = (0.5 * (b - a)[:, None] * x[None, :] + 0.5 * (a + b)[:, None]).ravel()
    W = (0.5 * (b - a)[:, None] * wt[None, :]).ravel()
    return s, W


# ---------------- truncated power series helpers (leading axis = order in eps) ----------------
def tmul(a, b):
    c = np.zeros_like(a if a.ndim >= b.ndim else b, dtype=float)
    for p in range(P + 1):
        for i in range(p + 1):
            c[p] = c[p] + a[i] * b[p - i]
    return c


def tlog(a):  # scalar series with a[0] > 0
    r = a / a[0]
    out = np.zeros(P + 1); out[0] = math.log(a[0])
    # log(1+x), x = r - 1
    x = r.copy(); x[0] = 0.0
    xp = x.copy()
    for m in range(1, P + 1):
        out += (-1) ** (m + 1) * xp / m
        xp = tmul(xp, x)
    return out


def texp(a):
    out = np.zeros(P + 1); out[0] = 1.0
    x = a.copy(); x0 = x[0]; x[0] = 0.0
    term = np.zeros(P + 1); term[0] = 1.0
    for m in range(1, P + 1):
        term = tmul(term, x) / m
        out += term
    return out * math.exp(x0)


def solve(lam, Nm=None, ng=16, panel=1.0, wmax=75.0, verbose=False):
    t0 = time.time()
    lam = float(lam)
    mu = math.sqrt(lam) / (2 * math.pi)
    if Nm is None:
        Nm = int(max(12, 30 * math.sqrt(mu) + 10))
    s, W = nodes(mu, ng, panel, wmax)
    korders = 2 * np.arange(Nm)
    sign = np.where((korders // 2) % 2 == 0, 1.0, -1.0) * np.where(korders == 0, 1.0, 2.0)
    hv = h_values(s / mu)
    A = {key: np.zeros((Nm, Nm)) for key in JN}
    CH = 8000                      # node chunks keep peak memory low
    for c0 in range(0, len(s), CH):
        sc = s[c0:c0 + CH]
        B = sp.jv(korders[None, :], sc[:, None])
        B *= sign[None, :]
        for key in JN:
            wq = W[c0:c0 + CH] * hv[key][c0:c0 + CH] / sc
            A[key] += B.T @ (wq[:, None] * B)
        del B
    # IR-regularised 00 entry for (1,0)
    j0 = sp.j0(s)
    A[(1, 0)][0, 0] = np.sum(W * hv[(1, 0)] * (j0 - 1.0) * (j0 + 1.0) / s)
    t_build = time.time() - t0
    kv = korders.astype(float)

    # series unknowns
    tau = np.zeros(P + 1)
    rho = np.zeros((P + 1, Nm)); rho[0, 0] = 1.0; rho[0, 1] = -0.5
    for sweep in range(P + 2):
        # tau^n / n!
        tpow = [np.zeros(P + 1) for _ in range(P + 1)]
        tpow[0][0] = 1.0
        for n in range(1, P + 1):
            tpow[n] = tmul(tpow[n - 1], tau) / n
        V = np.zeros((P + 1, Nm, Nm))
        for (j, n) in JN:
            for p in range(j, P + 1):
                c = tpow[n][p - j]
                if c != 0.0:
                    V[p] += c * A[(j, n)]
        X = np.zeros((P + 1, Nm))
        for p in range(P + 1):
            for i in range(p + 1):
                X[p] += 2.0 * V[i] @ rho[p - i]
        beta2 = -np.sum(X[:, 1:] * kv[None, 1:] / 2.0, axis=1)
        beta2[0] += 1.0
        tau = 0.5 * tlog(beta2)
        new = np.zeros_like(rho); new[0, 0] = 1.0
        new[:, 1:] = -(kv[None, 1:] / 4.0) * X[:, 1:]
        new[:, 1] += -(2.0 / 4.0) * beta2
        rho = new
    # final energy
    tpow = [np.zeros(P + 1) for _ in range(P + 1)]
    tpow[0][0] = 1.0
    for n in range(1, P + 1):
        tpow[n] = tmul(tpow[n - 1], tau) / n
    V = np.zeros((P + 1, Nm, Nm))
    for (j, n) in JN:
        for p in range(j, P + 1):
            c = tpow[n][p - j]
            if c != 0.0:
                V[p] += c * A[(j, n)]
    beta2 = texp(2 * tau)
    S = tmul(beta2, rho[:, 1] + np.eye(P + 1)[0])
    S = S - tau
    S[0] += math.log(2.0)
    S = S + np.sum(tmul(rho[:, 1:], rho[:, 1:]) * (2.0 / kv[None, 1:]), axis=1)
    Vr = np.zeros((P + 1, Nm))
    for p in range(P + 1):
        for i in range(p + 1):
            Vr[p] += V[i] @ rho[p - i]
    S = S + np.sum(tmul(rho, Vr), axis=1)
    # IR subtraction in s = beta t variables: int (ds/s) eps k1(s/(beta mu)) differs from its beta = 1 value
    # by eps*log(beta) (Frullani); the tau-expansion of A^{(1,n)}_00 above uses the unsubtracted entries for n >= 1,
    # which over-counts eps*tau. Remove it:
    S[1:] -= tau[:-1]
    f = -S
    fd = [math.factorial(2 * p) * f[p] for p in range(P + 1)]
    info = dict(mu=mu, Nm=Nm, Q=len(s), t_build=t_build, t_total=time.time() - t0,
                tau=tau, rho_tail=np.max(np.abs(rho[:, -3:])), S0=S[0])
    return fd, info


if __name__ == "__main__":
    lam = sys.argv[1] if len(sys.argv) > 1 else '1000'
    Nm = int(sys.argv[2]) if len(sys.argv) > 2 else None
    ng = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    panel = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    fd, info = solve(lam, Nm, ng, panel)
    print(f"lambda={lam} Nm={info['Nm']} Q={info['Q']} S0-(3/4+log2)={info['S0'] - 0.75 - math.log(2):.2e} "
          f"rho_tail={info['rho_tail']:.2e} time={info['t_total']:.1f}s")
    for p in range(1, P + 1):
        print(f"  f_{2*p} = {fd[p]:.17g}")
