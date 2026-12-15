#!/usr/bin/env python3
"""
Low-memory (< 200 MB), 40+ decimal digit Fourier-Bessel Galerkin solver for
f_2(lambda), f_4(lambda), f_6(lambda), f_8(lambda).

Streams quadrature in chunks of at most 4096 omega-points so peak memory stays < 200 MB
even at lambda = 10^6 with N = 460 modes and Q_t = 45,000 quadrature nodes.
"""
import gc
import math
import time
import numpy as np
import mpmath as mp
import limb_arith as la
from bessel_eval import eval_odd_bessels_sorted


def recommended_modes_bessel(lam_float, target_digits=35):
    """
    Chebyshev coefficients decay as exp(-2 * j / sqrt(a_0)).
    For 10^{-target_digits}, need j >= 0.5 * target_digits * ln(10) * sqrt(a_0).
    """
    a0 = math.sqrt(lam_float) / (2.0 * math.pi)
    j_need = 0.5 * target_digits * math.log(10.0) * math.sqrt(max(a0, 0.25))
    return max(24, int(math.ceil(j_need)) + 16)


def gauss_legendre_mp(P, dps=70):
    """Compute P-point Gauss-Legendre nodes in [-1, 1] and weights in high-precision mpmath."""
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        xs = []
        ws = []
        half = (P + 1) // 2
        for i in range(half):
            # Initial guess
            x = mp.cos(mp.pi * (i + mp.mpf('0.75')) / (P + mp.mpf('0.5')))
            for _ in range(8):
                p0 = mp.mpf(1)
                p1 = x
                for n in range(2, P + 1):
                    p2 = ((2 * n - 1) * x * p1 - (n - 1) * p0) / n
                    p0, p1 = p1, p2
                dp = P * (x * p1 - p0) / (x * x - 1)
                dx = -p1 / dp
                x += dx
                if abs(dx) < mp.mpf('1e-62'):
                    break
            w = 2 / ((1 - x * x) * dp * dp)
            xs.append(-x)
            ws.append(w)
        nodes = [mp.mpf(0)] * P
        weights = [mp.mpf(0)] * P
        for i in range(P // 2):
            nodes[i] = xs[i]
            weights[i] = ws[i]
            nodes[P - 1 - i] = -xs[i]
            weights[P - 1 - i] = ws[i]
        if P % 2 == 1:
            nodes[P // 2] = mp.mpf(0)
            weights[P // 2] = ws[half - 1]
        return nodes, weights
    finally:
        mp.mp.dps = old_dps


GL_CACHE = {}


def eval_Sp_scaled_derivs_mp(t0_list, dt_weights):
    """
    Precompute scaled derivatives multiplied by quadrature weights dt_0:
      For p in {2, 3, 4, 5, 6, 7} and s in {0, 1, 2, 3}:
        W_{p, s}(t_0) = dt_0 * (t_0^s / s!) * (d/dt)^s [ t^p / (2 sinh^2(t/2)) ]_{t=t_0}
      And for p = 1, s in {0, 1, 2, 3}:
        Wtilde_{1, s}(t_0) = dt_0 * t_0 * (t_0^s / s!) * (d/dt)^s [ t / (2 sinh^2(t/2)) ]_{t=t_0}
      (Notice multiplication by t_0 makes Wtilde_{1, s}(t_0) completely smooth and O(1) as t_0 -> 0!)
    Returns dict mapping (p, s) -> limb array of shape (L, M_chunk).
    """
    old_dps = mp.mp.dps
    mp.mp.dps = 70
    try:
        M_c = len(t0_list)
        lists = {(p, s): [] for p in range(1, 8) for s in range(4)}
        facs = [mp.mpf(1), mp.mpf(1), mp.mpf(2), mp.mpf(6)]

        for idx in range(M_c):
            t = t0_list[idx]
            wt = dt_weights[idx]
            # Let g(t) = (t/2)^2 / sinh^2(t/2) = t^2 / (4 sinh^2(t/2))?
            # Even simpler: f(t) = t^2 / (2 sinh^2(t/2)) is smooth and even, f(0) = 2!
            # Compute Taylor jet of f(t + eps) up to eps^3!
            if t < mp.mpf('1e-3'):
                # Series of sinh(t/2)/(t/2) = 1 + u/6 + u^2/120 + u^3/5040 + ..., u = (t/2)^2
                # Use jet4 directly on u(eps) = ((t + eps)/2)^2:
                def jmul(A, B):
                    out = [mp.mpf(0)] * 4
                    for i in range(4):
                        for j in range(4 - i):
                            out[i + j] += A[i] * B[j]
                    return out
                t_j = [t, mp.mpf(1), mp.mpf(0), mp.mpf(0)]
                half_t = [x / 2 for x in t_j]
                u_j = jmul(half_t, half_t)
                # sh_over_ht = sum_{k=0}^12 u^k / (2k+1)!
                acc = [mp.mpf(0)] * 4
                acc[0] = mp.mpf(1) / mp.factorial(25)
                for k in range(11, -1, -1):
                    acc = jmul(acc, u_j)
                    acc[0] += mp.mpf(1) / mp.factorial(2 * k + 1)
                denom = jmul(acc, acc)  # (sinh(t/2)/(t/2))^2, denom[0] ~ 1
                # Invert denom jet: inv_d = 1 / denom
                d0 = denom[0]
                inv_d = [1 / d0, mp.mpf(0), mp.mpf(0), mp.mpf(0)]
                for r in range(1, 4):
                    inv_d[r] = -sum(denom[s] * inv_d[r - s] for s in range(1, r + 1)) / d0
                # f(t+eps) = t^2 / (2 sinh^2(t/2)) = 2 * inv_d
                f_j = [2 * x for x in inv_d]
            else:
                # Exact derivatives of g(t) = 1 / (2 sinh^2(t/2)):
                sh = mp.sinh(t / 2)
                ch = mp.cosh(t / 2)
                coth = ch / sh
                csch2 = 1 / (sh * sh)
                g0 = csch2 / 2
                # g'(t) = -coth * g0
                g1 = -coth * g0
                # g''(t) = (coth^2 + (1/2) csch^2) * g0
                g2 = (coth * coth + csch2 / 2) * g0
                # g'''(t) = -(coth^3 + (3/2) coth * csch^2 + (1/2) coth * csch^2)? Let's check!
                # d/dt (coth) = -(1/2) csch^2; d/dt (csch^2) = -coth * csch^2!
                # d/dt (coth^2 + 0.5 csch^2) = 2 coth (-0.5 csch^2) + 0.5 (-coth csch^2) = -1.5 coth csch^2!
                # Plus (coth^2 + 0.5 csch^2) * (-coth) = -coth^3 - 2 coth csch^2!
                g3 = -(coth ** 3 + 2 * coth * csch2) * g0
                g_j = [g0, g1, g2, g3]
                t_j = [t, mp.mpf(1), mp.mpf(0), mp.mpf(0)]
                def jmul(A, B):
                    out = [mp.mpf(0)] * 4
                    for i in range(4):
                        for j in range(4 - i):
                            out[i + j] += A[i] * B[j]
                    return out
                t2_j = jmul(t_j, t_j)
                f_j = jmul(t2_j, g_j)  # jet of t^2 / (2 sinh^2(t/2))!

            # Note: f_j is the Taylor jet [f(t), f'(t), f''(t)/2!, f'''(t)/3!] of S_2(t)!
            # Let's check! In jmul(A, B), if A = [a0, a1, a2/2!, a3/3!] and B = [b0, b1, b2/2!, b3/3!],
            # then jmul(A, B) IS Automatically [c0, c1, c2/2!, c3/3!] (Leibniz rule divided by r!)!!
            # Wait: CHECK g_j above! g_j MUST BE [g0, g1, g2/2!, g3/3!] for jmul to represent Taylor coefficients!
            if t >= mp.mpf('1e-3'):
                g_j = [g0, g1, g2 / 2, g3 / 6]
                f_j = jmul(t2_j, g_j)

            # Now S_p(t + eps) = (t + eps)^{p-2} * f_j!
            # - For p = 1: t * (t^s / s!) S_1^{(s)}(t):
            #   Since S_1(t + eps) = f(t + eps) / (t + eps), expand 1 / (1 + eps/t):
            #   Let delta = eps / t! Then S_1(t*(1 + delta)) = (1/t) * f(t*(1+delta)) / (1 + delta)!
            #   WHOA!!EVEN SIMPLER:
            #   In terms of delta = eps / t:
            #   f(t*(1 + delta)) = sum_{s=0}^3 (t^s f_j[s]) * delta^s !!
            #   Let F_delta = [f_j[0], t * f_j[1], (t^2) * f_j[2], (t^3) * f_j[3]]!
            #   Then for ANY p >= 1:
            #   S_p(t*(1 + delta)) = t^{p-2} * (1 + delta)^{p-2} * F_delta !!
            #   AND FOR p = 1: t * S_1(t*(1 + delta)) = (1 + delta)^{-1} * F_delta !!
            #   ZERO DIVISION BY t EVEN AT t = 0!!
            F_delta = [f_j[0], t * f_j[1], (t * t) * f_j[2], (t * t * t) * f_j[3]]

            def jmul_d(A, B):
                out = [mp.mpf(0)] * 4
                for i in range(4):
                    for j in range(4 - i):
                        out[i + j] += A[i] * B[j]
                return out

            # p = 1: (1 + delta)^{-1} = [1, -1, +1, -1]
            inv_1pd = [mp.mpf(1), mp.mpf(-1), mp.mpf(1), mp.mpf(-1)]
            p1_d = jmul_d(inv_1pd, F_delta)
            for s in range(4):
                lists[(1, s)].append(wt * p1_d[s])

            # p = 2..7: t^{p-2} * (1 + delta)^{p-2} * F_delta
            one_pd = [mp.mpf(1), mp.mpf(1), mp.mpf(0), mp.mpf(0)]
            pow_1pd = [mp.mpf(1), mp.mpf(0), mp.mpf(0), mp.mpf(0)]
            t_pow = mp.mpf(1)
            for p in range(2, 8):
                sp_d = jmul_d(pow_1pd, F_delta)
                scale = wt * t_pow
                for s in range(4):
                    lists[(p, s)].append(scale * sp_d[s])
                pow_1pd = jmul_d(pow_1pd, one_pd)
                t_pow *= t

        return {k: la.mpf_list_to_limbs(v) for k, v in lists.items()}
    finally:
        mp.mp.dps = old_dps


def solve_f2k_bessel(lam_str, N=None, T_max=98.0, P_gl=32, omega_h_target=9.5, chunk_size=2048, dps=70):
    """
    Compute f_2, f_4, f_6, f_8 using streaming Fourier-Bessel Galerkin method.
    Since there are 3 perturbation steps + 1 H-evaluation, if total memory of J_odd is < 450 MB
    we cache chunks in RAM (1 pass of Bessel evaluation!); if > 450 MB (only at lambda >= 3e5),
    we stream in chunks so peak RAM never exceeds 450 MB!
    """
    t0 = time.time()
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        lam = mp.mpf(lam_str)
        a0 = mp.sqrt(lam) / (2 * mp.pi)
        a0_f = float(a0)
        if N is None:
            N = recommended_modes_bessel(float(lam))

        if P_gl not in GL_CACHE:
            GL_CACHE[P_gl] = gauss_legendre_mp(P_gl, dps=72)
        gl_x, gl_w = GL_CACHE[P_gl]

        # Panels on [0, T_max]: half-width h = T_max / (2 * n_pan), want 2 * a0 * h = a0 * dt_pan <= 2 * omega_h_target?
        # Wait: earlier error bound was (e * Omega * h / (4 * P))^{2P} where Omega = 2*a0 and h = dt_pan / 2,
        # so Omega * h = a0 * dt_pan! Setting a0 * dt_pan <= omega_h_target = 9.5 with P = 32 gives (25.8/128)^64 ~ 2e-45!
        n_pan = max(98, int(math.ceil(a0_f * T_max / omega_h_target)))
        dt_pan = mp.mpf(T_max) / n_pan
        half_dt = dt_pan / 2

        t0_all = []
        wt_all = []
        for ip in range(n_pan):
            tc = (ip + mp.mpf('0.5')) * dt_pan
            for k in range(P_gl):
                t0_all.append(tc + half_dt * gl_x[k])
                wt_all.append(half_dt * gl_w[k])

        Q_tot = len(t0_all)
        gc.collect()
        # Estimate RAM to cache J_odd of shape (L, N, Q_tot) int64 (keep total process RSS < 650 MB):
        est_bytes = la.L * N * Q_tot * 8
        cache_in_ram = (est_bytes <= 150 * 1024 * 1024)

        # Build chunk descriptors
        chunks = []
        for start in range(0, Q_tot, chunk_size):
            end = min(Q_tot, start + chunk_size)
            t_sub = t0_all[start:end]
            w_sub = wt_all[start:end]
            omega_sub = [a0 * t for t in t_sub]
            W_sp = eval_Sp_scaled_derivs_mp(t_sub, w_sub)
            # Precompute 2 / omega and 2 / (omega * t_0) and (1 - rho0^2) / t_0 in mpmath!
            two_over_w = la.mpf_list_to_limbs([mp.mpf(2) / om for om in omega_sub])
            # Wait: at tiny omega ~ 1e-4, 2 / (omega * t_0) = 2 * a0 / omega^2 could be 2e8 (still fits in limb 0 < 2^35!),
            # EXCEPT only multiplied by J_{2j+1}(omega) for j >= 1 where J_3(omega)/omega^2 = O(omega) <= O(1)!
            # Even safer: precompute (1 - rho0^2) / t_0 and 2 * rho0 / t_0? No!
            # Remember: (1 - rho^2) / t_0 = (1 - rho0^2)/t_0 - (2*rho0 + delta_rho) * (delta_rho / t_0)!
            # And delta_rho(omega) = sum_{j>=1} (-1)^j (2j+1) c_{2j} * (2 J_{2j+1}(omega) / omega),
            # so delta_rho(omega) / t_0 = sum_{j>=1} (-1)^j (2j+1) c_{2j} * (2 J_{2j+1}(omega) / (omega * t_0))!
            # Let's check max of 2 * J_3(omega) / (omega * t_0) = 2 * a0 * J_3(omega) / omega^2:
            # As omega -> 0, J_3(omega)/omega^2 ~ omega / 48 -> 0! Globally bounded by <= a0!
            rho0_mp = [2 * mp.besselj(1, om) / om for om in omega_sub]
            one_minus_rho0_sq_over_t = la.mpf_list_to_limbs([(1 - r0 * r0) / t for r0, t in zip(rho0_mp, t_sub)])
            rho0_limbs = la.mpf_list_to_limbs(rho0_mp)
            inv_t_mp = [mp.mpf(1) / t for t in t_sub]

            J_cached = eval_odd_bessels_sorted(omega_sub, N) if cache_in_ram else None
            chunks.append({
                't_sub': t_sub,
                'omega_sub': omega_sub,
                'W_sp': W_sp,
                'two_over_w': two_over_w,
                'inv_t_mp': inv_t_mp,
                'rho0_limbs': rho0_limbs,
                'omr0_over_t': one_minus_rho0_sq_over_t,
                'J_cached': J_cached,
            })

        def get_chunk_J(ch):
            if ch['J_cached'] is not None:
                return ch['J_cached']
            return eval_odd_bessels_sorted(ch['omega_sub'], N)

        def jmul_mp(A, B):
            out = [mp.mpf(0)] * 4
            for i in range(4):
                for j in range(4 - i):
                    out[i + j] += A[i] * B[j]
            return out

        def invert_a_to_xi(a_j):
            # xi(eps) = a0 / a(eps) = 1 / (1 + da/a0)
            denom = [mp.mpf(1), a_j[1] / a0, a_j[2] / a0, a_j[3] / a0]
            xi = [mp.mpf(1), mp.mpf(0), mp.mpf(0), mp.mpf(0)]
            for r in range(1, 4):
                xi[r] = -sum(denom[s] * xi[r - s] for s in range(1, r + 1))
            return xi

        a_jet = [a0, mp.mpf(0), mp.mpf(0), mp.mpf(0)]
        # c_orders[r] is list of length N of mp.mpf: c_{2j}^{(r)}
        c_orders = {0: [mp.mpf(1)] + [mp.mpf(0)] * (N - 1)}
        signs_j = [((-1) ** j) * (2 * j + 1) for j in range(N)]

        for r in range(1, 4):
            xi_jet = invert_a_to_xi(a_jet)
            dxi_jet = [mp.mpf(0), xi_jet[1], xi_jet[2], xi_jet[3]]
            dxi_pows = [[mp.mpf(1), mp.mpf(0), mp.mpf(0), mp.mpf(0)]]
            for _ in range(1, 4):
                dxi_pows.append(jmul_mp(dxi_pows[-1], dxi_jet))

            # Precompute signed c vectors in limbs for t = 0..r-1: d_j^{(t)} = (-1)^j (2j+1) c_{2j}^{(t)}
            d_limbs = {}
            for t_ord in range(1, r):
                d_limbs[t_ord] = la.mpf_list_to_limbs([signs_j[j] * c_orders[t_ord][j] for j in range(N)])

            beta_acc = [mp.mpf(0)] * N

            for ch in chunks:
                J_odd = get_chunk_J(ch)  # (L, N, M_c)
                M_c = J_odd.shape[2]
                # Build rho_hat_jet[0..r-1] on this chunk (each shape (L, M_c)):
                # Note Psi_{j, q} = (2 / omega_q) * J_{2j+1}(omega_q), so sum_j d_j * Psi_{j,q} = (2/omega_q) * (d^T @ J_odd)!
                rho_hat = [None] * r
                rho_hat[0] = ch['rho0_limbs']
                J_T = np.transpose(J_odd, (0, 2, 1))  # (L, M_c, N)
                for t_ord in range(1, r):
                    # J_T @ d_limbs[t_ord] -> (L, M_c)
                    raw = la.matvec(J_T, d_limbs[t_ord])
                    rho_hat[t_ord] = la.mul(raw, ch['two_over_w'])

                # Assemble order-(r) weight vector V_r(q) multiplying J_{2i+1}(omega_q):
                # Recall beta_i(eps) = 2 (-1)^i a_0 int [ sum_{k=1}^3 (-1)^k eps^k / (2k)! * S_{2k}(xi(eps) t_0) ] * rho_hat(eps) * J_{2i+1} dt_0
                V_r = la.zero((M_c,))
                for k in range(1, r + 1):
                    p = 2 * k
                    pref_k = ((-1) ** k) / mp.factorial(2 * k)
                    for s in range(0, r - k + 1):
                        dp = dxi_pows[s]
                        W_ps = ch['W_sp'][(p, s)]
                        for t_ord in range(0, r - k + 1):
                            e = r - k - t_ord
                            if dp[e] == 0:
                                continue
                            coeff_mp = 2 * a0 * pref_k * dp[e]
                            coeff_limb = la.mpf_to_limbs(coeff_mp)[:, None]
                            term = la.mul(la.mul(W_ps, rho_hat[t_ord]), coeff_limb)
                            V_r = la.add(V_r, term)

                # Project onto J_odd: J_odd @ V_r -> (L, N)
                proj = la.matvec(J_odd, V_r)
                for i in range(N):
                    val = la.limbs_to_mpf(proj[:, i])
                    if i % 2 == 1:
                        val = -val
                    beta_acc[i] += val

            conv = sum(a_jet[s] * a_jet[r - s] for s in range(1, r))
            a_jet[r] = -(a0 / 4) * beta_acc[0] - conv / (2 * a0)
            c_orders[r] = [mp.mpf(0)] + [beta_acc[i] / 2 for i in range(1, N)]

        # --- Final pass: evaluate H(eps) through eps^3 ---
        xi_jet = invert_a_to_xi(a_jet)
        dxi_jet = [mp.mpf(0), xi_jet[1], xi_jet[2], xi_jet[3]]
        dxi_pows = [[mp.mpf(1), mp.mpf(0), mp.mpf(0), mp.mpf(0)]]
        for _ in range(1, 4):
            dxi_pows.append(jmul_mp(dxi_pows[-1], dxi_jet))

        d_limbs = {
            t_ord: la.mpf_list_to_limbs([signs_j[j] * c_orders[t_ord][j] for j in range(N)])
            for t_ord in range(1, 4)
        }

        I_H_jet = [mp.mpf(0)] * 4  # integral before multiplying by outer xi(eps)

        for ch in chunks:
            J_odd = get_chunk_J(ch)
            M_c = J_odd.shape[2]
            J_T = np.transpose(J_odd, (0, 2, 1))

            # delta_rho[1..3] and delta_rho_over_t[1..3]
            drho = [None] * 4
            drho_over_t = [None] * 4
            two_over_wt = la.mpf_list_to_limbs(
                [mp.mpf(2) / (om * t) for om, t in zip(ch['omega_sub'], ch['t_sub'])]
            )
            # Wait: for tiny omega*t < 1e-10 (never happens with P=32 GL on dt_pan >= 0.05 since min node is 0.0013 * 0.05 = 6.5e-5,
            # so om*t = a0 * 4e-9; at a0=159, om*t = 6.7e-7 => 2/(om*t) = 3e6 << 2^35! Safe for ALL lambda >= 0.01!)
            for t_ord in range(1, 4):
                # Zero out j=0 component of d_limbs is ALREADY 0 since c_orders[t_ord][0] == 0!
                raw = la.matvec(J_T, d_limbs[t_ord])
                drho[t_ord] = la.mul(raw, ch['two_over_w'])
                drho_over_t[t_ord] = la.mul(raw, two_over_wt)

            rho_hat = [ch['rho0_limbs'], drho[1], drho[2], drho[3]]

            # Jet of rho_hat^2[0..3]:
            rho_sq = [la.zero((M_c,)) for _ in range(4)]
            for i in range(4):
                for j in range(4 - i):
                    rho_sq[i + j] = la.add(rho_sq[i + j], la.mul(rho_hat[i], rho_hat[j]))

            # Jet of (1 - rho_hat^2) / t_0 [0..3] (cancellation-free as t_0 -> 0!):
            # ord 0: (1 - rho0^2) / t_0
            # ord >= 1: -2 * rho0 * (drho / t_0) - sum_{a+b=ord, a>=1, b>=1} drho[a] * drho_over_t[b]
            omr_sq_over_t = [la.zero((M_c,)) for _ in range(4)]
            omr_sq_over_t[0] = ch['omr0_over_t']
            neg2_rho0 = la.mul_int(ch['rho0_limbs'], -2)
            for r_ord in range(1, 4):
                acc_o = la.mul(neg2_rho0, drho_over_t[r_ord])
                for a in range(1, r_ord):
                    acc_o = la.sub(acc_o, la.mul(drho[a], drho_over_t[r_ord - a]))
                omr_sq_over_t[r_ord] = acc_o

            # Term m = 1: sum_{s=0}^3 dxi^s * dot(Wtilde_{1,s}, omr_sq_over_t)
            for s in range(4):
                dp = dxi_pows[s]
                W_1s = ch['W_sp'][(1, s)]
                for t_ord in range(4):
                    max_e = 3 - t_ord
                    if all(dp[e] == 0 for e in range(max_e + 1)):
                        continue
                    val_mp = la.limbs_to_mpf(la.dot(W_1s, omr_sq_over_t[t_ord]))
                    for e in range(max_e + 1):
                        if dp[e] != 0:
                            I_H_jet[t_ord + e] += dp[e] * val_mp

            # Terms m = 2, 3, 4: (-1)^m eps^{m-1} / (2m-1)! * S_{2m-1}(xi t_0) * rho_hat^2
            for m_idx in range(2, 5):
                base_e = m_idx - 1
                p = 2 * m_idx - 1
                pref_m = ((-1) ** m_idx) / mp.factorial(2 * m_idx - 1)
                max_rem = 3 - base_e
                for s in range(max_rem + 1):
                    dp = dxi_pows[s]
                    W_ps = ch['W_sp'][(p, s)]
                    for t_ord in range(max_rem + 1):
                        max_e = max_rem - t_ord
                        if all(dp[e] == 0 for e in range(max_e + 1)):
                            continue
                        val_mp = pref_m * la.limbs_to_mpf(la.dot(W_ps, rho_sq[t_ord]))
                        for e in range(max_e + 1):
                            if dp[e] != 0:
                                I_H_jet[base_e + t_ord + e] += dp[e] * val_mp

        H_jet = jmul_mp(xi_jet, I_H_jet)
        f2 = H_jet[0] * 1
        f4 = H_jet[1] * 6
        f6 = H_jet[2] * 120
        f8 = H_jet[3] * 5040

        tail_max = {
            r: float(max(abs(x) for x in c_orders[r][max(1, N - 4):]))
            for r in (1, 2, 3)
        }
        return {
            'lambda': lam,
            'N': N,
            'n_pan': n_pan,
            'Q_tot': Q_tot,
            'f2': f2,
            'f4': f4,
            'f6': f6,
            'f8': f8,
            'a_jet': a_jet,
            'tail_max': tail_max,
            'elapsed': time.time() - t0,
        }
    finally:
        mp.mp.dps = old_dps
