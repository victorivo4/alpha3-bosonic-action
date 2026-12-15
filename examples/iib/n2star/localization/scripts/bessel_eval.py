#!/usr/bin/env python3
"""
Vectorized 50-digit Bessel evaluator for J_1(w), J_3(w), ..., J_{2N-1}(w)
on large batches of positive arguments w > 0.
"""
import math
import numpy as np
import mpmath as mp
import limb_arith as la

OMEGA_HANKEL = 62.0
HANKEL_CACHE = None


def precompute_hankel_coeffs(n_terms=48):
    old_dps = mp.mp.dps
    mp.mp.dps = 75
    try:
        W0 = mp.mpf(OMEGA_HANKEL)
        P_limbs = {}
        Q_limbs = {}
        for nu in (0, 1):
            a = [mp.mpf(1)]
            for m in range(1, 2 * n_terms + 2):
                a.append(a[-1] * (4 * nu * nu - (2 * m - 1) ** 2) / (m * 8))
            p_list = [((-1) ** k) * a[2 * k] * (W0 ** (-2 * k)) for k in range(n_terms + 1)]
            q_list = [((-1) ** k) * a[2 * k + 1] * (W0 ** (-(2 * k + 1))) for k in range(n_terms + 1)]
            P_limbs[nu] = la.mpf_list_to_limbs(p_list)
            Q_limbs[nu] = la.mpf_list_to_limbs(q_list)
        return P_limbs, Q_limbs, n_terms
    finally:
        mp.mp.dps = old_dps


def _eval_large_batch(w_mp_list, N):
    """Evaluate J_1, J_3, ..., J_{2N-1} for batch where ALL w >= OMEGA_HANKEL."""
    global HANKEL_CACHE
    if HANKEL_CACHE is None:
        HANKEL_CACHE = precompute_hankel_coeffs(48)
    P_limbs, Q_limbs, n_terms = HANKEL_CACHE

    M_p = len(w_mp_list)
    max_ord = 2 * N - 1
    w_min = float(min(w_mp_list))

    old_dps = mp.mp.dps
    mp.mp.dps = 68
    try:
        W0 = mp.mpf(OMEGA_HANKEL)
        inv_w_mp = [mp.mpf(1) / w for w in w_mp_list]
        two_inv_w = la.mpf_list_to_limbs([2 * iw for iw in inv_w_mp])
        u_limbs = la.mpf_list_to_limbs([W0 * iw for iw in inv_w_mp])
        u2_limbs = la.mul(u_limbs, u_limbs)

        c_scaled = []
        s_scaled = []
        for w in w_mp_list:
            inv_sq = 1 / mp.sqrt(mp.pi * w)
            c_scaled.append(mp.cos(w) * inv_sq)
            s_scaled.append(mp.sin(w) * inv_sq)
        cos_limbs = la.mpf_list_to_limbs(c_scaled)
        sin_limbs = la.mpf_list_to_limbs(s_scaled)

        PQ = {}
        for nu in (0, 1):
            p_tab = P_limbs[nu]
            q_tab = Q_limbs[nu]
            acc_p = np.broadcast_to(p_tab[:, n_terms][:, None], (la.L, M_p)).copy()
            acc_q = np.broadcast_to(q_tab[:, n_terms][:, None], (la.L, M_p)).copy()
            for k in range(n_terms - 1, -1, -1):
                acc_p = la.add(la.mul(acc_p, u2_limbs), p_tab[:, k][:, None])
                acc_q = la.add(la.mul(acc_q, u2_limbs), q_tab[:, k][:, None])
            acc_q = la.mul(acc_q, u_limbs)
            PQ[nu] = (acc_p, acc_q)

        P0, Q0 = PQ[0]
        P1, Q1 = PQ[1]
        J0 = la.add(la.mul(la.add(P0, Q0), cos_limbs), la.mul(la.sub(P0, Q0), sin_limbs))
        J1 = la.add(la.mul(la.sub(Q1, P1), cos_limbs), la.mul(la.add(P1, Q1), sin_limbs))

        # Group points if w_min < max_ord so n_switch = floor(w_min) is close to w for all points in sub-batch!
        n_switch = min(max_ord, int(math.floor(w_min)))
        J_odd = la.zero((N, M_p))
        if max_ord >= 1:
            J_odd[:, 0, :] = J1

        j_prev = J0
        j_curr = J1
        j_at_switch = J1 if n_switch == 1 else (J0 if n_switch == 0 else None)
        for n in range(1, n_switch):
            j_next = la.sub(la.mul(la.mul_int(two_inv_w, n), j_curr), j_prev)
            ord_next = n + 1
            if ord_next % 2 == 1 and ord_next <= max_ord:
                J_odd[:, ord_next // 2, :] = j_next
            if ord_next == n_switch:
                j_at_switch = j_next
            j_prev = j_curr
            j_curr = j_next

        if n_switch < max_ord:
            # Backward Miller from n_start down to n_switch with O(1) exponent tracking!
            n_start = max_ord + 110
            y_next = la.zero((M_p,))
            y_curr = la.zero((M_p,))
            y_curr[3, :] = 1
            exp_shift = np.zeros(M_p, dtype=np.int64)  # current y has been multiplied by 2^{-22 * exp_shift}
            tail_store = {}
            tail_shift = {}

            scale_one = np.zeros((la.L, M_p), dtype=np.int64)
            scale_one[0, :] = 1

            for n in range(n_start, n_switch, -1):
                y_prev = la.sub(la.mul(la.mul_int(two_inv_w, n), y_curr), y_next)
                big = np.abs(y_prev[0]) >= (1 << 16)
                if np.any(big):
                    sv = scale_one.copy()
                    sv[0, big] = 0
                    sv[1, big] = 1
                    y_prev = la.mul(y_prev, sv)
                    y_curr = la.mul(y_curr, sv)
                    exp_shift[big] += 1
                idx_ord = n - 1
                if idx_ord == n_switch or (idx_ord > n_switch and idx_ord <= max_ord and idx_ord % 2 == 1):
                    tail_store[idx_ord] = y_prev
                    tail_shift[idx_ord] = exp_shift.copy()
                y_next = y_curr
                y_curr = y_prev

            # Base ratio at n_switch: true J_{n_switch} / (tail_store[n_switch] * 2^{22 * tail_shift[n_switch]})
            base_ratios = []
            sw_shift = tail_shift[n_switch]
            for q in range(M_p):
                num = la.limbs_to_mpf(j_at_switch[:, q])
                den = la.limbs_to_mpf(tail_store[n_switch][:, q])
                base_ratios.append(num / den)

            for idx_ord, y_saved in tail_store.items():
                if idx_ord > n_switch and idx_ord % 2 == 1:
                    d_shift = tail_shift[idx_ord] - sw_shift  # >= 0? Wait: exp_shift INCREASES going backward, so tail_shift[idx_ord] <= sw_shift!
                    adj_ratios = [mp.ldexp(base_ratios[q], int(la.B_BITS * d_shift[q])) for q in range(M_p)]
                    J_odd[:, idx_ord // 2, :] = la.mul(y_saved, la.mpf_list_to_limbs(adj_ratios))

        return J_odd
    finally:
        mp.mp.dps = old_dps


def _eval_small_subbatch(w_mp_list, N):
    """Evaluate J_1, J_3, ..., J_{2N-1} for sub-batch with comparable w < OMEGA_HANKEL."""
    M_p = len(w_mp_list)
    max_ord = 2 * N - 1
    w_max = float(max(w_mp_list))

    old_dps = mp.mp.dps
    mp.mp.dps = 68
    try:
        two_inv_w = la.mpf_list_to_limbs([mp.mpf(2) / w for w in w_mp_list])
        n_need = max(int(math.ceil(w_max)) + 12, 20)
        while True:
            if n_need * math.log(max(w_max, 1e-30) * math.e / (2.0 * n_need)) < -56.0 * math.log(10.0):
                break
            n_need += 10
        n_active = min(max_ord, n_need)
        n_start = n_need + 40

        y_next = la.zero((M_p,))
        y_curr = la.zero((M_p,))
        y_curr[3, :] = 1
        exp_shift = np.zeros(M_p, dtype=np.int64)
        store = {}
        store_shift = {}
        norm_sum = la.zero((M_p,))

        scale_one = np.zeros((la.L, M_p), dtype=np.int64)
        scale_one[0, :] = 1

        for n in range(n_start, 0, -1):
            y_prev = la.sub(la.mul(la.mul_int(two_inv_w, n), y_curr), y_next)
            big = np.abs(y_prev[0]) >= (1 << 16)
            if np.any(big):
                sv = scale_one.copy()
                sv[0, big] = 0
                sv[1, big] = 1
                y_prev = la.mul(y_prev, sv)
                y_curr = la.mul(y_curr, sv)
                norm_sum = la.mul(norm_sum, sv)
                exp_shift[big] += 1
            idx_ord = n - 1
            if idx_ord == 0:
                norm_sum = la.add(norm_sum, y_prev)
            elif idx_ord % 2 == 0:
                norm_sum = la.add(norm_sum, la.mul_int(y_prev, 2))
            if idx_ord % 2 == 1 and idx_ord <= n_active:
                store[idx_ord] = y_prev
                store_shift[idx_ord] = exp_shift.copy()
            y_next = y_curr
            y_curr = y_prev

        # At the end (n=1 -> idx_ord=0), norm_sum is at shift exp_shift!
        final_shift = exp_shift
        base_inv = [mp.mpf(1) / la.limbs_to_mpf(norm_sum[:, q]) for q in range(M_p)]

        J_odd = la.zero((N, M_p))
        for idx_ord, y_saved in store.items():
            d_shift = store_shift[idx_ord] - final_shift  # <= 0
            adj_inv = [mp.ldexp(base_inv[q], int(la.B_BITS * d_shift[q])) for q in range(M_p)]
            J_odd[:, idx_ord // 2, :] = la.mul(y_saved, la.mpf_list_to_limbs(adj_inv))
        return J_odd
    finally:
        mp.mp.dps = old_dps


def eval_odd_bessels_sorted(w_mp_list, N):
    """
    Evaluate J_1(w), J_3(w), ..., J_{2N-1}(w) for an ASCENDING list of positive w values.
    Splits intelligently by magnitude so forward/backward switch is tight on every sub-batch!
    """
    M_tot = len(w_mp_list)
    out = la.zero((N, M_tot))
    w_f = np.array([float(w) for w in w_mp_list], dtype=np.float64)

    # 1. w < OMEGA_HANKEL: split into dyadic/small buckets so 2/w doesn't exceed 2^30 (if w >= 1e-8)
    # For tiny w < 1e-5, evaluate J_1, J_3, J_5 directly via mpmath (at most a handful of points near 0!)
    idx_tiny = np.nonzero(w_f < 1e-4)[0]
    if idx_tiny.size > 0:
        old_dps = mp.mp.dps
        mp.mp.dps = 68
        for q in idx_tiny:
            wq = w_mp_list[q]
            for j in range(min(N, 8)):
                out[:, j, q] = la.mpf_to_limbs(mp.besselj(2 * j + 1, wq))
        mp.mp.dps = old_dps

    idx_sm = np.nonzero((w_f >= 1e-4) & (w_f < OMEGA_HANKEL))[0]
    if idx_sm.size > 0:
        # Sub-batch in chunks of up to 256 points
        for s in range(0, idx_sm.size, 256):
            sl = idx_sm[s:s + 256]
            out[:, :, sl] = _eval_small_subbatch([w_mp_list[i] for i in sl], N)

    # 2. OMEGA_HANKEL <= w < 2*N: split into strips of width ~40 in w so n_switch = floor(w_min) is close to w_max!
    max_ord = 2 * N - 1
    idx_mid = np.nonzero((w_f >= OMEGA_HANKEL) & (w_f < max_ord + 2))[0]
    if idx_mid.size > 0:
        for s in range(0, idx_mid.size, 256):
            sl = idx_mid[s:s + 256]
            # further split if w spans > 50
            sub_start = 0
            while sub_start < sl.size:
                w0 = w_f[sl[sub_start]]
                sub_end = sub_start + 1
                while sub_end < sl.size and (w_f[sl[sub_end]] - w0) <= 50.0:
                    sub_end += 1
                sub_sl = sl[sub_start:sub_end]
                out[:, :, sub_sl] = _eval_large_batch([w_mp_list[i] for i in sub_sl], N)
                sub_start = sub_end

    # 3. w >= 2*N: PURE forward recurrence! Process in big vectorized chunks of 4096!
    idx_hi = np.nonzero(w_f >= max_ord + 2)[0]
    if idx_hi.size > 0:
        for s in range(0, idx_hi.size, 4096):
            sl = idx_hi[s:s + 4096]
            out[:, :, sl] = _eval_large_batch([w_mp_list[i] for i in sl], N)

    return out
