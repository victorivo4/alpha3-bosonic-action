#!/usr/bin/env python3
"""
Exact 53-digit fixed-point vectorized multi-limb int64 arithmetic in NumPy.
Representation:
  X has shape (L, ...) of dtype int64, with L = 9 and radix B = 2^22 (B_BITS = 22).
  Value(X) = sum_{k=0}^{L-1} X[k] * 2^{-22 * k}.
  Limb 0 is signed integer part (safe up to +-2^35 ~ +-3.4e10 without overflow in products).
  Limbs 1..8 are in [0, 2^22), providing 8 * 22 = 176 fractional bits = 52.98 decimal digits.
"""
import numpy as np
import mpmath as mp

B_BITS = 22
B = 1 << B_BITS
MASK = B - 1
HALF_B = 1 << (B_BITS - 1)
L = 9
FRAC_BITS = (L - 1) * B_BITS  # 176 fractional bits (~53.0 decimal digits)


def normalize(arr):
    """Carry-propagate limb array of shape (L, ...) in-place-safe copy."""
    out = np.array(arr, dtype=np.int64, copy=True)
    for k in range(L - 1, 0, -1):
        carry = out[k] >> B_BITS
        out[k] &= MASK
        out[k - 1] += carry
    return out


def zero(shape=()):
    return np.zeros((L,) + tuple(shape), dtype=np.int64)


def mpf_to_limbs(x):
    """Convert scalar mpmath.mpf to shape (L,) int64 limb array."""
    n = int(mp.nint(mp.ldexp(x, FRAC_BITS)))
    out = np.empty(L, dtype=np.int64)
    for k in range(L - 1, 0, -1):
        out[k] = n & MASK
        n >>= B_BITS
    out[0] = n
    return out


def mpf_list_to_limbs(xs, shape=None):
    """Convert sequence of mpmath.mpf to shape (L, *shape) int64 limb array."""
    flat = [mpf_to_limbs(x) for x in xs]
    arr = np.stack(flat, axis=1)  # (L, N)
    if shape is not None:
        arr = arr.reshape((L,) + tuple(shape))
    return arr


def limbs_to_mpf(arr):
    """Convert scalar limb array of shape (L,) to mpmath.mpf."""
    n = int(arr[0])
    for k in range(1, L):
        n = (n << B_BITS) + int(arr[k])
    return mp.ldexp(mp.mpf(n), -FRAC_BITS)


def add(A, B):
    return normalize(A + B)


def sub(A, B):
    return normalize(A - B)


def neg(A):
    return normalize(-A)


def mul_int(A, m):
    """Multiply limb array A by small Python integer m."""
    return normalize(A * int(m))


def mul(A, B):
    """Elementwise (broadcastable) product of limb arrays A and B."""
    sA = A.shape[1:]
    sB = B.shape[1:]
    out_shape = np.broadcast_shapes(sA, sB)
    acc = np.zeros((L + 2,) + out_shape, dtype=np.int64)
    for i in range(L):
        Ai = A[i]
        # i + j <= L + 1
        j_max = min(L, L + 2 - i)
        for j in range(j_max):
            acc[i + j] += Ai * B[j]
        # Intermediate carry cleanup on last two slots to guarantee zero overflow
        for k in range(L + 1, 0, -1):
            carry = acc[k] >> B_BITS
            acc[k] &= MASK
            acc[k - 1] += carry
    # Round from limb L into limb L-1
    acc[L - 1] += (acc[L] + HALF_B) >> B_BITS
    return normalize(acc[:L])


def matvec(A, x):
    """Matrix-vector product: A of shape (L, M, N), x of shape (L, N) -> (L, M)."""
    M = A.shape[1]
    acc = np.zeros((L + 2, M), dtype=np.int64)
    for i in range(L):
        Ai = A[i]
        j_max = min(L, L + 2 - i)
        for j in range(j_max):
            acc[i + j] += Ai @ x[j]
    for k in range(L + 1, 0, -1):
        carry = acc[k] >> B_BITS
        acc[k] &= MASK
        acc[k - 1] += carry
    acc[L - 1] += (acc[L] + HALF_B) >> B_BITS
    return normalize(acc[:L])


def dot(x, y):
    """Dot product of 1D limb vectors x, y of shape (L, M) -> scalar limb (L,)."""
    acc = np.zeros(L + 2, dtype=np.int64)
    for i in range(L):
        xi = x[i]
        j_max = min(L, L + 2 - i)
        for j in range(j_max):
            acc[i + j] += int(np.dot(xi, y[j]))
    for k in range(L + 1, 0, -1):
        carry = acc[k] >> B_BITS
        acc[k] &= MASK
        acc[k - 1] += carry
    acc[L - 1] += (acc[L] + HALF_B) >> B_BITS
    return normalize(acc[:L])
