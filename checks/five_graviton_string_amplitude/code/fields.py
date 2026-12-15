"""Linearized plane-wave fields with honest e^{ikx} (d -> i k)."""
import numpy as np
from forms import ETA, basis, D

low = lambda v: ETA @ v


def riemann(k, e):
    """g = eta + h e^{ikx}, h_ab = e_a e_b (lower). R_abcd = 2 k_[a k_[c h_b]d]."""
    kl, el = low(k), low(e)
    h = np.outer(el, el)
    R = (np.einsum('a,c,bd->abcd', kl, kl, h) - np.einsum('b,c,ad->abcd', kl, kl, h)
         - np.einsum('a,d,bc->abcd', kl, kl, h) + np.einsum('b,d,ac->abcd', kl, kl, h)) / 2
    return R


def threeform(k, e, f):
    """C_ab = e_a f_b - e_b f_a (lower), F = dC -> F_abc = i(k_a C_bc + k_b C_ca + k_c C_ab)."""
    kl, el, fl = low(k), low(e), low(f)
    C = np.outer(el, fl) - np.outer(fl, el)
    F = 1j * (np.einsum('a,bc->abc', kl, C) + np.einsum('b,ca->abc', kl, C) + np.einsum('c,ab->abc', kl, C))
    return F


def R_form(R):
    """R^a_b = 1/2 R^a_{bcd} dx^c dx^d -> [a,b,I] with I=(c<d)."""
    Rm = np.einsum('ae,ebcd->abcd', np.linalg.inv(ETA), R)
    b2, _ = basis(2)
    return np.stack([Rm[:, :, c, d] for c, d in b2], axis=-1)


def H_oneform(F):
    """calH^a_b = F_m^a_b dx^m -> [a,b,m]."""
    Fm = np.einsum('ae,meb->amb', np.linalg.inv(ETA), F)   # [a, m, b]
    return np.transpose(Fm, (0, 2, 1))


def H_threeform(F):
    b3, _ = basis(3)
    return np.array([F[c] for c in b3])
