"""Shared helpers for the deep-learning extension (KTC2023 tank).

Paths are relative to the project root (the folder that contains conformal_eit/).
"""
import os, sys
import numpy as np
import h5py
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "python_metrics"))      # reuse the existing loaders

SEED = 2026 + 1000          # all randomness of the extension starts from here


def paths(root):
    base = os.path.join(root, "conformal_eit")
    d = os.path.join(base, "data", "dl")
    return {
        "base": base,
        "dl": d,
        "ops": os.path.join(base, "data", "conf_ops_ktc.mat"),
        "phantoms": os.path.join(d, "ktc_phantoms.csv"),
        "geoms": os.path.join(d, "ktc_geoms.csv"),
        "chunks": os.path.join(d, "ktc_chunks"),
        "info": os.path.join(d, "ktc_model_info.mat"),
        "noise": os.path.join(d, "ktc_noise.npz"),
        "dataset": os.path.join(d, "ktc_dataset.npz"),
        "results": os.path.join(base, "results"),
    }


def load_ops(path):
    """GREIT matrix R (P x M), pixel Jacobian Jp (M x P), pixel centres C (P x 2), pitch dx."""
    with h5py.File(path, "r") as f:
        o = f["ops"]
        return o["R"][()].T, o["Jp"][()].T, o["C"][()].T, float(o["dx"][()].squeeze())


# ---------------------------------------------------------------------------
# Target shapes. Must match dl/dl_phantom_sigma.m exactly.
# A target is [type cx cy r asp rot nside a2 p2 a3 p3 q ds].
# ---------------------------------------------------------------------------
COLS = ["type", "cx", "cy", "r", "asp", "rot", "nside", "a2", "p2", "a3", "p3", "q", "ds"]


def shape_mask(x, y, t):
    typ, cx, cy, r, asp, rot, nside, a2, p2, a3, p3, q = t[:12]
    dx, dy = x - cx, y - cy
    a = np.sqrt(asp)
    u = (dx * np.cos(rot) + dy * np.sin(rot)) / a
    v = (-dx * np.sin(rot) + dy * np.cos(rot)) * a
    rho, phi = np.hypot(u, v), np.arctan2(v, u)
    if typ == 0:
        return rho <= r * (1 + a2 * np.cos(2 * phi - p2) + a3 * np.cos(3 * phi - p3))
    if typ == 1:
        n = nside
        return rho <= r * np.cos(np.pi / n) / np.cos(np.mod(phi, 2 * np.pi / n) - np.pi / n)
    if typ == 2:
        return (rho <= r) & (rho >= q * r)
    return np.zeros_like(x, dtype=bool)


def bounding_radius(t):
    typ, r, asp, a2, a3 = t[0], t[3], t[4], t[7], t[9]
    s = np.sqrt(max(asp, 1 / asp))
    return r * s * (1 + abs(a2) + abs(a3)) if typ == 0 else r * s


def truth_image(targets, C):
    """Signed relative conductivity change at the pixel centres (0 = background)."""
    x = np.zeros(C.shape[0])
    for t in targets:
        x[shape_mask(C[:, 0], C[:, 1], t)] = t[12]
    return x


# ---------------------------------------------------------------------------
# Noise model, in model units (real voltages divided by the scale scl_real).
#   n = e_drift * u_ref  +  a * |u_ref| * z1  +  b * max|u_ref| * z2
# The last two terms are the noise model of the KTC2023 organisers
# (EITFEM.SetInvGamma: a percentage of each voltage plus a percentage of the
# largest voltage); the first is a small uniform change of the water
# conductivity (drift), which changes every voltage in proportion.
# ---------------------------------------------------------------------------
def sample_param_noise(rng, uref, n, ranges):
    """n noise vectors (n x M). ranges: dict with log-uniform ranges for a, b and the drift sd."""
    M = uref.size
    lo, hi = np.log(ranges["a"]); a = np.exp(rng.uniform(lo, hi, (n, 1)))
    lo, hi = np.log(ranges["b"]); b = np.exp(rng.uniform(lo, hi, (n, 1)))
    drift = rng.normal(0, ranges["drift"], (n, 1))
    return (drift * uref[None, :] + a * np.abs(uref)[None, :] * rng.standard_normal((n, M))
            + b * np.abs(uref).max() * rng.standard_normal((n, M)))


def out_of_range_rms(Y, U):
    """rms of the part of each column of Y outside the range of the Jacobian (basis U)."""
    res = Y - U @ (U.T @ Y)
    return np.sqrt((res ** 2).sum(0) / max(Y.shape[0] - U.shape[1], 1))


def jacobian_basis(Jp):
    U, s, _ = np.linalg.svd(Jp, full_matrices=False)
    return U[:, : int((s > s[0] * 1e-8).sum())]
