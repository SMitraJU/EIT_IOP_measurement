"""Step 1d: collect the simulated chunks into one training file and check it.

Reads data/dl/ktc_chunks/chunk_*.mat (from run_dl_data.m) and ktc_phantoms.csv,
computes the pixel ground truth with the same shape rule as MATLAB, splits by
tank geometry (validation = 10 % of the geometries, never the nominal one, so
validation also measures generalisation to unseen geometry errors) and writes
    data/dl/ktc_dataset.npz   Y (N x M, noise-free, model units), X (N x P, signed
                              relative change), ids, gid, val (bool)
    results/fig_dl_data_check.png   simulated vs real, with and without real noise
It also prints two simple realism checks (real vs simulated-plus-noise):
  - rms of the out-of-range part of the data
  - background ripple: fraction of background pixels with relative GREIT score > 0.25

    python assemble_dl_dataset.py
"""
import argparse, glob, os
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dl_common import (DEFAULT_ROOT, SEED, paths, load_ops, truth_image, jacobian_basis,
                       out_of_range_rms, sample_param_noise)
from run_seg_metrics import load_ktc
from seg_metrics import Grid

VAL_FRAC = 0.10


def rel(X):
    return np.abs(X) / np.maximum(np.abs(X).max(0, keepdims=True), 1e-12)


def ripple(S, T):
    return np.array([(S[~T[:, i], i] > 0.25).mean() for i in range(S.shape[1])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    a = ap.parse_args()
    p = paths(a.root)
    R, Jp, C, dx = load_ops(p["ops"])
    grid = Grid(C, dx)

    files = sorted(glob.glob(os.path.join(p["chunks"], "chunk_*.mat")))
    if not files:
        raise SystemExit(f"No chunks in {p['chunks']}: run run_dl_data.m first.")
    Ys, ids, gid = [], [], []
    for f in files:
        m = sio.loadmat(f)
        Ys.append(m["Y"].T.astype(np.float32)); ids.append(m["ids"].ravel().astype(int)); gid.append(m["gid"].ravel().astype(int))
    Y, ids, gid = np.vstack(Ys), np.concatenate(ids), np.concatenate(gid)
    o = np.argsort(ids); Y, ids, gid = Y[o], ids[o], gid[o]

    Ph = np.loadtxt(p["phantoms"], delimiter=",", skiprows=1)
    X = np.zeros((ids.size, C.shape[0]), np.float32)
    for k, i in enumerate(ids):
        rows = Ph[(Ph[:, 0] == i) & (Ph[:, 2] >= 0), 2:]
        X[k] = truth_image(rows, C)
    n_all = np.unique(Ph[:, 0]).size
    print(f"> {ids.size} of {n_all} phantoms simulated ({len(files)} chunks)")

    rng = np.random.default_rng(SEED + 2)
    groups = np.unique(gid); cand = groups[groups != 0]
    nval = max(1, int(round(VAL_FRAC * groups.size))) if cand.size else 0
    vg = rng.choice(cand, size=min(nval, cand.size), replace=False) if nval else np.array([], int)
    val = np.isin(gid, vg)
    np.savez(p["dataset"], Y=Y, X=X, ids=ids, gid=gid, val=val, val_groups=vg)
    print(f"> saved {p['dataset']}: {(~val).sum()} training / {val.sum()} validation phantoms "
          f"({vg.size} validation geometries); {Y.nbytes / 1e6:.0f} MB of voltages")

    # ---------------- realism checks ----------------
    U = jacobian_basis(Jp)
    nz = np.load(p["noise"])
    uref = nz["uref"]; ranges = {"a": tuple(nz["a_range"]), "b": tuple(nz["b_range"]), "drift": float(nz["drift_sd"])}
    K = load_ktc(a.root); Yr = K["Y"] / float(nz["scl"]); Tr = K["T"]
    has = np.abs(X).sum(1) > 0
    pick = rng.choice(np.where(has)[0], size=min(500, has.sum()), replace=False)
    Ys_ = Y[pick].T.astype(float); Ts_ = X[pick].T != 0
    Np = sample_param_noise(rng, uref, pick.size, ranges).T
    bank = nz["res_bank"].astype(float)
    Nr = bank[rng.integers(0, bank.shape[0], pick.size)].T * rng.choice([-1, 1], pick.size)
    variants = {"clean": Ys_, "+ parametric noise": Ys_ + Np, "+ parametric + real residual": Ys_ + Np + Nr}
    print("\n  realism check                        out-of-range rms      background ripple")
    print(f"  {'real KTC2023 phantoms':36s} {np.median(out_of_range_rms(Yr, U)):10.3g}        "
          f"{ripple(rel(R @ Yr), Tr).mean():10.3f}")
    for k, v in variants.items():
        print(f"  {'simulated ' + k:36s} {np.median(out_of_range_rms(v, U)):10.3g}        "
              f"{ripple(rel(R @ v), Ts_).mean():10.3f}")

    # ---------------- check figure ----------------
    show = pick[:4]
    fig, ax = plt.subplots(5, 4, figsize=(9, 11.5))
    titles = ["truth (red: conductive, blue: resistive)", "GREIT, no noise", "+ parametric noise", "+ param. + real residual"]
    for r in range(4):
        imgs = [np.sign(X[show[r]]), R @ Ys_[:, r], R @ variants["+ parametric noise"][:, r],
                R @ variants["+ parametric + real residual"][:, r]]
        for c_, im in enumerate(imgs):
            v = np.abs(im).max() + 1e-12
            ax[r, c_].imshow(grid.image(im), cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
            ax[r, c_].set_xticks([]); ax[r, c_].set_yticks([])
            if r == 0: ax[r, c_].set_title(titles[c_], fontsize=9)
    Gr = R @ Yr
    for c_, j in enumerate(np.linspace(0, Gr.shape[1] - 1, 4).astype(int)):
        v = np.abs(Gr[:, j]).max()
        ax[4, c_].imshow(grid.image(Gr[:, j]), cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
        ax[4, c_].contour(grid.image(Tr[:, j].astype(float)), [0.5], colors="k", linewidths=0.8)
        ax[4, c_].set_xticks([]); ax[4, c_].set_yticks([])
        ax[4, c_].set_title(f"real: {K['names'][j]}", fontsize=9)
    fig.suptitle("Simulated training phantoms (rows 1-4) and real KTC2023 phantoms (row 5)", fontsize=10)
    fig.tight_layout()
    os.makedirs(p["results"], exist_ok=True)
    out = os.path.join(p["results"], "fig_dl_data_check.png")
    fig.savefig(out, dpi=130); print(f"\n> saved {out}")


if __name__ == "__main__":
    main()
