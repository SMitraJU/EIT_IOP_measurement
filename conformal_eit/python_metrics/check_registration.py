"""Orientation of the ground truth, checked without any of the reconstructions under comparison.

KTC2023: (1) the documented electrode geometry: the organisers' mesh (Mesh_dense.mat) fixes the
frame of the ground-truth images (interpolateRecoToPixGrid.m); the rotation and mirror that map the
32 electrodes of our reconstruction model onto the organisers' electrodes is the registration.
(2) the measured voltages: for each of the 32 rotations x mirror, the linearised forward model
(pixel Jacobian) applied to the ground truth is correlated with the measured difference data.
KIT4/KIT5: the same voltage check over the mirror options of the photographs.

    python python_metrics/check_registration.py
"""
import argparse, glob, os, re, sys
import numpy as np
import scipy.io as sio
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import __main__                                                       # noqa: E402
from run_kit import KitGrid, real_truth, TANKS                        # noqa: E402
__main__.KitGrid = KitGrid


def labels_at(G, P, ang, flip):
    """Ground-truth label (0 water, 1 resistive, 2 conductive) at points P of our frame (as gt_to_pixels.m)."""
    x, y = P[:, 0].copy(), P[:, 1].copy()
    if flip:
        x = -x
    a = np.radians(ang); xr = np.cos(a) * x - np.sin(a) * y; yr = np.sin(a) * x + np.cos(a) * y
    nr, nc = G.shape
    col = np.clip(np.round((xr + 1) / 2 * (nc - 1)).astype(int), 0, nc - 1)
    row = np.clip(np.round((1 - yr) / 2 * (nr - 1)).astype(int), 0, nr - 1)
    return G[row, col]


def ktc(base):
    with h5py.File(os.path.join(base, "data", "conf_ops_ktc.mat")) as f:
        Jp = f["ops"]["Jp"][()].T; C = f["ops"]["C"][()].T
        fm = f["ops"]["fmdl"]; nodes = fm["nodes"][()].T
        ours = [np.asarray(f[r][()]).ravel().astype(int) - 1 for r in fm["electrode"]["nodes"][()].ravel()]
    ours = np.array([np.arctan2(*nodes[i, :2].mean(0)[::-1]) for i in ours])
    m = sio.loadmat(os.path.join(base, "data", "ktc_download", "Codes_Matlab", "Mesh_dense.mat"),
                    squeeze_me=True, struct_as_record=False)["Mesh"]
    theirs = np.array([np.arctan2(*m.g[np.unique(np.asarray(e).astype(int).ravel()) - 1].mean(0)[::-1])
                       for e in m.elfaces])
    geo = []
    for flip in (0, 1):
        for ang in np.arange(0, 360, 0.25):
            x, y = np.cos(ours), np.sin(ours)
            if flip: x = -x
            a = np.radians(ang)
            d = np.angle(np.exp(1j * (np.arctan2(np.sin(a) * x + np.cos(a) * y, np.cos(a) * x - np.sin(a) * y) - theirs)))
            geo.append((np.degrees(np.sqrt(np.mean(d ** 2))), ang, flip))
    geo.sort()
    print(f"KTC2023, electrode geometry: rotation {geo[0][1]:g} deg, mirror {geo[0][2]} "
          f"(rms electrode mismatch {geo[0][0]:.2f} deg)")
    kdir = os.path.join(base, "data", "ktc"); uref = sio.loadmat(os.path.join(kdir, "ref.mat"))["Uelref"].ravel()
    files = sorted(glob.glob(os.path.join(kdir, "data*.mat")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[-1]))
    Y, Gs = [], []
    for fp in files:
        num = re.findall(r"\d+", os.path.basename(fp))[-1]; tf = os.path.join(kdir, f"true{num}.mat")
        if not os.path.exists(tf):
            continue
        d = sio.loadmat(fp); u = next(d[k] for k in d if k.lower().startswith("uel")).ravel()
        g = sio.loadmat(tf); G = np.asarray(next(v for k, v in g.items() if not k.startswith("__") and np.ndim(v) == 2), float)
        if (G > 0).any():
            Y.append(u - uref); Gs.append(G)
    Y = np.array(Y).T
    res = []
    for flip in (0, 1):
        for ang in np.arange(0, 360, 11.25):
            c = [np.corrcoef(Jp @ np.select([labels_at(G, C, ang, flip) == 1, labels_at(G, C, ang, flip) == 2],
                                             [-0.9, 5.0], 0.0), Y[:, j])[0, 1] for j, G in enumerate(Gs)]
            res.append((np.mean(c), ang, flip))
    res.sort(reverse=True)
    print("KTC2023, measured voltages: " + ";  ".join(f"rotation {r[1]:g} deg mirror {r[2]}: mean correlation {r[0]:.3f}"
                                                     for r in res[:3]))


def kit(base):
    for tank in TANKS:
        d = sio.loadmat(os.path.join(base, "data", f"kit_{tank}.mat"), squeeze_me=True)
        J, C = d["Jp"], d["C"]; files = [str(x) for x in np.atleast_1d(d["files"])]
        Yr = np.atleast_2d(d["Yr"]).reshape(J.shape[0], -1)
        opts = [(fx, fy, True) for fx in (0, 1) for fy in (0, 1)] if tank == "head" else [(0, 0, False), (1, 0, False)]
        out = []
        for fl in opts:
            X = real_truth(tank, files, C, os.path.join(base, "data", "kit_gt"), fl)
            out.append((np.mean([np.corrcoef(J @ X[:, j], Yr[:, j])[0, 1] for j in range(len(files))]), fl))
        out.sort(reverse=True)
        print(f"KIT {tank}, measured voltages: " + ";  ".join(f"{o[1]}: {o[0]:.3f}" for o in out))


def main():
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default=here)
    a = ap.parse_args()
    ktc(a.base); kit(a.base)


if __name__ == "__main__":
    main()
