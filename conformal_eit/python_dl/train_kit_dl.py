"""Deep-learning extension, check on new data: the KIT4/KIT5 tanks.

The recipe is fixed in advance from the KTC2023 work and is not changed here:
the same U-Net with the topological loss (train_dl.py, variant "topo"), the same
training settings, the same noise recipe (fresh white noise + a real out-of-range
residual, both scaled to the signal like in the real data) and, in the conformal
step, the same 1.5-pixel smoothing of the network output.

One network per tank and fold. Cross-fitting by setup (repeats of one setup are
not independent): the network of fold f never sees the residual vectors of the
setups in fold f and is the only one used to predict them.
    cylinder: 1 measurement, 1 fold; its residual bank is that of the chest tank
              (same KIT4 system), so the network never sees the cylinder's own residual
    chest:    3 setups, 3 folds        head: 12 setups, 4 folds of 3 setups

Training data: data/dl/kit/<tank>/chunk_*.mat (dl/dl_gen_kit.m) with the phantom
lists of make_kit_dl_phantoms.py; real data, operators and ground truth as in the
paper (data/kit_<tank>.mat, run_kit.py, orientation from results/exp8_kit_info.json).

    python python_dl/train_kit_dl.py                  (all three tanks, about 1 h on a GPU)
    python python_dl/train_kit_dl.py --tank head
    python python_dl/train_kit_dl.py --quick          (tiny test run)

Writes data/dl/kit/models/<tank>_topo_fold<f>.pt, data/dl/kit/train_<tank>.log and
data/dl/kit/pred_<tank>.npz (out-of-fold probabilities of the real measurements and
probabilities of the validation phantoms, for run_kit_dl_conformal.py).
"""
import argparse, glob, json, os, sys, time
import numpy as np
import scipy.io as sio
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python_metrics"))
import __main__                                                       # noqa: E402
from run_kit import KitGrid, sim_truth, real_truth                     # noqa: E402
__main__.KitGrid = KitGrid
from run_stats import setup_of                                         # noqa: E402
from dl_common import DEFAULT_ROOT, SEED                               # noqa: E402
from train_dl import train_fold, predict, evaluate                     # noqa: E402

TANKS = ["cyl", "chest", "head"]
N_FOLDS = {"cyl": 1, "chest": 3, "head": 4}
NOISE_RANGE = (0.25, 1.0)        # white-noise s.d. as a fraction of the real out-of-range noise level


def labels(x):
    return np.where(x < 0, 1, np.where(x > 0, 2, 0)).astype(np.int64)


def residuals(J, Yr):
    U, sv, _ = np.linalg.svd(J, full_matrices=False)
    U = U[:, sv > sv[0] * 1e-8]
    return Yr - U @ (U.T @ Yr)


def load_real(base, tank):
    d = sio.loadmat(os.path.join(base, "data", f"kit_{tank}.mat"), squeeze_me=True)
    J, C, R = d["Jp"], d["C"], d["R"]
    files = [str(x) for x in np.atleast_1d(d["files"])]
    Yr = np.atleast_2d(d["Yr"]).reshape(J.shape[0], -1)
    info = json.load(open(os.path.join(base, "results", "exp8_kit_info.json")))
    info = next(v for v in (info.values() if isinstance(info, dict) else info) if v["tank"] == tank)
    flip = eval(info["flip"])                                           # orientation used in the paper
    XR = real_truth(tank, files, C, os.path.join(base, "data", "kit_gt"), flip)
    return dict(J=J, C=C, R=R, files=files, Yr=Yr, XR=XR, sig_oor=float(d["sig_oor"]))


def assemble(base, tank, quick=False):
    """Training set of one tank (cached in data/dl/kit/kit_<tank>_dataset.npz)."""
    kdir = os.path.join(base, "data", "dl", "kit")
    fn = os.path.join(kdir, f"kit_{tank}_dataset{'_quick' if quick else ''}.npz")
    if os.path.exists(fn):
        return dict(np.load(fn))
    C = sio.loadmat(os.path.join(base, "data", f"kit_{tank}.mat"), squeeze_me=True)["C"]
    P = np.loadtxt(os.path.join(kdir, f"kit_{tank}_phantoms.csv"), delimiter=",", skiprows=1)
    Ys, ids, gid = [], [], []
    for f in sorted(glob.glob(os.path.join(kdir, tank, "chunk_*.mat"))):
        ch = sio.loadmat(f)
        Ys.append(ch["Y"].T.astype(np.float32)); ids.append(ch["ids"].ravel()); gid.append(ch["gid"].ravel())
    Y = np.concatenate(Ys); ids = np.concatenate(ids).astype(int); gid = np.concatenate(gid).astype(int)
    par = np.c_[P[:, 0], P[:, 2:]]                                      # id, target parameters
    X = sim_truth(tank, par, C)                                          # P x n_phantoms, ordered by id
    uid = np.unique(par[:, 0]).astype(int)
    X = X[:, np.searchsorted(uid, ids)].T
    keep = np.isfinite(Y).all(1) & (X != 0).any(1)
    Y, X, ids, gid = Y[keep], X[keep], ids[keep], gid[keep]
    rng = np.random.default_rng(SEED + 7)
    g = np.unique(gid); g = g[g != 0]
    vg = rng.choice(g, max(1, int(round(0.1 * len(g)))), replace=False)
    out = dict(Y=Y, lab=labels(X).astype(np.int8), ids=ids, gid=gid, val=np.isin(gid, vg))
    np.savez_compressed(fn, **out)
    print(f"> {tank}: {len(Y)} training phantoms ({out['val'].sum()} for validation, {len(vg)} geometries); "
          f"dropped {int((~keep).sum())}")
    return out


class KitData:
    """Same interface as train_dl.Data, for one KIT tank."""

    def __init__(self, base, tank, dev, quick=False):
        self.dev = dev
        r = load_real(base, tank)
        ds = assemble(base, tank, quick)
        g = KitGrid(r["C"]); self.grid = g
        assert g.shape[0] == g.shape[1] and g.shape[0] % 8 == 0
        self.n = g.shape[0]
        self.ix = torch.tensor(g.ix, device=dev); self.iy = torch.tensor(g.iy, device=dev)
        self.tank = torch.zeros(self.n, self.n, device=dev); self.tank[self.iy, self.ix] = 1
        self.Y = torch.tensor(ds["Y"], device=dev)
        self.lab = torch.tensor(ds["lab"].astype(np.int64), device=dev)
        self.val = ds["val"]
        self.R = torch.tensor(r["R"], dtype=torch.float32, device=dev)
        self.sim_norm_med = float(self.Y.norm(dim=1).median())
        # real measurements, setups and folds
        self.names = r["files"]
        st = [setup_of(f) for f in self.names]; us = list(dict.fromkeys(st))
        fold_of_setup = {u: i * N_FOLDS[tank] // len(us) for i, u in enumerate(us)}
        self.folds_real = np.array([fold_of_setup[s] for s in st])
        self.setups = np.array(st)
        self.Yr = torch.tensor(r["Yr"].T, dtype=torch.float32, device=dev)
        self.lab_r = labels(r["XR"].T)
        # residual bank: this tank's real residuals (+ the chest's for the cylinder)
        res = residuals(r["J"], r["Yr"]).T; folds = self.folds_real.copy()
        if tank == "cyl":
            rc = load_real(base, "chest")
            res = np.vstack([res, residuals(rc["J"], rc["Yr"]).T])
            folds = np.r_[folds, np.full(rc["Yr"].shape[1], -1)]        # never excluded
            nr = np.r_[np.linalg.norm(r["Yr"], axis=0), np.linalg.norm(rc["Yr"], axis=0)]
        else:
            nr = np.linalg.norm(r["Yr"], axis=0)
        self.res = torch.tensor(res, dtype=torch.float32, device=dev)
        self.res_folds = folds
        self.res_norm = torch.tensor(nr, dtype=torch.float32, device=dev)
        self.real_norm = self.Yr.norm(dim=1)
        self.sig = r["sig_oor"]

    def to_grid(self, v):
        img = torch.zeros(v.shape[0], self.n, self.n, device=v.device, dtype=v.dtype)
        img[:, self.iy, self.ix] = v
        return img

    def inputs(self, Y):
        G = Y @ self.R.T
        G = G / G.abs().amax(1, keepdim=True).clamp_min(1e-12)
        x = self.to_grid(G)
        return torch.stack([x, self.tank.expand_as(x)], 1)

    def noisy(self, idx, allowed, gen, p_res=0.8):
        """Fresh white noise + a real out-of-range residual, scaled to the signal as in the real data."""
        Y = self.Y[idx]; B, M = Y.shape
        nrm = Y.norm(dim=1, keepdim=True).clamp_min(0.25 * self.sim_norm_med)
        lo, hi = np.log(NOISE_RANGE[0]), np.log(NOISE_RANGE[1])
        s0 = torch.exp(torch.empty(B, 1, device=self.dev).uniform_(lo, hi, generator=gen)) * self.sig
        n = s0 * torch.randn(B, M, device=self.dev, generator=gen) * (nrm / float(self.real_norm.median()))
        if allowed.numel():
            j = allowed[torch.randint(0, allowed.numel(), (B,), device=self.dev, generator=gen)]
            s = torch.exp(torch.empty(B, 1, device=self.dev).uniform_(np.log(0.5), np.log(2.0), generator=gen))
            sign = torch.randint(0, 2, (B, 1), device=self.dev, generator=gen) * 2 - 1
            use = (torch.rand(B, 1, device=self.dev, generator=gen) < p_res).float()
            n = n + use * sign * s * self.res[j] * (nrm / self.res_norm[j][:, None])
        return Y + n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--tank", default="all", choices=["all"] + TANKS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--topo_w", type=float, default=0.05)
    ap.add_argument("--topo_n", type=int, default=16)
    ap.add_argument("--topo_start", type=int, default=5)
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.topo_start = 2, 0
    base = os.path.join(a.root, "conformal_eit")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"> device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    kdir = os.path.join(base, "data", "dl", "kit"); mdir = os.path.join(kdir, "models"); os.makedirs(mdir, exist_ok=True)
    for tank in (TANKS if a.tank == "all" else [a.tank]):
        print(f"\n===== {tank} =====", flush=True)
        data = KitData(base, tank, dev, a.quick)
        log = [json.dumps(vars(a))]
        P = data.R.shape[0]; nr = data.Yr.shape[0]
        real_prob = np.full((nr, 3, P), np.nan, np.float32)
        sim_prob = sim_lab = None
        folds = range(1 if a.quick else N_FOLDS[tank])
        data.res_folds_all = data.res_folds
        for f in folds:
            net, Yv = train_fold(data, f, "topo", a, dev, log)
            torch.save(net.state_dict(), os.path.join(mdir, f"{tank}_topo_fold{f}.pt"))
            pr = predict(net, data, data.Yr)
            own = data.folds_real == f
            real_prob[own] = pr[own]
            d, s = evaluate(pr[own], data.lab_r[own])
            msg = f"> {tank} fold {f}: real measurements of this fold ({own.sum()}): Dice {d:.3f}, sign acc {s:.3f}"
            print(msg, flush=True); log.append(msg)
            if f == 0:
                sim_prob = predict(net, data, Yv).astype(np.float16)
                sim_lab = data.lab[torch.tensor(np.where(data.val)[0][:Yv.shape[0]], device=dev)].cpu().numpy()
        done = ~np.isnan(real_prob[:, 0, 0])
        d, s = evaluate(real_prob[done], data.lab_r[done])
        G = (data.Yr @ data.R.T).cpu().numpy(); S = np.abs(G) / np.abs(G).max(1, keepdims=True)
        t = data.lab_r > 0; gr = S >= 0.25
        dg = (2 * (gr & t).sum(1) / np.maximum(gr.sum(1) + t.sum(1), 1))[done].mean()
        msg = f"> {tank}, real measurements, out-of-fold ({done.sum()}): network Dice {d:.3f} (sign acc {s:.3f}); GREIT 25% rule Dice {dg:.3f}"
        print(msg, flush=True); log.append(msg)
        np.savez_compressed(os.path.join(kdir, f"pred_{tank}.npz"), real_prob=real_prob, real_lab=data.lab_r,
                            real_names=np.array(data.names), real_setups=data.setups, real_folds=data.folds_real,
                            sim_prob=sim_prob, sim_lab=sim_lab)
        with open(os.path.join(kdir, f"train_{tank}.log"), "w") as fh:
            fh.write("\n".join(log) + "\n")
    print(f"\n> saved models in {mdir} and predictions pred_<tank>.npz in {kdir}")


if __name__ == "__main__":
    main()
