"""Step 2: train the learned reconstruction for the KTC2023 tank.

A small U-Net maps the GREIT image to per-pixel probabilities of water /
resistive / conductive. Two variants:
    base   cross-entropy + Dice
    topo   the same + a topological loss on the number of separate anomalies
Noise is drawn afresh for every batch (dl_common.sample_param_noise plus a real
residual vector), and scaled to the same noise-to-signal ratio as in the real data.

Cross-fitting: the 25 real phantoms are in 5 folds (ktc_noise.npz). The network
of fold f never sees the residual vectors of fold f, and is the only one used
to predict the real phantoms of fold f. Every real prediction is therefore
made by a network that never saw anything from that phantom.

    python python_dl/train_dl.py --variant base          (5 folds, about 10-20 min on a GPU)
    python python_dl/train_dl.py --variant topo
    python python_dl/train_dl.py --variant base --quick  (tiny test run)

Writes conformal_eit/data/dl/models/<variant>_fold<f>.pt, the training log, and
data/dl/pred_<variant>.npz with all predictions needed by the conformal step:
  real:  out-of-fold probabilities for the 25 real phantoms (+ truth, names)
  sim:   probabilities for the 2000 validation phantoms (unseen tank geometries,
         one fixed noise draw), from the fold-0 network
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from dl_common import DEFAULT_ROOT, SEED, paths, load_ops
from dl_model import UNet, dice_loss, topo_loss
from run_seg_metrics import load_ktc, gt_to_pixels
from seg_metrics import Grid
import scipy.io as sio, glob, re


def real_labels(root, K, C):
    """Truth labels 0/1/2 (water/resistive/conductive) of the real phantoms on the pixel grid."""
    kdir = os.path.join(root, "conformal_eit", "data", "ktc")
    out = []
    for nm in K["names"]:
        num = re.findall(r"\d+", nm)[-1]
        g = sio.loadmat(os.path.join(kdir, f"true{num}.mat"))
        G = np.asarray(next(v for k, v in g.items() if not k.startswith("__") and np.ndim(v) == 2), float)
        lab = np.zeros(C.shape[0], int)
        for v in (1, 2):
            lab[gt_to_pixels((G == v).astype(float), C, K["angle"], K["mirror"])] = v
        out.append(lab)
    return np.array(out)


class Data:
    """Everything on the GPU: voltages, labels, GREIT matrix, noise bank."""

    def __init__(self, root, dev):
        p = paths(root)
        R, Jp, C, dx = load_ops(p["ops"])
        self.grid = Grid(C, dx); self.dev = dev
        d = np.load(p["dataset"]); nz = np.load(p["noise"])
        X = d["X"]
        lab = np.where(X < 0, 1, np.where(X > 0, 2, 0))
        self.val = d["val"]
        self.Y = torch.tensor(d["Y"], device=dev)                       # N x M
        self.lab = torch.tensor(lab, device=dev, dtype=torch.long)        # N x P
        self.R = torch.tensor(R, dtype=torch.float32, device=dev)         # P x M
        self.ix = torch.tensor(self.grid.ix, device=dev); self.iy = torch.tensor(self.grid.iy, device=dev)
        self.n = self.grid.n
        self.tank = torch.zeros(self.n, self.n, device=dev); self.tank[self.iy, self.ix] = 1
        self.uref = torch.tensor(nz["uref"], dtype=torch.float32, device=dev)
        self.a_rng, self.b_rng, self.drift = nz["a_range"], nz["b_range"], float(nz["drift_sd"])
        self.res = torch.tensor(nz["res_bank"], dtype=torch.float32, device=dev)    # 25 x M
        self.res_folds = nz["res_folds"]; self.res_names = list(nz["res_names"])
        scl = float(nz["scl"])
        K = load_ktc(root)
        assert list(K["names"]) == self.res_names, "real phantom order differs from the noise bank"
        self.Yr = torch.tensor(K["Y"].T / scl, dtype=torch.float32, device=dev)      # 25 x M
        self.real_norm = self.Yr.norm(dim=1)
        self.lab_r = real_labels(root, K, C)
        self.names = list(K["names"])
        self.sim_norm_med = float(self.Y.norm(dim=1).median())

    def to_grid(self, v):                    # B x P -> B x n x n
        img = torch.zeros(v.shape[0], self.n, self.n, device=v.device, dtype=v.dtype)
        img[:, self.iy, self.ix] = v
        return img

    def inputs(self, Y):
        """GREIT image of each row of Y, divided by its largest absolute value, + tank mask."""
        G = Y @ self.R.T
        G = G / G.abs().amax(1, keepdim=True).clamp_min(1e-12)
        x = self.to_grid(G)
        return torch.stack([x, self.tank.expand_as(x)], 1)

    def noisy(self, idx, allowed, gen, p_res=0.8):
        """Training data with fresh noise, at the real noise-to-signal ratio."""
        Y = self.Y[idx]; B, M = Y.shape
        nrm = Y.norm(dim=1, keepdim=True).clamp_min(0.25 * self.sim_norm_med)
        lo_a, hi_a = np.log(self.a_rng); lo_b, hi_b = np.log(self.b_rng)
        a = torch.exp(torch.empty(B, 1, device=self.dev).uniform_(lo_a, hi_a, generator=gen))
        b = torch.exp(torch.empty(B, 1, device=self.dev).uniform_(lo_b, hi_b, generator=gen))
        dr = torch.randn(B, 1, device=self.dev, generator=gen) * self.drift
        n = (dr * self.uref + a * self.uref.abs() * torch.randn(B, M, device=self.dev, generator=gen)
             + b * self.uref.abs().max() * torch.randn(B, M, device=self.dev, generator=gen))
        n = n * (nrm / float(self.real_norm.median()))            # noise scaled to the signal like in real data
        if allowed.numel():
            j = allowed[torch.randint(0, allowed.numel(), (B,), device=self.dev, generator=gen)]
            s = torch.exp(torch.empty(B, 1, device=self.dev).uniform_(np.log(0.5), np.log(2.0), generator=gen))
            sign = torch.randint(0, 2, (B, 1), device=self.dev, generator=gen) * 2 - 1
            use = (torch.rand(B, 1, device=self.dev, generator=gen) < p_res).float()
            n = n + use * sign * s * self.res[j] * (nrm / self.real_norm[j][:, None])
        return Y + n


def predict(net, data, Y, bs=512):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, Y.shape[0], bs):
            pr = torch.softmax(net(data.inputs(Y[i:i + bs])), 1)
            out.append(pr[:, :, data.iy, data.ix].cpu().numpy())       # B x 3 x P
    return np.concatenate(out)


def evaluate(prob, lab):
    """Dice of the anomaly mask (P(water) < 0.5) and accuracy of the sign on true anomalies."""
    anom = prob[:, 0] < 0.5; t = lab > 0
    dice = 2 * (anom & t).sum(1) / np.maximum(anom.sum(1) + t.sum(1), 1)
    sign = np.argmax(prob[:, 1:], 1) + 1
    acc = (sign == lab)[t].mean() if t.any() else np.nan
    return float(dice[t.any(1)].mean()), float(acc)


def train_fold(data, fold, variant, a, dev, log):
    torch.manual_seed(SEED + 10 * fold)
    gen = torch.Generator(device=dev); gen.manual_seed(SEED + 10 * fold + 1)
    allowed = torch.tensor(np.where(data.res_folds != fold)[0], device=dev)
    tr = torch.tensor(np.where(~data.val)[0], device=dev)
    va = torch.tensor(np.where(data.val)[0], device=dev)
    if a.quick:
        tr = tr[:512]; va = va[:256]
    if a.n_train:
        tr = tr[:a.n_train]
    net = UNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(tr.numel() / a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    freq = torch.bincount(data.lab[tr].reshape(-1), minlength=3).float()
    wcls = (freq.sum() / (3 * freq.clamp_min(1))) ** 0.5
    tank_np = data.tank.cpu().numpy() > 0
    gv = torch.Generator(device=dev); gv.manual_seed(SEED + 999)
    Yv = data.noisy(va, allowed, gv)                                # fixed noisy validation set
    for ep in range(a.epochs):
        net.train(); t0 = time.time(); tot = 0.0
        perm = tr[torch.randperm(tr.numel(), device=dev, generator=gen)]
        for s in range(0, perm.numel(), a.bs):
            idx = perm[s:s + a.bs]
            x = data.inputs(data.noisy(idx, allowed, gen))
            y = data.to_grid(data.lab[idx].float()).long()
            m = data.tank.expand(idx.numel(), -1, -1)
            logit = net(x)
            ce = (F.cross_entropy(logit, y, weight=wcls, reduction="none") * m).sum() / m.sum()
            pa = 1 - torch.softmax(logit, 1)[:, 0]
            loss = ce + dice_loss(pa, (y > 0).float(), m)
            if variant == "topo" and ep >= a.topo_start:
                k = min(a.topo_n, idx.numel())
                loss = loss + a.topo_w * topo_loss(pa[:k] * m[:k], (y[:k] > 0).cpu().numpy(), tank_np)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss.detach()) * idx.numel()
        pv = predict(net, data, Yv)
        dv, av = evaluate(pv, data.lab[va].cpu().numpy())
        msg = f"  fold {fold} epoch {ep + 1:2d}/{a.epochs}: loss {tot / perm.numel():.4f}  val Dice {dv:.3f}  sign acc {av:.3f}  ({time.time() - t0:.1f}s)"
        print(msg, flush=True); log.append(msg)
    return net, Yv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--variant", choices=["base", "topo"], default="base")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--topo_w", type=float, default=0.05)
    ap.add_argument("--topo_n", type=int, default=16, help="samples per batch that get the topological loss")
    ap.add_argument("--topo_start", type=int, default=5, help="epoch from which the topological loss is used")
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--n_train", type=int, default=0, help="use only this many training phantoms (0 = all)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.folds, a.topo_start = 2, "0", 0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"> device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    p = paths(a.root); mdir = os.path.join(p["dl"], "models"); os.makedirs(mdir, exist_ok=True)
    data = Data(a.root, dev)
    folds = [int(f) for f in a.folds.split(",")]
    n_real = data.Yr.shape[0]
    P = data.R.shape[0]
    real_prob = np.full((n_real, 3, P), np.nan, np.float32)
    log = [json.dumps(vars(a))]
    sim_prob = None
    for f in folds:
        net, Yv = train_fold(data, f, a.variant, a, dev, log)
        torch.save(net.state_dict(), os.path.join(mdir, f"{a.variant}_fold{f}.pt"))
        pr = predict(net, data, data.Yr)
        own = data.res_folds == f
        real_prob[own] = pr[own]
        d, s = evaluate(pr[own], data.lab_r[own])
        msg = f"> fold {f}: real phantoms of this fold ({own.sum()}): Dice {d:.3f}, sign acc {s:.3f}"
        print(msg); log.append(msg)
        if f == folds[0]:
            sim_prob = predict(net, data, Yv).astype(np.float16)
            sim_lab = data.lab[torch.tensor(np.where(data.val)[0][:Yv.shape[0]], device=dev)].cpu().numpy()
    done = ~np.isnan(real_prob[:, 0, 0])
    if done.any():
        d, s = evaluate(real_prob[done], data.lab_r[done])
        G = (data.Yr @ data.R.T).cpu().numpy()
        S = np.abs(G) / np.abs(G).max(1, keepdims=True)
        gr = S >= 0.25
        t = data.lab_r > 0
        dg = (2 * (gr & t).sum(1) / np.maximum(gr.sum(1) + t.sum(1), 1))[done].mean()
        msg = (f"\n> real KTC2023 phantoms, out-of-fold ({done.sum()}): network Dice {d:.3f} "
               f"(sign acc {s:.3f});  GREIT 25% rule Dice {dg:.3f}")
        print(msg); log.append(msg)
    np.savez_compressed(os.path.join(p["dl"], f"pred_{a.variant}.npz"), real_prob=real_prob,
                        real_lab=data.lab_r, real_names=np.array(data.names), real_folds=data.res_folds,
                        sim_prob=sim_prob, sim_lab=sim_lab, folds=np.array(folds))
    with open(os.path.join(p["dl"], f"train_{a.variant}.log"), "w") as fh:
        fh.write("\n".join(log) + "\n")
    print(f"> saved models in {mdir} and predictions in {os.path.join(p['dl'], f'pred_{a.variant}.npz')}")


if __name__ == "__main__":
    main()
