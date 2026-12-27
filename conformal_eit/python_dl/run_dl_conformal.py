"""Step 3: conformal anomaly sets on top of the learned reconstruction (KTC2023).

The score of a pixel is the network's probability that it is NOT water,
1 - P(water); the GREIT score of the paper (|x| / max|x|) is the baseline.
For each score the same sets as in the paper are calibrated by conformal risk
control (inner/outer, pixel-level, object-level, both) and the anomalies are
counted by persistence. Three settings:

  sim validity   the 2000 validation phantoms (unseen tank geometries), split
                 50/50 200 times: do the guarantees hold where they should?
  real, LOO      calibrated on 24 real phantoms, tested on the 25th
                 (network predictions are out-of-fold, see train_dl.py)
  real, sim-cal  calibrated on the 2000 simulated phantoms, tested on the real ones

Paired comparisons network vs GREIT on the real phantoms (LOO): Wilcoxon
signed-rank, bootstrap 95% CI of the mean difference, rank-biserial r.

    python python_dl/run_dl_conformal.py

Writes results/dl_conformal_summary.csv, results/dl_conformal_tests.csv,
results/fig_dl_conformal_examples.png.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from dl_common import DEFAULT_ROOT, SEED, paths, load_ops
from train_dl import Data
import topology as tp
from seg_metrics import Grid

LGRID = np.linspace(0.0, 1.0001, 201)
I25 = int(np.argmin(np.abs(LGRID - 0.25)))
TAU_GRID = np.linspace(0.02, 0.98, 49)
ALPHAS = (0.10, 0.20)
SETS = ["inner_pix", "outer_pix", "inner_top", "outer_top", "inner_both", "outer_both"]


# ---------------------------------------------------------------- losses on the threshold grid
SMOOTH_SIGMA = 1.5          # pixels; fixed in advance, not tuned on the real phantoms


def smooth_score(S, grid, sig=SMOOTH_SIGMA):
    """Gaussian blur of each score image inside the tank (normalised convolution), rescaled to [0, 1].
    Gives pixels next to a predicted object intermediate scores instead of exactly 0."""
    from scipy.ndimage import gaussian_filter
    m = np.zeros((grid.n, grid.n)); m[grid.iy, grid.ix] = 1
    wm = gaussian_filter(m, sig)
    out = np.empty_like(S)
    for i, v in enumerate(S):
        im = np.zeros((grid.n, grid.n)); im[grid.iy, grid.ix] = v
        b = (gaussian_filter(im, sig) / np.maximum(wm, 1e-9))[grid.iy, grid.ix]
        out[i] = b / max(b.max(), 1e-12)
    return out


def crc_index(L, alpha, direction, B=1.0):
    n = L.shape[0]
    ok = np.where((n * L.mean(0) + B) / (n + 1) <= alpha)[0]
    if direction == "nonincreasing":
        return int(ok[0]) if ok.size else len(LGRID) - 1
    return int(ok[-1]) if ok.size else 0


class Prepared:
    """Loss curves, images and persistence of one score on one set of phantoms."""

    def __init__(self, S, T, grid):
        self.S, self.T, self.grid = S, T.astype(bool), grid          # S, T: N x P
        self.N = S.shape[0]
        self.img = [self.to_img(s) for s in S]
        self.tim = [self.to_img(t).astype(bool) for t in self.T]
        self.tank = self.to_img(np.ones(S.shape[1])).astype(bool)
        nt = np.maximum(self.T.sum(1), 1)
        K = len(LGRID)
        self.Lin, self.Lout, self.area, self.dice = (np.zeros((self.N, K)) for _ in range(4))
        for i in range(self.N):                                       # per phantom: P x K at a time
            inside = S[i][:, None] >= LGRID[None, :]; t = self.T[i][:, None]
            self.Lin[i] = np.minimum((inside & ~t).sum(0) / nt[i], 1.0)
            self.Lout[i] = (~inside & t).sum(0) / nt[i]
            self.area[i] = inside.sum(0) / nt[i]
            self.dice[i] = 2 * (inside & t).sum(0) / np.maximum(inside.sum(0) + self.T[i].sum(), 1)
        self.Lobj = np.zeros_like(self.Lin); self.Lcomp = np.zeros_like(self.Lin)
        self.cnt_exact = np.zeros_like(self.Lin); self.merged = np.zeros_like(self.Lin)
        for i in range(self.N):
            self.Lobj[i], self.Lcomp[i], self.cnt_exact[i], self.merged[i] = self.obj_curves(self.img[i], self.tim[i])
        self.true_n = np.array([tp.label(t)[1] for t in self.tim])
        pairs = [tp.persistence0(im, self.tank) for im in self.img]
        cnt = np.array([[tp.persistent_count(pr, tau) for tau in TAU_GRID] for pr in pairs])
        self.cnt_err = np.abs(cnt - self.true_n[:, None])

    def to_img(self, v):
        im = np.zeros((self.grid.n, self.grid.n)); im[self.grid.iy, self.grid.ix] = v
        return im

    @staticmethod
    def obj_curves(img, tim):
        tl, nt = tp.label(tim)
        peaks = np.array([img[tl == j].max() for j in range(1, nt + 1)])
        Lobj = (peaks[None, :] < LGRID[:, None]).mean(1) if nt else np.zeros(len(LGRID))
        Lc, ce, mg = np.zeros(len(LGRID)), np.zeros(len(LGRID)), np.zeros(len(LGRID))
        prev_n, prev = -1, (0.0, 0.0, 0.0)
        for k, lam in enumerate(LGRID):
            m = img >= lam; n = int(m.sum())
            if n != prev_n:
                o = tp.object_stats(m, tim); sl, ns = tp.label(m)
                prev = (o["n_spurious"] / ns if ns else 0.0, float(ns == nt), float(o["n_merged"]))
                prev_n = n
            Lc[k], ce[k], mg[k] = prev
        return Lobj, Lc, ce, mg

    def thresholds(self, cal, a):
        ki, ko = crc_index(self.Lin[cal], a, "nonincreasing"), crc_index(self.Lout[cal], a, "nondecreasing")
        kc, kb = crc_index(self.Lcomp[cal], a, "nonincreasing"), crc_index(self.Lobj[cal], a, "nondecreasing")
        return {"inner_pix": ki, "outer_pix": ko, "inner_top": kc, "outer_top": kb,
                "inner_both": max(ki, kc), "outer_both": min(ko, kb)}

    def tau_index(self, cal):
        return int(np.argmin(self.cnt_err[cal].mean(0)))


METRICS = ["spurious", "missed", "comp_spurious", "obj_missed", "area", "dice", "count_exact", "merged", "thr"]


def evaluate(Pc, Pt, splits, a):
    """Per-test-phantom values of every set, thresholds from Pc[cal] applied to Pt[test]
    (averaged over the splits in which the phantom was a test phantom).
    Returns {set: DataFrame indexed by test phantom}."""
    N = Pt.N
    sums = {s: np.zeros((N, len(METRICS))) for s in SETS}
    band, cnt, n = np.zeros(N), np.zeros(N), np.zeros(N)
    for cal, tst in splits:
        th = Pc.thresholds(cal, a); jt = Pc.tau_index(cal); tst = np.asarray(tst)
        for s in SETS:
            k = th[s]
            sums[s][tst] += np.stack([Pt.Lin[tst, k], Pt.Lout[tst, k], Pt.Lcomp[tst, k], Pt.Lobj[tst, k],
                                      Pt.area[tst, k], Pt.dice[tst, k], Pt.cnt_exact[tst, k], Pt.merged[tst, k],
                                      np.full(tst.size, LGRID[k])], 1)
        band[tst] += Pt.area[tst, th["outer_both"]] - Pt.area[tst, th["inner_both"]]
        cnt[tst] += (Pt.cnt_err[tst, jt] == 0)
        n[tst] += 1
    idx = np.where(n > 0)[0]
    out = {s: pd.DataFrame(sums[s][idx] / n[idx, None], columns=METRICS, index=idx) for s in SETS}
    out["band"] = pd.DataFrame({"band": band[idx] / n[idx]}, index=idx)
    out["count"] = pd.DataFrame({"count_exact": cnt[idx] / n[idx]}, index=idx)
    return out


def summarise(res, setting, score, a, rows):
    for s in SETS:
        df = res[s]
        rows.append(dict(setting=setting, score=score, alpha=a, set=s, **df.mean().to_dict()))
    rows.append(dict(setting=setting, score=score, alpha=a, set="band (outer-inner, both)", area=res["band"]["band"].mean()))
    rows.append(dict(setting=setting, score=score, alpha=a, set="persistence count", count_exact=res["count"]["count_exact"].mean()))


def paired(a, b, rng):
    d = np.asarray(a) - np.asarray(b)
    nz = d[d != 0]
    p = stats.wilcoxon(nz).pvalue if nz.size >= 1 else 1.0
    rk = stats.rankdata(np.abs(nz)); wp, wm = rk[nz > 0].sum(), rk[nz < 0].sum()
    r = (wp - wm) / (wp + wm) if (wp + wm) else 0.0
    bs = [rng.choice(d, d.size).mean() for _ in range(10000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    a = ap.parse_args()
    p = paths(a.root)
    dev = torch.device("cpu")
    data = Data(a.root, dev)
    grid = data.grid

    # ---- scores ----
    pred = {v: np.load(os.path.join(p["dl"], f"pred_{v}.npz")) for v in ("base", "topo")
            if os.path.exists(os.path.join(p["dl"], f"pred_{v}.npz"))}
    first = next(iter(pred.values()))
    T_real = first["real_lab"] > 0
    T_sim = first["sim_lab"] > 0
    Yr = data.Yr.numpy(); Gr = Yr @ data.R.numpy().T
    scores_real = {"GREIT": np.abs(Gr) / np.abs(Gr).max(1, keepdims=True)}
    # GREIT on the same simulated validation phantoms with the same noise as the networks saw
    va = torch.tensor(np.where(data.val)[0]); allowed = torch.tensor(np.where(data.res_folds != int(first["folds"][0]))[0])
    gv = torch.Generator(); gv.manual_seed(SEED + 999)
    Gs = (data.noisy(va, allowed, gv) @ data.R.T).numpy()
    scores_sim = {"GREIT": np.abs(Gs) / np.maximum(np.abs(Gs).max(1, keepdims=True), 1e-12)}
    for v, d in pred.items():
        scores_real[f"net-{v}"] = 1 - d["real_prob"][:, 0].astype(float)
        scores_sim[f"net-{v}"] = 1 - d["sim_prob"][:, 0].astype(float)
    if "net-topo" in scores_real:     # two fixed remedies for the over-confident network scores
        scores_real["net-topo-smooth"] = smooth_score(scores_real["net-topo"], grid)
        scores_sim["net-topo-smooth"] = smooth_score(scores_sim["net-topo"], grid)
        scores_real["mix"] = 0.5 * scores_real["net-topo"] + 0.5 * scores_real["GREIT"]
        scores_sim["mix"] = 0.5 * scores_sim["net-topo"] + 0.5 * scores_sim["GREIT"]
    n_real, n_sim = T_real.shape[0], T_sim.shape[0]
    print(f"> {n_real} real phantoms, {n_sim} simulated validation phantoms; scores: {list(scores_real)}")

    PR = {k: Prepared(s, T_real, grid) for k, s in scores_real.items()}
    PS = {k: Prepared(s, T_sim, grid) for k, s in scores_sim.items()}
    rng = np.random.default_rng(SEED + 3)
    loo = [(np.array([i for i in range(n_real) if i != j]), [j]) for j in range(n_real)]
    half = [np.split(rng.permutation(n_sim), [n_sim // 2]) for _ in range(200)]
    allsim = [(np.arange(n_sim), list(range(n_real)))]

    rows, keep = [], {}
    for al in ALPHAS:
        for k in scores_real:
            summarise(evaluate(PS[k], PS[k], half, al), "sim validity", k, al, rows)
            r = evaluate(PR[k], PR[k], loo, al); summarise(r, "real, LOO", k, al, rows); keep[(k, al)] = r
            summarise(evaluate(PS[k], PR[k], allsim, al), "real, sim-calibrated", k, al, rows)
        g25 = dict(setting="real", score="GREIT", alpha=np.nan, set="25% rule",
                   spurious=PR["GREIT"].Lin[:, I25].mean(), missed=PR["GREIT"].Lout[:, I25].mean(),
                   area=PR["GREIT"].area[:, I25].mean(), dice=PR["GREIT"].dice[:, I25].mean(),
                   count_exact=PR["GREIT"].cnt_exact[:, I25].mean(), merged=PR["GREIT"].merged[:, I25].mean())
    rows.append(g25)
    df = pd.DataFrame(rows)
    os.makedirs(p["results"], exist_ok=True)
    df.to_csv(os.path.join(p["results"], "dl_conformal_summary.csv"), index=False)

    # ---- printed summary ----
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    show = ["spurious", "missed", "comp_spurious", "obj_missed", "area", "dice", "count_exact", "merged"]
    for setting in ["sim validity", "real, LOO", "real, sim-calibrated"]:
        for al in ALPHAS:
            sub = df[(df.setting == setting) & (df.alpha == al) & df.set.isin(["inner_both", "outer_both"])]
            print(f"\n=== {setting}, alpha = {al:.2f}  (inner_both / outer_both sets) ===")
            print(sub.set_index(["score", "set"])[show].round(3).to_string())
            bd = df[(df.setting == setting) & (df.alpha == al) & (df.set == "band (outer-inner, both)")]
            pc = df[(df.setting == setting) & (df.alpha == al) & (df.set == "persistence count")]
            print("  band area / true area: " + ", ".join(f"{s} {v:.2f}" for s, v in zip(bd.score, bd.area))
                  + "   |  exact count by persistence: " + ", ".join(f"{s} {v:.2f}" for s, v in zip(pc.score, pc.count_exact)))
    print("\n  GREIT 25%% rule on the real phantoms: spurious %.3f, missed %.3f, Dice %.3f, exact count %.2f, merged %.2f"
          % (g25["spurious"], g25["missed"], g25["dice"], g25["count_exact"], g25["merged"]))

    # ---- paired tests on the real phantoms (LOO), network vs GREIT ----
    trs = []
    for al in ALPHAS:
        for k in [s for s in scores_real if s != "GREIT"]:
            for s, metric, better in [("outer_both", "dice", "higher"), ("inner_both", "area", "higher"),
                                      ("outer_both", "area", "lower"), ("band", "band", "lower"),
                                      ("outer_both", "merged", "lower"), ("inner_both", "comp_spurious", "lower")]:
                x = keep[(k, al)][s][metric].values; y = keep[("GREIT", al)][s][metric].values
                m, lo, hi, pv, r = paired(x, y, rng)
                trs.append(dict(alpha=al, score=k, set=s, metric=metric, better=better, mean_diff=m,
                                ci_low=lo, ci_high=hi, wilcoxon_p=pv, rank_biserial=r))
    tdf = pd.DataFrame(trs)
    tdf.to_csv(os.path.join(p["results"], "dl_conformal_tests.csv"), index=False)
    print("\n=== real phantoms, LOO: network minus GREIT (per-phantom paired) ===")
    print(tdf.round(4).to_string(index=False))

    # ---- figure: the four real phantoms of figure 5 of the first paper ----
    # Rows: photograph of the targets (if available), ground truth, GREIT score and its calibrated sets,
    # smoothed network score and its sets. The photographs are not part of the KTC2023 dataset; they come
    # from Rasanen et al. (2024), Applied Mathematics for Modern Challenges 2(2):93-118, and are read from
    # <root>/paper/figures/ktc_photos/ktc_photo_<name>.png (or .jpg), as in python_metrics/make_fig_ktc.py.
    # They are mirrored like the ground truth (registration of exp3_ktc_real.m), so they match the model frame.
    from PIL import Image, ImageOps
    import scipy.io as sio
    best = "net-topo-smooth" if "net-topo-smooth" in scores_real else [s for s in scores_real if s != "GREIT"][-1]
    al = 0.10
    names_r = [str(nm).replace(".mat", "") for nm in first["real_names"]]
    show = [nm for nm in ["data1", "data17", "data24", "data9"] if nm in names_r]
    js = [names_r.index(nm) for nm in show] if len(show) == 4 else list(np.linspace(0, n_real - 1, 4).astype(int))
    pdir = os.path.join(a.root, "paper", "figures", "ktc_photos")
    def find_photo(nm):
        for ext in (".jpg", ".jpeg", ".png"):
            q = os.path.join(pdir, f"ktc_photo_{nm}{ext}")
            if os.path.exists(q):
                return q
        return None
    photos = [find_photo(names_r[j]) for j in js]
    with_photos = all(photos)
    reg = os.path.join(p["results"], "exp3_ktc_registration.mat")
    mirror = bool(sio.loadmat(reg)["best"].ravel()[2]) if os.path.exists(reg) else False
    nrow = 4 if with_photos else 3
    fig, ax = plt.subplots(nrow, len(js), figsize=(2.3 * len(js), 2.35 * nrow), squeeze=False)
    for c, j in enumerate(js):
        r0 = 0
        if with_photos:
            ph = Image.open(photos[c]).convert("RGB")
            if mirror:
                ph = ImageOps.mirror(ph)
            ax[0, c].imshow(np.asarray(ph), interpolation="lanczos")
            r0 = 1
        ax[0, c].set_title(names_r[j], fontsize=9)
        lab = first["real_lab"][j]
        im = np.full((grid.n, grid.n), np.nan); im[grid.iy, grid.ix] = np.where(lab == 1, -1, np.where(lab == 2, 1, 0))
        from matplotlib.colors import ListedColormap
        ax[r0, c].imshow(im, cmap=ListedColormap(["#2b6cb0", "#e3e3e3", "#c0392b"]), origin="lower", vmin=-1.5, vmax=1.5)
        cal = np.array([i for i in range(n_real) if i != j])
        for r, k in enumerate(["GREIT", best], start=r0 + 1):
            P = PR[k]; th = P.thresholds(cal, al)
            ax[r, c].imshow(P.img[j], cmap="gray_r", origin="lower", vmin=0, vmax=1)
            ax[r, c].contour(P.img[j] >= LGRID[th["outer_both"]], [0.5], colors="tab:blue", linewidths=1.2)
            ax[r, c].contour(P.img[j] >= LGRID[th["inner_both"]], [0.5], colors="tab:orange", linewidths=1.2)
            ax[r, c].contour(P.tim[j], [0.5], colors="k", linewidths=0.8, linestyles="--")
    labels = (["photograph"] if with_photos else []) + ["ground truth", "GREIT score + sets", f"{best} + sets"]
    for r, t in enumerate(labels):
        ax[r, 0].set_ylabel(t, fontsize=8)
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"Real KTC2023, LOO calibration, alpha = {al}: inner set (orange), outer set (blue), truth (dashed)", fontsize=9)
    fig.tight_layout()
    out = os.path.join(p["results"], "fig_dl_conformal_examples.png"); fig.savefig(out, dpi=200)
    print(f"> figure {'with' if with_photos else 'without'} photograph row")
    print(f"\n> saved results/dl_conformal_summary.csv, dl_conformal_tests.csv, fig_dl_conformal_examples.png")


if __name__ == "__main__":
    main()
