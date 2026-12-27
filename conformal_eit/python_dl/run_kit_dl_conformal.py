"""Deep-learning extension, check on new data: calibrated sets on the KIT4/KIT5 tanks.

Fixed in advance from the KTC2023 work (run_dl_conformal.py): the score is the
topological network's anomaly probability smoothed by a 1.5-pixel Gaussian
("net-topo-smooth"); the raw probability ("net-topo") is reported too; the
baseline is GREIT with the paper's relative score, on the same measurements and
ground truth (results/exp8_kit_figdata.npy).

Settings
  sim validity      network, 800 validation phantoms per tank (unseen tank
                    geometries), 200 random 50/50 splits
  real, LOSO        calibrated on the real measurements of the other setups of the
                    same tank, tested on the left-out setup (head: 12 setups; chest:
                    3 setups, too few for alpha = 0.10; cylinder: 1 measurement, none)
  real, sim-cal     calibrated on simulations, tested on every real measurement
                    (network: its 800 validation phantoms; GREIT: the paper's 400
                    simulations with the paper's noise level)

Primary comparison (decided before the results): head tank, leave one setup out,
net-topo-smooth against GREIT: realised risks against alpha (one-sided bootstrap over
setups), band area and outer-set Dice (Wilcoxon over the 12 setups).

    python python_dl/run_kit_dl_conformal.py

Writes results/dl_kit_summary.csv, results/dl_kit_tests.csv, results/fig_dl_kit_examples.png.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import scipy.io as sio
import warnings
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python_metrics"))
import __main__                                                              # noqa: E402
from run_kit import KitGrid                                                   # noqa: E402
__main__.KitGrid = KitGrid
from run_seg_metrics import rel_score                                         # noqa: E402
from run_stats import boot_ci, boot_p_greater, wilcoxon, holm                 # noqa: E402
from run_dl_conformal import Prepared, evaluate, smooth_score, LGRID, ALPHAS  # noqa: E402
from dl_common import DEFAULT_ROOT, SEED                                      # noqa: E402

TANKS = ["cyl", "chest", "head"]
SCORES = ["GREIT", "net-topo", "net-topo-smooth"]
LOSSES = [("inner_both", "spurious", "inner: spurious area"),
          ("inner_both", "comp_spurious", "inner: spurious components"),
          ("outer_both", "missed", "outer: missed fraction"),
          ("outer_both", "obj_missed", "outer: anomalies missed entirely")]


class G:
    def __init__(self, C):
        k = KitGrid(C); self.n = k.shape[0]; self.ix, self.iy = k.ix, k.iy


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--pred_dir", default=None)
    a = ap.parse_args()
    base = os.path.join(a.root, "conformal_eit")
    pdir = a.pred_dir or os.path.join(base, "data", "dl", "kit")
    out = os.path.join(base, "results"); os.makedirs(out, exist_ok=True)
    F = np.load(os.path.join(out, "exp8_kit_figdata.npy"), allow_pickle=True).item()
    rng = np.random.default_rng(SEED + 11)
    rows, trows, keep = [], [], {}
    for tank in TANKS:
        d = np.load(os.path.join(pdir, f"pred_{tank}.npz"))
        f = F[tank]; C = f["C"]; grid = G(C)
        assert list(f["files"]) == list(d["real_names"]) and (f["Tr"].T == (d["real_lab"] > 0)).all()
        Tr = d["real_lab"] > 0; Ts = d["sim_lab"] > 0
        setups = d["real_setups"]; us = list(dict.fromkeys(setups))
        # scores (rows = phantoms)
        R = {"GREIT": f["Sr"].T.astype(float), "net-topo": 1 - d["real_prob"][:, 0].astype(float)}
        S = {"net-topo": 1 - d["sim_prob"][:, 0].astype(float)}
        R["net-topo-smooth"] = smooth_score(R["net-topo"], grid); S["net-topo-smooth"] = smooth_score(S["net-topo"], grid)
        # GREIT simulations as in the paper (400 phantoms + white noise at the out-of-range level)
        k = sio.loadmat(os.path.join(base, "data", f"kit_{tank}.mat"), squeeze_me=True)
        from run_kit import sim_truth
        par = np.loadtxt(os.path.join(base, "data", f"kit_phantoms_{tank}.csv"), delimiter=",", skiprows=1)
        Ys = k["Ysim"] + float(k["sig_oor"]) * rng.standard_normal(k["Ysim"].shape)
        Xs = sim_truth(tank, par, C)[:, :k["Ysim"].shape[1]]
        ok = (Xs != 0).any(0)
        S["GREIT"] = rel_score(k["R"] @ Ys[:, ok]).T; Tsg = (Xs[:, ok] != 0).T
        PR = {s: Prepared(R[s], Tr, grid) for s in SCORES}
        PS = {s: Prepared(S[s], Tsg if s == "GREIT" else Ts, grid) for s in SCORES}
        nr, ns = Tr.shape[0], Ts.shape[0]
        half = [np.split(rng.permutation(ns), [ns // 2]) for _ in range(200)]
        loso = [(np.where(setups != u)[0], list(np.where(setups == u)[0])) for u in us] if len(us) > 1 else []
        for al in ALPHAS:
            for s in SCORES:
                sets = {}
                if s != "GREIT":
                    sets["sim validity"] = evaluate(PS[s], PS[s], half, al)
                sets["real, sim-calibrated"] = evaluate(PS[s], PR[s], [(np.arange(PS[s].N), list(range(nr)))], al)
                if loso:
                    sets["real, LOSO"] = evaluate(PR[s], PR[s], loso, al)
                for setting, r in sets.items():
                    grp = setups if setting.startswith("real") else None
                    for st in ["inner_both", "outer_both"]:
                        df = r[st].copy()
                        if grp is not None:
                            df = df.groupby(grp[df.index.values]).mean()      # unit = setup
                        rows.append(dict(tank=tank, setting=setting, score=s, alpha=al, set=st, n_units=len(df),
                                         **df.mean().to_dict()))
                    keep[(tank, setting, s, al)] = (r, grp)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "dl_kit_summary.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    show = ["spurious", "comp_spurious", "missed", "obj_missed", "area", "dice"]
    for tank in TANKS:
        for setting in ["sim validity", "real, LOSO", "real, sim-calibrated"]:
            sub = df[(df.tank == tank) & (df.setting == setting)]
            if len(sub):
                print(f"\n=== {tank}, {setting} ===")
                print(sub.set_index(["alpha", "score", "set"])[["n_units"] + show].round(3).to_string())

    # ---------------- primary comparison: head, LOSO, per setup
    def unit(r, grp, st, m):
        x = r[st][m]; return x.groupby(grp[x.index.values]).mean()
    for al in ALPHAS:
        for s in ["GREIT", "net-topo-smooth"]:
            r, grp = keep[("head", "real, LOSO", s, al)]
            for st, m, name in LOSSES:
                x = unit(r, grp, st, m).values; lo, hi = boot_ci(x)
                trows.append(dict(kind="risk", alpha=al, score=s, metric=name, mean=x.mean(), ci_low=lo, ci_high=hi,
                                  p=boot_p_greater(x, al)))
        fam = []
        rg, gg = keep[("head", "real, LOSO", "GREIT", al)]; rn, gn = keep[("head", "real, LOSO", "net-topo-smooth", al)]
        for st, m, name, better in [("outer_both", "dice", "outer-set Dice", "higher"),
                                    ("inner_both", "area", "inner-set area", "higher"),
                                    ("outer_both", "area", "outer-set area", "lower")]:
            x, y = unit(rn, gn, st, m).values, unit(rg, gg, st, m).values
            pw, rr, dz = wilcoxon(x, y); lo, hi = boot_ci(x - y)
            fam.append(dict(kind="net-topo-smooth minus GREIT", alpha=al, metric=name, better=better,
                            mean_net=x.mean(), mean_GREIT=y.mean(), diff=(x - y).mean(), ci_low=lo, ci_high=hi,
                            p=pw, r=rr, dz=dz))
        bx = unit(rn, gn, "outer_both", "area").values - unit(rn, gn, "inner_both", "area").values
        by = unit(rg, gg, "outer_both", "area").values - unit(rg, gg, "inner_both", "area").values
        pw, rr, dz = wilcoxon(bx, by); lo, hi = boot_ci(bx - by)
        fam.append(dict(kind="net-topo-smooth minus GREIT", alpha=al, metric="band area", better="lower",
                        mean_net=bx.mean(), mean_GREIT=by.mean(), diff=(bx - by).mean(), ci_low=lo, ci_high=hi,
                        p=pw, r=rr, dz=dz))
        fam = pd.DataFrame(fam); fam["p_holm"] = holm(fam.p.values); trows += fam.to_dict("records")
    tdf = pd.DataFrame(trows); tdf.to_csv(os.path.join(out, "dl_kit_tests.csv"), index=False)
    print("\n=== head tank, leave one setup out (12 setups): realised risk against alpha ===")
    print(tdf[tdf.kind == "risk"][["alpha", "score", "metric", "mean", "ci_low", "ci_high", "p"]].round(3).to_string(index=False))
    print("\n=== head tank, leave one setup out: net-topo-smooth minus GREIT (Wilcoxon over setups, Holm within alpha) ===")
    print(tdf[tdf.kind != "risk"][["alpha", "metric", "better", "mean_net", "mean_GREIT", "diff", "ci_low", "ci_high",
                                   "p", "p_holm", "r"]].round(4).to_string(index=False))

    # ---------------- figure: head, one measurement per setup group
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f = F["head"]; d = np.load(os.path.join(pdir, "pred_head.npz")); grid = G(f["C"])
    setups = d["real_setups"]; us = list(dict.fromkeys(setups)); al = 0.10
    Rh = {"GREIT": f["Sr"].T.astype(float)}
    Rh["net-topo-smooth"] = smooth_score(1 - d["real_prob"][:, 0].astype(float), grid)
    PRh = {s: Prepared(Rh[s], d["real_lab"] > 0, grid) for s in Rh}
    picks = [int(np.where(setups == u)[0][0]) for u in us[::2]][:6]
    # Rows: photograph of the setup (KIT4/KIT5 dataset, Hamilton et al., CC BY 4.0), ground truth (disk drawn
    # from the photograph, as in the first paper), GREIT score and sets, smoothed network score and sets.
    # All model-grid images are turned into the orientation of the photographs exactly as in make_fig_kit.py.
    import json
    from make_fig_kit import photo_crop, to_display                       # noqa: E402
    info = json.load(open(os.path.join(out, "exp8_kit_info.json")))
    flip = tuple(int(v) if v not in ("True", "False") else v == "True"
                 for v in info["head"]["flip"].strip("()").replace(" ", "").split(","))
    raw = os.path.join(a.root, "conformal_eit", "data", "kit_download")
    disp = lambda im: to_display(im, "head", flip)
    e = f["grid"].extent; ext = [e[2], e[3], e[0], e[1]]                  # true aspect of the head tank
    from matplotlib.colors import ListedColormap
    kw = dict(origin="lower", extent=ext)
    fig, ax = plt.subplots(4, len(picks), figsize=(2.3 * len(picks), 7.0), squeeze=False)
    for c, j in enumerate(picks):
        cal = np.where(setups != setups[j])[0]
        try:
            ax[0, c].imshow(photo_crop(raw, "head", str(setups[j])))
        except (FileNotFoundError, IndexError):
            ax[0, c].text(0.5, 0.5, "photo missing", ha="center", va="center", fontsize=7)
        ax[0, c].set_title(str(setups[j]).split("_", 1)[1].replace("HeadPhantom_", ""), fontsize=7)
        tim = np.full((grid.n, grid.n), np.nan); tim[grid.iy, grid.ix] = 0.0
        tim[PRh["GREIT"].tim[j]] = 1.0                                     # target (more conductive): red
        ax[1, c].imshow(disp(tim), cmap=ListedColormap(["#e3e3e3", "#c0392b"]), vmin=0, vmax=1, **kw)
        for r, s in enumerate(["GREIT", "net-topo-smooth"], start=2):
            P = PRh[s]; th = P.thresholds(cal, al)
            ax[r, c].imshow(disp(P.img[j]), cmap="gray_r", vmin=0, vmax=1, **kw)
            ax[r, c].contour(disp((P.img[j] >= LGRID[th["outer_both"]]).astype(float)), [0.5], colors="tab:blue", linewidths=1.2, **kw)
            ax[r, c].contour(disp((P.img[j] >= LGRID[th["inner_both"]]).astype(float)), [0.5], colors="tab:orange", linewidths=1.2, **kw)
            ax[r, c].contour(disp(P.tim[j].astype(float)), [0.5], colors="k", linewidths=0.8, linestyles="--", **kw)
    for r, t in enumerate(["photograph", "ground truth", "GREIT", "net-topo-smooth"]):
        ax[r, 0].set_ylabel(t, fontsize=8)
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle("KIT5 head tank, leave one setup out, alpha = 0.10: inner set (orange), outer set (blue), truth (dashed)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_dl_kit_examples.png"), dpi=200)
    print("\n> saved results/dl_kit_summary.csv, dl_kit_tests.csv, fig_dl_kit_examples.png")


if __name__ == "__main__":
    main()
