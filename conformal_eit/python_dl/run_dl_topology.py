"""Topology of the deep-learning sets, as in table 6 of the paper (run_topology.py):
Betti numbers, objects found / missed, spurious and merged components, exact counts,
counting by persistence, and the bottleneck distance between the persistence diagram
of the score and the diagram of the truth.

Data: KTC2023 real phantoms (leave one out) and the KIT5 head tank (leave one setup
out; unit = setup), alpha = 0.10, topology-aware thresholds (inner_both, outer_both).
Scores: GREIT (relative score), the networks' anomaly probability raw and smoothed
(1.5 pixels); also the raw network cut at 0.5 and the GREIT 25% set.

    python python_dl/run_dl_topology.py

Writes results/dl_topology.csv and results/dl_topology_tests.csv.
"""
import argparse, os, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python_metrics"))
import __main__                                                              # noqa: E402
from run_kit import KitGrid                                                   # noqa: E402
__main__.KitGrid = KitGrid
import topology as tp                                                         # noqa: E402
from run_stats import bottleneck, truth_diagram, wilcoxon, boot_ci, holm      # noqa: E402
from run_seg_metrics import load_ktc, rel_score                               # noqa: E402
from run_dl_conformal import Prepared, smooth_score, LGRID, TAU_GRID           # noqa: E402
from dl_common import DEFAULT_ROOT, paths                                     # noqa: E402
from seg_metrics import Grid                                                  # noqa: E402
from dl_common import load_ops                                                # noqa: E402

AL = 0.10
METRICS = ["beta0", "beta1", "beta0_true", "object_recall", "missed_objects", "spurious_components",
           "merged_components", "count_exact"]


class G:
    def __init__(self, n, ix, iy): self.n, self.ix, self.iy = n, ix, iy


def per_unit(P, folds, raw_cut=None):
    """Per phantom: topology of the inner/outer sets (thresholds calibrated without the phantom's
    fold), of a fixed cut-off set, persistence count and bottleneck distance."""
    rows = []
    pairs = [tp.persistence0(im, P.tank) for im in P.img]
    for j in range(P.N):
        cal = np.where(folds != folds[j])[0]
        th = P.thresholds(cal, AL); jt = P.tau_index(cal)
        r = {}
        for st in ("inner_both", "outer_both"):
            sc = tp.topo_scores(P.img[j] >= LGRID[th[st]], P.tim[j])
            r.update({f"{st}:{m}": sc[m] for m in METRICS})
        if raw_cut is not None:
            sc = tp.topo_scores(P.img[j] >= raw_cut, P.tim[j])
            r.update({f"cut {raw_cut:g}:{m}": sc[m] for m in METRICS})
        r["persistence count exact"] = float(tp.persistent_count(pairs[j], TAU_GRID[jt]) == P.true_n[j])
        r["bottleneck"] = bottleneck(pairs[j], truth_diagram(P.tim[j]))
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--kit_pred_dir", default=None)
    a = ap.parse_args()
    p = paths(a.root); base = os.path.join(a.root, "conformal_eit"); out = p["results"]
    res, units = {}, {}
    # ---------------- KTC2023 real (leave one out)
    R, Jp, C, dx = load_ops(p["ops"]); g = Grid(C, dx); grid = G(g.n, g.ix, g.iy)
    K = load_ktc(a.root)
    pb, pt = (np.load(os.path.join(p["dl"], f"pred_{v}.npz")) for v in ("base", "topo"))
    T = pt["real_lab"] > 0
    S = {"GREIT": rel_score(K["X"]).T, "net-base": 1 - pb["real_prob"][:, 0].astype(float),
         "net-topo": 1 - pt["real_prob"][:, 0].astype(float)}
    S["net-base-smooth"] = smooth_score(S["net-base"], grid); S["net-topo-smooth"] = smooth_score(S["net-topo"], grid)
    folds = np.arange(T.shape[0])
    for s, v in S.items():
        cut = 0.25 if s == "GREIT" else (0.5 if s in ("net-base", "net-topo") else None)
        res[("KTC2023 real", s)] = per_unit(Prepared(v, T, grid), folds, cut)
        units[("KTC2023 real", s)] = None
        print(f"  KTC2023 {s} done", flush=True)
    # ---------------- KIT5 head (leave one setup out)
    F = np.load(os.path.join(out, "exp8_kit_figdata.npy"), allow_pickle=True).item()["head"]
    d = np.load(os.path.join(a.kit_pred_dir or os.path.join(base, "data", "dl", "kit"), "pred_head.npz"))
    k = KitGrid(F["C"]); grid = G(k.shape[0], k.ix, k.iy)
    T = d["real_lab"] > 0; setups = d["real_setups"]
    S = {"GREIT": F["Sr"].T.astype(float), "net-topo": 1 - d["real_prob"][:, 0].astype(float)}
    S["net-topo-smooth"] = smooth_score(S["net-topo"], grid)
    for s, v in S.items():
        cut = 0.25 if s == "GREIT" else (0.5 if s == "net-topo" else None)
        res[("KIT5 head real", s)] = per_unit(Prepared(v, T, grid), setups, cut)
        units[("KIT5 head real", s)] = setups
        print(f"  head {s} done", flush=True)
    # ---------------- summary (unit = phantom for KTC, setup for the head)
    rows, per = [], {}
    for (ds, s), df in res.items():
        u = units[(ds, s)]
        dfu = df.groupby(u).mean() if u is not None else df
        per[(ds, s)] = dfu
        rows.append(dict(dataset=ds, score=s, n_units=len(dfu), **dfu.mean().to_dict()))
    summ = pd.DataFrame(rows); summ.to_csv(os.path.join(out, "dl_topology.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for ds in ("KTC2023 real", "KIT5 head real"):
        sub = summ[summ.dataset == ds].set_index("score")
        print(f"\n=== {ds}, alpha = {AL} ({int(sub.n_units.iloc[0])} units) ===")
        for st in ("inner_both", "outer_both", "cut 0.25", "cut 0.5"):
            cols = [c for c in sub.columns if c.startswith(st + ":")]
            if cols:
                t = sub[cols].dropna(how="all"); t.columns = [c.split(":", 1)[1] for c in cols]
                print(f"-- {st}"); print(t.round(3).to_string())
        print("-- persistence count exact / bottleneck distance to the truth diagram")
        print(sub[["persistence count exact", "bottleneck"]].round(3).to_string())
    # ---------------- paired tests: smoothed topo network against GREIT
    trows = []
    for ds in ("KTC2023 real", "KIT5 head real"):
        fam = []
        for m, better in [("bottleneck", "lower"), ("persistence count exact", "higher"),
                          ("outer_both:spurious_components", "lower"), ("outer_both:merged_components", "lower"),
                          ("outer_both:count_exact", "higher"), ("inner_both:object_recall", "higher")]:
            x = per[(ds, "net-topo-smooth")][m].values; y = per[(ds, "GREIT")][m].values
            pw, r, dz = wilcoxon(x, y); lo, hi = boot_ci(x - y)
            fam.append(dict(dataset=ds, metric=m, better=better, mean_net=x.mean(), mean_GREIT=y.mean(),
                            diff=(x - y).mean(), ci_low=lo, ci_high=hi, p=pw, r=r))
        fam = pd.DataFrame(fam); fam["p_holm"] = holm(fam.p.values); trows.append(fam)
    tdf = pd.concat(trows, ignore_index=True); tdf.to_csv(os.path.join(out, "dl_topology_tests.csv"), index=False)
    print("\n=== net-topo-smooth minus GREIT (Wilcoxon, Holm within data set) ===")
    print(tdf.round(4).to_string(index=False))
    print("\n> saved results/dl_topology.csv and dl_topology_tests.csv")


if __name__ == "__main__":
    main()
