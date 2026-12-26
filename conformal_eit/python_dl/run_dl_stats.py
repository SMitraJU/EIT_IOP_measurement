"""Statistical tests for the deep-learning conformal sets (KTC2023), to the same standard as
run_stats.py for the paper:

  1. Calibration risk: mean realised loss per phantom with bootstrap 95% CI and a one-sided
     bootstrap test of H0: risk <= alpha against H1: risk > alpha, for the four controlled
     losses (inner set: spurious area, spurious components; outer set: missed fraction,
     anomalies missed entirely), every score, three settings, alpha 0.10 and 0.20.
  2. Comparison of scores on the real phantoms (leave-one-out): Friedman test over the six
     scores (Kendall's W), then paired comparisons of each network score against GREIT
     (Wilcoxon signed-rank, sign-flip permutation, bootstrap CI, rank-biserial r, Cohen's dz),
     Holm-adjusted within each alpha.
  3. Is the topological loss worth it? topo against base network, on the raw output (fixed
     cut-off 0.5) and on the smoothed calibrated sets, real (LOO) and simulated validation
     phantoms; Holm-adjusted within each data set.

    python python_dl/run_dl_stats.py

Writes results/dl_stats_risk.csv, dl_stats_friedman.csv, dl_stats_vs_greit.csv,
dl_stats_topo_vs_base.csv and fig_dl_risk.png.
"""
import argparse, os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dl_common import DEFAULT_ROOT, SEED, paths
from train_dl import Data
from run_dl_conformal import Prepared, evaluate, smooth_score, LGRID, ALPHAS
from run_stats import boot_ci, boot_p_greater, perm_test, wilcoxon, holm, friedman

SCORES = ["GREIT", "net-base", "net-topo", "net-base-smooth", "net-topo-smooth", "mix"]
I50 = int(np.argmin(np.abs(LGRID - 0.5)))
LOSSES = [("inner_both", "spurious", "inner: spurious area"),
          ("inner_both", "comp_spurious", "inner: spurious components"),
          ("outer_both", "missed", "outer: missed fraction"),
          ("outer_both", "obj_missed", "outer: anomalies missed entirely")]


def load_scores(root, p):
    data = Data(root, torch.device("cpu")); grid = data.grid
    pred = {v: np.load(os.path.join(p["dl"], f"pred_{v}.npz")) for v in ("base", "topo")}
    T_real, T_sim = pred["topo"]["real_lab"] > 0, pred["topo"]["sim_lab"] > 0
    Gr = data.Yr.numpy() @ data.R.numpy().T
    va = torch.tensor(np.where(data.val)[0])
    allowed = torch.tensor(np.where(data.res_folds != int(pred["topo"]["folds"][0]))[0])
    gv = torch.Generator(); gv.manual_seed(SEED + 999)          # same noise as run_dl_conformal.py
    Gs = (data.noisy(va, allowed, gv) @ data.R.T).numpy()
    R = {"GREIT": np.abs(Gr) / np.abs(Gr).max(1, keepdims=True)}
    S = {"GREIT": np.abs(Gs) / np.maximum(np.abs(Gs).max(1, keepdims=True), 1e-12)}
    for v in ("base", "topo"):
        R[f"net-{v}"] = 1 - pred[v]["real_prob"][:, 0].astype(float)
        S[f"net-{v}"] = 1 - pred[v]["sim_prob"][:, 0].astype(float)
        R[f"net-{v}-smooth"] = smooth_score(R[f"net-{v}"], grid)
        S[f"net-{v}-smooth"] = smooth_score(S[f"net-{v}"], grid)
    R["mix"] = 0.5 * R["net-topo"] + 0.5 * R["GREIT"]
    S["mix"] = 0.5 * S["net-topo"] + 0.5 * S["GREIT"]
    return R, S, T_real, T_sim, grid


def paired_row(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    pw, r, dz = wilcoxon(x, y)
    lo, hi = boot_ci(d)
    return dict(diff=d.mean(), ci_low=lo, ci_high=hi, p_wilcoxon=pw, p_perm=perm_test(d), r=r, dz=dz)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=DEFAULT_ROOT)
    a = ap.parse_args(); p = paths(a.root); out = p["results"]; os.makedirs(out, exist_ok=True)
    R, S, T_real, T_sim, grid = load_scores(a.root, p)
    print(f"> preparing loss curves for {len(SCORES)} scores ...", flush=True)
    PR = {k: Prepared(R[k], T_real, grid) for k in SCORES}
    PS = {k: Prepared(S[k], T_sim, grid) for k in SCORES}
    nr, ns = T_real.shape[0], T_sim.shape[0]
    rng = np.random.default_rng(SEED + 3)
    loo = [(np.array([i for i in range(nr) if i != j]), [j]) for j in range(nr)]
    half = [np.split(rng.permutation(ns), [ns // 2]) for _ in range(200)]
    allsim = [(np.arange(ns), list(range(nr)))]
    res = {}
    for al in ALPHAS:
        for k in SCORES:
            res[("real, LOO", k, al)] = evaluate(PR[k], PR[k], loo, al)
            res[("real, sim-calibrated", k, al)] = evaluate(PS[k], PR[k], allsim, al)
            res[("sim validity", k, al)] = evaluate(PS[k], PS[k], half, al)

    # ---------------------------------------------------------------- 1. calibration risk
    rows = []
    for (setting, k, al), r in res.items():
        for s, m, name in LOSSES:
            x = r[s][m].values; lo, hi = boot_ci(x)
            rows.append(dict(setting=setting, score=k, alpha=al, loss=name, n=len(x), risk=x.mean(),
                             ci_low=lo, ci_high=hi, p_risk_gt_alpha=boot_p_greater(x, al)))
    risk = pd.DataFrame(rows); risk.to_csv(os.path.join(out, "dl_stats_risk.csv"), index=False)
    print("\n=== 1. Calibration risk: one-sided bootstrap test of risk > alpha ===")
    for setting in ["sim validity", "real, LOO", "real, sim-calibrated"]:
        sub = risk[risk.setting == setting]
        bad = sub[sub.p_risk_gt_alpha < 0.05]
        print(f"  {setting}: {len(bad)} of {len(sub)} losses exceed alpha significantly; largest p-value among "
              f"those within alpha range: min p = {sub.p_risk_gt_alpha.min():.3f}")
        piv = sub.pivot_table(index=["score"], columns=["alpha", "loss"], values="risk").reindex(SCORES)
        print(piv.round(3).to_string())
        if len(bad):
            print("   significant excesses:")
            print(bad[["score", "alpha", "loss", "risk", "ci_low", "ci_high", "p_risk_gt_alpha"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- 2. scores against each other (real, LOO)
    metrics = [("outer_both", "dice", "outer-set Dice", 1), ("band", "band", "band area", -1),
               ("inner_both", "area", "inner-set area", 1), ("count", "count_exact", "exact count (persistence)", 1)]
    frows, crows = [], []
    for al in ALPHAS:
        for s, m, name, sign in metrics:
            M = np.column_stack([res[("real, LOO", k, al)][s][m].values for k in SCORES]) * sign
            ch, pf, W, ranks, n = friedman(M)
            frows.append(dict(alpha=al, metric=name, n=n, chi2=ch, p=pf, W=W,
                              **{f"rank {k}": rk for k, rk in zip(SCORES, ranks)}))
        fam = []
        for k in [s for s in SCORES if s != "GREIT"]:
            for s, m, name, sign in metrics:
                x = res[("real, LOO", k, al)][s][m].values; y = res[("real, LOO", "GREIT", al)][s][m].values
                fam.append(dict(alpha=al, score=k, metric=name, better="higher" if sign > 0 else "lower",
                                mean_score=x.mean(), mean_GREIT=y.mean(), **paired_row(x, y)))
        fam = pd.DataFrame(fam)
        fam["p_wilcoxon_holm"] = holm(fam.p_wilcoxon.values); fam["p_perm_holm"] = holm(fam.p_perm.values)
        crows.append(fam)
    fr = pd.DataFrame(frows); fr.to_csv(os.path.join(out, "dl_stats_friedman.csv"), index=False)
    cg = pd.concat(crows, ignore_index=True); cg.to_csv(os.path.join(out, "dl_stats_vs_greit.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\n=== 2a. Friedman test over the six scores, real phantoms (LOO); mean rank 1 = best ===")
    print(fr.round(4).to_string(index=False))
    print("\n=== 2b. Each network score minus GREIT, real phantoms (LOO), Holm within each alpha ===")
    print(cg[["alpha", "score", "metric", "better", "mean_score", "mean_GREIT", "diff", "ci_low", "ci_high",
              "p_wilcoxon_holm", "p_perm_holm", "r", "dz"]].round(4).to_string(index=False))

    # ---------------------------------------------------------------- 3. topo against base
    trows = []
    for data_name, P, key in [("real (25)", PR, "real, LOO"), ("simulated validation (2000)", PS, "sim validity")]:
        fam = []
        b, t = P["net-base"], P["net-topo"]
        n_true = b.true_n
        raw = {"Dice": (b.dice[:, I50], t.dice[:, I50], 1),
               "exact count": (b.cnt_exact[:, I50], t.cnt_exact[:, I50], 1),
               "merged components": (b.merged[:, I50], t.merged[:, I50], -1),
               "spurious component fraction": (b.Lcomp[:, I50], t.Lcomp[:, I50], -1)}
        for name, (xb, xt, sign) in raw.items():
            fam.append(dict(data=data_name, comparison="raw output, cut-off 0.5", metric=name,
                            better="higher" if sign > 0 else "lower", mean_base=xb.mean(), mean_topo=xt.mean(),
                            **paired_row(xt, xb)))
        for al in ALPHAS:
            rb, rt = res[(key, "net-base-smooth", al)], res[(key, "net-topo-smooth", al)]
            for s, m, name, sign in [("outer_both", "dice", "outer-set Dice", 1), ("band", "band", "band area", -1),
                                     ("inner_both", "area", "inner-set area", 1),
                                     ("outer_both", "merged", "outer-set merged components", -1),
                                     ("count", "count_exact", "exact count (persistence)", 1)]:
                xb, xt = rb[s][m].values, rt[s][m].values
                fam.append(dict(data=data_name, comparison=f"smoothed, calibrated, alpha {al:.2f}", metric=name,
                                better="higher" if sign > 0 else "lower", mean_base=xb.mean(), mean_topo=xt.mean(),
                                **paired_row(xt, xb)))
        fam = pd.DataFrame(fam)
        fam["p_wilcoxon_holm"] = holm(fam.p_wilcoxon.values); fam["p_perm_holm"] = holm(fam.p_perm.values)
        trows.append(fam)
    tb = pd.concat(trows, ignore_index=True); tb.to_csv(os.path.join(out, "dl_stats_topo_vs_base.csv"), index=False)
    print("\n=== 3. Topological loss: topo minus base network, Holm within each data set ===")
    print(tb[["data", "comparison", "metric", "better", "mean_base", "mean_topo", "diff", "ci_low", "ci_high",
              "p_wilcoxon_holm", "p_perm_holm", "r", "dz"]].round(4).to_string(index=False))

    # ---------------------------------------------------------------- figure: risk with CI
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5), sharey="row")
    cols = {"sim validity": "tab:gray", "real, LOO": "tab:blue", "real, sim-calibrated": "tab:orange"}
    for i, al in enumerate(ALPHAS):
        for j, (_, _, name) in enumerate(LOSSES):
            ax = axs[i, j]
            for o, setting in enumerate(cols):
                sub = risk[(risk.alpha == al) & (risk.loss == name) & (risk.setting == setting)].set_index("score").reindex(SCORES)
                x = np.arange(len(SCORES)) + (o - 1) * 0.25
                ax.errorbar(x, sub.risk, yerr=[sub.risk - sub.ci_low, sub.ci_high - sub.risk], fmt="o", ms=3.5,
                            color=cols[setting], label=setting if (i == 0 and j == 3) else None)
                for xx, yy, pp in zip(x, sub.ci_high, sub.p_risk_gt_alpha):
                    if pp < 0.05: ax.text(xx, yy + 0.01, "*", ha="center", fontsize=10)
            ax.axhline(al, color="k", lw=0.8)
            ax.set_xticks(range(len(SCORES))); ax.set_xticklabels(SCORES, rotation=40, ha="right", fontsize=7)
            if i == 0: ax.set_title(name, fontsize=9)
            if j == 0: ax.set_ylabel(f"realised risk, alpha = {al:.2f}")
    axs[0, 3].legend(fontsize=7, loc="upper right")
    fig.suptitle("KTC2023, deep-learning scores: mean realised loss with bootstrap 95% CI; line = alpha; "
                 "* one-sided p < 0.05 for risk > alpha", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_dl_risk.png"), dpi=140)
    print("\n> saved results/dl_stats_*.csv and fig_dl_risk.png")


if __name__ == "__main__":
    main()
