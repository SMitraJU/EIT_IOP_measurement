"""Distribution of the realised risk over the 200 random calibration/test splits
(GREIT, relative score, simulated model-error levels): the guarantees are marginal, so
the realised risk of an individual split often exceeds alpha while its mean does not.

    python python_metrics/make_fig_split_risk.py

Writes results/fig_split_risk.png and results/exp1_split_risk.csv (per level, set, alpha:
mean realised risk over splits and the fraction of splits whose realised risk exceeds alpha).
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_seg_metrics import crc_index, seg_loss_curves, CAL_FRAC, N_SPLITS, SEED     # noqa: E402
from run_topology import load_level                                                 # noqa: E402

ALPHAS = (0.05, 0.10, 0.20)


def main():
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=here)
    a = ap.parse_args()
    out = os.path.join(a.root, "conformal_eit", "results")
    rows, keep = [], {}
    for L, lv in enumerate(range(4), start=1):
        S, T, _ = load_level(a.root, lv)
        Lin, Lout = seg_loss_curves(S, T)
        n = S.shape[1]; nc = int(round(CAL_FRAC * n))
        rng = np.random.default_rng(SEED + L)            # the splits of run_topology.py
        splits = [(p[:nc], p[nc:]) for p in (rng.permutation(n) for _ in range(N_SPLITS))]
        for al in ALPHAS:
            ri = np.array([Lin[t, crc_index(Lin[c], al, "nonincreasing")].mean() for c, t in splits])
            ro = np.array([Lout[t, crc_index(Lout[c], al, "nondecreasing")].mean() for c, t in splits])
            for name, r in (("inner: spurious area", ri), ("outer: missed fraction", ro)):
                rows.append(dict(level=lv, set=name, alpha=al, mean=r.mean(), frac_above=np.mean(r > al)))
                keep[(lv, name, al)] = r
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "exp1_split_risk.csv"), index=False)
    print(df.round(3).to_string(index=False))
    print(f"\nfraction of splits above alpha: {df.frac_above.min():.2f}-{df.frac_above.max():.2f}")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(8.0, 4.4), sharey="row")
    for i, name in enumerate(("inner: spurious area", "outer: missed fraction")):
        for j, al in enumerate(ALPHAS):
            r = keep[(3, name, al)]; ax = axs[i, j]
            ax.hist(r, bins=24, color="#4a7fb5" if i == 0 else "#b55a4a", alpha=0.85)
            ax.axvline(al, color="k", lw=1.2, label=r"target $\alpha$")
            ax.axvline(r.mean(), color="k", lw=1.2, ls="--", label="mean over splits")
            ax.set_title(f"{name}, $\\alpha$ = {al:.2f}\n{100 * np.mean(r > al):.0f}% of splits above $\\alpha$", fontsize=8)
            ax.tick_params(labelsize=7)
            if j == 0: ax.set_ylabel("splits", fontsize=8)
            if i == 1: ax.set_xlabel("realised risk on the test half", fontsize=8)
    axs[0, 0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fn = os.path.join(out, "fig_split_risk.png"); fig.savefig(fn, dpi=250, facecolor="w")
    print("saved", fn)


if __name__ == "__main__":
    main()
