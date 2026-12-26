
## Step 2: train the network (on the GPU)

| # | Command | What it does | Time |
|---|---------|--------------|------|
| 7 | `python python_dl/train_dl.py --variant base --quick` | 2-epoch test run of one network | about 1 min |
| 8 | `python python_dl/train_dl.py --variant base` | 5 networks (one per fold of the real phantoms), cross-entropy + Dice | roughly 10-30 min |
| 9 | `python python_dl/train_dl.py --variant topo` | the same with the topological loss | roughly 30-60 min |

Outputs: `data/dl/models/<variant>_fold<f>.pt`, `data/dl/train_<variant>.log`,
`data/dl/pred_<variant>.npz` (out-of-fold probabilities for the 25 real phantoms and
probabilities for the 2000 validation phantoms; used by the conformal step).

## Step 3: conformal sets on the network output

| # | Command | What it does | Time |
|---|---------|--------------|------|
| 10 | `python python_dl/run_dl_conformal.py` | calibrated inner/outer sets (pixel, object, both) and persistence counting for GREIT, the two networks, a smoothed network score and a 50/50 mix; settings: simulated validity, real leave-one-out, real calibrated on simulations; paired tests against GREIT | about 5 min (CPU) |

Outputs: `results/dl_conformal_summary.csv`, `results/dl_conformal_tests.csv`,
`results/fig_dl_conformal_examples.png`.

| 11 | `python python_dl/run_dl_stats.py` | statistical tests: realised risk against alpha (one-sided bootstrap), Friedman over the six scores, each score against GREIT and topo against base network (Wilcoxon, permutation, bootstrap CI, effect sizes, Holm) | about 5 min (CPU) |

Outputs: `results/dl_stats_risk.csv`, `dl_stats_friedman.csv`, `dl_stats_vs_greit.csv`,
`dl_stats_topo_vs_base.csv`, `fig_dl_risk.png`.
