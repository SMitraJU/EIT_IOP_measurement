"""Step 1c: the noise bank for training, in model units (after run_dl_data.m).

Two kinds of noise are prepared; the training script draws from them on the fly,
so every pass over the data sees fresh noise.

1. Parametric noise (sample_param_noise in dl_common.py): the KTC2023 organisers'
   noise model (a % of each voltage + a % of the largest voltage) with levels
   drawn between the two settings in their own code (main.m: 0.05 % / 0.01 %,
   Main_SimData.m: 0.1 % / 0.001 %), widened by a factor 2 both ways, plus a
   small uniform drift of the water conductivity.
   -> no real phantom is used, so no leakage.

2. Real residual bank: for each real KTC2023 phantom, the part of its measured
   difference vector that lies OUTSIDE the range of the Jacobian. No
   conductivity change can produce it, so it is real noise plus real model
   error. It belongs to that phantom, so the training script must use it only
   for networks that are never calibrated or tested on that phantom
   (cross-fitting by fold; the fold of every phantom is stored here).

The KTC2023 download has only one independent water measurement (all level
references are the same file), so no water-water noise pair exists for this tank.

    python build_noise_bank.py
"""
import argparse
import numpy as np
import scipy.io as sio
from dl_common import DEFAULT_ROOT, SEED, paths, load_ops, jacobian_basis, out_of_range_rms, sample_param_noise
from run_seg_metrics import load_ktc

A_RANGE = (0.05e-2 / 2, 0.1e-2 * 2)        # fraction of each voltage
B_RANGE = (0.001e-2 / 2, 0.01e-2 * 2)      # fraction of the largest voltage
DRIFT_SD = 5e-4                            # uniform water-conductivity change (0.05 %)
N_FOLDS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    a = ap.parse_args()
    p = paths(a.root)
    info = sio.loadmat(p["info"])
    scl = float(info["scl_real"].squeeze()); uref = info["Uelref"].ravel() / scl
    R, Jp, C, dx = load_ops(p["ops"])
    U = jacobian_basis(Jp)

    K = load_ktc(a.root)
    if K is None:
        raise SystemExit("Real KTC data or results/exp3_ktc_registration.mat not found (run run_exp3.m first).")
    Yr = K["Y"] / scl                                   # real differences, model units
    res = Yr - U @ (U.T @ Yr)                           # out-of-range part of each phantom
    oor_real = out_of_range_rms(Yr, U)

    rng = np.random.default_rng(SEED + 1)
    folds = rng.permutation(np.arange(Yr.shape[1]) % N_FOLDS)
    ranges = {"a": A_RANGE, "b": B_RANGE, "drift": DRIFT_SD}
    Np = sample_param_noise(rng, uref, 2000, ranges).T
    oor_par = out_of_range_rms(Np, U)

    np.savez(p["noise"], uref=uref, scl=scl, a_range=A_RANGE, b_range=B_RANGE, drift_sd=DRIFT_SD,
             res_bank=res.T.astype(np.float32), res_names=np.array(K["names"]), res_folds=folds,
             oor_real=oor_real, oor_param=oor_par, rank=U.shape[1])
    q = lambda v: "median %.3g (5-95%%: %.3g-%.3g)" % (np.median(v), *np.percentile(v, [5, 95]))
    print(f"> voltage scale {scl:.4g}; Jacobian rank {U.shape[1]} of {Yr.shape[0]}")
    print(f"> out-of-range rms, real phantoms     : {q(oor_real)}")
    print(f"> out-of-range rms, parametric noise : {q(oor_par)}")
    print(f"  ratio real / parametric (medians)  : {np.median(oor_real) / np.median(oor_par):.2f}")
    print("  (a ratio well above 1 means the real data contain more than measurement noise,"
          " i.e. model error: that is what the residual bank and the geometry changes are for)")
    print(f"> saved {p['noise']} ({res.shape[1]} real residual vectors in {N_FOLDS} folds)")


if __name__ == "__main__":
    main()
