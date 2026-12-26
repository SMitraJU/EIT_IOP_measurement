"""Step 1a: draw the random training phantoms and tank geometries (KTC2023 tank).

Writes conformal_eit/data/dl/ktc_phantoms.csv (one row per target) and
ktc_geoms.csv (one row per perturbed tank model). MATLAB (run_dl_data.m)
simulates them; Python later computes the pixel ground truth from the same rows.

Phantoms: 0-4 full-height targets (smooth blobs, polygons, a few rings), each
conductive (metal-like) or resistive (plastic-like); every target covers at
least MIN_PIX pixel centres, targets do not touch, all lie inside radius 0.92.
Geometries: electrode positions, contact impedances and a slight elliptical
deformation of the tank vary from geometry to geometry; geometry 0 is the
nominal model.

    python make_dl_phantoms.py              (20000 phantoms on 200 geometries)
    python make_dl_phantoms.py --quick      (200 phantoms on 4 geometries, to time the MATLAB step)
"""
import argparse, os
import numpy as np
from dl_common import DEFAULT_ROOT, SEED, COLS, paths, load_ops, shape_mask, bounding_radius

N_ELEC = 32
MAX_RAD = 0.92                 # targets stay inside this radius (tank radius 1)
MIN_PIX = 3                    # every target covers at least this many pixel centres
P_N_TARGETS = {0: 0.03, 1: 0.27, 2: 0.33, 3: 0.25, 4: 0.12}
P_TYPE = {0: 0.55, 1: 0.38, 2: 0.07}          # blob, polygon, ring
P_CONDUCTIVE = 0.5
DS_POS = (2.0, 30.0)           # conductive: relative change, log-uniform (metal >> water)
DS_NEG = (-0.99, -0.7)         # resistive: uniform (plastic ~ insulating)
JITTER_SD, JITTER_MAX = 1.0, 2.5   # electrode position error, degrees
ZFAC = (1 / 3, 3.0)            # contact impedance factor, log-uniform
ELLIPSE = 0.02                 # tank stretched by up to +-2 % along a random axis


def draw_target(rng):
    typ = rng.choice(list(P_TYPE), p=list(P_TYPE.values()))
    asp = np.exp(rng.uniform(np.log(1 / 2.5), np.log(2.5)))
    rot = rng.uniform(0, np.pi)
    nside, a2, p2, a3, p3, q = 0, 0.0, 0.0, 0.0, 0.0, 0.0
    if typ == 0:
        r = rng.uniform(0.08, 0.30)
        a2, a3 = rng.uniform(0, 0.25), rng.uniform(0, 0.15)
        p2, p3 = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    elif typ == 1:
        r = rng.uniform(0.10, 0.32); nside = int(rng.integers(3, 7))
    else:
        r = rng.uniform(0.20, 0.35); q = rng.uniform(0.35, 0.6); asp = np.exp(rng.uniform(-0.3, 0.3))
    if rng.random() < P_CONDUCTIVE:
        ds = np.exp(rng.uniform(*np.log(DS_POS)))
    else:
        ds = rng.uniform(*DS_NEG)
    return [typ, 0.0, 0.0, r, asp, rot, nside, a2, p2, a3, p3, q, ds]


def draw_phantom(rng, C):
    k = rng.choice(list(P_N_TARGETS), p=list(P_N_TARGETS.values()))
    out, tries = [], 0
    while len(out) < k and tries < 2000:
        tries += 1
        t = draw_target(rng)
        br = bounding_radius(t)
        if br > MAX_RAD - 0.05:
            continue
        rr = (MAX_RAD - br) * np.sqrt(rng.random()); th = rng.uniform(0, 2 * np.pi)
        t[1], t[2] = rr * np.cos(th), rr * np.sin(th)
        if any(np.hypot(t[1] - s[1], t[2] - s[2]) < br + bounding_radius(s) + 0.05 for s in out):
            continue
        if shape_mask(C[:, 0], C[:, 1], t).sum() < MIN_PIX:
            continue
        out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--groups", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n, a.groups = 200, 4
    p = paths(a.root); os.makedirs(p["dl"], exist_ok=True)
    _, _, C, _ = load_ops(p["ops"])
    rng = np.random.default_rng(SEED)

    # ---- geometries ----
    G = np.zeros((a.groups, 3 + 2 * N_ELEC))
    G[:, 0] = np.arange(a.groups)
    for g in range(1, a.groups):                      # geometry 0 stays nominal
        G[g, 1] = rng.uniform(-ELLIPSE, ELLIPSE)
        G[g, 2] = rng.uniform(0, np.pi)
        G[g, 3:3 + N_ELEC] = np.clip(rng.normal(0, JITTER_SD, N_ELEC), -JITTER_MAX, JITTER_MAX)
        G[g, 3 + N_ELEC:] = np.exp(rng.uniform(*np.log(ZFAC), N_ELEC))
    G[0, 3 + N_ELEC:] = 1.0
    hdr = ",".join(["gid", "ex", "ephi"] + [f"jit{e+1}" for e in range(N_ELEC)] + [f"zfac{e+1}" for e in range(N_ELEC)])
    np.savetxt(p["geoms"], G, delimiter=",", header=hdr, comments="", fmt="%.8g")

    # ---- phantoms: equal numbers per geometry ----
    gid = np.repeat(np.arange(a.groups), int(np.ceil(a.n / a.groups)))[: a.n]
    rows, counts = [], np.zeros(5, int)
    for i in range(a.n):
        tg = draw_phantom(rng, C)
        counts[len(tg)] += 1
        if not tg:
            rows.append([i, gid[i], -1] + [0] * 12)
        for t in tg:
            rows.append([i, gid[i]] + list(t))
    hdr = ",".join(["id", "gid"] + COLS)
    np.savetxt(p["phantoms"], np.array(rows, float), delimiter=",", header=hdr, comments="", fmt="%.8g")
    print(f"> {a.n} phantoms on {a.groups} geometries -> {p['phantoms']}")
    print("  targets per phantom:", {k: int(v) for k, v in enumerate(counts)})


if __name__ == "__main__":
    main()
