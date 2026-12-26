"""Phantom and tank-geometry lists for the deep-learning training data of the KIT4/KIT5
tanks (simulated by dl/dl_gen_kit.m).

The phantoms follow exactly the distribution of the paper's simulated calibration sets
(python_metrics/make_kit_phantoms.py: 1-3 agar ellipses, or one vertical cylinder in the
head tank), with a different random seed so that training and calibration phantoms are
never the same. As for KTC2023, the contact impedance of every electrode is scaled by a
log-uniform factor in [1/3, 3] per tank geometry (geometry 0 is nominal).

    python python_dl/make_kit_dl_phantoms.py            # 4000 phantoms per tank, 100 per geometry
    python python_dl/make_kit_dl_phantoms.py --quick    # 100 per tank on 2 geometries (timing test)

Writes data/dl/kit/kit_<tank>_phantoms.csv (id, gid, target parameters) and kit_<tank>_geoms.csv.
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python_metrics"))
from make_kit_phantoms import tank_geometry, sample          # noqa: E402

N_ELEC = {"cyl": 16, "chest": 16, "head": 32}
ZFAC = (1 / 3, 3.0)
SEED = 3026


def main():
    root = os.path.abspath(os.path.join(HERE, ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(root, "data", "kit_download"))
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--per_geom", type=int, default=100)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n, a.per_geom = 100, 50
    out = os.path.join(root, "data", "dl", "kit"); os.makedirs(out, exist_ok=True)
    for j, tank in enumerate(["cyl", "chest", "head"]):
        b, sc = tank_geometry(a.raw, tank)
        P = sample(tank, b, sc, a.n, SEED + 10 * j)
        ids = P[:, 0].astype(int)
        gid = (ids - 1) // a.per_geom
        P = np.c_[ids, gid, P[:, 1:]]
        hdr = "id,gid,cx,cy,r,rel" if tank == "head" else "id,gid,cx,cy,a,b,theta,rel"
        np.savetxt(os.path.join(out, f"kit_{tank}_phantoms.csv"), P, delimiter=",", header=hdr,
                   comments="", fmt="%.10g")
        rng = np.random.default_rng(SEED + 100 + j)
        ng = gid.max() + 1
        Z = np.exp(rng.uniform(np.log(ZFAC[0]), np.log(ZFAC[1]), (ng, N_ELEC[tank])))
        Z[0] = 1.0
        G = np.c_[np.arange(ng), Z]
        np.savetxt(os.path.join(out, f"kit_{tank}_geoms.csv"), G, delimiter=",",
                   header="gid," + ",".join(f"z{e + 1}" for e in range(N_ELEC[tank])), comments="", fmt="%.10g")
        print(f"{tank}: {len(np.unique(ids))} phantoms, {len(P)} targets, {ng} geometries")


if __name__ == "__main__":
    main()
