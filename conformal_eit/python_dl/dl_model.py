"""Network and losses for the learned KTC2023 reconstruction (step 2).

UNet: input 2 x 32 x 32 (GREIT image divided by its largest absolute value; tank
mask), output 3 x 32 x 32 class scores: 0 water, 1 resistive, 2 conductive.
The anomaly probability 1 - P(water) is the score the conformal sets threshold.

Topological loss (variant 'topo'), after Hu et al. (NeurIPS 2019), for
0-dimensional persistence of the superlevel sets of the anomaly probability:
the k most persistent components (k = number of true objects) are pushed to
birth 1 / death 0, all other components to the diagonal (birth = death), so
that the prediction has the right number of separate anomalies.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=2, ncls=3, w=32):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 8 * w)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), block(8 * w, 4 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), block(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), block(2 * w, w)
        self.out = nn.Conv2d(w, ncls, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def dice_loss(p, t, mask):
    """Soft Dice between anomaly probability p and truth t (B x H x W), inside the tank."""
    p, t = p * mask, t * mask
    num = 2 * (p * t).sum((1, 2)) + 1.0
    den = p.sum((1, 2)) + t.sum((1, 2)) + 1.0
    return (1 - num / den).mean()


S8 = np.ones((3, 3), bool)


def n_objects(t, min_size=3):
    lab, n = ndi.label(t, structure=S8)
    if n == 0:
        return 0
    return int((np.bincount(lab.ravel())[1:] >= min_size).sum())


def persistence_pairs(img, tank):
    """0-dim persistence of superlevel sets (8-neighbour, elder rule) with pixel
    indices: list of (birth_index, death_index); death_index = -1 for the component
    that never dies (its death value is taken as 0)."""
    H, W = img.shape
    flat = img.ravel()
    idx = np.flatnonzero(tank.ravel())
    order = idx[np.argsort(-flat[idx], kind="stable")]
    parent = -np.ones(H * W, np.int64)
    born = np.zeros(H * W, np.int64)           # pixel where the component of a root was born

    def find(a):
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r

    pairs = []
    for p in order:
        parent[p] = p; born[p] = p
        r, c = divmod(int(p), W)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    q = rr * W + cc
                    if parent[q] >= 0:
                        a, b = find(p), find(q)
                        if a != b:
                            if flat[born[a]] < flat[born[b]]:
                                young, old = a, b
                            else:
                                young, old = b, a
                            if born[young] != p:
                                pairs.append((born[young], p))
                            parent[young] = old
    for r in {find(p) for p in order}:
        pairs.append((born[r], -1))
    return pairs


def topo_loss(prob, truth, tank_np):
    """Hu-style 0-dim topological loss for a batch. prob: B x H x W tensor (anomaly
    probability); truth: B x H x W numpy bool; tank_np: H x W numpy bool."""
    losses = []
    pn = prob.detach().cpu().numpy()
    for i in range(prob.shape[0]):
        k = n_objects(truth[i])
        pairs = persistence_pairs(pn[i], tank_np)
        flat = prob[i].reshape(-1)
        b = torch.stack([flat[bi] for bi, _ in pairs])
        d = torch.stack([flat[di] if di >= 0 else flat.new_zeros(()) for _, di in pairs])
        pers = (b - d).detach()
        o = torch.argsort(pers, descending=True)
        keep, rest = o[:k], o[k:]
        l = ((1 - b[keep]) ** 2 + d[keep] ** 2).sum() + ((b[rest] - d[rest]) ** 2).sum()
        losses.append(l)
    return torch.stack(losses).mean()
