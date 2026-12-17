"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

E4: a patch network trained from coarse labels with a label-super-resolution (LSR) loss (Malkin et al., ICLR 2019,
https://www3.cs.stonybrook.edu/~cvl/content/papers/2019/Malkin_ICLR19.pdf). It is a new expert (its own geo
rasters with p_1 / ensemble_p1_q05 / ensemble_p1_q95), not a context-assignment option.

Each coarse cell j gives an interval [lo_j, hi_j] for the fine-scale target fraction, derived from the reference's
error model (a positive FDC cell means the fraction is probably above the detection threshold; a negative cell with
a sensitive detector bounds it from above; a reported fire area gives a lognormal interval). The network's pixel
probabilities p_i in cell j have mean mu_j and (independent Bernoulli) variance s_j^2 = sum p(1 - p) / n^2; the loss
is -log P(lo_j <= fraction <= hi_j) under N(mu_j, s_j^2), averaged over cells. A deep ensemble (n_members seeds)
gives the spread.
"""
from __future__ import annotations

import math

import numpy as np


def interval_targets(y, em, v=None, pos_q=0.2, neg_q=0.8, pixel_split=0.5, value_k=2.0):
    """Coarse labels -> (lo, hi) fraction intervals from an ErrorModel.

    detection kind: positive -> [f(d = pos_q), 1]; negative -> [0, f(d = neg_q)]; with a reported fraction v ->
    v * 10^(+-value_k * frac_sd). identity kind (pixel labels): positive -> [pixel_split, 1], negative -> [0, split].
    Cells with y not in {0, 1} get NaN (ignored)."""
    y = np.asarray(y, float)
    lo, hi = np.full(y.shape, np.nan), np.full(y.shape, np.nan)
    if em.kind == "identity":
        lo[y == 1], hi[y == 1] = pixel_split, 1.0
        lo[y == 0], hi[y == 0] = 0.0, pixel_split
        return lo, hi
    fp, fn = em.f_at(pos_q) or 0.0, em.f_at(neg_q) or 1.0
    lo[y == 1], hi[y == 1] = min(fp, 1.0), 1.0
    lo[y == 0], hi[y == 0] = 0.0, min(fn, 1.0)
    if v is not None and em.frac_sd:
        v = np.asarray(v, float)
        k = (y == 1) & np.isfinite(v) & (v > 0)
        lo[k] = np.clip(v[k] * 10 ** (-value_k * em.frac_sd), 0, 1)
        hi[k] = np.clip(v[k] * 10 ** (value_k * em.frac_sd), 0, 1)
    return lo, hi


def _phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def lsr_loss_numpy(p, cell, lo, hi, eps=1e-6):
    """Reference implementation. p, cell: flat pixel arrays (cell -1 = ignored); lo, hi per cell id."""
    p, cell = np.asarray(p, float).ravel(), np.asarray(cell).ravel()
    m = cell >= 0
    n = np.bincount(cell[m], minlength=len(lo)).astype(float)
    mu = np.bincount(cell[m], weights=p[m], minlength=len(lo)) / np.maximum(n, 1)
    var = np.bincount(cell[m], weights=p[m] * (1 - p[m]), minlength=len(lo)) / np.maximum(n, 1) ** 2
    sd = np.sqrt(var + 1e-4)
    k = (n > 0) & np.isfinite(lo) & np.isfinite(hi)
    pr = _phi((hi[k] - mu[k]) / sd[k]) - _phi((lo[k] - mu[k]) / sd[k])
    return float(-np.mean(np.log(pr + eps))) if k.any() else 0.0


def lsr_loss(p, cell, lo, hi, eps=1e-6):
    """Torch LSR loss. p (N,) probabilities, cell (N,) long (-1 ignored), lo / hi (n_cells,) float tensors."""
    import torch
    m = cell >= 0
    c = cell[m]
    pp = p[m]
    n_cells = lo.shape[0]
    n = torch.zeros(n_cells, dtype=p.dtype, device=p.device).index_add_(0, c, torch.ones_like(pp))
    s = torch.zeros_like(n).index_add_(0, c, pp)
    v = torch.zeros_like(n).index_add_(0, c, pp * (1 - pp))
    nn_ = n.clamp(min=1)
    mu, sd = s / nn_, torch.sqrt(v / nn_ ** 2 + 1e-4)
    k = (n > 0) & torch.isfinite(lo) & torch.isfinite(hi)
    if not bool(k.any()):
        return p.sum() * 0.0
    nd = torch.distributions.Normal(0.0, 1.0)
    pr = nd.cdf((hi[k] - mu[k]) / sd[k]) - nd.cdf((lo[k] - mu[k]) / sd[k])
    return -torch.log(pr + eps).mean()


def patch_net(in_ch, width=32, depth=3):
    import torch.nn as nn
    layers, c = [], in_ch
    for _ in range(depth):
        layers += [nn.Conv2d(c, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
        c = width
    layers.append(nn.Conv2d(c, 1, 1))
    return nn.Sequential(*layers)


def train_ensemble(tiles, n_members=5, epochs=30, lr=1e-3, width=32, depth=3, device="cpu", seed=0,
                   fine_tiles=None, fine_weight=1.0, log=None):
    """tiles: [dict(x (C, H, W) float32, cell (H, W) int64 (-1 ignored), lo, hi (n_cells,))].
    fine_tiles (optional): [dict(x, y (H, W) 0 / 1 / other ignored)] pixel labels added with BCE * fine_weight.
    Returns a list of trained models (eval mode, on cpu)."""
    import torch
    import torch.nn.functional as F
    if not tiles:
        raise ValueError("no training tiles")
    C = tiles[0]["x"].shape[0]
    members = []
    for k in range(int(n_members)):
        torch.manual_seed(seed + k)
        rng = np.random.default_rng(seed + k)
        net = patch_net(C, width, depth).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        T = [(torch.as_tensor(t["x"][None], dtype=torch.float32), torch.as_tensor(t["cell"].ravel()),
              torch.as_tensor(t["lo"], dtype=torch.float32), torch.as_tensor(t["hi"], dtype=torch.float32))
             for t in tiles]
        FT = [(torch.as_tensor(t["x"][None], dtype=torch.float32), torch.as_tensor(t["y"].ravel()))
              for t in (fine_tiles or [])]
        for ep in range(int(epochs)):
            net.train()
            tot = 0.0
            for i in rng.permutation(len(T)):
                x, cell, lo, hi = (a.to(device) for a in T[i])
                p = torch.sigmoid(net(x)).ravel()
                loss = lsr_loss(p, cell, lo, hi)
                if FT:
                    xf, yf = (a.to(device) for a in FT[int(rng.integers(len(FT)))])
                    pf = net(xf).ravel()
                    mk = (yf == 0) | (yf == 1)
                    if bool(mk.any()):
                        loss = loss + fine_weight * F.binary_cross_entropy_with_logits(pf[mk], yf[mk].float())
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
            if log and (ep + 1) % max(1, epochs // 5) == 0:
                log.info("E4 member %d epoch %d loss %.4f", k, ep + 1, tot / max(1, len(T)))
        members.append(net.cpu().eval())
    return members


def predict_ensemble(members, x, q=(5, 95), tile=1024):
    """x (C, H, W) -> mean p, q_lo, q_hi over members (tiled inference with a 16-px overlap)."""
    import torch
    C, H, W = x.shape
    P = np.zeros((len(members), H, W), np.float32)
    pad = 16
    with torch.no_grad():
        for r0 in range(0, H, tile):
            for c0 in range(0, W, tile):
                a0, b0 = max(0, r0 - pad), max(0, c0 - pad)
                a1, b1 = min(H, r0 + tile + pad), min(W, c0 + tile + pad)
                xt = torch.as_tensor(x[None, :, a0:a1, b0:b1], dtype=torch.float32)
                for k, net in enumerate(members):
                    pt = torch.sigmoid(net(xt))[0, 0].numpy()
                    P[k, r0:min(H, r0 + tile), c0:min(W, c0 + tile)] = \
                        pt[r0 - a0:r0 - a0 + min(tile, H - r0), c0 - b0:c0 - b0 + min(tile, W - c0)]
    return P.mean(0), np.percentile(P, q[0], axis=0), np.percentile(P, q[1], axis=0)


def normalise(x, valid=None, stats=None):
    """Per-band robust standardisation (median / IQR); returns (x_norm, stats)."""
    x = np.asarray(x, np.float32)
    if stats is None:
        stats = []
        for b in range(x.shape[0]):
            v = x[b][np.isfinite(x[b]) & (valid if valid is not None else True)]
            med = float(np.median(v)) if v.size else 0.0
            iqr = float(np.subtract(*np.percentile(v, [75, 25]))) if v.size else 1.0
            stats.append((med, iqr if iqr > 0 else 1.0))
    out = np.stack([(x[b] - m) / s for b, (m, s) in enumerate(stats)])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), stats
