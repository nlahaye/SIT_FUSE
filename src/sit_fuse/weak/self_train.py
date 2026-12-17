"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

E5: self-training on persistent objects. Pixels whose assigned probability stays high over several co-registered
frames (GEO time steps, overlapping flight lines) inside a connected object of minimum size become pseudo
positives; pixels that stay low everywhere become pseudo negatives; the rest stay unknown. The pseudo labels re-enter
the assigner as a pixel-footprint observation with a noisy-identity error model (pseudo_noise) and a reduced weight,
so persistent structure sharpens P(context | cluster) without being treated as truth.
"""
from __future__ import annotations

import numpy as np

POS, NEG, UNKNOWN = 1, 0, 2


def persistent_pseudo_labels(p_stack, t_hi=0.8, t_lo=0.05, min_frames=3, min_object_px=4, valid=None):
    """p_stack (T, H, W) probabilities (NaN = unobserved) -> uint8 (H, W) POS / NEG / UNKNOWN pseudo labels."""
    from scipy import ndimage
    P = np.asarray(p_stack, float)
    obs = np.isfinite(P) if valid is None else (np.asarray(valid, bool) & np.isfinite(P))
    n_obs = obs.sum(0)
    n_hi = (obs & (np.nan_to_num(P) >= t_hi)).sum(0)
    n_lo = (obs & (np.nan_to_num(P, nan=1.0) <= t_lo)).sum(0)
    pos = n_hi >= int(min_frames)
    if min_object_px > 1 and pos.any():
        lab, n = ndimage.label(pos)
        sizes = ndimage.sum(pos, lab, index=np.arange(1, n + 1))
        pos = np.isin(lab, np.flatnonzero(sizes >= min_object_px) + 1)
    neg = (n_lo == n_obs) & (n_obs >= int(min_frames)) & ~pos
    out = np.full(P.shape[1:], UNKNOWN, np.uint8)
    out[pos], out[neg] = POS, NEG
    return out


def balance_weights(labels, max_neg_per_pos=20.0):
    """Cell weights that cap the pseudo negatives at max_neg_per_pos x the positives (the rest weighted down)."""
    lab = np.asarray(labels).ravel()
    npos, nneg = int((lab == POS).sum()), int((lab == NEG).sum())
    w = np.ones(lab.shape, float)
    if npos and nneg > max_neg_per_pos * npos:
        w[lab == NEG] = max_neg_per_pos * npos / nneg
    return w
