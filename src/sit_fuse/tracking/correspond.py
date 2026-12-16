"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Cluster crosswalks between experts. Cluster ids of different experts (and of re-trained encoders) carry no shared
meaning, so tracking compares objects through a soft cluster-to-cluster coupling:

    colocated   joint label histogram over co-located valid pixels. With co-registered rasters this is the optimal
                transport plan for a zero cost on co-located pixel pairs.
    spatial     entropic OT (Sinkhorn) between subsampled labelled pixels with a squared-distance cost. Allows for
                registration offsets of a few pixels between experts.
    gromov      Gromov-Wasserstein between the experts' cluster-structure matrices (spatial adjacency of clusters, or
                feature-centroid distances). Needs no shared space or co-location.
                Refs: Memoli 2011; Peyre et al. 2016 (ICML); Alvarez-Melis and Jaakkola 2018 (EMNLP).

Couplings are row-normalised to P(cluster_b | cluster_a). Bootstrap stability is the mass-weighted agreement of
each cluster's argmax partner between resamples and the full data. With concept labels for the anchor expert's
clusters (e.g. fire core, thick smoke, cloud), every expert's clusters get concept probabilities.
"""
from __future__ import annotations

import numpy as np


def _labels(a):
    a = np.asarray(a, float)
    return np.where(np.isfinite(a), a, np.nan)


def colocated_coupling(la, lb, valid=None, weights=None, ignore=(0,)):
    """-> (ua, ub, P) with P the joint distribution of (label a, label b) over co-located pixels."""
    la, lb = _labels(la).ravel(), _labels(lb).ravel()
    ok = np.isfinite(la) & np.isfinite(lb)
    if valid is not None:
        ok &= np.asarray(valid).ravel()
    ok &= ~np.isin(la, list(ignore)) & ~np.isin(lb, list(ignore))
    if not ok.any():
        return np.array([]), np.array([]), np.zeros((0, 0))
    a, b = la[ok].astype(np.int64), lb[ok].astype(np.int64)
    w = np.ones(a.size) if weights is None else np.asarray(weights, float).ravel()[ok]
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    P = np.zeros((ua.size, ub.size))
    np.add.at(P, (ia, ib), w)
    return ua, ub, P / P.sum()


def spatial_coupling(la, lb, X, Y, reg=0.05, max_points=2000, scale_m=None, seed=0, ignore=(0,)):
    """Entropic OT between labelled pixels of two experts on the same grid; aggregated to clusters."""
    import ot
    rng = np.random.default_rng(seed)

    def pts(lab):
        lab = _labels(lab)
        ok = np.isfinite(lab) & ~np.isin(lab, list(ignore))
        idx = np.flatnonzero(ok.ravel())
        if idx.size > max_points:
            idx = rng.choice(idx, max_points, replace=False)
        return np.c_[X.ravel()[idx], Y.ravel()[idx]], lab.ravel()[idx].astype(np.int64)
    Pa, ca = pts(la)
    Pb, cb = pts(lb)
    if len(ca) == 0 or len(cb) == 0:
        return np.array([]), np.array([]), np.zeros((0, 0))
    M = ot.dist(Pa, Pb)
    s = scale_m ** 2 if scale_m else max(np.median(M), 1e-9)
    G = ot.sinkhorn(np.full(len(ca), 1 / len(ca)), np.full(len(cb), 1 / len(cb)), M / s, reg)
    ua, ia = np.unique(ca, return_inverse=True)
    ub, ib = np.unique(cb, return_inverse=True)
    P = np.zeros((ua.size, ub.size))
    np.add.at(P, (ia[:, None].repeat(len(cb), 1), ib[None, :].repeat(len(ca), 0)), G)
    return ua, ub, P / max(P.sum(), 1e-300)


def adjacency_structure(lab, ignore=(0,), accum=None):
    """Cluster co-adjacency counts (4-neighbour pairs with different or equal labels); add to `accum` dict."""
    lab = _labels(lab)
    acc = {} if accum is None else accum
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        ok = np.isfinite(a) & np.isfinite(b) & ~np.isin(a, list(ignore)) & ~np.isin(b, list(ignore))
        if not ok.any():
            continue
        x, y = a[ok].astype(np.int64), b[ok].astype(np.int64)
        lo, hi = np.minimum(x, y), np.maximum(x, y)
        pairs, n = np.unique(np.c_[lo, hi], axis=0, return_counts=True)
        for (i, j), k in zip(pairs, n):
            acc[(int(i), int(j))] = acc.get((int(i), int(j)), 0) + int(k)
    return acc


def structure_matrix(acc, labels=None):
    """Distance matrix between clusters from co-adjacency: 1 - normalised association (diagonal 0)."""
    labs = sorted({i for i, _ in acc} | {j for _, j in acc}) if labels is None else list(labels)
    pos = {c: k for k, c in enumerate(labs)}
    A = np.zeros((len(labs), len(labs)))
    for (i, j), n in acc.items():
        if i in pos and j in pos:
            A[pos[i], pos[j]] += n
            if i != j:
                A[pos[j], pos[i]] += n
    mass = A.sum(1)
    d = np.sqrt(np.outer(mass, mass))
    S = np.divide(A, d, out=np.zeros_like(A), where=d > 0)
    C = 1.0 - S / max(S.max(), 1e-12)
    np.fill_diagonal(C, 0.0)
    return np.array(labs), C, mass / max(mass.sum(), 1e-300)


def centroid_structure(features, labels):
    """Distance matrix between cluster feature centroids (for experts that expose an embedding)."""
    labs = np.unique(labels)
    cen = np.stack([features[labels == c].mean(0) for c in labs])
    D = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1))
    w = np.array([(labels == c).mean() for c in labs])
    return labs, D / max(D.max(), 1e-12), w / w.sum()


def gromov_coupling(Ca, Cb, p, q, epsilon=None, seed=0):
    """Gromov-Wasserstein coupling between two cluster-structure matrices (square loss)."""
    import ot
    if epsilon:
        return ot.gromov.entropic_gromov_wasserstein(Ca, Cb, p, q, "square_loss", epsilon=epsilon)
    G0 = None
    if seed:
        rng = np.random.default_rng(seed)
        G0 = np.outer(p, q) * rng.uniform(0.5, 1.5, (len(p), len(q)))
        G0 = ot.sinkhorn(p, q, -np.log(G0 + 1e-12), 1.0)
    return ot.gromov.gromov_wasserstein(Ca, Cb, p, q, "square_loss", G0=G0)


def conditional(P):
    """Row-normalised coupling P(b | a)."""
    r = P.sum(1, keepdims=True)
    return np.divide(P, r, out=np.zeros_like(P), where=r > 0)


def argmax_map(ua, ub, P):
    return {int(a): int(ub[j]) for a, j in zip(ua, np.argmax(P, 1))} if P.size else {}


def stability(ua, ub, P_full, boots):
    """Mass-weighted agreement of each a-cluster's argmax partner between bootstrap couplings and the full one."""
    ref = argmax_map(ua, ub, P_full)
    wa = dict(zip(ua.tolist(), P_full.sum(1).tolist()))
    scores = []
    for bua, bub, bP in boots:
        m = argmax_map(bua, bub, bP)
        tot = sum(wa.get(a, 0) for a in m)
        if tot <= 0:
            continue
        scores.append(sum(wa.get(a, 0) for a, b in m.items() if ref.get(a) == b) / tot)
    return float(np.mean(scores)) if scores else float("nan")


def concept_probabilities(ua, ub, P, anchor_concepts):
    """P(concept | cluster b) from a coupling with anchor expert a whose clusters carry concept labels.

    anchor_concepts: {cluster_a: concept}. Unlabelled anchor clusters count as their own concept "a<id>".
    -> ({cluster_b: {concept: prob}}, concepts)
    """
    if P.size == 0:
        return {}, []
    con = [anchor_concepts.get(int(a), f"a{int(a)}") for a in ua]
    concepts = sorted(set(con))
    onehot = np.zeros((len(ua), len(concepts)))
    for i, c in enumerate(con):
        onehot[i, concepts.index(c)] = 1
    Pb = conditional(P.T) @ onehot          # P(concept | b)
    return {int(b): {c: float(v) for c, v in zip(concepts, row) if v > 0} for b, row in zip(ub, Pb)}, concepts


def to_concept_histogram(hist, probs):
    """Map an object's cluster histogram {cluster: frac} to {concept: frac} with a crosswalk."""
    out = {}
    for c, f in hist.items():
        for k, v in (probs.get(int(c)) or {f"u{int(c)}": 1.0}).items():
            out[k] = out.get(k, 0.0) + f * v
    return out
