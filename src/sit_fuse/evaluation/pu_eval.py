"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Positive-unlabelled (PU) evaluation: scoring a probability map when the reference marks only positives (ground
points, hand-drawn plots) and every other pixel is unlabelled, not negative. Complements reference_eval (whose
negative_rule "none" gives recall only).

    recall_at_threshold      share of positives with p >= thr, plus the mapped area share at thr
    recall_at_area           share of positives inside the top-q share of the unlabelled area (q = mapped budget; ties are
                             split so the mapped area is q)
    auc_lu                   AUC of positives vs a random unlabelled sample; with class prior pi,
                             AUC_PN = (AUC_LU - pi / 2) / (1 - pi) (Menon et al. 2015) -> auc_pn_from_lu
    area_ratio               mapped area at thr / expected area pi * N (over / under mapping)
Every metric has grouped-bootstrap 90 % intervals (groups = spatial blocks), resampling positives and unlabelled
pixels by block together.

    from sit_fuse.evaluation.pu_eval import evaluate_pu
    out = evaluate_pu(p_pos, g_pos, p_unl, g_unl, prior=0.006, thresholds=[0.5], area_fractions=[0.01, 0.02])
"""
from __future__ import annotations

import numpy as np


def _auc(pos, unl):
    """Mann-Whitney AUC of pos vs unl (ties count 1/2)."""
    pos, unl = np.asarray(pos, float), np.asarray(unl, float)
    if len(pos) == 0 or len(unl) == 0:
        return np.nan
    from scipy.stats import rankdata
    ranks = rankdata(np.concatenate([pos, unl]))           # average ranks over ties
    r = ranks[:len(pos)].sum()
    return (r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(unl))


def auc_pn_from_lu(auc_lu, prior):
    return (auc_lu - 0.5 * prior) / (1.0 - prior) if np.isfinite(auc_lu) else np.nan


def _recall_at_area(pp, pu, q, thr):
    """Share of positives inside a mapped area of exactly q. Piecewise-constant maps have many pixels tied at the
    threshold; only the share of the tie that fits the area budget counts (expected recall under random tie-breaking)."""
    if not len(pp) or not np.isfinite(thr):
        return np.nan
    above, tied = float(np.mean(pu > thr)), float(np.mean(pu == thr))
    frac = min(max((q - above) / tied, 0.0), 1.0) if tied > 0 else 0.0
    return float(np.mean(pp > thr) + frac * np.mean(pp == thr))


def _metrics(pp, pu, prior, thresholds, area_fractions):
    out = {}
    out["n_pos"], out["n_unl"] = int(len(pp)), int(len(pu))
    a = _auc(pp, pu)
    out["auc_lu"] = a
    if prior is not None:
        out["auc_pn"] = auc_pn_from_lu(a, prior)
    for t in thresholds:
        out[f"recall@{t:g}"] = float(np.mean(pp >= t)) if len(pp) else np.nan
        mapped = float(np.mean(pu >= t)) if len(pu) else np.nan
        out[f"mapped_share@{t:g}"] = mapped
        if prior:
            out[f"area_ratio@{t:g}"] = mapped / prior if np.isfinite(mapped) else np.nan
    for q in area_fractions:
        thr = np.quantile(pu, 1.0 - q, method="higher") if len(pu) else np.nan
        out[f"recall@area{q:g}"] = _recall_at_area(pp, pu, q, thr)
    return out


def evaluate_pu(p_pos, g_pos, p_unl, g_unl, prior=None, thresholds=(0.5,), area_fractions=(0.01, 0.02, 0.05),
                n_boot=500, seed=0):
    """
    p_pos / g_pos: probabilities and block ids at the labelled positives.
    p_unl / g_unl: probabilities and block ids of an unlabelled pixel sample (same domain, e.g. the test fold).
    prior: positive share of the unlabelled domain (needed for auc_pn and area_ratio).
    """
    p_pos, p_unl = np.asarray(p_pos, float), np.asarray(p_unl, float)
    g_pos, g_unl = np.asarray(g_pos), np.asarray(g_unl)
    mp, mu = np.isfinite(p_pos), np.isfinite(p_unl)
    out = _metrics(p_pos[mp], p_unl[mu], prior, thresholds, area_fractions)
    out["n_pos_missing_p"] = int((~mp).sum())
    gp, pp = g_pos[mp], p_pos[mp]
    gu, pu = g_unl[mu], p_unl[mu]
    ug = np.unique(np.concatenate([gp, gu]))
    out["n_groups"] = int(len(np.unique(gp)))
    if n_boot and out["n_groups"] >= 3:
        rng = np.random.default_rng(seed)
        ip = {g: np.flatnonzero(gp == g) for g in ug}
        iu = {g: np.flatnonzero(gu == g) for g in ug}
        keys = [k for k, v in out.items() if isinstance(v, float)]
        samp = {k: [] for k in keys}
        for _ in range(n_boot):
            pick = rng.choice(ug, size=len(ug), replace=True)
            a = np.concatenate([ip[g] for g in pick])
            b = np.concatenate([iu[g] for g in pick])
            if len(a) == 0 or len(b) == 0:
                continue
            m = _metrics(pp[a], pu[b], prior, thresholds, area_fractions)
            for k in keys:
                if np.isfinite(m.get(k, np.nan)):
                    samp[k].append(m[k])
        for k, v in samp.items():
            if len(v) >= 10:
                out[f"{k}_lo"], out[f"{k}_hi"] = float(np.percentile(v, 5)), float(np.percentile(v, 95))
    return out


def paired_pu_difference(pa_pos, pb_pos, g_pos, pa_unl, pb_unl, g_unl, metric="recall@area0.01", n_boot=500,
                         seed=0, **kw):
    """Model A - model B for one PU metric, or a list of metrics (one result per metric, one shared bootstrap),
    with a paired grouped bootstrap (same blocks for both)."""
    metrics = [metric] if isinstance(metric, str) else list(metric)
    pa_pos, pb_pos, pa_unl, pb_unl = (np.asarray(x, float) for x in (pa_pos, pb_pos, pa_unl, pb_unl))
    g_pos, g_unl = np.asarray(g_pos), np.asarray(g_unl)

    def both(a, b):
        ma = evaluate_pu(pa_pos[a], g_pos[a], pa_unl[b], g_unl[b], n_boot=0, **kw)
        mb = evaluate_pu(pb_pos[a], g_pos[a], pb_unl[b], g_unl[b], n_boot=0, **kw)
        return [ma.get(m, np.nan) - mb.get(m, np.nan) for m in metrics]

    ref = both(np.arange(len(g_pos)), np.arange(len(g_unl)))
    ug = np.unique(np.concatenate([g_pos, g_unl]))
    rng = np.random.default_rng(seed)
    ip = {g: np.flatnonzero(g_pos == g) for g in ug}
    iu = {g: np.flatnonzero(g_unl == g) for g in ug}
    d = []
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        a = np.concatenate([ip[g] for g in pick])
        b = np.concatenate([iu[g] for g in pick])
        if len(a) == 0 or len(b) == 0:
            continue
        d.append(both(a, b))
    d = np.asarray(d, float).reshape(-1, len(metrics))
    out = []
    for j, m in enumerate(metrics):
        v = d[np.isfinite(d[:, j]), j]
        lo, hi = (np.percentile(v, 5), np.percentile(v, 95)) if len(v) >= 10 else (np.nan, np.nan)
        out.append(dict(metric=m, diff=float(ref[j]), lo=float(lo), hi=float(hi), n_boot=len(v)))
    return out[0] if isinstance(metric, str) else out
