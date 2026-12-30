"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Reference-specific evaluation of probability products against tri-state references.

Only POS / NEG pixels enter probabilistic scores; UNKNOWN pixels are counted (coverage) but never treated as
negatives. References with negative_rule == "none" get recall-only metrics (detection rate at threshold, mean p on
positives), because precision / Brier would silently count unlabelled pixels as wrong.

evaluate(p, y, groups, ...) returns one row of metrics with grouped-bootstrap CIs, where groups are the
independent units (event, day, flight, scene) - pixels within a scene are not independent.
evaluate_table(df, by=[...]) runs evaluate per stratum (instrument, reference, event, land cover, time-of-day...).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sit_fuse.matchups.footprint import NEG, POS, UNKNOWN

EPS = 1e-6


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def logloss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def reliability(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        rows.append(dict(bin_lo=edges[b], bin_hi=edges[b + 1], n=int(m.sum()),
                         p_mean=float(p[m].mean()) if m.any() else np.nan,
                         y_mean=float(y[m].mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)


def auprc(p, y):
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    o = np.argsort(-p, kind="mergesort")
    ys = y[o]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float(np.sum(prec[ys == 1]) / ys.sum())


def auroc(p, y):
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(p).rank().values
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def thresholded(p, y, thr):
    yh = p >= thr
    tp = float(np.sum(yh & (y == 1)))
    fp = float(np.sum(yh & (y == 0)))
    fn = float(np.sum(~yh & (y == 1)))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and np.isfinite(prec) and np.isfinite(rec) else np.nan
    return dict(precision=prec, recall=rec, f1=f1, tp=tp, fp=fp, fn=fn)


def _metrics(p, y, thr, recall_only):
    out = dict(n=int(len(y)), n_pos=int(y.sum()), base_rate=float(y.mean()) if len(y) else np.nan)
    if len(y) == 0:
        return out
    if recall_only:
        pos = y == 1
        out.update(recall=float((p[pos] >= thr).mean()) if pos.any() else np.nan,
                   mean_p_pos=float(p[pos].mean()) if pos.any() else np.nan)
        return out
    out.update(brier=brier(p, y), logloss=logloss(p, y), ece=ece(p, y), auprc=auprc(p, y), auroc=auroc(p, y))
    # Brier skill vs the climatological base rate of this evaluation set
    out["brier_skill"] = 1 - out["brier"] / max(brier(np.full_like(p, out["base_rate"]), y), 1e-12)
    out.update(thresholded(p, y, thr))
    return out


def evaluate(p, labels, groups=None, threshold=0.5, recall_only=False, n_boot=200, seed=0,
             ci_metrics=("brier", "logloss", "ece", "auprc", "f1", "recall", "brier_skill")):
    """
    p: probabilities; labels: tri-state codes (POS/NEG/UNKNOWN/INVALID); groups: independent unit per pixel.
    Returns dict of metrics (+ <metric>_lo / _hi 90% grouped-bootstrap intervals) and coverage counts.
    """
    p = np.asarray(p, float).ravel()
    lab = np.asarray(labels).ravel()
    g = np.zeros(len(p), int) if groups is None else pd.factorize(np.asarray(groups).ravel())[0]
    known = np.isin(lab, (POS, NEG)) & np.isfinite(p)
    cov = dict(n_unknown=int(np.sum((lab == UNKNOWN) & np.isfinite(p))), n_known=int(known.sum()),
               n_missing_p=int(np.sum(np.isin(lab, (POS, NEG)) & ~np.isfinite(p))))
    pk, yk, gk = p[known], (lab[known] == POS).astype(float), g[known]
    out = _metrics(pk, yk, threshold, recall_only)
    out.update(cov)
    out["n_groups"] = int(len(np.unique(gk))) if len(gk) else 0
    if n_boot and out["n_groups"] >= 3:
        rng = np.random.default_rng(seed)
        ug = np.unique(gk)
        members = {u: np.flatnonzero(gk == u) for u in ug}
        samples = {k: [] for k in ci_metrics}
        for _ in range(n_boot):
            pick = rng.choice(ug, size=len(ug), replace=True)
            ix = np.concatenate([members[u] for u in pick])
            m = _metrics(pk[ix], yk[ix], threshold, recall_only)
            for k in ci_metrics:
                if k in m and m[k] is not None and np.isfinite(m[k]):
                    samples[k].append(m[k])
        for k, v in samples.items():
            if len(v) >= 10:
                out[f"{k}_lo"], out[f"{k}_hi"] = float(np.percentile(v, 5)), float(np.percentile(v, 95))
    return out


def evaluate_table(df: pd.DataFrame, p_col="p", label_col="label", group_col="group", by=(), threshold=0.5,
                   recall_only_refs=(), ref_col="ref_name", **kw) -> pd.DataFrame:
    """Per-stratum metrics. df has one row per matched pixel (p, tri-state label, group, strata columns)."""
    by = list(by)
    rows = []
    it = df.groupby(by, dropna=False) if by else [((), df)]
    for key, g in it:
        key = key if isinstance(key, tuple) else (key,)
        ro = bool(ref_col in g and g[ref_col].isin(recall_only_refs).all())
        thr = g["threshold"].iloc[0] if "threshold" in g and g["threshold"].notna().any() else threshold
        m = evaluate(g[p_col].values, g[label_col].values, g[group_col].values if group_col in g else None,
                     threshold=float(thr), recall_only=ro, **kw)
        rows.append({**dict(zip(by, key)), **m, "recall_only": ro})
    return pd.DataFrame(rows)


def paired_difference(df: pd.DataFrame, a: str, b: str, label_col="label", group_col="group", metric="brier",
                      n_boot=500, seed=0, fallback_group_col=None, min_groups=3):
    """Grouped-bootstrap difference metric(a) - metric(b) on the SAME pixels (both finite). Negative = a better
    for loss-type metrics (brier, logloss, ece). Returns dict(diff, lo, hi, p_better, n_groups, group_level, n_pos).
    With fewer than `min_groups` groups and `fallback_group_col` present (e.g. scene), the bootstrap resamples that
    finer unit instead; group_level records which one was used (finer units are correlated: a weaker interval)."""
    lab = df[label_col].values
    m = np.isin(lab, (POS, NEG)) & np.isfinite(df[a].values) & np.isfinite(df[b].values)
    y = (lab[m] == POS).astype(float)
    pa, pb = df[a].values[m], df[b].values[m]
    level = group_col
    g = pd.factorize(df[group_col].values[m])[0] if group_col in df else np.zeros(m.sum(), int)
    if len(np.unique(g)) < min_groups and fallback_group_col and fallback_group_col in df:
        g, level = pd.factorize(df[fallback_group_col].values[m])[0], fallback_group_col
    f = {"brier": brier, "logloss": logloss, "ece": ece, "auprc": lambda p, y: -auprc(p, y)}[metric]
    d0 = f(pa, y) - f(pb, y) if m.any() else np.nan
    ug = np.unique(g)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if len(ug) < min_groups:
        return dict(diff=d0, lo=np.nan, hi=np.nan, p_better=np.nan, n_groups=len(ug), group_level=level, n_pos=n_pos,
                    n_neg=n_neg)
    rng = np.random.default_rng(seed)
    members = {u: np.flatnonzero(g == u) for u in ug}
    ds = []
    for _ in range(n_boot):
        ix = np.concatenate([members[u] for u in rng.choice(ug, len(ug))])
        ds.append(f(pa[ix], y[ix]) - f(pb[ix], y[ix]))
    ds = np.array(ds)
    return dict(diff=float(d0), lo=float(np.percentile(ds, 5)), hi=float(np.percentile(ds, 95)),
                p_better=float((ds < 0).mean()), n_groups=int(len(ug)), group_level=level, n_pos=n_pos,
                n_neg=n_neg)
