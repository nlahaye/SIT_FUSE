"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Skill and trustworthiness of weakly supervised fine-scale products, judged on references independent of the
teachers.

size_bin_skill        skill beyond the teacher by sub-pixel size bin: fine pixels grouped by the independent
                      reference's target fraction inside the teacher footprint; Brier skill 1 - B_weak / B_teacher
                      (teacher = nearest-resampled coarse label) with a cell bootstrap interval. Sub-pixel bins
                      (fraction < 0.05) are where super-resolution has to earn its keep.
calibration_by_regime ECE / Brier per regime (event, fire size bin, view, day / night, ...)
risk_coverage         selective-prediction curve: risk on the most certain fraction of pixels; AURC
disagreement_audit    teacher cells where the weak product and the teacher disagree, with which side the independent
                      reference supports (for human review)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sit_fuse.evaluation.reference_eval import auprc, brier, ece

POS, NEG = 1, 0
DEFAULT_BINS = (0.0, 1e-9, 0.01, 0.05, 0.2, 0.5, 1.0000001)


def _bin_labels(bins):
    out = []
    for a, b in zip(bins[:-1], bins[1:]):
        out.append("0" if b <= 1e-9 * 1.01 else f"({0 if a <= 1e-9 * 1.01 else a:g},{min(b, 1):g}]")
    return out


def cell_fraction(fine_ref, cell):
    """Independent fine reference fraction per teacher cell (NaN where the cell has no labelled pixel)."""
    lab, c = np.asarray(fine_ref).ravel(), np.asarray(cell).ravel()
    m = (c >= 0) & np.isin(lab, (POS, NEG))
    n = int(c.max()) + 1 if (c >= 0).any() else 0
    npos = np.bincount(c[m], weights=(lab[m] == POS).astype(float), minlength=n)
    nall = np.bincount(c[m], minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(nall > 0, npos / nall, np.nan)


def size_bin_skill(p, teacher, fine_ref, cell, bins=DEFAULT_BINS, n_boot=200, seed=0):
    """p, teacher: fine-grid probabilities (teacher may be 0 / 1); fine_ref tri-state; cell: teacher cell id per fine
    pixel (-1 outside). Returns one row per size bin."""
    p, t = np.asarray(p, float).ravel(), np.asarray(teacher, float).ravel()
    lab, c = np.asarray(fine_ref).ravel(), np.asarray(cell).ravel()
    frac = cell_fraction(lab, c)
    ok = (c >= 0) & np.isin(lab, (POS, NEG)) & np.isfinite(p) & np.isfinite(t)
    fpx = np.where(c >= 0, frac[np.clip(c, 0, None)] if len(frac) else np.nan, np.nan)
    rows = []
    rng = np.random.default_rng(seed)
    for (a, b), name in zip(zip(bins[:-1], bins[1:]), _bin_labels(bins)):
        with np.errstate(invalid="ignore"):
            sel = ok & (fpx == 0) if b <= 1e-9 * 1.01 else ok & (fpx > a) & (fpx <= b)
        if not sel.any():
            rows.append(dict(size_bin=name, n_pixels=0, n_cells=0))
            continue
        y = (lab[sel] == POS).astype(float)
        bw, bt = brier(p[sel], y), brier(t[sel], y)
        r = dict(size_bin=name, n_pixels=int(sel.sum()), n_cells=int(len(np.unique(c[sel]))), brier_weak=bw,
                 brier_teacher=bt, skill=1.0 - bw / bt if bt > 0 else np.nan,
                 recall_weak=float(((p[sel] >= 0.5) & (y == 1)).sum() / max(1, (y == 1).sum())),
                 recall_teacher=float(((t[sel] >= 0.5) & (y == 1)).sum() / max(1, (y == 1).sum())),
                 auprc_weak=auprc(p[sel], y) if 0 < y.sum() < len(y) else np.nan)
        cells = np.unique(c[sel])
        if len(cells) >= 3 and n_boot:
            idx = {u: np.flatnonzero(sel & (c == u)) for u in cells}
            sk = []
            for _ in range(int(n_boot)):
                ii = np.concatenate([idx[u] for u in rng.choice(cells, len(cells))])
                yy = (lab[ii] == POS).astype(float)
                b_t = brier(t[ii], yy)
                sk.append(1.0 - brier(p[ii], yy) / b_t if b_t > 0 else np.nan)
            r["skill_lo"], r["skill_hi"] = np.nanpercentile(sk, 5), np.nanpercentile(sk, 95)
        rows.append(r)
    return pd.DataFrame(rows)


def calibration_by_regime(p, y, regime, bins=15, min_n=50):
    p, y, g = np.asarray(p, float), np.asarray(y, float), np.asarray(regime)
    rows = []
    for u in pd.unique(g):
        m = (g == u) & np.isfinite(p) & np.isfinite(y)
        if m.sum() < min_n:
            rows.append(dict(regime=u, n=int(m.sum()), ece=np.nan, brier=np.nan))
            continue
        rows.append(dict(regime=u, n=int(m.sum()), ece=ece(p[m], y[m], bins), brier=brier(p[m], y[m]),
                         mean_p=float(p[m].mean()), base_rate=float(y[m].mean())))
    return pd.DataFrame(rows)


def risk_coverage(p, y, unc=None, n_points=20):
    """Risk (Brier, error rate at 0.5) on the most certain fraction of pixels. unc defaults to 1 - |2p - 1|.
    Returns (curve DataFrame, AURC on Brier)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    m = np.isfinite(p) & np.isfinite(y)
    p, y = p[m], y[m]
    u = (1.0 - np.abs(2 * p - 1)) if unc is None else np.asarray(unc, float)[m]
    order = np.argsort(u, kind="stable")
    se = (p[order] - y[order]) ** 2
    err = ((p[order] >= 0.5) != (y[order] > 0.5)).astype(float)
    n = len(p)
    rows = []
    for cov in np.linspace(1.0 / n_points, 1.0, n_points):
        k = max(1, int(round(cov * n)))
        rows.append(dict(coverage=float(cov), risk_brier=float(se[:k].mean()), risk_error=float(err[:k].mean()),
                         n=k))
    df = pd.DataFrame(rows)
    aurc = float(np.trapezoid(df.risk_brier, df.coverage)) if hasattr(np, "trapezoid") else \
        float(np.trapz(df.risk_brier, df.coverage))
    return df, aurc


def disagreement_audit(cells: pd.DataFrame, f_col="f_weak", t_col="teacher", r_col="f_ref", thr=0.05, top=200):
    """cells: one row per teacher cell with the weak product's mean fraction, the teacher label (0 / 1) and the
    independent reference fraction (NaN = none). Flags disagreements and who the reference supports."""
    d = cells.copy()
    weak_pos = d[f_col] >= thr
    d["disagree"] = weak_pos != (d[t_col] > 0)
    ref_pos = d[r_col] > 0
    has_ref = d[r_col].notna()
    d["supported"] = np.where(~d.disagree, "agree", np.where(~has_ref, "no_reference",
                                                             np.where(weak_pos == ref_pos, "weak", "teacher")))
    d["gap"] = (d[f_col] - d[t_col]).abs()
    summary = d[d.disagree].supported.value_counts().to_dict()
    return d[d.disagree].sort_values("gap", ascending=False).head(top), summary
