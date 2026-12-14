"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Uncertainty experiments: how much of the evaluation error is due to registration, timing, the choice of
reference, and model variability. Each experiment yields an effect size on the same metric (default Brier / log-
loss) with a grouped-bootstrap interval, so the sources can be ranked ("dominant limitations").

registration_sensitivity(scenes, shifts_px)   shift each probability raster against its reference by (dy, dx)
                                              over magnitudes x 8 directions; metric vs shift; the expected loss
                                              at the QC-estimated geolocation residual is the registration effect
timing_sensitivity(df, dt_col, bins)          metric by |dt| bin between scene and reference (matchup table rows
                                              with rank_dt > 1 included); effect = metric(widest) - metric(tightest)
reference_sensitivity(df, refs)               same product against each reference (perspective); effect =
                                              spread between references on shared pixels
model_sensitivity(df, member_cols)            ensemble members / seeds / encoder variants; effect = spread across
                                              members (and the gap between the mean member and the ensemble)
rank_limitations(effects)                     ordered table of effects with intervals; `dominant` flags
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sit_fuse.evaluation.reference_eval import brier, logloss
from sit_fuse.matchups.footprint import NEG, POS

METRICS = {"brier": brier, "logloss": logloss}


def _known(p, lab):
    m = np.isin(lab, (POS, NEG)) & np.isfinite(p)
    return p[m], (lab[m] == POS).astype(float), m


def _boot(fn, groups, n_boot=200, seed=0):
    ug = np.unique(groups)
    if len(ug) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    members = {u: np.flatnonzero(groups == u) for u in ug}
    vals = []
    for _ in range(n_boot):
        ix = np.concatenate([members[u] for u in rng.choice(ug, len(ug))])
        v = fn(ix)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 5)), float(np.percentile(vals, 95))) if len(vals) >= 10 else (np.nan, np.nan)


def registration_sensitivity(scenes, shifts_px=(0, 0.5, 1, 2, 3, 5), metric="brier", n_dirs=8,
                             residual_px=None):
    """
    scenes: iterable of dict(p=(H, W) probability, label=(H, W) tri-state, group=str, residual_px=float optional)
    Returns (curve DataFrame[shift_px, metric, n], effect dict at the QC residual).
    """
    from sit_fuse.qc.registration import shift_image
    f = METRICS[metric]
    scenes = list(scenes)
    rows = []
    per_scene = {}
    for s_px in shifts_px:
        dirs = [(0.0, 0.0)] if s_px == 0 else [(s_px * np.sin(a), s_px * np.cos(a))
                                                for a in np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)]
        P, Y, G = [], [], []
        for i, sc in enumerate(scenes):
            for dy, dx in dirs:
                ps = shift_image(sc["p"], dy, dx) if s_px else np.asarray(sc["p"], float)
                p, y, _ = _known(ps.ravel(), np.asarray(sc["label"]).ravel())
                P.append(p)
                Y.append(y)
                G.append(np.full(len(p), i))
                per_scene.setdefault((i, s_px), []).append(f(p, y) if len(p) else np.nan)
        P, Y, G = np.concatenate(P), np.concatenate(Y), np.concatenate(G)
        rows.append(dict(shift_px=s_px, metric=metric, value=f(P, Y) if len(P) else np.nan, n=len(P)))
    curve = pd.DataFrame(rows)
    res = residual_px
    if res is None:
        r = [sc.get("residual_px") for sc in scenes if sc.get("residual_px") is not None]
        res = float(np.median(r)) if r else None
    eff = dict(source="registration", metric=metric, at_px=res)
    if res is not None and len(curve) > 1:
        v = np.interp(res, curve.shift_px, curve.value)
        eff["effect"] = float(v - curve.value.iloc[0])
        # scene-level bootstrap of the effect
        d = np.array([np.interp(res, list(shifts_px),
                                [np.nanmean(per_scene.get((i, s), [np.nan])) for s in shifts_px]) -
                      np.nanmean(per_scene.get((i, shifts_px[0]), [np.nan])) for i in range(len(scenes))])
        d = d[np.isfinite(d)]
        if len(d) >= 3:
            rng = np.random.default_rng(0)
            bs = [rng.choice(d, len(d)).mean() for _ in range(500)]
            eff["lo"], eff["hi"] = float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
    return curve, eff


def timing_sensitivity(df, p_col="p", label_col="label", group_col="group", dt_col="dt_minutes",
                       bins=(0, 5, 10, 20, 30, 60, 120), metric="brier"):
    f = METRICS[metric]
    d = df.copy()
    d["adt"] = d[dt_col].abs()
    d["dt_bin"] = pd.cut(d.adt, list(bins), include_lowest=True)
    rows = []
    for b, g in d.groupby("dt_bin", observed=True):
        p, y, m = _known(g[p_col].values, g[label_col].values)
        if len(p) == 0:
            continue
        gg = g[group_col].values[m]
        lo, hi = _boot(lambda ix: f(p[ix], y[ix]), gg)
        rows.append(dict(dt_bin=str(b), dt_hi=b.right, value=f(p, y), lo=lo, hi=hi, n=len(p),
                         n_groups=len(np.unique(gg))))
    curve = pd.DataFrame(rows)
    eff = dict(source="timing", metric=metric)
    if len(curve) >= 2:
        eff.update(effect=float(curve.value.iloc[-1] - curve.value.iloc[0]),
                   detail=f"{curve.dt_bin.iloc[0]} -> {curve.dt_bin.iloc[-1]}")
    return curve, eff


def reference_sensitivity(df, ref_label_cols: dict, p_col="p", group_col="group", metric="brier", shared=True):
    """ref_label_cols: {reference: label column}. shared=True restricts to pixels known in all references."""
    f = METRICS[metric]
    known = np.ones(len(df), bool)
    if shared:
        for c in ref_label_cols.values():
            known &= np.isin(df[c].values, (POS, NEG))
    rows = []
    for r, c in ref_label_cols.items():
        p, y, m = _known(df[p_col].values[known], df[c].values[known])
        if len(p) == 0:
            continue
        rows.append(dict(reference=r, value=f(p, y), n=len(p), base_rate=float(y.mean())))
    t = pd.DataFrame(rows)
    eff = dict(source="reference", metric=metric)
    if len(t) >= 2:
        eff.update(effect=float(t.value.max() - t.value.min()),
                   detail=f"{t.loc[t.value.idxmin(), 'reference']} .. {t.loc[t.value.idxmax(), 'reference']}")
        # agreement between references on shared known pixels (label disagreement bounds achievable skill)
        cols = list(ref_label_cols.values())
        if shared and known.sum():
            L = np.stack([(df[c].values[known] == POS) for c in cols], 1)
            eff["label_disagreement"] = float((L.min(1) != L.max(1)).mean())
    return t, eff


def model_sensitivity(df, member_cols: list[str], label_col="label", group_col="group", metric="brier",
                      ensemble_col=None):
    f = METRICS[metric]
    rows = []
    for c in member_cols:
        p, y, _ = _known(df[c].values, df[label_col].values)
        rows.append(dict(member=c, value=f(p, y) if len(p) else np.nan, n=len(p)))
    t = pd.DataFrame(rows)
    eff = dict(source="model", metric=metric)
    if len(t) >= 2:
        eff.update(effect=float(t.value.max() - t.value.min()), member_sd=float(t.value.std()))
        if ensemble_col and ensemble_col in df:
            p, y, _ = _known(df[ensemble_col].values, df[label_col].values)
            eff["ensemble_gain"] = float(t.value.mean() - f(p, y))
    return t, eff


def rank_limitations(effects: list[dict], dominant_frac=0.5):
    """Rank sources by effect; `dominant` = effects >= dominant_frac x largest (several can be dominant)."""
    t = pd.DataFrame([e for e in effects if e and np.isfinite(e.get("effect", np.nan))])
    if t.empty:
        return t
    t = t.sort_values("effect", ascending=False).reset_index(drop=True)
    top = t.effect.iloc[0]
    t["share_of_largest"] = t.effect / top if top > 0 else np.nan
    t["dominant"] = t.effect >= dominant_frac * top if top > 0 else False
    t["rank"] = np.arange(1, len(t) + 1)
    return t
