#!/usr/bin/env python3
"""Mixture-of-experts fusion judged on fires it never saw.

  python -m sit_fuse.fusion.heldout <config.yaml> [-n 8] [--grid-set fine]

Reads the stacks of `run_expert_fusion --stage align`. Every case in heldout.fit_cases is predicted by models fitted on
the other fit cases only; heldout.transfer_cases are predicted by models fitted on all fit cases. Scenes of fit_cases
must not have been used to train or calibrate the experts.

Differences from run_expert_fusion --stage sample|fit|apply
  * samples carry weight 1 / (fraction kept), so subsampled negatives do not bias the probabilities; each fire gets the
    same total weight (heldout.balance_cases)
  * each availability pattern (all experts, or only some of them) has its own recalibration and cutoff, chosen on
    predictions for training fires left out of the fit; cutoffs have no lower limit, so rare targets keep detections
  * every pixel of the held-out fire is predicted and scored, not a sample
  * single experts and simple rules get the same recalibration and cutoffs as the fitted models

heldout:
  grid_sets: {fine: [durkee_fine, line_fine], coarse: [...]}      # grids pooled in one fit
  case_sep: "__"                      # event name <case>__<day>; the day is the bootstrap unit
  fit_cases: [durkee_2024, line_2024, gifford_2025]
  transfer_cases: [la_2025]           # optional
  fit_references: [adp_v02, viirs]
  primary: {model: gated_log_pool, fit_reference: adp_v02, judge: viirs, against: [best_available, current]}
  second_judge: adp_v02               # the adopted model must not be worse here
  models: [gated_log_pool, gated_mixture, pattern_pool]
  current: {fine: <fusion_model_fine.json>, coarse: ...}           # optional: weights of the fusion in use
  context: [age_minutes, sza, own_sd] # vza has one value per fire, so it would only encode the fire
  platform_lon: {goes: -137.0, tempo: -91.0}      # fills vza / sza where the rasters have no such band
  pos_per_frame: 3000
  neg_per_frame: 3000
  balance_cases: true
  n_boot: 500

Outputs in <out_dir>/heldout: metrics.csv, metrics_by_day.csv, differences.csv, cutoffs.csv, gates.csv, verdict.json,
models/*.pkl (fit on all fit cases) and rasters/<grid>/<event>/<time>.tif for the primary model.
"""
import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
# imported here, before any thread starts: first imports inside the fitting threads can deadlock
import sklearn.model_selection  # noqa: F401 - used by experts.py
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from sit_fuse.evaluation.reference_eval import evaluate
from sit_fuse.fusion import align as A
from sit_fuse.fusion import run_expert_fusion as R
from sit_fuse.fusion.experts import baseline_predict, make_model, sigmoid
from sit_fuse.matchups.footprint import INVALID, NEG, POS

VERSION = "v5"   # must match complete_eval.VERSION in sitfuse-firesmoke

LOG = logging.getLogger("heldout")
CTX = ["age_minutes", "log_gsd_ratio", "own_sd", "qc_restricted", "geoloc_frac", "vza", "sza"]
GEO_RATIO = 6378.137 / 42164.0
MIN_POS, NBIN = 20, 1500


# ------------------------------------------------------------------ geometry
def geo_vza(lon, lat, sub_lon):
    """Viewing zenith angle (deg) from a geostationary platform (spherical Earth)."""
    c = np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(np.asarray(lon) - sub_lon))
    return np.rad2deg(np.arctan2(np.sqrt(np.clip(1 - c ** 2, 0, 1)), c - GEO_RATIO))


def solar_zenith(t, lon, lat):
    """Solar zenith angle (deg), NOAA low-accuracy formula."""
    h = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (t.day_of_year - 1 + (h - 12) / 24)
    eq = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                   - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.deg2rad((h * 60 + eq + 4 * np.asarray(lon)) / 4 - 180)
    la = np.deg2rad(lat)
    return np.rad2deg(np.arccos(np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1)))


def _lonlat(g):
    x = g.west + (np.arange(g.width) + 0.5) * g.res
    y = g.north - (np.arange(g.height) + 0.5) * g.res
    x, y = np.meshgrid(x, y)
    if str(g.crs).upper() in ("EPSG:4326", "OGC:CRS84"):
        return x, y
    from rasterio.warp import transform
    lo, la = transform(g.crs, "EPSG:4326", x.ravel(), y.ravel())
    return np.reshape(lo, x.shape), np.reshape(la, x.shape)


# ------------------------------------------------------------------ data
def load_frames(cfg, H, names, grids):
    """Pixels with at least one expert, all frames of the grids: dict of arrays + frame table."""
    root, sep = Path(cfg["out_dir"]) / "stacks", H.get("case_sep", "__")
    cases = [*H["fit_cases"], *(H.get("transfer_cases") or [])]
    lon0 = H.get("platform_lon") or {}
    keep = [CTX.index(c) for c in H.get("context", ["age_minutes", "sza", "own_sd"])]
    refs = list(cfg["references"])
    out, frames, off = {k: [] for k in ("M", "S", "X", "frame", "px", *(["wet"] if cfg.get("water_mask") else []), *refs)}, [], 0
    for gname in grids:
        g = A.Grid.from_cfg(cfg["grids"][gname])
        lon, lat = _lonlat(g)
        if "wet" in out:
            from rasterio.transform import from_origin
            from sit_fuse.train.sf_uq_utils import water_mask
            wet = water_mask({"crs": g.crs, "transform": from_origin(g.west, g.north, g.res, g.res),
                              "height": g.height, "width": g.width}, cfg["water_mask"])
        for f in sorted((root / gname).glob("*/*.npz")):
            case = f.parent.name.split(sep)[0]
            if case not in cases:
                continue
            try:
                M, S, X, lab, meta = A.load_stack(f)
            except Exception as ex:  # noqa: BLE001
                LOG.warning("skip unreadable stack %s: %s", f, ex)
                continue
            use = np.isfinite(M).any(0)
            if M.shape[1:] != g.shape or not use.any():
                continue
            t = pd.Timestamp(meta["time"])
            for e, n in enumerate(names):
                if n in lon0:
                    for k, v in (("vza", geo_vza(lon, lat, float(lon0[n]))), ("sza", solar_zenith(t, lon, lat))):
                        x = X[e, CTX.index(k)]
                        fill = ~np.isfinite(x) & np.isfinite(M[e])
                        x[fill] = v[fill]
            out["M"].append(M[:, use].T)
            out["S"].append(S[:, use].T)
            out["X"].append(X[:, keep][:, :, use].transpose(2, 0, 1))
            out["frame"].append(np.full(use.sum(), len(frames), np.int32))
            out["px"].append(np.flatnonzero(use).astype(np.int32))
            if "wet" in out:
                out["wet"].append(wet[use])
            for r in refs:
                out[r].append(lab[r][use] if r in lab else np.full(use.sum(), INVALID, np.uint8))
            frames.append({"grid": gname, "event": f.parent.name, "case": case, "time": t, "file": f.name})
            off += use.sum()
    if not frames:
        return None, None
    D = {k: np.concatenate(v) for k, v in out.items()}
    F = pd.DataFrame(frames)
    D["case"] = F.case.values[D["frame"]]
    D["day"] = F.event.values[D["frame"]]
    av = np.isfinite(D["M"])
    D["pattern"] = (av * (1 << np.arange(av.shape[1]))).sum(1).astype(np.int8)
    return D, F


def pattern_name(k, names):
    on = [n for i, n in enumerate(names) if k >> i & 1]
    return "all" if len(on) == len(names) else "+".join(on) + "_only"


def sample(D, ref, cases, H, seed):
    """Row numbers, labels, weights: up to pos_per_frame / neg_per_frame pixels per frame, weight 1 / kept fraction."""
    rng = np.random.default_rng(seed)
    y = D[ref]
    rows, w = [], []
    base = np.isin(D["case"], cases)
    for code, cap in ((POS, int(H.get("pos_per_frame", 3000))), (NEG, int(H.get("neg_per_frame", 3000)))):
        ix = np.flatnonzero(base & (y == code))
        ix = ix[np.argsort(D["frame"][ix], kind="stable")]
        fr = D["frame"][ix]
        for part in np.split(ix, np.flatnonzero(np.diff(fr)) + 1) if len(ix) else []:
            k = min(cap, len(part))
            rows.append(rng.choice(part, k, replace=False) if k < len(part) else part)
            w.append(np.full(k, len(part) / k))
    if not rows:
        return np.zeros(0, int), np.zeros(0), np.zeros(0)
    rows, w = np.concatenate(rows), np.concatenate(w)
    if H.get("balance_cases", True):
        for c in cases:
            m = D["case"][rows] == c
            if m.any():
                w[m] /= w[m].sum()
        w *= len(w) / w.sum()
    return rows, (y[rows] == POS).astype(float), w


# ------------------------------------------------------------------ models
class PatternPool:
    """One weighted log-linear pool per availability pattern (the form of fuse_multiscale_products.py)."""

    def fit(self, M, S, X, y, sample_weight=None):
        w = np.ones(len(y)) if sample_weight is None else sample_weight
        av = np.isfinite(M)
        z = np.nansum(M, 1) / np.maximum(av.sum(1), 1)
        lr = LogisticRegression(C=100.0, max_iter=500).fit(z[:, None], y, sample_weight=w / w.mean())
        self.any_ = float(lr.intercept_[0]), float(lr.coef_[0, 0])      # patterns with too few pixels: mean log-odds
        self.par_ = {}
        for a in np.unique(av, axis=0):
            m = (av == a).all(1)
            if a.any() and min(y[m].sum(), (1 - y[m]).sum()) >= MIN_POS:
                lr = LogisticRegression(C=100.0, max_iter=500).fit(M[m][:, a], y[m], sample_weight=w[m] / w[m].mean())
                self.par_[tuple(a)] = (float(lr.intercept_[0]), lr.coef_[0])
        return self

    def predict(self, M, S=None, X=None, return_all=False):
        av = np.isfinite(M)
        with np.errstate(all="ignore"):
            z = np.where(av.any(1), self.any_[0] + self.any_[1] * np.nansum(M, 1) / np.maximum(av.sum(1), 1), np.nan)
        W = av / np.maximum(av.sum(1, keepdims=True), 1)
        for a, (b, c) in self.par_.items():
            m = (av == np.array(a)).all(1)
            z[m] = b + M[m][:, np.array(a)] @ c
            wt = np.zeros(len(a))
            wt[np.array(a)] = np.abs(c) / max(np.abs(c).sum(), 1e-12)
            W[m] = wt
        p = sigmoid(z)
        return dict(p=p, weights_norm=W) if return_all else p


class Centred:
    """Log pool on each expert's log-odds minus its own mean: a missing expert is then no evidence, not evidence for a
    probability of 0.5, and one intercept (the base rate) fits every availability pattern."""

    def __init__(self, model):
        self.model = model

    def fit(self, M, S, X, y, sample_weight=None):
        w = np.where(np.isfinite(M), 1.0 if sample_weight is None else np.asarray(sample_weight)[:, None], 0.0)
        self.mu_ = (w * np.nan_to_num(M)).sum(0) / np.maximum(w.sum(0), 1e-12)
        self.model.fit(M - self.mu_, S, X, y, sample_weight=sample_weight)
        return self

    def predict(self, M, S=None, X=None, return_all=False):
        return self.model.predict(M - self.mu_, S, X, return_all=return_all)


class Rule:
    """Fixed rule: baseline_predict kind, or the saved weights of the fusion in use."""

    def __init__(self, kind, names, saved=None):
        self.kind, self.names, self.saved = kind, names, saved

    def fit(self, M, S, X, y, sample_weight=None):
        if self.kind == "best_available":
            sc = []
            for e in range(M.shape[1]):
                m = np.isfinite(M[:, e])
                sc.append(ap_weighted(M[m, e], y[m], sample_weight[m]) if m.any() else -1)
            self.order_ = list(np.argsort(-np.nan_to_num(np.array(sc), nan=-1)))
        return self

    def predict(self, M, S=None, X=None, return_all=False):
        if self.kind == "best_available":
            p = baseline_predict("best_single", M, S, self.order_)
        elif self.kind in self.names:
            p = sigmoid(M[:, self.names.index(self.kind)].astype(float))
        elif self.kind == "current":
            av, p = np.isfinite(M), np.full(len(M), np.nan)
            for k, v in self.saved.items():
                on = np.array([n in v["weights"] for n in self.names])
                m = (av == on).all(1)
                p[m] = sigmoid(v["bias"] + M[m][:, on] @ np.array([v["weights"][n] for n, o in zip(self.names, on) if o]))
        else:
            p = baseline_predict(self.kind, M, S)
        return dict(p=p, weights_norm=None) if return_all else p


def ap_weighted(s, y, w):
    return average_precision_score(y, s, sample_weight=w) if 0 < y.sum() < len(y) else np.nan


# tiny probabilities (rare targets) must not be clipped, so the recalibration works on log-odds with a low floor
def lo(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _platt(z, y, w):
    sd = z.std() or 1.0
    lr = LogisticRegression(C=1e4, max_iter=500).fit(((z - z.mean()) / sd)[:, None], y, sample_weight=w / w.mean())
    b = float(lr.coef_[0, 0]) / sd
    return (float(lr.intercept_[0]) - b * z.mean(), b) if b > 0 else None


def _cutoff(p, y, w):
    """Probability with the highest weighted F1; no lower limit."""
    o = np.argsort(-p)
    ps, tp, n = p[o], np.cumsum((y * w)[o]), np.cumsum(w[o])
    last = np.r_[np.diff(ps) != 0, True]
    f1 = 2 * tp / (n + (y * w).sum())
    f1 = np.where(last, f1, -1)
    i = int(np.argmax(f1))
    nxt = ps[i + 1] if i + 1 < len(ps) else ps[i]
    return float((ps[i] + nxt) / 2 if nxt < ps[i] else ps[i]), float(f1[i])


def calibrate(p, y, w, pattern):
    """{pattern: (intercept, slope, cutoff, F1)}; a pattern with too few pixels of a class uses the pooled values."""
    ok = np.isfinite(p)
    p, y, w, pattern = p[ok], y[ok], w[ok], pattern[ok]
    if min(y.sum(), (1 - y).sum()) < MIN_POS:
        return None
    z = lo(p)

    def one(m):
        ab = _platt(z[m], y[m], w[m]) or (0.0, 1.0)
        return (*ab, *_cutoff(sigmoid(ab[0] + ab[1] * z[m]), y[m], w[m]))
    C = {-1: one(np.ones(len(y), bool))}
    for k in np.unique(pattern):
        m = pattern == k
        if min(y[m].sum(), (1 - y[m]).sum()) >= MIN_POS:
            C[int(k)] = one(m)
    return C


def apply_cal(p, pattern, C):
    q_, hit = np.full(len(p), np.nan), np.zeros(len(p), bool)
    for k in np.unique(pattern):
        a, b, cut, _ = C.get(int(k), C[-1])
        m = pattern == k
        q_[m] = sigmoid(a + b * lo(p[m]))
        hit[m] = q_[m] >= cut
    q_[~np.isfinite(p)] = np.nan
    return q_, hit & np.isfinite(p)


def build(kind, names, specs, saved, l2):
    if kind == "pattern_pool":
        return PatternPool()
    if kind in ("best_available", "current", "mean_logit", "noisy_or", "max", "inverse_variance", *names):
        return Rule(kind, names, saved)
    if kind == "gated_mixture":                       # averages probabilities: nothing to centre
        return make_model(kind, specs, l2=l2["l2"])
    return Centred(make_model(kind, specs, **l2))


def penalties(y, w):
    """Ridge penalties scaled by the entropy of the base rate: the mean log-loss of a rare target is far smaller than
    that of a balanced one, and a fixed penalty would keep every gate weight at its prior."""
    r = np.clip((y * w).sum() / w.sum(), 1e-9, 1 - 1e-9)
    h = -(r * np.log(r) + (1 - r) * np.log(1 - r)) / np.log(2)
    return {"l2": 1e-3 * h, "l2_a": 1e-4 * h}


def fit_one(kind, D, ref, train, H, names, specs, saved, seed):
    """Model on all training cases; recalibration and cutoffs on training cases (or days) left out of an inner fit."""
    rows, y, w = sample(D, ref, train, H, seed)
    if min(y.sum(), (1 - y).sum()) < MIN_POS:
        return None
    M, S, X = D["M"][rows].astype(float), D["S"][rows].astype(float), D["X"][rows].astype(float)
    if kind in names and not np.isfinite(M[:, names.index(kind)]).any():
        return None
    grp = D["case"][rows]
    usable = [c for c in np.unique(grp) if min(y[grp == c].sum(), (1 - y[grp == c]).sum()) >= MIN_POS]
    if len(usable) < 2:                               # one usable fire: leave days out instead
        day = pd.factorize(D["day"][rows])[0]
        grp = day % min(4, day.max() + 1)
    p, l2 = np.full(len(y), np.nan), penalties(y, w)
    for g in np.unique(grp):
        te = grp == g
        tr = ~te
        if min(y[tr].sum(), (1 - y[tr]).sum()) < MIN_POS:
            continue
        p[te] = build(kind, names, specs, saved, l2).fit(M[tr], S[tr], X[tr], y[tr], sample_weight=w[tr]) \
            .predict(M[te], S[te], X[te])
    C = calibrate(p, y, w, D["pattern"][rows])
    if C is None:
        return None
    return build(kind, names, specs, saved, l2).fit(M, S, X, y, sample_weight=w), C


# ------------------------------------------------------------------ scores
def _hist(p, y, day, days, edges):
    b = np.clip(np.searchsorted(edges, p, side="right"), 0, len(edges))
    n = len(edges) + 1
    H1, H0 = np.zeros((len(days), n)), np.zeros((len(days), n))
    np.add.at(H1, (day[y], b[y]), 1)
    np.add.at(H0, (day[~y], b[~y]), 1)
    return H1, H0


def _ap(h1, h0):
    tp, fp = np.cumsum(h1[..., ::-1], -1), np.cumsum(h0[..., ::-1], -1)
    with np.errstate(all="ignore"):
        prec = np.nan_to_num(tp / (tp + fp))
        rec = tp / tp[..., -1:]
    return (np.diff(rec, axis=-1, prepend=0) * prec).sum(-1)


def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), np.nan)


def day_stats(p, hit, lab, day):
    """Per-day positive / negative score histograms and contingency counts of one method on one fire."""
    k = np.isin(lab, (POS, NEG)) & np.isfinite(p)
    if not k.any():
        return None
    p, hit, y = p[k], hit[k], lab[k] == POS
    days, d = np.unique(day[k], return_inverse=True)
    if not y.any() or y.all():
        return None
    edges = np.unique(np.quantile(np.r_[p[y], p[~y][:: max(1, (~y).sum() // 200000)]], np.linspace(0, 1, NBIN)))
    H1, H0 = _hist(p, y, d, days, edges)
    c = np.stack([np.bincount(d, m, len(days)) for m in (y & hit, ~y & hit, y & ~hit)], 1)
    return {"days": days, "H1": H1, "H0": H0, "c": c}


def boot_diff(a, b, rng, n):
    """Paired day bootstrap of (a - b): PR-AUC and F1 draws, plus the point differences."""
    days = np.intersect1d(a["days"], b["days"])
    ia, ib = np.searchsorted(a["days"], days), np.searchsorted(b["days"], days)
    W = np.vstack([np.ones(len(days)), rng.multinomial(len(days), np.full(len(days), 1 / len(days)), n)])
    out = []
    for s, i in ((a, ia), (b, ib)):
        c = W @ s["c"][i]
        out.append((_ap(W @ s["H1"][i], W @ s["H0"][i]), _f1(*c.T)))
    return out[0][0] - out[1][0], out[0][1] - out[1][1], len(days)


def score(p, hit, lab):
    m = evaluate(p, lab, n_boot=0)
    k = np.isin(lab, (POS, NEG)) & np.isfinite(p)
    y, h = lab[k] == POS, hit[k]
    tp, fp, fn = (y & h).sum(), (~y & h).sum(), (y & ~h).sum()
    r = {c: m.get(c) for c in ("auprc", "auroc", "brier", "ece")}
    r.update(f1=float(_f1(tp, fp, fn)), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
             area_ratio=(tp + fp) / max(tp + fn, 1), n=int(k.sum()), n_pos=int(y.sum()))
    return r


# ------------------------------------------------------------------ run
def run_set(cfg, H, gs, grids, n_jobs, out):
    specs = R.experts_of(cfg)
    names = [s.name for s in specs]
    D, F = load_frames(cfg, H, names, grids)
    if D is None:
        LOG.warning("%s: no stacks", gs)
        return None
    refs = list(cfg["references"])
    pats = {int(k): pattern_name(int(k), names) for k in np.unique(D["pattern"])}
    print(f"{gs}: {len(F)} frames, {len(D['frame']):,} pixels; " +
          ", ".join(f"{c}={n}" for c, n in F.case.value_counts().items()), flush=True)
    for r in refs:
        n = {c: tuple(int(((D["case"] == c) & (D[r] == v)).sum()) for v in (POS, NEG)) for c in F.case.unique()}
        print(f"  {r} positive / negative pixels: " + ", ".join(f"{c}={a:,}/{b:,}" for c, (a, b) in n.items()), flush=True)
        if not any(a for a, _ in n.values()):
            LOG.warning("%s: reference %s has no positive pixels on any case", gs, r)
    cur = (H.get("current") or {}).get(gs)
    saved = None
    if cur and os.path.exists(cur):
        saved = json.loads(Path(cur).read_text())["log_linear_pool"]
    elif cur:
        LOG.warning("%s: %s not found; the fusion in use is not compared", gs, cur)
    kinds = [*names, "best_available", *H.get("rules", ["mean_logit", "noisy_or"]), *(["current"] if saved else []),
             *H.get("models", ["gated_log_pool", "gated_mixture", "pattern_pool"])]
    P = H["primary"]
    have = set(np.unique(D["case"]))
    fit_cases = [c for c in H["fit_cases"] if c in have]
    lost = set(H["fit_cases"]) - have
    if lost:
        LOG.warning("%s: no stacks for %s", gs, sorted(lost))
    folds = {c: [x for x in fit_cases if x != c] for c in fit_cases if len(fit_cases) > 1}
    folds.update({c: fit_cases for c in H.get("transfer_cases") or [] if c in have})
    folds["(all)"] = fit_cases
    jobs = [(fr, tgt, kind) for fr in H["fit_references"] for tgt in folds for kind in kinds]
    got = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(fit_one)(k, D, fr, folds[t], H, names, specs, saved, int(H.get("seed", 0))) for fr, t, k in jobs)
    fits = dict(zip(jobs, got))
    met, byday, cuts, gates, stats = [], [], [], [], {}
    for (fr, tgt, kind), fc in fits.items():
        base = {"grid_set": gs, "fit_reference": fr, "case": tgt, "method": kind}
        if fc is None:
            if tgt != "(all)":
                LOG.warning("%s: not fitted (too few reference pixels)", base)
            continue
        mdl, C = fc
        cuts += [dict(base, pattern=pats.get(k, "(pooled)"), intercept=v[0], slope=v[1], cutoff=v[2], f1_training=v[3])
                 for k, v in C.items()]
        if tgt == "(all)":
            (out / "models").mkdir(parents=True, exist_ok=True)
            with open(out / "models" / f"{gs}_{fr}_{kind}.pkl", "wb") as fh:
                pickle.dump({"model": mdl, "calibration": C, "experts": names, "patterns": pats,
                             "context": H.get("context"), "fit_cases": fit_cases}, fh)
            continue
        ix = np.flatnonzero(D["case"] == tgt)
        r = mdl.predict(D["M"][ix].astype(float), D["S"][ix].astype(float), D["X"][ix].astype(float), return_all=True)
        p, hit = apply_cal(r["p"], D["pattern"][ix], C)
        if "wet" in D:                      # every method gets the same mask, after its own fit and calibration
            w = D["wet"][ix] & np.isfinite(p)
            p, hit = np.where(w, 0.0, p), hit & ~w
        pat, day = D["pattern"][ix], D["day"][ix]
        for jr in refs:
            lab = D[jr][ix]
            if not (lab == POS).any():
                continue
            for pn, m in [("any", np.ones(len(ix), bool)), *((pats[k], pat == k) for k in pats)]:
                if ((lab == POS) & m & np.isfinite(p)).any():
                    met.append(dict(base, reference=jr, pattern=pn, **score(p[m], hit[m], lab[m])))
                    stats[(fr, tgt, kind, jr, pn)] = day_stats(p[m], hit[m], lab[m], day[m])
            for d in np.unique(day):
                m = day == d
                if ((lab == POS) & m & np.isfinite(p)).any():
                    byday.append(dict(base, reference=jr, day=d, **score(p[m], hit[m], lab[m])))
        W = r.get("weights_norm")
        if W is not None:
            for k in pats:
                if (pat == k).any():
                    gates += [dict(base, pattern=pats[k], expert=n, mean_weight=float(W[pat == k, e].mean()))
                              for e, n in enumerate(names)]
        if kind == P["model"] and fr == P["fit_reference"]:
            write_rasters(cfg, D, F, ix, p, hit, W, names, out)
    dif = differences(stats, fits, H, refs, kinds, gs)
    return met, byday, cuts, gates, dif


def differences(stats, fits, H, refs, kinds, gs):
    """Paired differences on held-out fires: per fire, and the mean over the fit fires."""
    rows, against = [], H["primary"].get("against", ["best_available", "current"])
    n = int(H.get("n_boot", 500))
    for fr in H["fit_references"]:
        for jr in refs:
            for pn in sorted({k[4] for k in stats}):
                for kind in kinds:
                    for b in against:
                        if kind == b:
                            continue
                        acc = []
                        for tgt in dict.fromkeys(k[1] for k in fits if k[1] != "(all)"):
                            s, t = stats.get((fr, tgt, kind, jr, pn)), stats.get((fr, tgt, b, jr, pn))
                            if s is None or t is None:
                                continue
                            dap, df1, nd = boot_diff(s, t, np.random.default_rng(7), n)
                            row = dict(grid_set=gs, fit_reference=fr, reference=jr, pattern=pn, method=kind, against=b)
                            rows.append(dict(row, case=tgt, n_days=nd, **_ci("auprc", dap), **_ci("f1", df1)))
                            if tgt in H["fit_cases"]:
                                acc.append((dap, df1, nd))
                        if acc:
                            dap, df1 = (np.nanmean([a[i] for a in acc], 0) for i in (0, 1))
                            rows.append(dict(row, case="(mean of held-out fires)", n_days=sum(a[2] for a in acc),
                                             n_better=sum(a[0][0] > 0 for a in acc), n_cases=len(acc),
                                             **_ci("auprc", dap), **_ci("f1", df1)))
    return rows


def _ci(k, d):
    b = d[1:][np.isfinite(d[1:])]
    q = np.percentile(b, [5, 95]) if len(b) >= 10 else (np.nan, np.nan)
    return {f"d_{k}": float(d[0]), f"d_{k}_lo": float(q[0]), f"d_{k}_hi": float(q[1])}


def write_rasters(cfg, D, F, ix, p, hit, W, names, out):
    import rasterio
    fr = D["frame"][ix]
    desc = ["p_1", "discrete", "availability"] + ([f"weight_{n}" for n in names] if W is not None else [])
    for f in np.unique(fr):
        m = fr == f
        r = F.iloc[f]
        g = A.Grid.from_cfg(cfg["grids"][r.grid])
        a = np.full((len(desc), g.height * g.width), -9999.0, np.float32)
        px = D["px"][ix][m]
        a[0, px], a[1, px], a[2, px] = p[m], hit[m], D["pattern"][ix][m]
        if W is not None:
            a[3:, px] = W[m].T
        a[~np.isfinite(a)] = -9999.0
        path = out / "rasters" / r.grid / r.event / r.file.replace(".npz", ".tif")
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", height=g.height, width=g.width, count=len(desc), dtype="float32",
                           crs=g.crs, transform=g.transform, nodata=-9999.0, compress="deflate", predictor=3) as s:
            s.write(a.reshape(len(desc), g.height, g.width))
            s.descriptions = desc
            s.update_tags(scene_time=str(r.time), held_out_case=r.case)


def verdict(dif, H):
    """Adoption rule fixed in the config before the results: see heldout.primary / second_judge."""
    P = H["primary"]
    out = {"rule": "mean PR-AUC gain over the held-out fires with a 90% interval above 0, a gain in most fires, and no "
                   "loss with the second reference (interval not below 0)", "primary": P, "grid_sets": {}}
    if dif.empty:
        return dict(out, note="no comparison was possible")
    q = dif[(dif["case"] == "(mean of held-out fires)") & (dif.method == P["model"]) & (dif.pattern == "any") &
            (dif.fit_reference == P["fit_reference"])]
    for gs, g in q.groupby("grid_set"):
        t, ok = {}, True
        for b in P.get("against", ["best_available", "current"]):
            a = g[(g.against == b) & (g.reference == P["judge"])]
            s = g[(g.against == b) & (g.reference == H.get("second_judge"))]
            good = len(a) == 1 and a.d_auprc_lo.iloc[0] > 0 and a.n_better.iloc[0] * 2 > a.n_cases.iloc[0]
            safe = not len(s) or not s.d_auprc_hi.iloc[0] < 0
            t[b] = {"gain": bool(good), "second_reference_ok": bool(safe),
                    **({k: float(a[k].iloc[0]) for k in ("d_auprc", "d_auprc_lo", "d_auprc_hi", "d_f1")} if len(a) else {})}
            ok &= bool(good and safe)
        out["grid_sets"][gs] = {"adopt": bool(ok), "against": t}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("-n", type=int, default=4, help="parallel fits")
    ap.add_argument("--grid-set", default=None)
    ap.add_argument("--water-mask", type=float, default=None, metavar="FRACTION",
                    help="fire only: cells with at least this water share are scored as no fire (e.g. 0.5)")
    ap.add_argument("--shore-km", type=float, default=0.0, help="with --water-mask: keep water this close to land")
    ap.add_argument("--out-name", default="heldout", help="folder under out_dir for the scores")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = R.load_cfg(a.config)
    H = cfg["heldout"]
    if a.water_mask is not None:
        if cfg.get("target") == "smoke":
            sys.exit("--water-mask is for fire; smoke is real over water")
        cfg["water_mask"] = {"min_water_fraction": a.water_mask, "shore_km": a.shore_km}
    out = Path(cfg["out_dir"]) / a.out_name
    out.mkdir(parents=True, exist_ok=True)
    T = {k: [] for k in ("metrics", "metrics_by_day", "cutoffs", "gates", "differences")}
    for gs, grids in H["grid_sets"].items():
        if a.grid_set in (None, gs):
            for k, v in zip(T, run_set(cfg, H, gs, grids, a.n, out) or [[]] * 5):
                T[k] += v
    T = {k: pd.DataFrame(v) for k, v in T.items()}
    if T["metrics"].empty:
        sys.exit("heldout: nothing could be scored (no stacks, or too few reference pixels)")
    for k, v in T.items():
        v.to_csv(out / f"{k}.csv", index=False)
    v = verdict(T["differences"], H)
    (out / "verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
