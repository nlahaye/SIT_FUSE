"""
Target-only recalibration of a transferred probabilistic product.

The source model, clusters and thresholds stay frozen; a monotone map g(p) is fitted on target calibration pixels
(an independent reference, calibration split only, never the test split) and applied to p_1 and to the ensemble
quantile bands (a monotone map keeps the quantiles ordered):

    temperature   g(p) = sigmoid(logit(p) / T)              1 parameter
    platt         g(p) = sigmoid(a * logit(p) + b)          2 parameters (default)
    isotonic      piecewise-constant non-decreasing fit     (needs many calibration pixels; scikit-learn)

Only the fit is target-specific, so the transferred expert keeps the source model's ranking (ROC / PR) and only its
probability scale changes. Positives are usually rare; class weights are not used, so the fitted scale matches the
target base rate seen in the calibration reference.
"""
from __future__ import annotations

import json
import os

import numpy as np

EPS = 1e-6
P_BANDS = ("p_1", "ensemble_p1_q05", "ensemble_p1_q95", "ensemble_p1_mean", "p1_q05", "p1_q95")


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _nll(z, y, w):
    q = 1 / (1 + np.exp(-z))
    q = np.clip(q, EPS, 1 - EPS)
    return float(-np.sum(w * (y * np.log(q) + (1 - y) * np.log(1 - q))) / max(w.sum(), 1e-12))


def fit(p, y, method="platt", weights=None, min_n=200, min_pos=20) -> dict:
    """-> {method, params, n, n_pos, nll_before, nll_after} or {method: identity, reason} if too few pixels."""
    p, y = np.asarray(p, float).ravel(), np.asarray(y, float).ravel()
    k = np.isfinite(p) & np.isfinite(y)
    p, y = p[k], y[k]
    w = np.ones_like(p) if weights is None else np.asarray(weights, float).ravel()[k]
    n, npos = int(len(p)), int(y.sum())
    if n < min_n or npos < min_pos or npos == n:
        return dict(method="identity", params={}, n=n, n_pos=npos,
                    reason=f"too few calibration pixels (n={n}, pos={npos}; need {min_n} / {min_pos})")
    x = _logit(p)
    before = _nll(x, y, w)
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression
        ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y, sample_weight=w)
        xs = np.unique(np.quantile(p, np.linspace(0, 1, 201)))
        ys = ir.predict(xs)
        after = _nll(_logit(ir.predict(p)), y, w)
        return dict(method="isotonic", params=dict(x=xs.tolist(), y=ys.tolist()), n=n, n_pos=npos,
                    nll_before=before, nll_after=after)
    from scipy.optimize import minimize
    if method == "temperature":
        r = minimize(lambda t: _nll(x / np.exp(t[0]), y, w), [0.0], method="Nelder-Mead")
        params = dict(T=float(np.exp(r.x[0])))
        after = _nll(x / params["T"], y, w)
    elif method == "platt":
        r = minimize(lambda ab: _nll(ab[0] * x + ab[1], y, w), [1.0, 0.0], method="Nelder-Mead")
        params = dict(a=float(r.x[0]), b=float(r.x[1]))
        if params["a"] <= 0:                     # a non-increasing map would flip the ranking: refuse it
            return dict(method="identity", params={}, n=n, n_pos=npos, nll_before=before,
                        reason="Platt slope <= 0 (no positive association on the calibration pixels)")
        after = _nll(params["a"] * x + params["b"], y, w)
    else:
        raise ValueError(f"unknown recalibration method {method!r}")
    return dict(method=method, params=params, n=n, n_pos=npos, nll_before=before, nll_after=after)


def apply(p, cal: dict):
    p = np.asarray(p, float)
    m = cal.get("method", "identity")
    if m == "identity":
        return p
    out = np.full_like(p, np.nan)
    k = np.isfinite(p)
    if m == "temperature":
        out[k] = 1 / (1 + np.exp(-_logit(p[k]) / cal["params"]["T"]))
    elif m == "platt":
        out[k] = 1 / (1 + np.exp(-(cal["params"]["a"] * _logit(p[k]) + cal["params"]["b"])))
    elif m == "isotonic":
        out[k] = np.interp(p[k], cal["params"]["x"], cal["params"]["y"])
    else:
        raise ValueError(m)
    return out


def apply_raster(src_path, dst_path, cal: dict, bands=P_BANDS, extra_tags=None, overwrite=False) -> str:
    """Copy a geo raster, mapping the probability bands (by description) through the calibration."""
    import rasterio
    if os.path.exists(dst_path) and not overwrite:
        return "exists"
    os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
    with rasterio.open(src_path) as s:
        prof, desc, tags = s.profile.copy(), list(s.descriptions), s.tags()
        a = s.read()
        nd = s.nodata
    for i, d in enumerate(desc):
        if d in bands:
            x = a[i].astype(float)
            bad = ~np.isfinite(x) | ((x == nd) if nd is not None else False)
            y = apply(np.where(bad, np.nan, x), cal)
            a[i] = np.where(bad, a[i], y).astype(a.dtype)
    tmp = dst_path + ".part"
    with rasterio.open(tmp, "w", **prof) as d:
        d.write(a)
        for i, nm in enumerate(desc):
            if nm:
                d.set_band_description(i + 1, nm)
        new = dict(recalibration=json.dumps({k: v for k, v in cal.items() if k != "params"} |
                                            {"params": cal.get("params", {})})[:20000]) | dict(extra_tags or {})
        d.update_tags(**({k: v for k, v in tags.items() if k not in new} | new))
    os.replace(tmp, dst_path)
    return "ok"
