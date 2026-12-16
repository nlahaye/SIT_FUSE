"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Evaluation metrics for tracked objects.

Overlap and boundary-distance definitions are the same as fire_spread_compare's case_report_metrics
(overlap_scores, boundary, directed_distances_km, distance_summary), so tracked fire fronts and spread simulations
are scored on the same scale. Grids are described by pixel sizes dx_m, dy_m.

Also: growth fronts and front-normal spread rates, track continuity, probabilistic calibration (Brier, reliability,
ECE), point agreement within uncertainty (aircraft smoke age, etc.) and paired bootstrap differences.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt


def _safe_div(a, b):
    return float(a) / float(b) if b else float("nan")


def overlap_scores(sim, obs, px_km2, prefix=""):
    sim = np.asarray(sim).astype(bool)
    obs = np.asarray(obs).astype(bool)
    tp = int(np.sum(sim & obs))
    fp = int(np.sum(sim & ~obs))
    fn = int(np.sum(~sim & obs))
    s_area, o_area = (tp + fp) * px_km2, (tp + fn) * px_km2
    d = {"iou": _safe_div(tp, tp + fp + fn), "dice": _safe_div(2 * tp, 2 * tp + fp + fn),
         "precision": _safe_div(tp, tp + fp), "recall": _safe_div(tp, tp + fn), "sim_area_km2": s_area,
         "obs_area_km2": o_area, "overlap_area_km2": tp * px_km2, "overpred_area_km2": fp * px_km2,
         "underpred_area_km2": fn * px_km2, "area_ratio": _safe_div(s_area, o_area),
         "area_bias_pct": 100.0 * (s_area - o_area) / o_area if o_area else float("nan")}
    return {f"{prefix}{k}": v for k, v in d.items()}


def boundary(mask):
    mask = np.asarray(mask).astype(bool)
    return mask & ~binary_erosion(mask, iterations=1, border_value=0)


def directed_distances_km(a_pix, b_pix, dx_m, dy_m):
    """Distance (km) from every True pixel of a_pix to the nearest True pixel of b_pix."""
    a_pix, b_pix = np.asarray(a_pix, bool), np.asarray(b_pix, bool)
    if not a_pix.any() or not b_pix.any():
        return np.array([])
    edt = distance_transform_edt(~b_pix, sampling=(dy_m, dx_m))
    return edt[a_pix] / 1000.0


def distance_summary(obs_pix, sim_pix, dx_m, dy_m, prefix="", tol_km=0.5):
    o2s = directed_distances_km(obs_pix, sim_pix, dx_m, dy_m)
    s2o = directed_distances_km(sim_pix, obs_pix, dx_m, dy_m)
    nan = float("nan")
    return {
        f"{prefix}obs_to_sim_mean_km": float(o2s.mean()) if o2s.size else nan,
        f"{prefix}obs_to_sim_median_km": float(np.median(o2s)) if o2s.size else nan,
        f"{prefix}obs_to_sim_p90_km": float(np.percentile(o2s, 90)) if o2s.size else nan,
        f"{prefix}sim_to_obs_mean_km": float(s2o.mean()) if s2o.size else nan,
        f"{prefix}sim_to_obs_p90_km": float(np.percentile(s2o, 90)) if s2o.size else nan,
        f"{prefix}mean_sym_km": float(0.5 * (o2s.mean() + s2o.mean())) if o2s.size and s2o.size else nan,
        f"{prefix}hausdorff_km": float(max(o2s.max(), s2o.max())) if o2s.size and s2o.size else nan,
        f"{prefix}obs_within_tol_frac": float(np.mean(o2s <= tol_km)) if o2s.size else nan,
        f"{prefix}sim_within_tol_frac": float(np.mean(s2o <= tol_km)) if s2o.size else nan,
    }


def front_length_km(front_pix, dx_m, dy_m):
    return float(np.asarray(front_pix).sum()) * 0.5 * (dx_m + dy_m) / 1000.0


# ------------------------------------------------------------------------------------------------- growth fronts
def growth_front(now, prev):
    """Active front: boundary pixels of `now` adjacent to newly burned area (now & ~prev)."""
    now, prev = np.asarray(now, bool), np.asarray(prev, bool)
    new = now & ~prev
    if not new.any():
        return np.zeros_like(now)
    return boundary(now) & binary_dilation(new, iterations=1)


def spread_rate(now, prev, dt_s, dx_m, dy_m):
    """Front-normal spread: distance (m) of each active-front pixel of `now` to the previous perimeter / dt.

    -> dict(mean_mps, median_mps, p90_mps, n_front, front_km)
    """
    f = growth_front(now, prev)
    nan = float("nan")
    if not f.any() or not np.asarray(prev, bool).any() or dt_s <= 0:
        return dict(mean_mps=nan, median_mps=nan, p90_mps=nan, n_front=int(f.sum()),
                    front_km=front_length_km(f, dx_m, dy_m))
    d = directed_distances_km(f, boundary(prev), dx_m, dy_m) * 1000.0 / dt_s
    return dict(mean_mps=float(d.mean()), median_mps=float(np.median(d)), p90_mps=float(np.percentile(d, 90)),
                n_front=int(f.sum()), front_km=front_length_km(f, dx_m, dy_m))


# ------------------------------------------------------------------------------------------------- continuity
def continuity(tracks, events=None, ref_ids=None):
    """Track continuity.

    Intrinsic (always): n_tracks, mean/median track duration (min), fraction of tracks lasting >= 3 steps, births
    and deaths per hour, merge/split counts. With ref_ids (Series aligned to tracks rows giving the reference object
    id, e.g. a known fire/plume name): fragments per reference object (number of distinct track ids) and id
    switches (changes of track id along a reference object's time series).
    """
    out = {}
    if tracks is None or len(tracks) == 0:
        return dict(n_tracks=0)
    t = tracks[tracks.state == "active"].copy()
    t["time"] = pd.to_datetime(t.time, utc=True)
    g = t.groupby("track_id").time
    dur = (g.max() - g.min()).dt.total_seconds() / 60
    steps = g.size()
    span_h = max((t.time.max() - t.time.min()).total_seconds() / 3600, 1e-9)
    out.update(n_tracks=int(len(dur)), mean_duration_min=float(dur.mean()), median_duration_min=float(dur.median()),
               frac_ge3_steps=float((steps >= 3).mean()))
    if events is not None and len(events):
        ev = events.event.value_counts()
        out.update(births_per_h=float(ev.get("birth", 0) / span_h), deaths_per_h=float(ev.get("death", 0) / span_h),
                   n_merge=int(ev.get("merge", 0)), n_split=int(ev.get("split", 0)),
                   n_unobserved=int(ev.get("unobserved", 0)), n_reappear=int(ev.get("reappear", 0)))
    if ref_ids is not None:
        r = t.assign(ref=pd.Series(ref_ids, index=tracks.index).loc[t.index]).dropna(subset=["ref"])
        frag, sw = [], 0
        for _, gg in r.sort_values("time").groupby("ref"):
            frag.append(gg.track_id.nunique())
            sw += int((gg.track_id.diff().fillna(0) != 0).sum())
        out.update(fragments_per_ref=float(np.mean(frag)) if frag else float("nan"), id_switches=int(sw))
    return out


# ------------------------------------------------------------------------------------------------- calibration
def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    return float(np.mean((p[ok] - y[ok]) ** 2)) if ok.any() else float("nan")


def reliability(p, y, n_bins=10):
    """-> (table with bin, p_mean, y_mean, n), ECE."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    if p.size == 0:
        return pd.DataFrame(columns=["bin", "p_mean", "y_mean", "n"]), float("nan")
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame(dict(bin=b, p=p, y=y)).groupby("bin").agg(p_mean=("p", "mean"), y_mean=("y", "mean"),
                                                                n=("p", "size")).reset_index()
    ece = float(np.sum(df.n * np.abs(df.p_mean - df.y_mean)) / df.n.sum())
    return df, ece


def point_agreement(pred, pred_sd, obs, obs_sd=None, k=2.0):
    """Fraction of points where |pred - obs| <= k * sqrt(pred_sd^2 + obs_sd^2); plus bias and MAE."""
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    s = np.asarray(pred_sd, float) ** 2 + (np.asarray(obs_sd, float) ** 2 if obs_sd is not None else 0.0)
    ok = np.isfinite(pred) & np.isfinite(obs) & np.isfinite(s)
    if not ok.any():
        return dict(n=0, frac_within=float("nan"), bias=float("nan"), mae=float("nan"))
    d = pred[ok] - obs[ok]
    return dict(n=int(ok.sum()), frac_within=float(np.mean(np.abs(d) <= k * np.sqrt(s[ok]))),
                bias=float(d.mean()), mae=float(np.abs(d).mean()))


def paired_bootstrap(a, b, n_boot=1000, seed=0, groups=None, higher_is_better=True):
    """Paired difference mean(a - b) with a bootstrap CI (resampling groups if given).

    -> dict(diff, lo, hi, p_better) where p_better is the bootstrap probability that a beats b.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size == 0:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), p_better=float("nan"), n=0)
    d = a - b if higher_is_better else b - a
    rng = np.random.default_rng(seed)
    if groups is not None:
        g = np.asarray(groups)[ok]
        ug = np.unique(g)
        idx = [np.flatnonzero(g == u) for u in ug]
        bs = np.array([d[np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])].mean()
                       for _ in range(n_boot)])
    else:
        bs = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)])
    return dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_better=float(np.mean(bs > 0)), n=int(d.size))


def km_per_degree(lat):
    return 111.32 * math.cos(math.radians(lat)), 110.57
