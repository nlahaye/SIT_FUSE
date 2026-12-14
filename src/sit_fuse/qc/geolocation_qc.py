"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Geolocation QC (Gate B), separate from measurement QC.

nav_sanity(lat, lon)                 per-scene navigation checks on swath geolocation arrays: non-finite fraction,
                                     along/cross-track spacing (median, robust spread), jumps (spacing > k x median),
                                     fold-overs (sign changes of the along-track bearing / negative Jacobian),
                                     aircraft turns (heading change along track) -> restricted scan lines
resample_to_grid(...)                swath values -> reference grid (nearest neighbour within max_dist via cKDTree)
run_geolocation_qc(img, ref, ...)    tile offsets of the instrument image (on the reference grid) against an
                                     independent reference image over stable surface features (roads, shorelines,
                                     field edges; smoke / fire / cloud / water masked out), robust translation and
                                     affine fits, residuals on withheld tiles, metres and fraction of the analysis
                                     footprint -> accepted / restricted / rejected plus the coarsest analysis scale
                                     the residual supports (`usable_scale_m`)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sit_fuse.qc import registration as R
from sit_fuse.qc.status import ACCEPTED, REJECTED, RESTRICTED

EARTH_R = 6371008.8


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _bearing(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x))


@dataclass
class GeolocationRules:
    max_nonfinite_frac: float = 0.05
    jump_factor: float = 3.0              # spacing > factor x median spacing is a jump
    max_jump_frac: float = 0.01
    max_turn_deg_per_line: float = 1.0    # heading change between lines above this -> turn (restricted lines)
    max_turn_frac: float = 0.2
    max_foldover_frac: float = 0.001
    tile: int = 64
    step: int | None = None
    min_texture: float = 0.05
    min_ratio: float = 2.5
    min_tiles: int = 6
    withheld_frac: float = 0.3
    accept_residual_frac: float = 0.25    # residual / footprint for accepted
    restrict_residual_frac: float = 1.0   # ... for restricted (above -> rejected at this footprint)
    accept_residual_m: float | None = None   # absolute alternative (used when set)
    restrict_residual_m: float | None = None
    footprint_m: float = 500.0            # analysis footprint the gate is evaluated at
    apply_correction: bool = True        # False: judge the uncorrected offset (no downstream re-registration)
    candidate_scales_m: tuple = (30, 60, 100, 250, 375, 500, 1000, 2000, 4000, 10000)
    seed: int = 0

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        out = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "candidate_scales_m" in out:
            out["candidate_scales_m"] = tuple(out["candidate_scales_m"])
        return cls(**out)


def nav_sanity(lat, lon, rules: GeolocationRules | dict | None = None, along_axis=0):
    """Navigation sanity for (lines, samples) or (n,) geolocation. Returns dict(status, reasons, metrics, bad_lines)."""
    rules = rules if isinstance(rules, GeolocationRules) else GeolocationRules.from_dict(rules)
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    if lat.ndim == 1:
        lat, lon = lat[:, None], lon[:, None]
    if along_axis == 1:
        lat, lon = lat.T, lon.T
    fin = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 360)
    m = dict(nonfinite_frac=float(1 - fin.mean()))
    reasons = []
    bad_lines = np.zeros(lat.shape[0], bool)
    # along-track spacing on the centre column
    c = lat.shape[1] // 2
    la, lo = lat[:, c], lon[:, c]
    ok = np.isfinite(la) & np.isfinite(lo)
    d_al = haversine(la[:-1], lo[:-1], la[1:], lo[1:])
    d_al[~(ok[:-1] & ok[1:])] = np.nan
    med_al = float(np.nanmedian(d_al)) if np.isfinite(d_al).any() else np.nan
    m["along_spacing_m"] = med_al
    jump = d_al > rules.jump_factor * med_al if np.isfinite(med_al) else np.zeros_like(d_al, bool)
    m["along_jump_frac"] = float(np.nanmean(jump)) if jump.size else 0.0
    bad_lines[1:] |= jump
    if lat.shape[1] > 1:
        d_ct = haversine(lat[:, :-1], lon[:, :-1], lat[:, 1:], lon[:, 1:])
        m["cross_spacing_m"] = float(np.nanmedian(d_ct))
        jct = d_ct > rules.jump_factor * np.nanmedian(d_ct)
        m["cross_jump_frac"] = float(np.nanmean(jct))
        bad_lines |= np.nanmean(jct, axis=1) > 0.05
        # fold-over: Jacobian sign of the local (x, y) mapping
        y = np.radians(lat) * EARTH_R
        x = np.radians(lon) * EARTH_R * np.cos(np.radians(np.nanmedian(lat)))
        jac = (np.diff(x, axis=0)[:, :-1] * np.diff(y, axis=1)[:-1] - np.diff(y, axis=0)[:, :-1] *
               np.diff(x, axis=1)[:-1])
        sgn = np.sign(np.nanmedian(jac))
        fold = (np.sign(jac) != sgn) & np.isfinite(jac)
        m["foldover_frac"] = float(fold.mean())
        bad_lines[1:] |= fold.mean(axis=1) > 0.01
    else:
        m["cross_spacing_m"] = np.nan
        m["cross_jump_frac"] = 0.0
        m["foldover_frac"] = 0.0
    if ok.sum() > 3:
        hdg = _bearing(la[:-1], lo[:-1], la[1:], lo[1:])
        dh = np.abs((np.diff(hdg) + 180) % 360 - 180)
        turn = np.zeros(lat.shape[0], bool)
        turn[1:-1] = dh > rules.max_turn_deg_per_line
        m["turn_frac"] = float(turn.mean())
        bad_lines |= turn
    else:
        m["turn_frac"] = 0.0
    if m["nonfinite_frac"] > rules.max_nonfinite_frac:
        reasons.append(f"non-finite geolocation {m['nonfinite_frac']:.3f}")
    if m["along_jump_frac"] > rules.max_jump_frac or m["cross_jump_frac"] > rules.max_jump_frac:
        reasons.append("navigation jumps")
    if m["foldover_frac"] > rules.max_foldover_frac:
        reasons.append(f"fold-over {m['foldover_frac']:.4f}")
    if m["turn_frac"] > rules.max_turn_frac:
        reasons.append(f"turns over {m['turn_frac']:.2f} of lines")
    hard = m["nonfinite_frac"] > 0.5 or m["foldover_frac"] > 0.05
    st = REJECTED if hard else (RESTRICTED if reasons or bad_lines.any() else ACCEPTED)
    if bad_lines.any() and not reasons:
        reasons.append(f"{int(bad_lines.sum())} line(s) masked (jump/turn/fold)")
    return dict(status=st, reasons="; ".join(reasons), metrics=m, bad_lines=bad_lines)


def resample_to_grid(values, lat, lon, grid_lat, grid_lon, max_dist_m=None):
    """Nearest-neighbour swath -> grid. grid_lat/grid_lon: 2-D arrays (or 1-D axes). NaN where no sample is close."""
    from scipy.spatial import cKDTree
    values = np.asarray(values, float)
    lat = np.asarray(lat, float).ravel()
    lon = np.asarray(lon, float).ravel()
    v = values.reshape(-1) if values.ndim <= 2 else values.reshape(values.shape[0], -1)
    if np.ndim(grid_lat) == 1:
        grid_lon, grid_lat = np.meshgrid(grid_lon, grid_lat)
    ok = np.isfinite(lat) & np.isfinite(lon)
    lat0 = np.nanmedian(lat)

    def xy(la, lo):
        return np.c_[np.radians(lo) * EARTH_R * np.cos(np.radians(lat0)), np.radians(la) * EARTH_R]
    tree = cKDTree(xy(lat[ok], lon[ok]))
    d, idx = tree.query(xy(np.asarray(grid_lat).ravel(), np.asarray(grid_lon).ravel()))
    src = np.flatnonzero(ok)[idx]
    if values.ndim <= 2:
        out = v[src].astype(float)
        if max_dist_m is not None:
            out[d > max_dist_m] = np.nan
        return out.reshape(np.shape(grid_lat))
    out = v[:, src].astype(float)
    if max_dist_m is not None:
        out[:, d > max_dist_m] = np.nan
    return out.reshape((values.shape[0],) + np.shape(grid_lat))


def _fit(rows, cols, dy, dx, model):
    if model == "translation":
        return np.array([np.median(dy), np.median(dx)])
    A = np.c_[np.ones_like(rows), rows, cols]
    # Huber-like IRLS for robustness to a few bad tiles
    w = np.ones_like(rows)
    for _ in range(10):
        Wm = np.sqrt(w)[:, None]
        cy = np.linalg.lstsq(A * Wm, dy * Wm[:, 0], rcond=None)[0]
        cx = np.linalg.lstsq(A * Wm, dx * Wm[:, 0], rcond=None)[0]
        r = np.hypot(A @ cy - dy, A @ cx - dx)
        s = np.median(r) * 1.4826 + 1e-6
        w = np.where(r <= 1.5 * s, 1.0, 1.5 * s / r)
    return np.r_[cy, cx]


def _pred(params, rows, cols, model):
    if model == "translation":
        return np.full_like(rows, params[0]), np.full_like(rows, params[1])
    A = np.c_[np.ones_like(rows), rows, cols]
    return A @ params[:3], A @ params[3:]


def run_geolocation_qc(img, ref, pixel_size_m: float, stable=None, rules: GeolocationRules | dict | None = None,
                       footprint_m: float | None = None):
    """
    img, ref: (H, W) arrays on the SAME reference grid (img resampled with resample_to_grid if needed).
    Returns dict(status, reasons, metrics, tiles DataFrame, correction {model, params (pixels)}, usable_scale_m).
    The fit is done on a training subset of confident tiles; residuals are reported on withheld tiles so a
    flexible model cannot hide its own error.
    """
    rules = rules if isinstance(rules, GeolocationRules) else GeolocationRules.from_dict(rules)
    fp = float(footprint_m or rules.footprint_m)
    tiles = pd.DataFrame(R.tile_offsets(img, ref, tile=rules.tile, step=rules.step, stable=stable,
                                        min_texture=rules.min_texture, min_ratio=rules.min_ratio,
                                        max_shift=rules.tile // 4))
    used = tiles[tiles.used] if len(tiles) else tiles
    m = dict(n_tiles=int(len(tiles)), n_confident=int(len(used)), pixel_size_m=float(pixel_size_m),
             footprint_m=fp)
    if len(used) < rules.min_tiles:
        return dict(status=RESTRICTED, reasons=f"only {len(used)} confident tiles (< {rules.min_tiles}); "
                    "geolocation not verifiable", metrics=m, tiles=tiles, correction=None,
                    usable_scale_m=None)
    rng = np.random.default_rng(rules.seed)
    idx = rng.permutation(len(used))
    n_hold = max(2, int(round(rules.withheld_frac * len(used))))
    hold, train = used.iloc[idx[:n_hold]], used.iloc[idx[n_hold:]]
    res = {}
    for model in ("translation", "affine"):
        if model == "affine" and len(train) < 6:
            continue
        p = _fit(train.row.values, train.col.values, train.dy.values, train.dx.values, model)
        py, px = _pred(p, hold.row.values, hold.col.values, model)
        r_px = np.hypot(hold.dy.values - py, hold.dx.values - px)
        res[model] = (p, float(np.sqrt(np.mean(r_px ** 2))), float(np.percentile(r_px, 90)))
    best = min(res, key=lambda k: res[k][1] + (0.05 if k == "affine" else 0))   # prefer the simpler model on ties
    p, rmse_px, p90_px = res[best]
    raw = float(np.median(np.hypot(used.dy, used.dx)))
    m.update(raw_offset_px=raw, raw_offset_m=raw * pixel_size_m, model=best, withheld_rmse_px=rmse_px,
             withheld_rmse_m=rmse_px * pixel_size_m, withheld_p90_m=p90_px * pixel_size_m,
             translation_dy_px=float(res["translation"][0][0]), translation_dx_px=float(res["translation"][0][1]))
    # what remains after correction (withheld residual) and the uncorrected offset are both judged
    resid_m = m["withheld_p90_m"] if rules.apply_correction else max(m["raw_offset_m"], m["withheld_p90_m"])
    m["residual_frac_footprint"] = resid_m / fp
    m["raw_frac_footprint"] = m["raw_offset_m"] / fp
    acc = rules.accept_residual_m if rules.accept_residual_m is not None else rules.accept_residual_frac * fp
    rst = rules.restrict_residual_m if rules.restrict_residual_m is not None else rules.restrict_residual_frac * fp
    if resid_m <= acc:
        st, why = ACCEPTED, ""
    elif resid_m <= rst:
        st, why = RESTRICTED, f"withheld p90 residual {resid_m:.0f} m > {acc:.0f} m"
    else:
        st, why = REJECTED, f"withheld p90 residual {resid_m:.0f} m > {rst:.0f} m at {fp:.0f} m footprint"
    usable = [s for s in rules.candidate_scales_m if resid_m <= rules.accept_residual_frac * s]
    return dict(status=st, reasons=why, metrics=m, tiles=tiles,
                correction=dict(model=best, params_px=[float(v) for v in p]),
                usable_scale_m=float(min(usable)) if usable else None)
