"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Probabilistic objects from probability fields.

An object is a connected component of the superlevel set {p >= t} at one of several thresholds t. Objects at a higher
threshold are nested in one object at the next lower threshold (parent). Noise is removed with split-tree
persistence: a component is kept only if its peak rises at least `min_persistence` above t. Each object carries its
probability mass, shape descriptors, peak persistences (a 0-dimensional persistence diagram restricted to the
object) and, per expert, the histogram of that expert's cluster labels over the object's pixels, so association can
compare distributions instead of hard masks.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy import ndimage

EIGHT = np.ones((3, 3), bool)
R_EARTH_M = 6371008.8


# ------------------------------------------------------------------------------------------------------ grid helpers
def is_geographic(crs) -> bool:
    s = str(crs).upper()
    return "4326" in s or "CRS84" in s or "LONGLAT" in s


def pixel_coords(transform, shape):
    """x (cols) and y (rows) map coordinates of pixel centres."""
    h, w = shape
    xs = transform.c + transform.a * (np.arange(w) + 0.5)
    ys = transform.f + transform.e * (np.arange(h) + 0.5)
    return xs, ys


def metric_xy(transform, shape, crs):
    """Pixel-centre coordinates in metres (local equirectangular for geographic grids) and per-row pixel area (m2)."""
    xs, ys = pixel_coords(transform, shape)
    if is_geographic(crs):
        lat0 = float(np.mean(ys))
        kx = math.pi / 180 * R_EARTH_M * math.cos(math.radians(lat0))
        ky = math.pi / 180 * R_EARTH_M
        X, Y = np.meshgrid(xs * kx, ys * ky)
        area_row = (abs(transform.a) * math.pi / 180 * R_EARTH_M * np.cos(np.radians(ys))) * \
                   (abs(transform.e) * math.pi / 180 * R_EARTH_M)
    else:
        X, Y = np.meshgrid(xs, ys)
        area_row = np.full(shape[0], abs(transform.a * transform.e))
    return X, Y, np.repeat(area_row[:, None], shape[1], 1)


# ---------------------------------------------------------------------------------------------- split-tree persistence
def split_tree_peaks(p, floor=0.0, valid=None):
    """0-dim persistence of superlevel sets (union-find, elder rule).

    Returns an array of peaks (row, col, birth, death): every local maximum region is born at its peak value and
    dies when it merges into a component with a higher peak; the global peak of each final component dies at `floor`.
    Only pixels with p >= floor are processed.
    """
    p = np.asarray(p, float)
    ok = np.isfinite(p) & (p >= floor)
    if valid is not None:
        ok &= valid
    h, w = p.shape
    idx = np.flatnonzero(ok.ravel())
    if idx.size == 0:
        return np.zeros((0, 4))
    order = idx[np.argsort(-p.ravel()[idx], kind="stable")]
    parent = -np.ones(h * w, np.int64)
    peak = {}                       # root -> (peak index, birth)
    out = []

    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r
    pf = p.ravel()
    for i in order:
        parent[i] = i
        r0, c0 = divmod(int(i), w)
        roots = set()
        for dr in (-1, 0, 1):
            rr = r0 + dr
            if rr < 0 or rr >= h:
                continue
            for dc in (-1, 0, 1):
                cc = c0 + dc
                if (dr == 0 and dc == 0) or cc < 0 or cc >= w:
                    continue
                j = rr * w + cc
                if parent[j] >= 0:
                    roots.add(find(j))
        if not roots:
            peak[i] = (i, pf[i])
            continue
        rs = sorted(roots, key=lambda r: -peak[r][1])
        keep = rs[0]
        for r in rs[1:]:
            pi, b = peak.pop(r)
            out.append((pi // w, pi % w, b, pf[i]))
            parent[r] = keep
        parent[i] = keep
    for r, (pi, b) in peak.items():
        out.append((pi // w, pi % w, b, floor))
    return np.array(out, float)


# ---------------------------------------------------------------------------------------------------------- objects
def extract_objects(p, transform, crs, thresholds=(0.3, 0.5, 0.7), min_pixels=2, min_persistence=0.05, valid=None,
                    sd=None):
    """-> (table, labels) with labels[t] an int32 raster per threshold (0 = background, else object id).

    Object ids are unique across thresholds. Columns: object_id, threshold, parent_id, n_pix, area_km2, p_mass_km2,
    p_mean, p_max, sd_mean, cx_m, cy_m, x, y (map coords of the p-weighted centroid), axis_deg (major axis, degrees
    from +x counter-clockwise), major_km, minor_km, n_peaks, persistence (max peak persistence above t),
    peaks (JSON list of peak persistences), valid_frac (valid pixels in the bounding box), bbox (r0, r1, c0, c1).
    """
    p = np.asarray(p, float)
    thr = sorted(float(t) for t in thresholds)
    X, Y, A = metric_xy(transform, p.shape, crs)
    xs, ys = pixel_coords(transform, p.shape)
    fin = np.isfinite(p) if valid is None else (np.isfinite(p) & valid)
    peaks = split_tree_peaks(np.where(fin, p, -np.inf), floor=thr[0])
    pk_r = peaks[:, 0].astype(int) if len(peaks) else np.zeros(0, int)
    pk_c = peaks[:, 1].astype(int) if len(peaks) else np.zeros(0, int)
    rows, labels, nid = [], {}, 0
    prev_lab = None
    for t in thr:
        m = fin & (p >= t)
        lab, n = ndimage.label(m, structure=EIGHT)
        out = np.zeros(p.shape, np.int32)
        if n:
            sl = ndimage.find_objects(lab)
            for k in range(1, n + 1):
                s = sl[k - 1]
                sub = lab[s] == k
                npx = int(sub.sum())
                pv = p[s][sub]
                pers_peaks = []
                if len(peaks):
                    sel = (pk_r >= s[0].start) & (pk_r < s[0].stop) & (pk_c >= s[1].start) & (pk_c < s[1].stop)
                    for j in np.flatnonzero(sel):
                        if lab[pk_r[j], pk_c[j]] == k:
                            pers_peaks.append(float(peaks[j, 2] - max(peaks[j, 3], t)))
                pers = max(pers_peaks) if pers_peaks else float(pv.max() - t)
                if npx < min_pixels or pers < min_persistence:
                    continue
                nid += 1
                out[s][sub] = nid
                a = A[s][sub]
                wgt = pv * a
                W = wgt.sum()
                cx = float((X[s][sub] * wgt).sum() / W)
                cy = float((Y[s][sub] * wgt).sum() / W)
                dx, dy = X[s][sub] - cx, Y[s][sub] - cy
                cov = np.array([[np.sum(wgt * dx * dx), np.sum(wgt * dx * dy)],
                                [np.sum(wgt * dx * dy), np.sum(wgt * dy * dy)]]) / W
                ev, evec = np.linalg.eigh(cov)
                major = evec[:, 1]
                rr, cc = np.nonzero(sub)
                rr = rr + s[0].start
                cc = cc + s[1].start
                xm = float(np.average(xs[cc], weights=wgt))
                ym = float(np.average(ys[rr], weights=wgt))
                parent = 0
                if prev_lab is not None:
                    pv_ids = prev_lab[rr, cc]
                    pv_ids = pv_ids[pv_ids > 0]
                    parent = int(np.bincount(pv_ids).argmax()) if pv_ids.size else 0
                box = (s[0].start, s[0].stop, s[1].start, s[1].stop)
                rows.append(dict(object_id=nid, threshold=t, parent_id=parent, n_pix=npx,
                                 area_km2=float(a.sum() / 1e6), p_mass_km2=float(W / 1e6), p_mean=float(pv.mean()),
                                 p_max=float(pv.max()),
                                 sd_mean=float(np.nanmean(sd[s][sub])) if sd is not None else float("nan"),
                                 cx_m=cx, cy_m=cy, x=xm, y=ym,
                                 axis_deg=float(math.degrees(math.atan2(major[1], major[0]))) % 180.0,
                                 major_km=float(4 * math.sqrt(max(ev[1], 0)) / 1e3),
                                 minor_km=float(4 * math.sqrt(max(ev[0], 0)) / 1e3),
                                 n_peaks=int(sum(q >= min_persistence for q in pers_peaks)) or 1,
                                 persistence=float(pers), peaks=json.dumps([round(q, 4) for q in sorted(pers_peaks)]),
                                 valid_frac=float(np.isfinite(p[s]).mean()), bbox=json.dumps(box)))
        labels[t] = out
        prev_lab = out
    cols = ["object_id", "threshold", "parent_id", "n_pix", "area_km2", "p_mass_km2", "p_mean", "p_max", "sd_mean",
            "cx_m", "cy_m", "x", "y", "axis_deg", "major_km", "minor_km", "n_peaks", "persistence", "peaks",
            "valid_frac", "bbox"]
    return pd.DataFrame(rows, columns=cols), labels


def cluster_histograms(labels, cluster_map, ids=None, ignore=(0,)):
    """{object_id: {cluster: fraction}} of an expert's cluster labels over each object's pixels (NaN / ignore off)."""
    cm = np.asarray(cluster_map)
    ok = np.isfinite(cm) if cm.dtype.kind == "f" else np.ones(cm.shape, bool)
    out = {}
    lab = np.asarray(labels)
    sel = (lab > 0) & ok
    if not sel.any():
        return out
    o = lab[sel]
    c = np.rint(cm[sel]).astype(np.int64)
    keep = ~np.isin(c, list(ignore))
    o, c = o[keep], c[keep]
    df = pd.DataFrame(dict(o=o, c=c)).value_counts().reset_index(name="n")
    for oid, g in df.groupby("o"):
        if ids is not None and oid not in ids:
            continue
        tot = g.n.sum()
        out[int(oid)] = {int(k): float(v / tot) for k, v in zip(g.c, g.n)}
    return out


def cluster_values(arr, scale=1000.0):
    """SIT-FUSE full_geo cluster rasters store label / 1000; return integer labels (NaN stays NaN)."""
    a = np.asarray(arr, float)
    fin = np.isfinite(a)
    if fin.any() and np.abs(a[fin]).max() <= 1.0 + 1e-9 and not np.allclose(a[fin], np.rint(a[fin])):
        a = a * scale
    return np.where(np.isfinite(a), np.rint(a), np.nan)


def object_mask(labels, oid):
    return np.asarray(labels) == oid


def shift_mask(mask, drow, dcol):
    """Integer-pixel shift with zero fill."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    r0, c0 = int(round(drow)), int(round(dcol))
    rs = slice(max(0, r0), min(h, h + r0))
    rd = slice(max(0, -r0), min(h, h - r0))
    cs = slice(max(0, c0), min(w, w + c0))
    cd = slice(max(0, -c0), min(w, w - c0))
    out[rs, cs] = mask[rd, cd]
    return out
