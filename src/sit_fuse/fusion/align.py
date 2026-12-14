"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Align per-instrument geo probability products (export_geo_products.py layout: <root>/<model>/rasters/*.tif with
bands p_1, ensemble_p1_q05, ensemble_p1_q95 and a scene_time tag) onto one analysis grid and time, with change of
support and per-expert context features, plus tri-state reference labels.

Change of support (source finer than the analysis cell)
    mean      average probability                    (smoke / aerosol: areal fraction semantics)
    noisy_or  1 - prod(1 - p) over the sub-pixels     (fire: any active fire in the cell)
    max       maximum sub-pixel probability
Source coarser than the cell: nearest neighbour (no invented sub-pixel detail).

Context features per expert (CONTEXT order)
    age_minutes      |scene_time - analysis time|
    log_gsd_ratio    log(source GSD / analysis cell)
    own_sd           expert logit-space sd from its ensemble quantiles
    qc_restricted    1 when the scene is QC-restricted (ledger), else 0
    geoloc_frac      geolocation residual / analysis cell (ledger usable_scale_m or metrics), NaN if unknown
    vza, sza         view / solar zenith (bands "vza" / "sza" when present)
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re

import numpy as np
import pandas as pd

from sit_fuse.matchups.footprint import INVALID, NEG, POS, UNKNOWN

LOG = logging.getLogger(__name__)
CONTEXT = ("age_minutes", "log_gsd_ratio", "own_sd", "qc_restricted", "geoloc_frac", "vza", "sza")
_TIME_PATTERNS = (
    (re.compile(r"_s(\d{13})"), "%Y%j%H%M%S"),
    (re.compile(r"(\d{8}T\d{6})"), "%Y%m%dT%H%M%S"),
    (re.compile(r"(\d{8}_\d{4})"), "%Y%m%d_%H%M"),
    (re.compile(r"A(\d{7}\.\d{4})"), "%Y%j.%H%M"),
)


def file_time(path, tags=None):
    v = (tags or {}).get("scene_time")
    if v and v not in ("NaT", "None", "nan"):
        return pd.Timestamp(v).tz_localize("UTC") if pd.Timestamp(v).tzinfo is None else pd.Timestamp(v)
    name = os.path.basename(path)
    for rx, fmt in _TIME_PATTERNS:
        m = rx.search(name)
        if m:
            return pd.Timestamp(pd.to_datetime(m.group(1), format=fmt), tz="UTC")
    return pd.NaT


def index_rasters(pattern: str, cache: str | None = None) -> pd.DataFrame:
    """path, scene_time, crs, res_m, bounds, bands for every GeoTIFF matching pattern (cached to CSV)."""
    import rasterio
    files = sorted(glob.glob(pattern, recursive=True))
    if cache and os.path.exists(cache):
        old = pd.read_csv(cache)
        if set(old.path) == set(files):
            old["scene_time"] = pd.to_datetime(old.scene_time, utc=True)
            return old
    rows = []
    for f in files:
        try:
            with rasterio.open(f) as s:
                t = s.tags()
                rows.append(dict(path=f, scene_time=file_time(f, t), crs=str(s.crs), res=abs(s.transform.a),
                                 west=s.bounds.left, south=s.bounds.bottom, east=s.bounds.right,
                                 north=s.bounds.top, bands="|".join(d or "" for d in s.descriptions),
                                 scene_id=t.get("scene_id", t.get("pair_id", os.path.splitext(os.path.basename(f))[0]))))
        except Exception as e:  # noqa: BLE001 - corrupt rasters are skipped with a warning
            LOG.warning("skip unreadable raster %s: %s", f, e)
    df = pd.DataFrame(rows, columns=["path", "scene_time", "crs", "res", "west", "south", "east", "north", "bands",
                                     "scene_id"])
    df["scene_time"] = pd.to_datetime(df.scene_time, utc=True)
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        df.to_csv(cache, index=False)
    return df


class Grid:
    def __init__(self, crs, bounds, res):
        from rasterio.transform import from_origin
        self.crs = crs
        self.west, self.south, self.east, self.north = bounds
        self.res = float(res)
        self.width = int(round((self.east - self.west) / self.res))
        self.height = int(round((self.north - self.south) / self.res))
        self.transform = from_origin(self.west, self.north, self.res, self.res)
        self.shape = (self.height, self.width)

    @classmethod
    def from_cfg(cls, d):
        return cls(d["crs"], d["bounds"], d["res"])

    def res_m(self):
        return self.res * (111320.0 if str(self.crs).upper() in ("EPSG:4326", "OGC:CRS84") else 1.0)


def _res_m(row):
    return row.res * (111320.0 if "4326" in str(row.crs) else 1.0)


def _reproject(arr, src_transform, src_crs, grid: Grid, method):
    import rasterio.warp as W
    from rasterio.enums import Resampling
    out = np.full(grid.shape, np.nan, np.float32)
    W.reproject(np.asarray(arr, np.float32), out, src_transform=src_transform, src_crs=src_crs,
                dst_transform=grid.transform, dst_crs=grid.crs, src_nodata=np.nan, dst_nodata=np.nan,
                resampling={"average": Resampling.average, "nearest": Resampling.nearest,
                            "max": Resampling.max}[method])
    return out


def read_expert(path, grid: Grid, support="mean", band="p_1", q_lo="ensemble_p1_q05", q_hi="ensemble_p1_q95"):
    """-> dict(p, sd, vza, sza) on the grid (NaN outside the scene)."""
    import rasterio
    from sit_fuse.fusion.experts import sd_from_quantiles
    with rasterio.open(path) as s:
        desc = list(s.descriptions)

        def rd(name):
            if name not in desc:
                return None
            a = s.read(desc.index(name) + 1).astype(np.float32)
            if s.nodata is not None:
                a[a == s.nodata] = np.nan
            return a
        p = rd(band) if band in desc else s.read(1).astype(np.float32)
        lo, hi, vza, sza = rd(q_lo), rd(q_hi), rd("vza"), rd("sza")
        src_res_m = abs(s.transform.a) * (111320.0 if s.crs and s.crs.to_epsg() == 4326 else 1.0)
        tr, crs = s.transform, s.crs
    finer = src_res_m < 0.75 * grid.res_m()
    if not finer:
        m = "nearest"
        pp = _reproject(p, tr, crs, grid, m)
    elif support == "noisy_or":
        n_sub = (grid.res_m() / src_res_m) ** 2
        lq = _reproject(np.log1p(-np.clip(p, 0, 1 - 1e-6)), tr, crs, grid, "average")
        pp = 1 - np.exp(lq * n_sub)
    elif support == "max":
        pp = _reproject(p, tr, crs, grid, "max")
    else:
        pp = _reproject(p, tr, crs, grid, "average")
    m = "average" if finer else "nearest"
    sd = sd_from_quantiles(lo, hi) if lo is not None and hi is not None else None
    out = dict(p=pp, src_res_m=src_res_m,
               sd=_reproject(sd, tr, crs, grid, m) if sd is not None else np.zeros(grid.shape, np.float32),
               vza=_reproject(vza, tr, crs, grid, m) if vza is not None else np.full(grid.shape, np.nan, np.float32),
               sza=_reproject(sza, tr, crs, grid, m) if sza is not None else np.full(grid.shape, np.nan, np.float32))
    return out


def read_reference(path, grid: Grid, min_pos_frac=0.5, min_neg_frac=0.9):
    """Tri-state reference raster (POS/NEG/UNKNOWN/INVALID codes) -> grid, aggregating fractions when finer."""
    import rasterio
    with rasterio.open(path) as s:
        a = s.read(1)
        tr, crs = s.transform, s.crs
        src_res_m = abs(tr.a) * (111320.0 if crs and crs.to_epsg() == 4326 else 1.0)
    valid = (a != INVALID).astype(np.float32)
    valid[valid == 0] = np.nan
    m = "average" if src_res_m < 0.75 * grid.res_m() else "nearest"
    pos = _reproject(np.where(a == POS, 1, 0) * valid, tr, crs, grid, m)
    neg = _reproject(np.where(a == NEG, 1, 0) * valid, tr, crs, grid, m)
    out = np.full(grid.shape, INVALID, np.uint8)
    fin = np.isfinite(pos)
    out[fin] = UNKNOWN
    out[fin & (pos >= min_pos_frac)] = POS
    out[fin & (pos < 1e-6) & (neg >= min_neg_frac)] = NEG
    return out


def _ledger_lookup(ledger_scenes: pd.DataFrame | None, scene_id, cell_m):
    if ledger_scenes is None or scene_id not in ledger_scenes.index:
        return 0.0, np.nan, True
    r = ledger_scenes.loc[scene_id]
    if r.status == "rejected":
        return 1.0, np.nan, False
    us = pd.to_numeric(r.get("usable_scale_m"), errors="coerce")
    restricted = float(r.status == "restricted")
    if pd.notna(us) and us > cell_m:
        return restricted, float(us / cell_m), False     # residual does not support this analysis cell
    return restricted, (float(0.25 * us / cell_m) if pd.notna(us) else np.nan), True


def align_time(t, experts, indexes, grid: Grid, ledger_scenes=None, supports=None):
    """
    Stack all experts at analysis time t.
    Returns M (E, H, W) logits, S (E, H, W), X (E, K, H, W), meta {expert: [scene_ids], ...}.
    """
    from sit_fuse.fusion.experts import logit
    t = pd.Timestamp(t)
    E, K = len(experts), len(CONTEXT)
    M = np.full((E,) + grid.shape, np.nan, np.float32)
    S = np.zeros((E,) + grid.shape, np.float32)
    X = np.full((E, K) + grid.shape, np.nan, np.float32)
    meta = {}
    cell_m = grid.res_m()
    for e, spec in enumerate(experts):
        idx = indexes.get(spec.name)
        if idx is None or idx.empty:
            continue
        dt = (idx.scene_time - t).dt.total_seconds().abs() / 60.0
        cand = idx[dt <= spec.max_age_minutes].assign(age=dt[dt <= spec.max_age_minutes])
        same_crs = cand.crs.astype(str).str.upper() == str(grid.crs).upper()
        overlap = ((cand.east > grid.west) & (cand.west < grid.east) & (cand.north > grid.south) &
                   (cand.south < grid.north))
        cand = cand[~same_crs | overlap]          # bbox pre-filter only when the index CRS matches the grid
        best_age = np.full(grid.shape, np.inf, np.float32)
        used = []
        for _, r in cand.sort_values("age").iterrows():
            q_r, g_f, ok = _ledger_lookup(ledger_scenes, r.scene_id, cell_m)
            if not ok:
                continue
            try:
                d = read_expert(r.path, grid, (supports or {}).get(spec.name, "mean"), spec.product_band,
                                spec.q_lo_band, spec.q_hi_band)
            except Exception as ex:  # noqa: BLE001
                LOG.warning("expert %s: cannot read %s (%s)", spec.name, r.path, ex)
                continue
            take = np.isfinite(d["p"]) & (r.age < best_age)
            if not take.any():
                continue
            best_age[take] = r.age
            M[e][take] = logit(d["p"][take])
            S[e][take] = d["sd"][take]
            X[e, 0][take] = r.age
            X[e, 1][take] = np.log(max(d["src_res_m"], 1e-3) / cell_m)
            X[e, 2][take] = d["sd"][take]
            X[e, 3][take] = q_r
            X[e, 4][take] = g_f
            X[e, 5][take] = d["vza"][take]
            X[e, 6][take] = d["sza"][take]
            used.append(str(r.scene_id))
        meta[spec.name] = used
    return M, S, X, meta


def save_stack(path, M, S, X, labels: dict, meta: dict, t, grid: Grid):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, M=M, S=S, X=X, **{f"ref__{k}": v for k, v in labels.items()},
                        meta=json.dumps(dict(meta=meta, time=str(pd.Timestamp(t)), crs=str(grid.crs),
                                             bounds=[grid.west, grid.south, grid.east, grid.north],
                                             res=grid.res)))
    os.replace(tmp, path)


def load_stack(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    labels = {k[5:]: z[k] for k in z.files if k.startswith("ref__")}
    return z["M"], z["S"], z["X"], labels, meta
