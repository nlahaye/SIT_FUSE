#!/usr/bin/env python
"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Weak-supervision context assignment: cluster maps + fallible coarse references -> P(context | cluster) ->
per-scene probability products and tri-state training labels, with the E0-E5 experiment ladder.

    python -m sit_fuse.weak.run_weak_assign weak.yaml --stage index
    python -m sit_fuse.weak.run_weak_assign weak.yaml --stage fit --variant E3
    python -m sit_fuse.weak.run_weak_assign weak.yaml --stage apply --variant E3 [--shard 0 --nshards 4]
    python -m sit_fuse.weak.run_weak_assign weak.yaml --stage synthetic
    python -m sit_fuse.weak.run_weak_assign weak.yaml --stage evaluate --variant E3
    python -m sit_fuse.weak.run_weak_assign weak.yaml --stage summary
    python -m sit_fuse.weak.run_weak_assign weak.yaml --stage diversity      # teacher agreement / error correlation
    python -m sit_fuse.weak.run_weak_assign weak.yaml --list-variants

Config keys (see weak_assign.example.yaml):
  out_dir, target
  cluster_maps: {model: glob}      SIT-FUSE cluster GeoTIFFs (full_geo); several models -> model-spread uncertainty
  cluster_band (1), cluster_nodata ([-1]), invalid_clusters ([])
  scenes_csv / pairs_csv           optional precomputed scene / pair tables (path, split, group, event columns);
                                   otherwise `index` builds them (time window or file-stem match, bbox overlap)
  splits: {test_days, calibration_days, default}, fit_splits ([train, calibration]), eval_splits ([test])
  references: {name: {glob, role: teacher | independent | baseline, value_map | tristate, nodata, error_model,
               max_dt_minutes, match: time | stem, exclude_regex (default: FDCC sidecars), fraction_band | fraction_sidecar, fraction_scale, covariates: {name: {band, scale,
               offset}}, psf_sigma, min_cover, derived_from, weight, cluster_weight_cap (fine references: most pixels one cluster of one scene
               counts for; keeps the positive / negative ratio), alignment (overrides the variant's)}}
  variants: {name: {kind: resampled | majority | product | weak | self_train | patch, ...}}
      resampled  teacher nearest-resampled to the fine grid (E0)
      majority   positive fraction of the nearest-resampled teacher per cluster (E0, = current method on coarse
                 labels)
      product    an existing mask / physical threshold product matched by stem or time (E0; e.g. the previous
                 SIT-FUSE labels)
      weak       footprint-consistent assigner: teachers, fit_error (E1 false, E2 true), alignment (E3):
                 {grid_m: [...], sd_m, parallax: {height_m, sat_lon}}
      self_train base variant + persistence pseudo labels (E5)
      patch      LSR patch-network ensemble on the fine inputs (E4; inputs glob matched by stem)
  ablations: {drop_each_teacher: [variant, ...]}   adds <variant>_minus_<ref> variants
  uncertainty: {n_boot, prior_swaps: [{ref: {det_shift, commission_factor}}]}
  assignment: {pos: 0.5, neg: 0.1}     tri-state label thresholds on (p_lo, p_hi)
  evaluation: {independent: [...], size_bins: [...], max_pixels_per_scene, min_regime_n}
  gate: {max_ece, subpixel_bins, min_refs_beaten, synthetic: {...}}

Every stage skips completed outputs (--force recomputes), warns and continues on unreadable rasters and missing
references, and writes a status JSON.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re

import numpy as np
import pandas as pd
import yaml

from sit_fuse.matchups.footprint import INVALID, NEG, POS, UNKNOWN

LOG = logging.getLogger("weak-assign")
WEAK_KINDS = ("weak", "self_train")
# float sidecars next to a label raster (eo-data-pull FDCC: <stem>_Area.tif, <stem>_area_fraction.tif, ...)
SIDECAR_RE = r"_(Area|Power|Temp|DQF|area_fraction)\.tif$"


def _excluded(path, spec):
    """Reference files to skip: spec exclude_regex, plus fraction / covariate sidecars by default."""
    rx = spec.get("exclude_regex", SIDECAR_RE)
    return bool(rx) and re.search(rx, os.path.basename(path)) is not None
_EXTRA_TIME = (
    (re.compile(r"(\d{8})_(\d{6})Z"), "%Y%m%d%H%M%S"),        # AirMSPI
    (re.compile(r"(?<!\d)(\d{8})_(\d{6})_"), "%Y%m%d%H%M%S"),  # PlanetScope
    (re.compile(r"_(\d{12})(?:\.|_)"), "%Y%m%d%H%M"),           # GK2A
)


# ----------------------------------------------------------------------------------------------------- utilities
def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_path"] = os.path.abspath(path)
    cfg.setdefault("out_dir", os.path.join(os.path.dirname(cfg["_path"]), "weak"))
    return cfg


def _out(cfg, *parts):
    p = os.path.join(cfg["out_dir"], *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def _wjson(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    os.replace(tmp, path)


def _wcsv(path, df):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def scene_time(path, tags=None):
    from sit_fuse.fusion.align import file_time
    t = file_time(path, tags)
    if pd.notna(t):
        return t
    name = os.path.basename(path)
    for rx, fmt in _EXTRA_TIME:
        m = rx.search(name)
        if m:
            try:
                return pd.Timestamp(pd.to_datetime("".join(m.groups()), format=fmt), tz="UTC")
            except ValueError:
                continue
    m = re.search(r"(20\d{6})", name)
    return pd.Timestamp(pd.to_datetime(m.group(1), format="%Y%m%d"), tz="UTC") if m else pd.NaT


def stem(path):
    b = os.path.basename(str(path))
    b = re.sub(r"\.tiff?$", "", b, flags=re.I)
    return re.sub(r"\.(fire|smoke)$", "", b, flags=re.I)


class RGrid:
    """Raster grid of one scene (crs, transform, shape) with a metre resolution."""

    def __init__(self, crs, transform, shape):
        self.crs, self.transform, self.shape = crs, transform, tuple(shape)
        self.height, self.width = self.shape
        self.res = abs(transform.a)

    def res_m(self):
        from sit_fuse.weak.footprint_ops import _is_geographic
        return self.res * (111320.0 if _is_geographic(self.crs) else 1.0)

    def bounds(self):
        t = self.transform
        return t.c, t.f + self.height * t.e, t.c + self.width * t.a, t.f

    def center_lonlat(self):
        from rasterio.warp import transform as warp
        w, s, e, n = self.bounds()
        x, y = warp(self.crs, "EPSG:4326", [(w + e) / 2], [(s + n) / 2])
        return x[0], y[0]


def _bounds4326(crs, b):
    from rasterio.warp import transform_bounds
    try:
        return transform_bounds(crs, "EPSG:4326", *b)
    except Exception:  # noqa: BLE001
        return b


def read_clusters(cfg, path):
    import rasterio
    with rasterio.open(path) as s:
        a = s.read(int(cfg.get("cluster_band", 1))).astype(np.float64)
        g = RGrid(s.crs, s.transform, (s.height, s.width))
        nd = s.nodata
        tags = s.tags()
    bad = ~np.isfinite(a)
    for v in list(cfg.get("cluster_nodata", [-1])) + ([nd] if nd is not None else []):
        bad |= a == v
    for v in cfg.get("invalid_clusters") or []:
        bad |= a == v
    a[bad] = np.nan
    return a, g, tags


def _tri(arr, spec, nodata=None):
    """Raw reference values -> POS / NEG / UNKNOWN / INVALID."""
    a = np.asarray(arr)
    if spec.get("tristate"):
        out = a.astype(np.uint8)
    else:
        code = {"POS": POS, "NEG": NEG, "UNKNOWN": UNKNOWN, "INVALID": INVALID, 1: POS, 0: NEG}
        vm = spec.get("value_map") or {1: "POS", 0: "NEG"}
        out = np.full(a.shape, code.get(spec.get("default", "UNKNOWN"), UNKNOWN), np.uint8)
        for k, v in vm.items():
            out[a == float(k)] = code[v] if not isinstance(v, int) else v
    if nodata is not None:
        out[a == nodata] = INVALID
    if not np.issubdtype(a.dtype, np.integer):
        out[~np.isfinite(a)] = INVALID
    return out


def read_ref_window(path, spec, grid: RGrid, pad_m=0.0):
    """Window of a (coarse) reference raster around the scene: tri-state, transform, crs, shape, fraction, X."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds
    with rasterio.open(path) as s:
        b = transform_bounds(grid.crs, s.crs, *grid.bounds()) if str(grid.crs) != str(s.crs) else grid.bounds()
        res_m = abs(s.transform.a) * (111320.0 if s.crs and s.crs.is_geographic else 1.0)
        pad = (pad_m / res_m + 2) * abs(s.transform.a)
        w = from_bounds(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad, s.transform).round_offsets().round_lengths()
        w = w.intersection(Window(0, 0, s.width, s.height))
        raw = s.read(int(spec.get("band", 1)), window=w)
        tr = s.window_transform(w)
        tri = _tri(raw, spec, s.nodata)
        frac = None
        if spec.get("fraction_band"):
            frac = s.read(int(spec["fraction_band"]), window=w).astype(float) * float(spec.get("fraction_scale", 1.0))
        elif spec.get("fraction_sidecar"):   # e.g. "_area_fraction" -> <stem>_area_fraction.tif (eo-data-pull FDCC)
            sc = re.sub(r"\.tiff?$", "", path, flags=re.I) + str(spec["fraction_sidecar"]) + ".tif"
            if os.path.exists(sc):
                with rasterio.open(sc) as f2:
                    frac = f2.read(1, window=w).astype(float) * float(spec.get("fraction_scale", 1.0))
            else:
                LOG.warning("fraction sidecar missing for %s (%s); binary detections only", path, sc)
        X = {}
        for name, c in (spec.get("covariates") or {}).items():
            X[name] = s.read(int(c["band"]), window=w).astype(float) * float(c.get("scale", 1.0)) + \
                float(c.get("offset", 0.0))
        return tri, tr, s.crs, tri.shape, frac, X, res_m


def ref_on_grid(path, spec, grid: RGrid):
    """Reference -> tri-state on the scene grid (fractions averaged when the reference is finer)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    with rasterio.open(path) as s:
        raw = s.read(int(spec.get("band", 1)))
        tri = _tri(raw, spec, s.nodata)
        tr, crs = s.transform, s.crs
        res_m = abs(tr.a) * (111320.0 if crs and crs.is_geographic else 1.0)
    method = Resampling.average if res_m < 0.75 * grid.res_m() else Resampling.nearest
    valid = (tri != INVALID).astype(np.float32)
    valid[valid == 0] = np.nan
    pos = np.full(grid.shape, np.nan, np.float32)
    neg = np.full(grid.shape, np.nan, np.float32)
    for src, dst in (((tri == POS) * valid, pos), ((tri == NEG) * valid, neg)):
        reproject(src.astype(np.float32), dst, src_transform=tr, src_crs=crs, dst_transform=grid.transform,
                  dst_crs=grid.crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=method)
    out = np.full(grid.shape, INVALID, np.uint8)
    fin = np.isfinite(pos)
    out[fin] = UNKNOWN
    out[fin & (pos >= float(spec.get("min_pos_frac", 0.5)))] = POS
    out[fin & (pos < 1e-6) & (neg >= float(spec.get("min_neg_frac", 0.9)))] = NEG
    return out


def _is_coarse(ref_res_m, grid):
    return ref_res_m >= 1.5 * grid.res_m()


def _refs(cfg, role=None):
    r = cfg.get("references") or {}
    return {k: v for k, v in r.items() if role is None or v.get("role", "teacher") == role}


# ----------------------------------------------------------------------------------------------------- variants
def variants(cfg):
    v = {k: dict(x or {}) for k, x in (cfg.get("variants") or {}).items()}
    for base in (cfg.get("ablations") or {}).get("drop_each_teacher") or []:
        if base not in v:
            continue
        for t in v[base].get("teachers") or []:
            if len(v[base]["teachers"]) > 1:
                v[f"{base}_minus_{t}"] = {**v[base], "teachers": [x for x in v[base]["teachers"] if x != t],
                                          "ablation_of": base}
    return v


# ----------------------------------------------------------------------------------------------------- index
def _read_csv(p):
    """CSV -> DataFrame; an empty file (no scenes / pairs were found) -> empty table."""
    try:
        return pd.read_csv(p, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def stage_index(cfg, force=False):
    sp, pp = _out(cfg, "scenes.csv"), _out(cfg, "pairs.csv")
    src = cfg.get("scenes_csv")
    fresh = not (src and os.path.exists(src) and os.path.exists(sp) and os.path.getmtime(src) > os.path.getmtime(sp))
    if not force and fresh and os.path.exists(sp) and os.path.exists(pp) and not _read_csv(sp).empty:
        LOG.info("index exists (%s); --force to rebuild", pp)
        return
    import rasterio
    if cfg.get("scenes_csv") and os.path.exists(cfg["scenes_csv"]):
        sc = _read_csv(cfg["scenes_csv"])
    else:
        rows = []
        for model, g in (cfg.get("cluster_maps") or {}).items():
            files = sorted(glob.glob(g, recursive=True))
            if not files:
                LOG.warning("cluster maps for %s: no files match %s", model, g)
            for f in files:
                try:
                    with rasterio.open(f) as s:
                        b = _bounds4326(s.crs, tuple(s.bounds))
                        t = scene_time(f, s.tags())
                        rows.append(dict(model=model, path=f, scene=stem(f), scene_time=t, west=b[0], south=b[1],
                                         east=b[2], north=b[3], res_m=abs(s.transform.a) *
                                         (111320.0 if s.crs and s.crs.is_geographic else 1.0)))
                except Exception as e:  # noqa: BLE001
                    LOG.warning("skip unreadable cluster map %s: %s", f, e)
        sc = pd.DataFrame(rows)
    if sc.empty:
        LOG.warning("no cluster scenes; nothing to assign")
        _wcsv(sp, sc)
        _wcsv(pp, pd.DataFrame())
        return
    sc["scene_time"] = pd.to_datetime(sc.scene_time, utc=True, errors="coerce")
    if "split" not in sc or (sc.split == "").all():
        sc["split"] = [_split(t, cfg) for t in sc.scene_time]
    if "group" not in sc:
        sc["group"] = [t.strftime("%Y-%m-%d") if pd.notna(t) else "na" for t in sc.scene_time]
    if "event" not in sc:
        sc["event"] = ""
    _wcsv(sp, sc)
    if cfg.get("pairs_csv") and os.path.exists(cfg["pairs_csv"]):
        _wcsv(pp, pd.read_csv(cfg["pairs_csv"], keep_default_na=False))
        return
    pairs = []
    for rname, spec in (cfg.get("references") or {}).items():
        files = sorted(glob.glob(spec.get("glob", ""), recursive=True)) if spec.get("glob") else []
        files = [f for f in files if not _excluded(f, spec)]
        if not files:
            LOG.warning("reference %s: no files match %s (continuing without it)", rname, spec.get("glob"))
            continue
        ri = []
        for f in files:
            try:
                with rasterio.open(f) as s:
                    b = _bounds4326(s.crs, tuple(s.bounds))
                    ri.append(dict(ref_path=f, ref_stem=stem(f), ref_time=scene_time(f, s.tags()), w=b[0], s=b[1],
                                   e=b[2], n=b[3]))
            except Exception as e:  # noqa: BLE001
                LOG.warning("skip unreadable reference %s: %s", f, e)
        ri = pd.DataFrame(ri)
        if ri.empty:
            continue
        ri["ref_time"] = pd.to_datetime(ri.ref_time, utc=True, errors="coerce")
        how = spec.get("match", "time")
        mdt = float(spec.get("max_dt_minutes", 30))
        for _, r in sc.iterrows():
            ov = (ri.w < r.east) & (ri.e > r.west) & (ri.s < r.north) & (ri.n > r.south)
            if how == "stem":
                ok = ov & np.array([(a in r.scene) or (r.scene in a) for a in ri.ref_stem])
                dt = (ri.ref_time - r.scene_time).dt.total_seconds() / 60.0
            else:
                dt = (ri.ref_time - r.scene_time).dt.total_seconds() / 60.0
                ok = ov & (dt.abs() <= mdt)
            for j in np.flatnonzero(ok.values):
                pairs.append(dict(model=r.model, scene=r.scene, path=r.path, split=r.split, group=r.group,
                                  event=r.event, ref=rname, role=spec.get("role", "teacher"),
                                  ref_path=ri.ref_path.iloc[j], dt_minutes=float(dt.iloc[j])
                                  if pd.notna(dt.iloc[j]) else np.nan))
    pr = pd.DataFrame(pairs)
    if len(pr):
        pr["adt"] = pr.dt_minutes.abs().fillna(0)
        pr["primary"] = pr.groupby(["model", "scene", "ref"]).adt.rank(method="first") == 1
        pr = pr.drop(columns="adt")
    _wcsv(pp, pr)
    LOG.info("index: %d scenes, %d pairs", len(sc), len(pr))


def _split(t, cfg):
    s = cfg.get("splits") or {}
    d = t.strftime("%Y-%m-%d") if pd.notna(t) else ""
    if d in {str(x) for x in s.get("test_days") or []}:
        return "test"
    if d in {str(x) for x in s.get("calibration_days") or []}:
        return "calibration"
    return s.get("default", "train")


def _tables(cfg):
    sc = _read_csv(_out(cfg, "scenes.csv"))
    pr = _read_csv(_out(cfg, "pairs.csv"))
    if len(pr):
        pr["primary"] = pr.primary.astype(str).str.lower() == "true"
    return sc, pr


# ----------------------------------------------------------------------------------------------------- observations
class ClusterIndex:
    """Contiguous cluster index over all scenes of one model (values as written by SIT-FUSE)."""

    def __init__(self, values):
        self.values = np.unique(np.asarray(values, float)[np.isfinite(values)])
        self.K = len(self.values)

    def map(self, a):
        a = np.asarray(a, float).ravel()
        out = np.full(a.shape, -1, np.int64)
        m = np.isfinite(a)
        pos = np.searchsorted(self.values, a[m])
        pos = np.clip(pos, 0, max(self.K - 1, 0))
        hit = self.values[pos] == a[m] if self.K else np.zeros(m.sum(), bool)
        tmp = np.full(m.sum(), -1, np.int64)
        tmp[hit] = pos[hit]
        out[m] = tmp
        return out


def _shifts(vspec, grid, spec):
    # a reference's own alignment (e.g. a fine teacher on the same aircraft: +-100 m) replaces the variant's
    al = (spec.get("alignment") if "alignment" in spec else vspec.get("alignment")) or {}
    if not al:
        return [(0.0, 0.0)], None
    g = [float(x) for x in al.get("grid_m", [0.0])]
    cx, cy = 0.0, 0.0
    px = al.get("parallax") or {}
    if px and float(px.get("height_m", 0) or 0) > 0 and spec.get("geo_satellite_lon", px.get("sat_lon")) is not None:
        from sit_fuse.tracking.motion import parallax_shift
        lon, lat = grid.center_lonlat()
        dlat, dlon = parallax_shift(lat, lon, float(px["height_m"]), float(spec.get("geo_satellite_lon",
                                                                                     px.get("sat_lon"))))
        cx, cy = float(dlon) * 111320.0 * np.cos(np.deg2rad(lat)), float(dlat) * 110540.0
    sh = [(cx + dx, cy + dy) for dx in g for dy in g]
    sd = float(al.get("sd_m", max(abs(x) for x in g) or 1.0))
    prior = np.array([np.exp(-0.5 * ((a - cx) ** 2 + (b - cy) ** 2) / sd ** 2) for a, b in sh])
    return sh, prior


def collapse_pixels(k, lab, K, weight=1.0, cluster_cap=None):
    """Pixel-footprint observation with an identity error model collapses to per-cluster positive / negative
    counts (sufficient statistics): rows (cluster, y) with weight = count. cluster_cap: neighbouring pixels are not
    independent, so one cluster counts for at most this many pixels per scene; its positive fraction is unchanged."""
    from scipy import sparse
    m = (k >= 0) & np.isin(lab, (POS, NEG))
    npos = np.bincount(k[m], weights=(lab[m] == POS).astype(float), minlength=K)
    nneg = np.bincount(k[m], weights=(lab[m] == NEG).astype(float), minlength=K)
    if cluster_cap:
        f = np.minimum(1.0, float(cluster_cap) / np.maximum(npos + nneg, 1.0))
        npos, nneg = npos * f, nneg * f
    ks = np.concatenate([np.flatnonzero(npos), np.flatnonzero(nneg)])
    y = np.concatenate([np.ones((npos > 0).sum()), np.zeros((nneg > 0).sum())])
    w = np.concatenate([npos[npos > 0], nneg[nneg > 0]]) * weight
    M = sparse.coo_matrix((np.ones(len(ks)), (np.arange(len(ks)), ks)), shape=(len(ks), K)).tocsr()
    return M, y, w


def build_observation(cfg, pair, spec, kidx, grid, K, vspec, rng):
    """One reference scene vs one cluster scene -> Observation (None when nothing labelled overlaps)."""
    from sit_fuse.weak.assign import Observation
    from sit_fuse.weak.footprint_ops import cluster_operator, footprint_index, footprint_matrix
    import rasterio
    with rasterio.open(pair["ref_path"]) as s:
        ref_res_m = abs(s.transform.a) * (111320.0 if s.crs and s.crs.is_geographic else 1.0)
    meta = dict(scene=pair["scene"], ref_path=pair["ref_path"])
    if not _is_coarse(ref_res_m, grid):
        lab = ref_on_grid(pair["ref_path"], spec, grid).ravel()
        M, y, w = collapse_pixels(kidx, lab, K, float(spec.get("weight", 1.0)),
                                  spec.get("cluster_weight_cap"))
        return Observation(pair["ref"], M, y, w=w, group=str(pair["group"]), meta=meta) if len(y) else None
    shifts, prior = _shifts(vspec, grid, spec)
    pad = max(abs(a) for sh in shifts for a in sh) if shifts else 0.0
    tri, tr, crs, shape, frac, X, _ = read_ref_window(pair["ref_path"], spec, grid, pad)
    lab = tri.ravel()
    valid = kidx.reshape(grid.shape) >= 0
    fpc = (ref_res_m / grid.res_m()) ** 2
    Ms, keep = [], None
    for sh in shifts:
        r, c = footprint_index(grid.transform, grid.shape, grid.crs, tr, shape, crs, sh)
        A, ids = footprint_matrix(r, c, shape, valid, spec.get("psf_sigma"), float(spec.get("min_cover", 0.5)), fpc)
        Ms.append((cluster_operator(A, kidx, K), ids))
        good = set(ids[np.isin(lab[ids], (POS, NEG))].tolist())
        keep = good if keep is None else keep & good
    keep = np.array(sorted(keep or []), np.int64)
    if not len(keep):
        return None
    w = np.ones(len(keep))
    mx = int((cfg.get("fit") or {}).get("max_cells_per_observation", 200_000))
    y_all = (lab[keep] == POS).astype(float)
    if len(keep) > mx:
        pos_i, neg_i = np.flatnonzero(y_all == 1), np.flatnonzero(y_all == 0)
        nn = max(0, mx - len(pos_i))
        pick = rng.choice(neg_i, min(nn, len(neg_i)), replace=False) if nn and len(neg_i) else np.zeros(0, int)
        sel = np.sort(np.concatenate([pos_i, pick]))
        w = np.where(y_all[sel] == 0, len(neg_i) / max(1, len(pick)), 1.0)
        keep, y_all = keep[sel], y_all[sel]
    M_list = [M[np.searchsorted(ids, keep)] for M, ids in Ms]
    v = frac.ravel()[keep] if frac is not None else None
    Xc = {k2: a.ravel()[keep] for k2, a in X.items()} or None
    w = w * float(spec.get("weight", 1.0))
    return Observation(pair["ref"], M_list, y_all, w=w, X=Xc, v=v, shift_prior=prior, shifts=shifts,
                       group=str(pair["group"]), meta=meta)


def _majority_counts(pair, spec, kidx, grid, K):
    """E0 majority: nearest-resampled teacher label per fine pixel -> per-cluster counts."""
    from sit_fuse.weak.footprint_ops import footprint_index
    tri, tr, crs, shape, _, _, _ = read_ref_window(pair["ref_path"], spec, grid)
    r, c = footprint_index(grid.transform, grid.shape, grid.crs, tr, shape, crs)
    r, c = np.floor(r).astype(int).ravel(), np.floor(c).astype(int).ravel()
    ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    lab = np.full(r.shape, INVALID, np.uint8)
    lab[ok] = tri[r[ok], c[ok]]
    return lab


def _model_scenes(sc, pr, model, splits, refs):
    s = sc[(sc.model == model) & sc.split.isin(splits)]
    p = pr[(pr.model == model) & pr.ref.isin(refs) & pr.primary & pr.split.isin(splits)] if len(pr) else pr
    return s, p


def _cluster_index(cfg, model, sc):
    p = _out(cfg, "cluster_index", f"{model}.npy")
    if os.path.exists(p):
        ci = ClusterIndex(np.zeros(0))
        ci.values = np.load(p)
        ci.K = len(ci.values)
        return ci
    vals = []
    for f in sc[sc.model == model].path:
        try:
            a, _, _ = read_clusters(cfg, f)
            vals.append(np.unique(a[np.isfinite(a)]))
        except Exception as e:  # noqa: BLE001
            LOG.warning("skip unreadable cluster map %s: %s", f, e)
    ci = ClusterIndex(np.concatenate(vals) if vals else np.zeros(0))
    np.save(p, ci.values)
    return ci


# ----------------------------------------------------------------------------------------------------- fit
def stage_fit(cfg, vname, force=False):
    from sit_fuse.weak.assign import WeakContextAssigner, count_assignment
    from sit_fuse.weak.error_models import ErrorModel
    vs = variants(cfg)
    if vname not in vs:
        raise SystemExit(f"unknown variant {vname}; one of {sorted(vs)}")
    v = vs[vname]
    kind = v.get("kind", "weak")
    done = _out(cfg, vname, "fit.json")
    if os.path.exists(done) and not force:
        LOG.info("%s: fit exists", vname)
        return json.load(open(done))
    if kind in ("resampled", "product"):
        out = dict(variant=vname, kind=kind, status="ok", note="no fit needed")
        _wjson(done, out)
        return out
    if kind == "patch":
        return stage_fit_patch(cfg, vname, v, force)
    sc, pr = _tables(cfg)
    if sc.empty:                       # nothing is stored, so the stage runs again once cluster maps exist
        LOG.warning("%s: no cluster scenes; not fitted", vname)
        return dict(variant=vname, kind=kind, status="no_scenes")
    refs_all = cfg.get("references") or {}
    teachers = [t for t in v.get("teachers") or [] if t in refs_all]
    missing = sorted(set(v.get("teachers") or []) - set(teachers))
    if missing:
        LOG.warning("%s: teachers %s not configured; continuing without them", vname, missing)
    fit_splits = list(v.get("fit_splits") or cfg.get("fit_splits") or ["train", "calibration"])
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    unc = cfg.get("uncertainty") or {}
    summary = dict(variant=vname, kind=kind, teachers=teachers, models={})
    for model in (cfg.get("cluster_maps") or {}) or sorted(set(sc.model)):
        ci = _cluster_index(cfg, model, sc)
        if not ci.K:
            summary["models"][model] = dict(status="no_clusters")
            continue
        scenes, pairs = _model_scenes(sc, pr, model, fit_splits, teachers)
        if pairs.empty:
            LOG.warning("%s/%s: no teacher matchups on the fit splits", vname, model)
            summary["models"][model] = dict(status="no_matchups")
            continue
        obs, majority = [], []
        cache = {}
        for _, p in pairs.iterrows():
            if p.path not in cache:
                try:
                    a, g, _ = read_clusters(cfg, p.path)
                except Exception as e:  # noqa: BLE001
                    LOG.warning("skip %s: %s", p.path, e)
                    continue
                cache.clear()
                cache[p.path] = (ci.map(a), g)
            kidx, g = cache[p.path]
            spec = refs_all[p.ref]
            try:
                if kind == "majority":
                    majority.append((kidx, _majority_counts(p, spec, kidx, g, ci.K)))
                    continue
                o = build_observation(cfg, p, spec, kidx, g, ci.K, v, rng)
            except Exception as e:  # noqa: BLE001
                LOG.warning("%s: observation %s x %s failed: %s", vname, p.scene, p.ref, e)
                continue
            if o is not None:
                obs.append(o)
        if kind == "majority":
            if not majority:
                summary["models"][model] = dict(status="no_observations")
                continue
            th, n = count_assignment(np.concatenate([m[0] for m in majority]),
                                     np.concatenate([m[1] for m in majority]), ci.K)
            tab = pd.DataFrame(dict(cluster=ci.values, p=th, n_eff=n, p_lo=th, p_hi=th, sd_data=np.nan,
                                    sd_label_noise=np.nan))
            _wcsv(_out(cfg, vname, f"assignment_{model}.csv"), tab)
            summary["models"][model] = dict(status="ok", n_scenes=int(len(majority)), K=ci.K)
            continue
        if kind == "self_train":
            obs += _pseudo_observations(cfg, v, model, ci, sc, fit_splits)
        if not obs:
            summary["models"][model] = dict(status="no_observations")
            continue
        ems = {}
        for t in {o.ref for o in obs}:
            if t in refs_all:
                ems[t] = ErrorModel.from_config(t, refs_all[t].get("error_model") or {"preset": "pixel_label"})
            else:
                ems[t] = ErrorModel.from_config(t, dict(kind="identity", c=float(v.get("pseudo_noise", 0.05)),
                                                        m=float(v.get("pseudo_noise", 0.05)), fit=[]))
        if v.get("error_models_from"):   # start from (and keep) another variant's fitted error models
            prev = _out(cfg, v["error_models_from"], f"error_models_{model}.csv")
            if os.path.exists(prev):
                for _, r in pd.read_csv(prev).iterrows():
                    if r["name"] in ems:
                        for k2 in ("a", "b", "c", "m"):
                            setattr(ems[r["name"]], k2, float(r[k2]))
        th_prior = v.get("theta_prior", cfg.get("theta_prior", [1.0, 1.0]))
        a = WeakContextAssigner(ci.K, ems, theta_prior=tuple(th_prior), fit_error=bool(v.get("fit_error", True)),
                                max_iter=int(v.get("max_iter", 500)))
        a.fit(obs)
        boot = a.bootstrap(obs, int(unc.get("n_boot", 20)), seed=int(cfg.get("seed", 0))) \
            if int(unc.get("n_boot", 20)) else None
        swaps = a.prior_swaps(obs, [{k: s for k, s in sw.items() if k in ems} for sw in unc.get("prior_swaps") or []])
        tab = a.table(boot, swaps, cluster_ids=ci.values)
        _wcsv(_out(cfg, vname, f"assignment_{model}.csv"), tab)
        _wcsv(_out(cfg, vname, f"error_models_{model}.csv"), a.error_table())
        if any(len(o.M) > 1 for o in obs):
            _wcsv(_out(cfg, vname, f"shifts_{model}.csv"), pd.DataFrame(a.best_shifts(obs)))
        summary["models"][model] = dict(status="ok", K=ci.K, n_observations=len(obs), converged=a.converged,
                                        loglik=float(a.loglik), n_clusters_observed=int((a.n_eff > 0).sum()),
                                        error_models=[m.to_dict() for m in a.models.values()],
                                        uncertainty=_unc_parts(tab))
    summary["status"] = "ok" if any(m.get("status") == "ok" for m in summary["models"].values()) else "no_fit"
    _wjson(done, summary)
    return summary


def _unc_parts(tab):
    w = tab.n_eff.clip(lower=0).values
    out = {}
    for c in ("sd_data", "sd_label_noise"):
        if c in tab and np.isfinite(tab[c]).any() and w.sum() > 0:
            m = np.isfinite(tab[c].values)
            out[c] = float(np.average(tab[c].values[m], weights=w[m] + 1e-12))
    return out


def _pseudo_observations(cfg, v, model, ci, sc, fit_splits):
    """E5: persistence pseudo labels from the base variant's products over co-registered frames."""
    from sit_fuse.weak.assign import Observation
    from sit_fuse.weak.self_train import balance_weights, persistent_pseudo_labels
    import rasterio
    base = v.get("base")
    if not base:
        LOG.warning("self_train variant without base; no pseudo labels")
        return []
    prod = _out(cfg, base, "products", model)
    groups = {}
    for _, r in sc[(sc.model == model) & sc.split.isin(fit_splits)].iterrows():
        f = os.path.join(prod, f"{r.scene}.tif")
        if not os.path.exists(f):
            continue
        with rasterio.open(f) as s:
            key = (str(s.crs), tuple(round(x, 9) for x in tuple(s.transform)[:6]), s.height, s.width)
        groups.setdefault(key, []).append((r, f))
    obs = []
    for key, items in groups.items():
        if len(items) < int(v.get("min_frames", 3)):
            continue
        stack = []
        for _, f in items:
            with rasterio.open(f) as s:
                stack.append(s.read(1))
        lab = persistent_pseudo_labels(np.stack(stack), float(v.get("t_hi", 0.8)), float(v.get("t_lo", 0.05)),
                                       int(v.get("min_frames", 3)), int(v.get("min_object_px", 4)))
        wts = balance_weights(lab, float(v.get("max_neg_per_pos", 20)))
        for r, _ in items:
            a, g, _ = read_clusters(cfg, r.path)
            kidx = ci.map(a)
            M, y, w = _collapse_weighted(kidx, lab.ravel(), wts, ci.K, float(v.get("weight", 0.3)))
            if len(y):
                obs.append(Observation("_pseudo", M, y, w=w, group=str(r.group), meta=dict(scene=r.scene)))
    LOG.info("E5 %s: %d pseudo-label observations from %d frame groups", model, len(obs), len(groups))
    return obs


def _collapse_weighted(k, lab, wts, K, weight):
    from scipy import sparse
    m = (k >= 0) & np.isin(lab, (POS, NEG))
    npos = np.bincount(k[m], weights=(lab[m] == POS) * wts[m], minlength=K)
    nneg = np.bincount(k[m], weights=(lab[m] == NEG) * wts[m], minlength=K)
    ks = np.concatenate([np.flatnonzero(npos), np.flatnonzero(nneg)])
    y = np.concatenate([np.ones((npos > 0).sum()), np.zeros((nneg > 0).sum())])
    w = np.concatenate([npos[npos > 0], nneg[nneg > 0]]) * weight
    M = sparse.coo_matrix((np.ones(len(ks)), (np.arange(len(ks)), ks)), shape=(len(ks), K)).tocsr()
    return M, y, w


# ----------------------------------------------------------------------------------------------------- E4 patch
def _inputs_for(v, scene):
    files = sorted(glob.glob(v.get("inputs", ""), recursive=True)) if v.get("inputs") else []
    for f in files:
        s = stem(f)
        if s in scene or scene in s:
            return f
    return None


def _read_inputs(path, bands=None):
    import rasterio
    with rasterio.open(path) as s:
        idx = [int(b) for b in bands] if bands else list(range(1, s.count + 1))
        x = s.read(idx).astype(np.float32)
        nd = s.nodata
        g = RGrid(s.crs, s.transform, (s.height, s.width))
    if nd is not None:
        x[x == nd] = np.nan
    return x, g


def stage_fit_patch(cfg, vname, v, force=False):
    import pickle

    from sit_fuse.weak.error_models import ErrorModel
    from sit_fuse.weak.footprint_ops import footprint_index
    from sit_fuse.weak.lsr import interval_targets, normalise, train_ensemble
    sc, pr = _tables(cfg)
    if sc.empty:
        LOG.warning("%s: no cluster scenes; not fitted", vname)
        return dict(variant=vname, kind="patch", status="no_scenes")
    refs_all = cfg.get("references") or {}
    teachers = [t for t in v.get("teachers") or [] if t in refs_all]
    fit_splits = list(v.get("fit_splits") or cfg.get("fit_splits") or ["train", "calibration"])
    model = v.get("model") or next(iter(cfg.get("cluster_maps") or {"default": None}))
    scenes, pairs = _model_scenes(sc, pr, model, fit_splits, teachers)
    tiles, stats = [], None
    tsz = int(v.get("tile", 256))
    em_src = v.get("error_models_from")
    for _, p in pairs.iterrows():
        f = _inputs_for(v, p.scene)
        if not f:
            LOG.warning("E4: no input raster for %s (inputs %s)", p.scene, v.get("inputs"))
            continue
        x, g = _read_inputs(f, v.get("bands"))
        valid = np.all(np.isfinite(x), 0)
        xn, stats = normalise(x, valid, stats)
        spec = refs_all[p.ref]
        em = ErrorModel.from_config(p.ref, spec.get("error_model") or {"preset": "pixel_label"})
        if em_src and os.path.exists(_out(cfg, em_src, f"error_models_{model}.csv")):
            t = pd.read_csv(_out(cfg, em_src, f"error_models_{model}.csv"))
            t = t[t["name"] == p.ref]
            for k2 in ("a", "b", "c", "m"):
                if len(t):
                    setattr(em, k2, float(t[k2].iloc[0]))
        tri, tr, crs, shape, frac, _, _ = read_ref_window(p.ref_path, spec, g)
        r, c = footprint_index(g.transform, g.shape, g.crs, tr, shape, crs)
        r, c = np.floor(r).astype(int), np.floor(c).astype(int)
        ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1]) & valid
        cell = np.where(ok, r * shape[1] + c, -1)
        lab = tri.ravel().astype(float)
        lab[~np.isin(tri.ravel(), (POS, NEG))] = np.nan
        lo, hi = interval_targets(np.where(np.isfinite(lab), lab, -1), em,
                                  frac.ravel() if frac is not None else None)
        for r0 in range(0, g.height, tsz):
            for c0 in range(0, g.width, tsz):
                ct = cell[r0:r0 + tsz, c0:c0 + tsz]
                if (ct >= 0).sum() < 0.25 * ct.size:
                    continue
                u, inv = np.unique(ct[ct >= 0], return_inverse=True)
                loc = np.full(ct.shape, -1, np.int64)
                loc[ct >= 0] = inv
                tiles.append(dict(x=xn[:, r0:r0 + tsz, c0:c0 + tsz], cell=loc, lo=lo[u], hi=hi[u]))
    if not tiles:
        out = dict(variant=vname, kind="patch", status="no_tiles")
        _wjson(_out(cfg, vname, "fit.json"), out)
        return out
    dev = "cuda" if v.get("gpu") and _cuda() else "cpu"
    members = train_ensemble(tiles, int(v.get("n_members", 5)), int(v.get("epochs", 30)), float(v.get("lr", 1e-3)),
                             int(v.get("width", 32)), int(v.get("depth", 3)), dev, int(cfg.get("seed", 0)), log=LOG)
    import torch
    torch.save([m.state_dict() for m in members], _out(cfg, vname, "members.pt"))
    with open(_out(cfg, vname, "norm_stats.pkl"), "wb") as f:
        pickle.dump(dict(stats=stats, in_ch=tiles[0]["x"].shape[0], width=int(v.get("width", 32)),
                         depth=int(v.get("depth", 3))), f)
    out = dict(variant=vname, kind="patch", status="ok", n_tiles=len(tiles), device=dev, model=model)
    _wjson(_out(cfg, vname, "fit.json"), out)
    return out


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ----------------------------------------------------------------------------------------------------- apply
def stage_apply(cfg, vname, shard=0, nshards=1, force=False):
    from sit_fuse.fusion.product_expert import write_expert_raster
    vs = variants(cfg)
    v = vs[vname]
    kind = v.get("kind", "weak")
    sc, pr = _tables(cfg)
    if sc.empty:
        LOG.warning("no scenes")
        return dict(status="no_scenes")
    asg = cfg.get("assignment") or {}
    t_pos, t_neg = float(asg.get("pos", 0.5)), float(asg.get("neg", 0.1))
    todo = sc.iloc[int(shard)::int(nshards)]
    members = None
    n_done = n_skip = n_fail = 0
    tables = {}
    for _, r in todo.iterrows():
        po = _out(cfg, vname, "products", r.model, f"{r.scene}.tif")
        lo_ = _out(cfg, vname, "labels", r.model, f"{r.scene}.tif")
        if os.path.exists(po) and os.path.exists(lo_) and not force:
            n_skip += 1
            continue
        try:
            a, g, tags = read_clusters(cfg, r.path)
        except Exception as e:  # noqa: BLE001
            LOG.warning("skip %s: %s", r.path, e)
            n_fail += 1
            continue
        p = q05 = q95 = None
        if kind in WEAK_KINDS + ("majority",):
            if r.model not in tables:
                tp = _out(cfg, vname, f"assignment_{r.model}.csv")
                tables[r.model] = pd.read_csv(tp) if os.path.exists(tp) else None
            t = tables[r.model]
            if t is None:
                LOG.warning("%s: no assignment for %s (run fit)", vname, r.model)
                n_fail += 1
                continue
            vals = t.cluster.values.astype(float)
            order = np.argsort(vals)
            vals = vals[order]
            flat = a.ravel()
            idx = np.searchsorted(vals, flat)
            idx = np.clip(idx, 0, len(vals) - 1)
            hit = np.isfinite(flat) & (vals[idx] == flat)

            def look(col):
                out = np.full(flat.shape, np.nan, np.float32)
                out[hit] = t[col].values[order][idx[hit]]
                return out.reshape(a.shape)
            p, q05, q95 = look("p"), look("p_lo"), look("p_hi")
        elif kind == "resampled":
            p = _resampled(cfg, v, pr, r, g)
            q05 = q95 = p
        elif kind == "product":
            p = _product_mask(v, r, g)
            q05 = q95 = p
        elif kind == "patch":
            if members is None:
                members = _load_members(cfg, vname)
            f = _inputs_for(v, r.scene)
            if not f or members is None:
                n_fail += 1
                continue
            from sit_fuse.weak.lsr import normalise, predict_ensemble
            x, g = _read_inputs(f, v.get("bands"))
            valid = np.all(np.isfinite(x), 0)
            xn, _ = normalise(x, valid, members[1]["stats"])
            p, q05, q95 = predict_ensemble(members[0], xn)
            p[~valid], q05[~valid], q95[~valid] = np.nan, np.nan, np.nan
        if p is None:
            LOG.warning("%s: no product for %s", vname, r.scene)
            n_fail += 1
            continue
        tg = dict(scene_time=str(r.scene_time), classifier_split=r.split, event=r.get("event", ""), variant=vname,
                  method=kind, teachers=",".join(v.get("teachers") or []), source_scene=r.scene)
        write_expert_raster(po, p, q05, q95, g.transform, g.crs, tags=tg)
        lab = np.full(p.shape, INVALID, np.uint8)
        fin = np.isfinite(p)
        lab[fin] = UNKNOWN
        lab[fin & (np.nan_to_num(q05, nan=-1) >= t_pos)] = POS
        lab[fin & (np.nan_to_num(q95, nan=2) <= t_neg)] = NEG
        _write_labels(lo_, lab, g, tg)
        n_done += 1
    out = dict(variant=vname, shard=int(shard), nshards=int(nshards), written=n_done, skipped=n_skip, failed=n_fail)
    _wjson(_out(cfg, vname, "apply", f"shard_{shard}_of_{nshards}.json"), out)
    return out


def _write_labels(path, lab, g, tags):
    import rasterio
    tmp = path + ".tmp.tif"
    with rasterio.open(tmp, "w", driver="GTiff", height=lab.shape[0], width=lab.shape[1], count=1, dtype="uint8",
                       crs=g.crs, transform=g.transform, nodata=INVALID, compress="deflate") as d:
        d.write(lab, 1)
        d.update_tags(**{k: str(v) for k, v in tags.items()}, codes="1=POS 0=NEG 2=UNKNOWN 255=INVALID")
    os.replace(tmp, path)


def _load_members(cfg, vname):
    import pickle

    import torch

    from sit_fuse.weak.lsr import patch_net
    mp, sp = _out(cfg, vname, "members.pt"), _out(cfg, vname, "norm_stats.pkl")
    if not (os.path.exists(mp) and os.path.exists(sp)):
        LOG.warning("%s: no trained members (run fit)", vname)
        return None
    with open(sp, "rb") as f:
        meta = pickle.load(f)
    nets = []
    for sd in torch.load(mp, map_location="cpu"):
        n = patch_net(meta["in_ch"], meta["width"], meta["depth"])
        n.load_state_dict(sd)
        nets.append(n.eval())
    return nets, meta


def _resampled(cfg, v, pr, r, g):
    from sit_fuse.weak.footprint_ops import footprint_index
    t = (v.get("teachers") or [v.get("teacher")])[0]
    spec = (cfg.get("references") or {}).get(t)
    if spec is None or pr.empty:
        return None
    m = pr[(pr.model == r.model) & (pr.scene == r.scene) & (pr.ref == t) & pr.primary]
    if m.empty:
        return None
    tri, tr, crs, shape, _, _, _ = read_ref_window(m.ref_path.iloc[0], spec, g)
    rr, cc = footprint_index(g.transform, g.shape, g.crs, tr, shape, crs)
    rr, cc = np.floor(rr).astype(int), np.floor(cc).astype(int)
    ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
    p = np.full(g.shape, np.nan, np.float32)
    lab = np.full(g.shape, INVALID, np.uint8)
    lab[ok] = tri[rr[ok], cc[ok]]
    p[lab == POS], p[lab == NEG] = 1.0, 0.0
    return p


def _product_mask(v, r, g):
    files = sorted(glob.glob(v.get("glob", ""), recursive=True))
    strip = v.get("strip")          # regex removed from the product's stem before matching (e.g. a processing suffix)
    name = {f: re.sub(strip, "", stem(f)) if strip else stem(f) for f in files}
    cand = [f for f in files if name[f] and (name[f] in r.scene or r.scene in name[f])]
    if not cand:
        return None
    spec = dict(value_map=v.get("value_map") or {1: "POS", 0: "NEG"}, band=v.get("band", 1),
                min_pos_frac=v.get("min_pos_frac", 0.5), min_neg_frac=v.get("min_neg_frac", 0.9))
    lab = ref_on_grid(cand[0], spec, g)
    p = np.full(g.shape, np.nan, np.float32)
    p[lab == POS], p[lab == NEG] = 1.0, 0.0
    return p


# ----------------------------------------------------------------------------------------------------- synthetic
def stage_synthetic(cfg, force=False):
    from sit_fuse.weak.synthetic import recovery_test
    p = _out(cfg, "synthetic.json")
    if os.path.exists(p) and not force:
        return json.load(open(p))
    s = dict((cfg.get("gate") or {}).get("synthetic") or {})
    res = recovery_test(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in s.items()})
    # binary-only diagnostic: what coarse detections alone can recover
    sb = {**s, "use_fraction": False}
    res["binary_only"] = recovery_test(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in sb.items()})
    res["binary_only"].pop("criteria", None)
    _wjson(p, res)
    return res


# ----------------------------------------------------------------------------------------------------- evaluate
def stage_evaluate(cfg, vname, force=False):
    import rasterio

    from sit_fuse.weak.evaluate import (DEFAULT_BINS, calibration_by_regime, disagreement_audit, risk_coverage,
                                        size_bin_skill)
    from sit_fuse.weak.footprint_ops import footprint_index
    odir = _out(cfg, vname, "evaluation")
    sp = os.path.join(odir, "summary.json")
    vs = variants(cfg)
    v = vs[vname]
    ev = cfg.get("evaluation") or {}
    report = [k for k in ev.get("report_only") or [] if k in (cfg.get("references") or {})]
    if os.path.exists(sp) and not force:
        old = json.load(open(sp))
        if sorted(old.get("report_only") or []) == sorted(report):
            return old                       # references added since -> evaluated again
    sc, pr = _tables(cfg)
    if sc.empty:
        LOG.warning("%s: no cluster scenes; not evaluated", vname)
        return dict(variant=vname, status="no_scenes")
    refs_all = cfg.get("references") or {}
    indep = [k for k in ev.get("independent") or _refs(cfg, "independent") if k in refs_all]
    teachers = [t for t in (v.get("teachers") or []) if t in refs_all] or \
        [k for k in _refs(cfg, "teacher")][:1]
    eval_splits = list(ev.get("eval_splits") or cfg.get("eval_splits") or ["test"])
    bins = tuple(ev.get("size_bins") or DEFAULT_BINS)
    maxpx = int(ev.get("max_pixels_per_scene", 200_000))
    rows = []
    status = dict(variant=vname, independent=indep, report_only=report, teacher=teachers)
    if pr.empty or not (indep or report):
        status["status"] = "no_independent_references"
        LOG.warning("%s: no independent references / pairs to evaluate", vname)
        _wjson(sp, status)
        return status
    ip = pr[pr.ref.isin(indep + report) & pr.primary & pr.split.isin(eval_splits)]
    for j, (_, p) in enumerate(ip.iterrows()):
        prod = _out(cfg, vname, "products", p.model, f"{p.scene}.tif")
        if not os.path.exists(prod):
            continue
        try:
            with rasterio.open(prod) as s:
                pp, lo, hi = s.read(1), s.read(2), s.read(3)
                g = RGrid(s.crs, s.transform, (s.height, s.width))
            lab = ref_on_grid(p.ref_path, refs_all[p.ref], g)
        except Exception as e:  # noqa: BLE001
            LOG.warning("evaluate %s x %s failed: %s", p.scene, p.ref, e)
            continue
        tp = np.full(g.shape, np.nan, np.float32)
        cell = np.full(g.shape, -1, np.int64)
        # first teacher (in the variant's order) that has a pair for this scene: a teacher with no granules (e.g.
        # FDCC absent from a tier) must not leave every scene without teacher cells (empty size bins)
        tm = pr.iloc[0:0]
        for tname in teachers:
            tm = pr[(pr.model == p.model) & (pr.scene == p.scene) & (pr.ref == tname) & pr.primary]
            if len(tm):
                break
        if len(tm):
            tri, tr, crs, shape, _, _, _ = read_ref_window(tm.ref_path.iloc[0], refs_all[tm.ref.iloc[0]], g)
            rr, cc = footprint_index(g.transform, g.shape, g.crs, tr, shape, crs)
            rr, cc = np.floor(rr).astype(int), np.floor(cc).astype(int)
            ok = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
            tl = np.full(g.shape, INVALID, np.uint8)
            tl[ok] = tri[rr[ok], cc[ok]]
            tp[tl == POS], tp[tl == NEG] = 1.0, 0.0
            cell[ok] = j * 10_000_000 + rr[ok] * shape[1] + cc[ok]
        known = np.isin(lab, (POS, NEG))
        ii = np.flatnonzero(known.ravel())
        rng = np.random.default_rng(j)   # same pixels for every variant (depends only on the reference)
        if len(ii) > maxpx:
            pos = ii[lab.ravel()[ii] == POS]
            neg = ii[lab.ravel()[ii] == NEG]
            neg = rng.choice(neg, max(0, maxpx - len(pos)), replace=False) if len(neg) else neg
            ii = np.sort(np.concatenate([pos, neg]))
        rows.append(pd.DataFrame(dict(key=f"{p.scene}|{p.ref}", pix=ii, p=pp.ravel()[ii],
                                      unc=(hi - lo).ravel()[ii], label=lab.ravel()[ii], teacher=tp.ravel()[ii],
                                      cell=cell.ravel()[ii], ref=p.ref, group=p.group, event=p.event,
                                      scene=p.scene)))
    if not rows:
        status["status"] = "no_matched_pixels"
        _wjson(sp, status)
        return status
    px = pd.concat(rows, ignore_index=True)
    px.to_parquet(os.path.join(odir, "pixels.parquet"), index=False)
    from sit_fuse.evaluation.reference_eval import auprc, brier, ece
    per_ref = []
    for rn, gdf in px.groupby("ref"):
        m = np.isfinite(gdf.p.values)
        y = (gdf.label.values[m] == POS).astype(float)
        if not m.sum():
            continue
        per_ref.append(dict(ref=rn, n=int(m.sum()), brier=brier(gdf.p.values[m], y), ece=ece(gdf.p.values[m], y),
                            auprc=auprc(gdf.p.values[m], y) if 0 < y.sum() < len(y) else np.nan,
                            coverage=float(m.mean())))
    _wcsv(os.path.join(odir, "per_reference.csv"), pd.DataFrame(per_ref))
    px = px[~px.ref.isin(report)].reset_index(drop=True)      # report-only references never enter the gated numbers
    if px.empty:
        status.update(status="no_matched_pixels", per_reference=per_ref)
        _wjson(sp, status)
        return status
    m = np.isfinite(px.p.values) & np.isfinite(px.teacher.values) & (px.cell.values >= 0)
    cc = pd.factorize(px.cell.values[m])[0] if m.any() else np.zeros(0, np.int64)
    sb = size_bin_skill(px.p.values[m], px.teacher.values[m], px.label.values[m], cc, bins,
                        n_boot=int(ev.get("n_boot", 200)))
    _wcsv(os.path.join(odir, "size_bin_skill.csv"), sb)
    # regimes: size bin of the pixel's teacher cell and event
    from sit_fuse.weak.evaluate import _bin_labels, cell_fraction
    fr = pd.Series(dtype=float)
    if m.any():
        uc, inv = np.unique(px.cell.values[m], return_inverse=True)
        f = cell_fraction(px.label.values[m], inv)
        fr = pd.Series(np.nan, index=px.index)
        fr.iloc[np.flatnonzero(m)] = f[inv]
    labs = _bin_labels(bins)
    sizes = np.full(len(px), "no_teacher", object)
    for (a, b), name in zip(zip(bins[:-1], bins[1:]), labs):
        with np.errstate(invalid="ignore"):
            k = (fr.values == 0) if b <= 1e-9 * 1.01 else (fr.values > a) & (fr.values <= b)
        sizes[np.nan_to_num(k, nan=0).astype(bool)] = name
    px["size_bin"] = sizes
    fin = np.isfinite(px.p.values)
    y = (px.label.values == POS).astype(float)
    mn = int(ev.get("min_regime_n", 50))
    cal = pd.concat([calibration_by_regime(px.p.values[fin], y[fin], px.size_bin.values[fin], min_n=mn)
                     .assign(regime_type="size_bin"),
                     calibration_by_regime(px.p.values[fin], y[fin], px.event.astype(str).values[fin], min_n=mn)
                     .assign(regime_type="event")], ignore_index=True)
    _wcsv(os.path.join(odir, "calibration_by_regime.csv"), cal)
    rc, aurc = risk_coverage(px.p.values[fin], y[fin], px.unc.values[fin] if np.isfinite(px.unc.values[fin]).all()
                             else None)
    _wcsv(os.path.join(odir, "risk_coverage.csv"), rc)
    if m.any():
        c = px[m].groupby("cell").agg(f_weak=("p", "mean"), teacher=("teacher", "first"),
                                      f_ref=("label", lambda s: float((s == POS).mean())), scene=("scene", "first"),
                                      ref=("ref", "first")).reset_index()
        aud, aud_sum = disagreement_audit(c, thr=float(ev.get("audit_threshold", 0.05)))
        _wcsv(os.path.join(odir, "disagreement_audit.csv"), aud)
    else:
        aud_sum = {}
    cal_ok = cal[(cal.n >= mn) & cal.ece.notna()]
    status.update(status="ok", n_pixels=int(len(px)), per_reference=per_ref, aurc=aurc,
                  max_ece=float(cal_ok.ece.max()) if len(cal_ok) else None,
                  size_bin_skill=sb.to_dict("records"), disagreement=aud_sum)
    _wjson(sp, status)
    return status


# ----------------------------------------------------------------------------------------------------- summary
def stage_summary(cfg):
    from sit_fuse.evaluation.reference_eval import paired_difference
    vs = variants(cfg)
    gate = cfg.get("gate") or {}
    e0 = [k for k, v in vs.items() if v.get("kind") in ("resampled", "majority", "product")
          and not v.get("report_only")]
    weak = [k for k, v in vs.items() if v.get("kind") in WEAK_KINDS + ("patch",) and not v.get("ablation_of")
            and not v.get("report_only")]
    rep_v = [k for k, v in vs.items() if v.get("report_only")]
    rep_r = list((cfg.get("evaluation") or {}).get("report_only") or [])
    px = {}
    for k in vs:
        f = _out(cfg, k, "evaluation", "pixels.parquet")
        if os.path.exists(f):
            px[k] = pd.read_parquet(f)
        else:
            LOG.warning("summary: no evaluation pixels for %s", k)
    syn = _out(cfg, "synthetic.json")
    syn_ok = bool(json.load(open(syn)).get("passed")) if os.path.exists(syn) else False
    out = dict(variants=sorted(vs), evaluated=sorted(px), e0=e0, weak=weak)
    if not px:   # no fine-reference pixels in the held-out split: still report the (data-free) synthetic check
        out.update(status="no_evaluations", beats_e0=False, subpixel_skill=False, calibrated=False,
                   synthetic_passed=syn_ok, synthetic_present=os.path.exists(syn))
        _wjson(_out(cfg, "weak_summary.json"), out)
        return out
    base = None
    for k, d in px.items():
        d = d[["key", "pix", "label", "group", "ref", "p"]].rename(columns={"p": f"p__{k}"})
        d[f"p__{k}"] = d[f"p__{k}"].astype(np.float32)
        base = d if base is None else base.merge(d, on=["key", "pix", "label", "group", "ref"], how="outer")
        del d
    px = {k: None for k in px}
    from sit_fuse.evaluation.reference_eval import brier
    scores = []
    for rn, g in base.groupby("ref"):
        y = (g.label.values == POS).astype(float)
        for k in px:
            m = np.isfinite(g[f"p__{k}"].values)
            if m.any():
                scores.append(dict(ref=rn, variant=k, n=int(m.sum()), brier=brier(g[f"p__{k}"].values[m], y[m])))
    sc = pd.DataFrame(scores)
    _wcsv(_out(cfg, "variant_scores.csv"), sc)
    report = []                              # report-only variants vs E3 on every reference; never judged
    if "E3" in px:
        for rn, g in base.groupby("ref"):
            for k in rep_v:
                if k in px:
                    report.append(dict(ref=rn, a=k, b="E3", **paired_difference(
                        g, f"p__{k}", "p__E3", metric="brier", n_boot=int(gate.get("n_boot", 500)),
                        fallback_group_col=gate.get("ci_fallback_group", "key") if gate.get(
                            "ci_fallback_group", "key") not in (None, False, "none") else None,
                        min_groups=int(gate.get("min_groups", 3)))))
    base = base[~base.ref.isin(rep_r)]
    if len(sc):
        sc = sc[~sc.ref.isin(rep_r)]
    if base.empty or sc.empty:
        out.update(status="no_evaluations", beats_e0=False, subpixel_skill=False, calibrated=False,
                   synthetic_passed=syn_ok, synthetic_present=os.path.exists(syn), report_only=report)
        _wjson(_out(cfg, "weak_summary.json"), out)
        return out
    cand_w = [k for k in weak if k in px]
    cand_0 = [k for k in e0 if k in px]
    best_w = sc[sc.variant.isin(cand_w)].groupby("variant").brier.mean().idxmin() if cand_w else None
    best_0 = sc[sc.variant.isin(cand_0)].groupby("variant").brier.mean().idxmin() if cand_0 else None
    comps = []
    fb = gate.get("ci_fallback_group", "key")   # scene|reference key when the held-out set has < min_groups days
    fb = None if fb in (None, False, "none") else fb
    min_pos = int(gate.get("min_positives", 30))
    if best_w and best_0:
        for rn, g in base.groupby("ref"):
            d = paired_difference(g, f"p__{best_w}", f"p__{best_0}", metric="brier",
                                  n_boot=int(gate.get("n_boot", 500)), fallback_group_col=fb,
                                  min_groups=int(gate.get("min_groups", 3)))
            comps.append(dict(ref=rn, a=best_w, b=best_0, **d))
    comp = pd.DataFrame(comps)
    if len(comp):   # too few positives / negatives, or a validation-only (ground) reference: reported, not judged
        vo = {k for k, v in (cfg.get("references") or {}).items() if v.get("role") == "validation_only"}
        comp["counts"] = (comp.n_pos >= min_pos) & (comp.n_neg >= min_pos) & ~comp.ref.isin(vo)
    _wcsv(_out(cfg, "weak_vs_e0.csv"), comp)
    need = int(gate.get("min_refs_beaten", 1))
    beaten = int(((comp.hi < 0) & comp.counts).sum()) if len(comp) else 0
    worse = int(((comp.lo > 0) & comp.counts).sum()) if len(comp) else 0
    beats = bool(beaten >= need and worse == 0)
    sub_bins = gate.get("subpixel_bins") or ["(0,0.01]", "(0.01,0.05]"]
    sub_ok, cal_ok, max_ece = False, False, None
    if best_w:
        es = _out(cfg, best_w, "evaluation", "summary.json")
        if os.path.exists(es):
            s = json.load(open(es))
            for r in s.get("size_bin_skill") or []:
                if r.get("size_bin") in sub_bins and r.get("n_pixels"):
                    lo = r.get("skill_lo")
                    if (lo is not None and np.isfinite(lo) and lo > 0) or (lo is None and (r.get("skill") or 0) > 0):
                        sub_ok = True
            max_ece = s.get("max_ece")
            cal_ok = bool(max_ece is not None and max_ece <= float(gate.get("max_ece", 0.1)))
    unc = {}
    if best_w and os.path.exists(_out(cfg, best_w, "fit.json")):
        f = json.load(open(_out(cfg, best_w, "fit.json")))
        unc = {m: d.get("uncertainty") for m, d in (f.get("models") or {}).items()}
    abl = sc[sc.variant.str.contains("_minus_")].to_dict("records") if len(sc) else []
    out.update(ci_group_levels=sorted(set(comp.group_level)) if len(comp) and "group_level" in comp else [])
    out.update(status="ok", best_weak=best_w, best_e0=best_0, beats_e0=beats, n_refs_beaten=beaten,
               n_refs_worse=worse, subpixel_skill=sub_ok, calibrated=cal_ok, max_ece=max_ece,
               synthetic_passed=syn_ok, synthetic_present=os.path.exists(syn), uncertainty_parts=unc, ablations=abl,
               report_only=report,
               comparisons=comp.to_dict("records") if len(comp) else [])
    _wjson(_out(cfg, "weak_summary.json"), out)
    return out


# ----------------------------------------------------------------------------------------------------- main
# ----------------------------------------------------------------------------------------------------- diversity
def stage_diversity(cfg, force=False):
    """Per-cluster positive fraction of each teacher (fit splits) and of the pooled independent references (every
    split; diagnostic anchor only) -> diversity.json, diversity_pairs.csv (sit_fuse.weak.diversity)."""
    from sit_fuse.weak.diversity import teacher_diversity
    done = _out(cfg, "diversity.json")
    refs = cfg.get("references") or {}
    teach = [k for k, v in refs.items() if v.get("role", "teacher") == "teacher"]
    if os.path.exists(done) and not force:
        old = json.load(open(done))
        if old.get("teachers", teach) == teach:
            return old
    sc, pr = _tables(cfg)
    indep = [k for k in (cfg.get("evaluation") or {}).get("independent") or [] if k in refs]
    if sc.empty or pr.empty or len(teach) < 1:
        out = dict(status="no_scenes" if sc.empty else "no_matchups")
        LOG.warning("diversity: %s", out["status"])
        return out
    fit_splits = list(cfg.get("fit_splits") or ["train", "calibration"])
    a = cfg.get("assignment") or {}
    out = dict(status="ok", teachers=teach, anchor=indep, models={})
    for model in (cfg.get("cluster_maps") or {}) or sorted(set(sc.model)):
        ci = _cluster_index(cfg, model, sc)
        if not ci.K:
            continue
        npos = {k: np.zeros(ci.K) for k in teach + ["__anchor__"]}
        nall = {k: np.zeros(ci.K) for k in teach + ["__anchor__"]}
        p = pr[(pr.model == model) & pr.primary & (pr.ref.isin(indep) | pr.ref.isin(teach) & pr.split.isin(fit_splits))]
        cache = {}
        for _, r in p.iterrows():
            if r.path not in cache:
                try:
                    c, g, _ = read_clusters(cfg, r.path)
                except Exception as e:  # noqa: BLE001
                    LOG.warning("skip %s: %s", r.path, e)
                    continue
                cache.clear()
                cache[r.path] = (ci.map(c), g)
            kidx, g = cache[r.path]
            try:
                lab = _majority_counts(r, refs[r.ref], kidx, g, ci.K)
            except Exception as e:  # noqa: BLE001
                LOG.warning("diversity: %s x %s failed: %s", r.scene, r.ref, e)
                continue
            key = r.ref if r.ref in teach else "__anchor__"
            m = (kidx >= 0) & np.isin(lab, (POS, NEG))
            npos[key] += np.bincount(kidx[m], weights=(lab[m] == POS).astype(float), minlength=ci.K)
            nall[key] += np.bincount(kidx[m], minlength=ci.K)
        fr = {k: (np.where(nall[k] > 0, npos[k] / np.maximum(nall[k], 1), np.nan), nall[k]) for k in npos}
        anchor = fr.pop("__anchor__")
        pairs, summ = teacher_diversity(fr, anchor if np.isfinite(anchor[0]).any() else None,
                                        pos=float(a.get("pos", 0.5)), neg=float(a.get("neg", 0.1)),
                                        min_pixels=int((cfg.get("diversity") or {}).get("min_pixels", 20)))
        _wcsv(_out(cfg, f"diversity_pairs_{model}.csv"), pairs)
        out["models"][model] = summ
    _wjson(done, out)
    return out


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--stage", choices=["index", "fit", "apply", "synthetic", "evaluate", "summary", "diversity", "all"])
    ap.add_argument("--variant")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list-variants", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.list_variants:
        print("\n".join(variants(cfg)))
        return 0
    if a.stage == "index":
        stage_index(cfg, a.force)
    elif a.stage == "fit":
        print(json.dumps(stage_fit(cfg, a.variant, a.force), default=str)[:3000])
    elif a.stage == "apply":
        print(json.dumps(stage_apply(cfg, a.variant, a.shard, a.nshards, a.force), default=str))
    elif a.stage == "synthetic":
        print(json.dumps(stage_synthetic(cfg, a.force), default=str)[:3000])
    elif a.stage == "evaluate":
        print(json.dumps(stage_evaluate(cfg, a.variant, a.force), default=str)[:3000])
    elif a.stage == "summary":
        print(json.dumps(stage_summary(cfg), default=str)[:3000])
    elif a.stage == "diversity":
        print(json.dumps(stage_diversity(cfg, a.force), default=str)[:3000])
    elif a.stage == "all":
        stage_index(cfg, a.force)
        stage_synthetic(cfg, a.force)
        order = _ordered(variants(cfg))
        for k in order:
            stage_fit(cfg, k, a.force)
            stage_apply(cfg, k, force=a.force)
        for k in order:
            stage_evaluate(cfg, k, a.force)
        stage_diversity(cfg, a.force)
        print(json.dumps(stage_summary(cfg), default=str)[:3000])
    else:
        ap.error("--stage or --list-variants required")
    return 0


def _ordered(vs):
    """Variants in dependency order (self_train after its base, error_models_from after its source)."""
    out, seen = [], set()

    def visit(k):
        if k in seen or k not in vs:
            return
        seen.add(k)
        for d in (vs[k].get("base"), vs[k].get("error_models_from")):
            if d:
                visit(d)
        out.append(k)
    for k in vs:
        visit(k)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
