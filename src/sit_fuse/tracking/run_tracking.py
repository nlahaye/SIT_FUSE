"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Cross-scale, cross-expert object tracking runner (any target, any calibrated probability products).

Stages (each skips completed outputs, warns and continues on missing inputs, exits 3 if any item failed;
--shard k --nshards n splits events)
    objects    per time: superlevel objects + split-tree persistence + per-expert cluster histograms
                                                          -> <out>/objects/<event>/<t>.parquet, <t>.npz
    crosswalk  cluster crosswalks anchor expert -> other experts (co-located OT or Gromov-Wasserstein), bootstrap
               stability, concept probabilities          -> <out>/crosswalk/<expert>.json, crosswalk_summary.csv
    motion     per consecutive pair: object displacements from the configured provider
                                                          -> <out>/motion/<event>/<t>.json
    tracks     tracking graph (continuation/birth/death/merge/split/unobserved) + exports
                                                          -> <out>/tracks/<event>/{tracks,events,links}.csv
                                                             <out>/exports/<event>/mask_<t>.tif, tracks.gpkg
    updates    attach LEO / airborne objects to tracks    -> <out>/updates/<event>/<expert>.csv
    evaluate   against vector / raster references; continuity, calibration
                                                          -> <out>/evaluation/<event>/<ref>.csv, summary.json

Exports are compatible with fire_spread_compare: mask_<t>.tif series (model type raster_series, time_regex
"mask_(\\d{8}T\\d{4})", threshold 0.5) and tracks.gpkg layers "perimeter" (polygons) and "front" (lines) with a
`time` column (observation type vector, geometry_role auto).

Configuration (YAML)
    out_dir, target, target_kind (advected | growing), grids{name: {crs, bounds, res}},
    events[{name, start, end, step_minutes, grid}],
    products{path (glob; {event} {grid} placeholders), band (p_fused), sd_band (sd_fused)},
    cluster_maps{expert: glob}, cluster_max_dt_minutes,
    objects{thresholds, track_threshold, min_pixels, min_persistence},
    crosswalk{anchor, method (colocated | gromov), concepts{cluster: concept}, n_boot},
    motion{provider (none | ot | wind | ot+wind), wind{path ({event} placeholder), u_band, v_band, max_dt_minutes}, floor, reg, reg_m,
           max_points},
    tracks{weights, max_speed_mps, max_cost, max_gap_minutes, min_observable, split_frac, merge_frac, tau},
    observability{sza_max, degraded_times (CSV start,end), require_finite},
    updates{experts{name: glob}, band, max_dt_minutes, max_dist_m},
    references{name: {kind (vector | raster), path, time_column, band, threshold, role (perimeter | front | auto),
               max_dt_minutes, independent, tol_km, pos_values, neg_values, calibration}}
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os

import numpy as np
import pandas as pd
import yaml

from sit_fuse.fusion.align import Grid, file_time
from sit_fuse.tracking import associate as AS
from sit_fuse.tracking import correspond as CO
from sit_fuse.tracking import metrics as ME
from sit_fuse.tracking import motion as MO
from sit_fuse.tracking import objects as OB

LOG = logging.getLogger("run_tracking")


# ------------------------------------------------------------------------------------------------- config / io
def load_cfg(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k in ("objects", "crosswalk", "motion", "tracks", "observability", "updates", "references", "cluster_maps"):
        cfg.setdefault(k, {})
    cfg["objects"].setdefault("thresholds", [0.3, 0.5, 0.7])
    cfg["objects"].setdefault("track_threshold", 0.5)
    cfg.setdefault("target_kind", "advected")
    return cfg


def _tkey(t):
    return pd.Timestamp(t).strftime("%Y%m%dT%H%M")


def _shard(items, k, n):
    return [x for i, x in enumerate(items) if i % n == k]


def _grid(cfg, ev):
    g = cfg["grids"][ev.get("grid") or (ev.get("grids") or [None])[0]]
    return Grid.from_cfg(g)


def _pix_m(grid):
    X, Y, _ = OB.metric_xy(grid.transform, grid.shape, grid.crs)
    dx = float(np.abs(np.diff(X[0, :2]))[0]) if grid.shape[1] > 1 else grid.res_m()
    dy = float(np.abs(np.diff(Y[:2, 0]))[0]) if grid.shape[0] > 1 else grid.res_m()
    return X, Y, dx, dy


def read_band(path, grid, band=None, method="average"):
    """Band (by description, else index 1) reprojected to grid, + tags."""
    import rasterio
    from sit_fuse.fusion.align import _reproject
    with rasterio.open(path) as s:
        desc = list(s.descriptions)
        if isinstance(band, int):
            bi = band
        elif band and band in desc:
            bi = desc.index(band) + 1
        else:
            bi = 1
        arr = s.read(bi).astype(np.float32)
        if s.nodata is not None:
            arr[arr == s.nodata] = np.nan
        tags = s.tags()
        return _reproject(arr, s.transform, s.crs, grid, method), tags


def _index(pattern, fmt=None):
    """[(time, path)] for a glob (time from tags / filename)."""
    import rasterio
    pat = pattern.format(**(fmt or {})) if fmt else pattern
    out = []
    for f in sorted(glob.glob(pat, recursive=True)):
        try:
            with rasterio.open(f) as s:
                t = file_time(f, s.tags())
        except Exception as e:  # noqa: BLE001 - unreadable rasters are skipped with a warning
            LOG.warning("skip unreadable raster %s: %s", f, e)
            continue
        if pd.notna(t):
            out.append((t, f))
    return out


def _nearest(index, t, max_dt_minutes):
    if not index:
        return None
    dts = [abs((ti - t).total_seconds()) for ti, _ in index]
    k = int(np.argmin(dts))
    return index[k][1] if dts[k] <= max_dt_minutes * 60 else None


def _evfmt(ev):
    """Placeholders for paths: {event}, {base} (event name without a _<window> suffix), {grid}."""
    import re
    return dict(event=ev["name"], base=re.sub(r"_\d+$", "", ev["name"]),
                grid=ev.get("grid") or (ev.get("grids") or [""])[0])


def _in_event(t, ev):
    return pd.Timestamp(ev["start"], tz="UTC") <= t <= pd.Timestamp(ev["end"], tz="UTC")


def _product_files(cfg, ev):
    pr = cfg["products"]
    idx = _index(pr["path"], _evfmt(ev))
    return [(t, f) for t, f in idx if _in_event(t, ev)]


def _degraded(cfg):
    p = (cfg["observability"] or {}).get("degraded_times")
    if not p or not os.path.exists(p):
        return []
    df = pd.read_csv(p)
    if not {"start", "end"} <= set(df.columns):
        LOG.warning("degraded_times %s needs start,end columns", p)
        return []
    return [(pd.Timestamp(a, tz="UTC") if pd.Timestamp(a).tzinfo is None else pd.Timestamp(a),
             pd.Timestamp(b, tz="UTC") if pd.Timestamp(b).tzinfo is None else pd.Timestamp(b))
            for a, b in zip(df.start, df.end)]


def observable_mask(cfg, t, p, grid, degraded=None):
    ob = cfg["observability"] or {}
    m = np.isfinite(p) if ob.get("require_finite", True) else np.ones(p.shape, bool)
    if ob.get("sza_max") is not None:
        xs, ys = OB.pixel_coords(grid.transform, grid.shape)
        if OB.is_geographic(grid.crs):
            lon, lat = np.meshgrid(xs, ys)
            m &= MO.solar_zenith(t, lat, lon) <= float(ob["sza_max"])
    for a, b in degraded or []:
        if a <= t <= b:
            m[:] = False
    return m


# ------------------------------------------------------------------------------------------------- objects
def stage_objects(cfg, shard=0, nshards=1):
    oc = cfg["objects"]
    failed = 0
    cl_idx = {k: _index(v) for k, v in (cfg["cluster_maps"] or {}).items()}
    for k, v in cl_idx.items():
        if not v:
            LOG.warning("no cluster maps for expert %s", k)
    for ev in _shard(cfg["events"], shard, nshards):
        grid = _grid(cfg, ev)
        files = _product_files(cfg, ev)
        if not files:
            LOG.warning("event %s: no products", ev["name"])
            continue
        od = os.path.join(cfg["out_dir"], "objects", ev["name"])
        os.makedirs(od, exist_ok=True)
        for t, f in files:
            out = os.path.join(od, _tkey(t) + ".parquet")
            if os.path.exists(out):
                continue
            try:
                p, _ = read_band(f, grid, cfg["products"].get("band", "p_fused"))
                sd = None
                if cfg["products"].get("sd_band"):
                    try:
                        sd, _ = read_band(f, grid, cfg["products"]["sd_band"])
                    except Exception:  # noqa: BLE001 - sd is optional
                        sd = None
                tab, labs = OB.extract_objects(p, grid.transform, grid.crs, oc["thresholds"],
                                               oc.get("min_pixels", 2), oc.get("min_persistence", 0.05), sd=sd)
                tt = float(oc["track_threshold"])
                lab_t = labs[min(labs, key=lambda k: abs(k - tt))]
                for ex, idx in cl_idx.items():
                    cf = _nearest(idx, t, cfg.get("cluster_max_dt_minutes", 30))
                    col = f"hist_{ex}"
                    tab[col] = None
                    if cf is None:
                        continue
                    cm, _ = read_band(cf, grid, None, "nearest")
                    h = OB.cluster_histograms(lab_t, OB.cluster_values(cm))
                    tab[col] = [json.dumps(h.get(int(o), {})) for o in tab.object_id]
                tab.insert(0, "time", t)
                np.savez_compressed(out[:-8] + ".npz", p=p.astype(np.float32),
                                    **{f"lab_{k:.2f}": v for k, v in labs.items()})
                tab.to_parquet(out, index=False)
            except Exception as e:  # noqa: BLE001 - failures are counted, other items continue
                LOG.error("objects %s %s: %s", ev["name"], f, e)
                failed += 1
    return 3 if failed else 0


def _load_obj(cfg, ev, tk):
    base = os.path.join(cfg["out_dir"], "objects", ev["name"], tk)
    tab = pd.read_parquet(base + ".parquet")
    z = np.load(base + ".npz")
    tt = float(cfg["objects"]["track_threshold"])
    keys = [k for k in z.files if k.startswith("lab_")]
    k = min(keys, key=lambda s: abs(float(s[4:]) - tt))
    thr = float(k[4:])
    sub = tab[np.isclose(tab.threshold, thr)].reset_index(drop=True)
    return sub, z[k], z["p"]


def _times(cfg, ev):
    d = os.path.join(cfg["out_dir"], "objects", ev["name"])
    return sorted(os.path.basename(f)[:-8] for f in glob.glob(os.path.join(d, "*.parquet")))


# ------------------------------------------------------------------------------------------------- crosswalk
def stage_crosswalk(cfg):
    cw = cfg["crosswalk"] or {}
    experts = list(cfg["cluster_maps"] or {})
    if len(experts) < 1:
        LOG.warning("crosswalk: no cluster_maps configured")
        return 0
    anchor = cw.get("anchor", experts[0])
    od = os.path.join(cfg["out_dir"], "crosswalk")
    os.makedirs(od, exist_ok=True)
    summ = os.path.join(od, "crosswalk_summary.csv")
    if os.path.exists(summ):
        return 0
    idx = {k: _index(v) for k, v in cfg["cluster_maps"].items()}
    concepts = {int(k): v for k, v in (cw.get("concepts") or {}).items()}
    rows, failed = [], 0
    rng = np.random.default_rng(cw.get("seed", 0))
    for ex in experts:
        out = os.path.join(od, f"{ex}.json")
        try:
            pairs = []                                   # per-time (la, lb) on the event grid
            for ev in cfg["events"]:
                grid = _grid(cfg, ev)
                for ta, fa in idx.get(anchor, []):
                    if not _in_event(ta, ev):
                        continue
                    fb = fa if ex == anchor else _nearest(idx.get(ex, []), ta, cfg.get("cluster_max_dt_minutes", 30))
                    if fb is None:
                        continue
                    la, _ = read_band(fa, grid, None, "nearest")
                    lb, _ = read_band(fb, grid, None, "nearest")
                    pairs.append((OB.cluster_values(la), OB.cluster_values(lb)))
            if not pairs:
                LOG.warning("crosswalk %s: no co-located times with anchor %s", ex, anchor)
                continue
            method = cw.get("method", "colocated")

            def couple(sel):
                if method == "gromov":
                    acc_a, acc_b = {}, {}
                    for i in sel:
                        CO.adjacency_structure(pairs[i][0], accum=acc_a)
                        CO.adjacency_structure(pairs[i][1], accum=acc_b)
                    ua, Ca, pa = CO.structure_matrix(acc_a)
                    ub, Cb, pb = CO.structure_matrix(acc_b)
                    return ua, ub, CO.gromov_coupling(Ca, Cb, pa, pb, cw.get("epsilon"))
                la = np.concatenate([pairs[i][0].ravel() for i in sel])
                lb = np.concatenate([pairs[i][1].ravel() for i in sel])
                return CO.colocated_coupling(la, lb)
            allsel = list(range(len(pairs)))
            ua, ub, P = couple(allsel)
            boots = [couple(list(rng.integers(0, len(pairs), len(pairs)))) for _ in range(int(cw.get("n_boot", 20)))]
            stab = CO.stability(ua, ub, P, boots)
            cp, cnames = CO.concept_probabilities(ua, ub, P, concepts)
            with open(out, "w") as f:
                json.dump(dict(anchor=anchor, expert=ex, method=method, ua=ua.tolist(), ub=ub.tolist(),
                               P=P.tolist(), stability=stab, concepts=cnames,
                               concept_probs={str(k): v for k, v in cp.items()}), f)
            rows.append(dict(expert=ex, anchor=anchor, method=method, n_times=len(pairs), n_a=len(ua), n_b=len(ub),
                             stability=stab))
        except Exception as e:  # noqa: BLE001
            LOG.error("crosswalk %s: %s", ex, e)
            failed += 1
    if not failed:
        pd.DataFrame(rows).to_csv(summ, index=False)
    return 3 if failed else 0


def _concept_hists(cfg, tab):
    """{object_id: concept histogram} averaged over experts with crosswalks (raw anchor hist otherwise)."""
    od = os.path.join(cfg["out_dir"], "crosswalk")
    cols = [c for c in tab.columns if c.startswith("hist_")]
    cws = {}
    for c in cols:
        p = os.path.join(od, f"{c[5:]}.json")
        if os.path.exists(p):
            with open(p) as f:
                cws[c] = {int(k): v for k, v in json.load(f)["concept_probs"].items()}
    out = {}
    for _, o in tab.iterrows():
        acc, n = {}, 0
        for c in cols:
            h = json.loads(o[c]) if isinstance(o[c], str) else None
            if not h:
                continue
            h = {int(k): v for k, v in h.items()}
            if c in cws:
                h = CO.to_concept_histogram(h, cws[c])
            elif cws:
                continue                                # do not mix raw ids with concepts
            for k, v in h.items():
                acc[k] = acc.get(k, 0.0) + v
            n += 1
            if not cws:
                break                                   # raw ids: only the first expert is comparable over time
        if n:
            out[int(o.object_id)] = {k: v / n for k, v in acc.items()}
    return out


# ------------------------------------------------------------------------------------------------- motion
def _wind_index(cfg, ev=None):
    """Wind rasters (bands u / v in m/s, earth-relative); the path may hold an {event} placeholder."""
    w = (cfg["motion"] or {}).get("wind") or {}
    return _index(w["path"], _evfmt(ev) if ev else None) if w.get("path") else []


def stage_motion(cfg, shard=0, nshards=1):
    mc = cfg["motion"] or {}
    prov = mc.get("provider", "ot" if cfg["target_kind"] == "advected" else "none")
    failed = 0
    for ev in _shard(cfg["events"], shard, nshards):
        widx = _wind_index(cfg, ev) if "wind" in prov else []
        if "wind" in prov and not widx:
            LOG.warning("event %s: motion provider %s but no wind files; wind terms fall back to OT / zero motion",
                        ev["name"], prov)
        grid = _grid(cfg, ev)
        X, Y, _, _ = _pix_m(grid)
        ts = _times(cfg, ev)
        od = os.path.join(cfg["out_dir"], "motion", ev["name"])
        os.makedirs(od, exist_ok=True)
        for i, tk in enumerate(ts):
            out = os.path.join(od, tk + ".json")
            if os.path.exists(out):
                continue
            try:
                tab, lab, p0 = _load_obj(cfg, ev, tk)
                t0 = pd.Timestamp(pd.to_datetime(tk, format="%Y%m%dT%H%M"), tz="UTC")
                p1, dt = None, float(ev.get("step_minutes", 10)) * 60
                if i + 1 < len(ts):
                    _, _, p1 = _load_obj(cfg, ev, ts[i + 1])
                    dt = (pd.Timestamp(pd.to_datetime(ts[i + 1], format="%Y%m%dT%H%M"), tz="UTC")
                          - t0).total_seconds()
                wind = None
                wf = _nearest(widx, t0, ((mc.get("wind") or {}).get("max_dt_minutes", 90))) if widx else None
                if wf:
                    w = mc["wind"]
                    u, _ = read_band(wf, grid, w.get("u_band", "u"), "average")
                    v, _ = read_band(wf, grid, w.get("v_band", "v"), "average")
                    wind = (u, v)
                d = MO.displacements(prov, tab, lab, p0=p0, p1=p1, X=X, Y=Y, wind=wind, dt_s=dt,
                                     floor=mc.get("floor", cfg["objects"]["thresholds"][0]), reg=mc.get("reg", 0.05),
                                     reg_m=mc.get("reg_m", 1.0), max_points=mc.get("max_points", 1500),
                                     scale_m=mc.get("scale_m"))
                for v in d.values():
                    v["dt_s"] = dt
                with open(out, "w") as f:
                    json.dump({str(k): v for k, v in d.items()}, f)
            except Exception as e:  # noqa: BLE001
                LOG.error("motion %s %s: %s", ev["name"], tk, e)
                failed += 1
    return 3 if failed else 0


# ------------------------------------------------------------------------------------------------- tracks
def _write_mask(path, mask, grid, t):
    import rasterio
    with rasterio.open(path, "w", driver="GTiff", height=grid.shape[0], width=grid.shape[1], count=1,
                       dtype="uint8", crs=grid.crs, transform=grid.transform, compress="deflate", nodata=255) as d:
        d.write(mask.astype(np.uint8), 1)
        d.update_tags(scene_time=pd.Timestamp(t).isoformat())


def _polys(mask, grid):
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union
    g = [shape(s) for s, v in shapes(mask.astype(np.uint8), mask=mask.astype(bool), transform=grid.transform)
         if v == 1]
    return unary_union(g) if g else None


def export_series(cfg, ev, grid, times, masks, prev_cum=None):
    """Per-time masks (cumulative for growing targets) + perimeter / front GeoPackage."""
    import geopandas as gpd
    od = os.path.join(cfg["out_dir"], "exports", ev["name"])
    os.makedirs(od, exist_ok=True)
    growing = cfg["target_kind"] == "growing"
    cum = prev_cum
    per, fr = [], []
    _, _, dx, dy = _pix_m(grid)
    half = 0.5 * grid.res
    for t, m in zip(times, masks):
        cur = m if not growing else (m if cum is None else (cum | m))
        mp = os.path.join(od, f"mask_{_tkey(t)}.tif")
        if not os.path.exists(mp):
            _write_mask(mp, cur, grid, t)
        poly = _polys(cur, grid)
        if poly is not None:
            per.append(dict(time=t.isoformat(), area_km2=float(cur.sum()) * dx * dy / 1e6, geometry=poly))
            if cum is not None and growing:
                new = _polys(cur & ~cum, grid)
                if new is not None:
                    f = poly.boundary.intersection(new.buffer(half))
                    if not f.is_empty and f.geom_type in ("LineString", "MultiLineString", "GeometryCollection"):
                        fr.append(dict(time=t.isoformat(), geometry=f))
        cum = cur
    gp = os.path.join(od, "tracks.gpkg")
    if per:
        gpd.GeoDataFrame(per, geometry="geometry", crs=grid.crs).to_file(
            gp, layer="perimeter", driver="GPKG")
    if fr:
        g = gpd.GeoDataFrame(fr, geometry="geometry", crs=grid.crs).explode(index_parts=False)
        g = g[g.geom_type.isin(["LineString", "MultiLineString"])]
        if len(g):
            g.to_file(gp, layer="front", driver="GPKG")
    return cum


def stage_tracks(cfg, shard=0, nshards=1):
    tc = dict(cfg["tracks"] or {})
    degraded = _degraded(cfg)
    failed = 0
    for ev in _shard(cfg["events"], shard, nshards):
        od = os.path.join(cfg["out_dir"], "tracks", ev["name"])
        if os.path.exists(os.path.join(od, "tracks.csv")):
            continue
        ts = _times(cfg, ev)
        if not ts:
            LOG.warning("tracks %s: no objects", ev["name"])
            continue
        try:
            grid = _grid(cfg, ev)
            _, _, dx, dy = _pix_m(grid)
            trk = AS.Tracker(dx, dy, **tc)
            times, masks = [], []
            for tk in ts:
                t = pd.Timestamp(pd.to_datetime(tk, format="%Y%m%dT%H%M"), tz="UTC")
                tab, lab, p = _load_obj(cfg, ev, tk)
                mp = os.path.join(cfg["out_dir"], "motion", ev["name"], tk + ".json")
                mot = {}
                if os.path.exists(mp):
                    with open(mp) as f:
                        mot = {int(k): v for k, v in json.load(f).items()}
                else:
                    LOG.warning("tracks %s %s: no motion, assuming zero", ev["name"], tk)
                trk.step(t, tab, lab, _concept_hists(cfg, tab), mot, observable_mask(cfg, t, p, grid, degraded))
                times.append(t)
                masks.append(lab > 0)
            os.makedirs(od, exist_ok=True)
            rows, events, links = trk.tables()
            export_series(cfg, ev, grid, times, masks)
            rows.to_csv(os.path.join(od, "tracks.csv"), index=False)
            events.to_csv(os.path.join(od, "events.csv"), index=False)
            links.to_csv(os.path.join(od, "links.csv"), index=False)
        except Exception as e:  # noqa: BLE001
            LOG.error("tracks %s: %s", ev["name"], e)
            failed += 1
    return 3 if failed else 0


# ------------------------------------------------------------------------------------------------- updates
def stage_updates(cfg, shard=0, nshards=1):
    uc = cfg["updates"] or {}
    oc = cfg["objects"]
    failed = 0
    for ev in _shard(cfg["events"], shard, nshards):
        tp = os.path.join(cfg["out_dir"], "tracks", ev["name"], "tracks.csv")
        if not os.path.exists(tp):
            LOG.warning("updates %s: no tracks yet", ev["name"])
            continue
        tracks = pd.read_csv(tp)
        grid = _grid(cfg, ev)
        od = os.path.join(cfg["out_dir"], "updates", ev["name"])
        os.makedirs(od, exist_ok=True)
        for ex, pat in (uc.get("experts") or {}).items():
            out = os.path.join(od, f"{ex}.csv")
            if os.path.exists(out):
                continue
            try:
                files = [(t, f) for t, f in _index(pat, _evfmt(ev)) if _in_event(t, ev)]
                if not files:
                    LOG.warning("updates %s/%s: no files", ev["name"], ex)
                    continue
                rows = []
                for t, f in files:
                    p, _ = read_band(f, grid, uc.get("band", "p_1"))
                    tab, _ = OB.extract_objects(p, grid.transform, grid.crs, [oc["track_threshold"]],
                                                oc.get("min_pixels", 2), oc.get("min_persistence", 0.05))
                    tab.insert(0, "time", t)
                    tab.insert(1, "expert", ex)
                    rows.append(tab)
                ups = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
                AS.attach_updates(tracks, ups, uc.get("max_dt_minutes", 30), uc.get("max_dist_m", 5000)).to_csv(
                    out, index=False)
            except Exception as e:  # noqa: BLE001
                LOG.error("updates %s/%s: %s", ev["name"], ex, e)
                failed += 1
    return 3 if failed else 0


# ------------------------------------------------------------------------------------------------- evaluate
def _ref_snapshots(spec, grid, ev):
    """[(time, mask, role)] of a reference on the event grid."""
    out = []
    if spec.get("kind", "vector") == "raster":
        for t, f in _index(spec["path"], _evfmt(ev)):
            if not _in_event(t, ev):
                continue
            a, _ = read_band(f, grid, spec.get("band"), "nearest")
            if spec.get("pos_values") is not None:           # tri-state references (POS 1, NEG 0, UNKNOWN 2)
                m = np.isin(a, spec["pos_values"])
            else:
                m = np.nan_to_num(a) >= float(spec.get("threshold", 0.5))
            out.append((t, m, spec.get("role", "perimeter"), a))
        return out
    import geopandas as gpd
    from rasterio.features import rasterize
    paths = sorted(glob.glob(spec["path"].format(**_evfmt(ev)), recursive=True))
    for p in paths:
        try:
            g = gpd.read_file(p, layer=spec.get("layer"))
        except Exception as e:  # noqa: BLE001
            LOG.warning("reference %s unreadable: %s", p, e)
            continue
        if g.crs is not None:
            g = g.to_crs(grid.crs)
        tcol = spec.get("time_column", "time")
        if tcol not in g.columns:
            LOG.warning("reference %s has no time column %s", p, tcol)
            continue
        g["_t"] = pd.to_datetime(g[tcol], utc=True, errors="coerce")
        for t, gg in g.dropna(subset=["_t"]).groupby("_t"):
            if not _in_event(t, ev):
                continue
            role = spec.get("role", "auto")
            if role == "auto":
                role = "front" if gg.geom_type.str.contains("Line").all() else "perimeter"
            m = rasterize([(geom, 1) for geom in gg.geometry if geom is not None and not geom.is_empty],
                          out_shape=grid.shape, transform=grid.transform, fill=0, all_touched=role == "front",
                          dtype="uint8").astype(bool)
            out.append((t, m, role, None))
    return out


def _export_index(cfg, ev):
    d = os.path.join(cfg["out_dir"], "exports", ev["name"])
    return _index(os.path.join(d, "mask_*.tif"))


def stage_evaluate(cfg):
    out_dir = os.path.join(cfg["out_dir"], "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    summ = os.path.join(out_dir, "summary.json")
    if os.path.exists(summ):
        return 0
    refs = cfg["references"] or {}
    result = dict(target=cfg.get("target"), events={}, references={})
    allrows = []
    calib = {}
    for ev in cfg["events"]:
        grid = _grid(cfg, ev)
        _, _, dx, dy = _pix_m(grid)
        px_km2 = dx * dy / 1e6
        evd = os.path.join(out_dir, ev["name"])
        os.makedirs(evd, exist_ok=True)
        tp = os.path.join(cfg["out_dir"], "tracks", ev["name"])
        if os.path.exists(os.path.join(tp, "tracks.csv")):
            tr = pd.read_csv(os.path.join(tp, "tracks.csv"))
            evs = pd.read_csv(os.path.join(tp, "events.csv"))
            result["events"][ev["name"]] = ME.continuity(tr, evs)
        else:
            LOG.warning("evaluate %s: no tracks", ev["name"])
            continue
        exp = _export_index(cfg, ev)
        prev_mask, prev_t = None, None
        rates = []
        for t, f in exp:
            m, _ = read_band(f, grid, 1, "nearest")
            m = np.nan_to_num(m) >= 0.5
            if prev_mask is not None and cfg["target_kind"] == "growing":
                rates.append(dict(time=t, **ME.spread_rate(m, prev_mask, (t - prev_t).total_seconds(), dx, dy)))
            prev_mask, prev_t = m, t
        if rates:
            pd.DataFrame(rates).to_csv(os.path.join(evd, "spread_rate.csv"), index=False)
        for rn, spec in refs.items():
            rp = os.path.join(evd, f"{rn}.csv")
            if os.path.exists(rp):
                df = pd.read_csv(rp)
            else:
                rows = []
                prods = _product_files(cfg, ev) if spec.get("calibration") else []
                for t, rm, role, raw in _ref_snapshots(spec, grid, ev):
                    if prods and raw is not None:
                        pf = _nearest(prods, t, spec.get("max_dt_minutes", 30))
                        if pf is not None:
                            p, _ = read_band(pf, grid, cfg["products"].get("band", "p_fused"))
                            y = np.where(np.isin(raw, spec.get("pos_values", [1])), 1.0,
                                         np.where(np.isin(raw, spec.get("neg_values", [0])), 0.0, np.nan))
                            ok = np.isfinite(p) & np.isfinite(y)
                            c = calib.setdefault(rn, ([], []))
                            c[0].append(p[ok])
                            c[1].append(y[ok])
                    f = _nearest(exp, t, spec.get("max_dt_minutes", 30))
                    if f is None:
                        continue
                    sm, _ = read_band(f, grid, 1, "nearest")
                    sm = np.nan_to_num(sm) >= 0.5
                    tol = float(spec.get("tol_km", 2 * max(dx, dy) / 1000))
                    r = dict(event=ev["name"], reference=rn, time=t, role=role)
                    if role == "front":
                        r.update(ME.distance_summary(rm, ME.boundary(sm), dx, dy, "front_", tol))
                    else:
                        r.update(ME.overlap_scores(sm, rm, px_km2))
                        r.update(ME.distance_summary(ME.boundary(rm), ME.boundary(sm), dx, dy, "perim_", tol))
                    rows.append(r)
                df = pd.DataFrame(rows)
                df.to_csv(rp, index=False)
            if len(df):
                allrows.append(df)
    for rn, spec in refs.items():
        d = [x for x in allrows if len(x) and x.reference.iloc[0] == rn]
        if not d:
            continue
        df = pd.concat(d, ignore_index=True)
        num = df.select_dtypes("number")
        result["references"][rn] = dict(n=int(len(df)), independent=bool(spec.get("independent", True)),
                                        **{k: float(v) for k, v in num.mean().items() if math.isfinite(v)})
    result["calibration"] = {}
    for rn, (ps, ys) in calib.items():
        p, y = np.concatenate(ps) if ps else np.array([]), np.concatenate(ys) if ys else np.array([])
        tab, ece = ME.reliability(p, y, int(cfg.get("calibration_bins", 10)))
        tab.to_csv(os.path.join(out_dir, f"reliability_{rn}.csv"), index=False)
        result["calibration"][rn] = dict(n=int(p.size), brier=ME.brier(p, y), ece=ece)
    with open(summ, "w") as f:
        json.dump(result, f, indent=2, default=str)
    return 0


STAGES = dict(objects=lambda c, a: stage_objects(c, a.shard, a.nshards), crosswalk=lambda c, a: stage_crosswalk(c),
              motion=lambda c, a: stage_motion(c, a.shard, a.nshards),
              tracks=lambda c, a: stage_tracks(c, a.shard, a.nshards),
              updates=lambda c, a: stage_updates(c, a.shard, a.nshards), evaluate=lambda c, a: stage_evaluate(c))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--stage", choices=list(STAGES) + ["all"], default="all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_cfg(a.config)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    stages = list(STAGES) if a.stage == "all" else [a.stage]
    rc = 0
    for s in stages:
        rc = max(rc, STAGES[s](cfg, a) or 0)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
