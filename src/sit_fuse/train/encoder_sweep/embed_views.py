"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Encoder embeddings at the geo_layers lattice pixels, paired views for Rep_Taxonomy, and encoder FLOPs, for the
smoke / fire encoder sweep. Reuses the HAB follow-on helpers (sit_fuse.pipelines.habs.followon.embed_views:
select_tile_pixels, embed_scene, embed_scene_tiled, block_groups; encoder_cost: _params, _encoder_part, _flops).

    export  -y <arm model YAML> --matchup <arm window matchup> --layers <geo_layers dir> --name <arm>_<sensor>
            --out <dir>      one <name>.<pair_id>.npz per scene: row, col, lat, lon, time, embed (float16),
                             parent, maxprob; pixels = the lattice pixels of the scene (same for every arm)
    pair    --view name=dir ... --layers <dir> --out bundle.npz [--cross other_name=dir --cross-layers <dir>]
            same sensor: rows = (pair_id, row, col) present in every view; targets = geophysical layers + reference
            cross sensor (TEMPO <-> GOES): each row of the first sensor paired with the nearest pixel of the other
            sensor's nearest scan (<= --max-dt-minutes, <= --max-km)
    export-cross -y <other-sensor arm model YAML> --matchup <other-sensor arm matchup> --layers <first-sensor
            geo_layers dir> --name <arm>_<other> --out <dir>
                             the first sensor's export pixels (same split / max-per-scene / every / seed selection),
                             embedded by the other sensor's arm from its nearest scan in time (<= --max-dt-minutes, any
                             split of the other sensor) at the other-sensor pixel holding each location (<= --max-km
                             between pixel centres); files are keyed by the first sensor's (pair_id, row, col), so a
                             cross bundle is a plain `pair` over --view first-sensor views + --view these views.
                             Each file also holds other_pair_id, other_split, other_dt_minutes, other_km.
    cost    -y <arm model YAML> --matchup <...> --name <arm>_<sensor> --out <dir>   -> <name>.flops.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # train/

LOG = logging.getLogger("encoder_sweep_embed")
R_EARTH = 6371.0088


def _sf_yaml(path):
    from sit_fuse.compute_resources import apply_compute_limits
    from sit_fuse.train.classifier_utils import load_yaml
    y = load_yaml(path)
    apply_compute_limits(y)
    return y


def _use_trained_scaler(y):
    """Dense (non-tiled) encoders with data.scale_data: load <out_dir>/encoder_scaler.pkl, check that it is fitted,
    and make get_prediction_dataset use it. Older dataset_utils versions only load the saved scaler when the cached
    train_data.npy / train_data.indices.npy are also in out_dir (otherwise a new, unfitted scaler is built and
    scaler.transform raises NotFittedError on the first scene); patching dataset_utils.get_scaler for this process
    returns the trained scaler in that branch too. Stops before any scene is read if the scaler is missing/unfitted."""
    d = y.get("data") or {}
    name = (y.get("scaler") or {}).get("name")
    if d.get("tile") or not d.get("scale_data") or name in (None, "none", "None"):
        return
    from joblib import load
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted
    import sit_fuse.datasets.dataset_utils as du
    od = Path(y["output"]["out_dir"])
    f = od / "encoder_scaler.pkl"
    if not f.is_file():
        other = sorted(str(p.name) for p in od.glob("*scaler*")) if od.is_dir() else []
        raise SystemExit(f"{f} not found: the encoder was trained with data.scale_data and scaler.name={name}, but its "
                         f"fitted scaler is not in output.out_dir ({od}; scaler-like files there: {other or 'none'}). "
                         f"Restore encoder_scaler.pkl from the training run (or point output.out_dir at it); a new "
                         f"scaler cannot be fitted at prediction time.")
    sc = load(f)
    try:
        check_is_fitted(sc)
    except NotFittedError:
        raise SystemExit(f"{f} holds an unfitted {type(sc).__name__}; restore the scaler saved by the training run")
    du.get_scaler = lambda *_a, **_k: (sc, False)
    LOG.info("using trained scaler %s (%s, %d features)", f, type(sc).__name__, int(getattr(sc, "n_features_in_", -1)))


def _entries(matchup):
    """pair_id -> sit_fuse_input entry of the matchup records."""
    from sit_fuse.train.classifier_utils import load_yaml
    out = {}
    for r in load_yaml(matchup).get("matchups", []):
        e = r.get("sit_fuse_input") or r.get("sit_fuse_context_free")
        pid = str(r.get("scene_id") or r.get("pair_id"))
        if e is not None:
            out[pid] = e
    return out


def _input_files(e):
    """Flatten a sit_fuse_input entry (path, list of paths, or nested lists / dicts) to its file paths."""
    if isinstance(e, (str, os.PathLike)):
        return [str(e)]
    if isinstance(e, dict):
        return [f for v in e.values() for f in _input_files(v)]
    if isinstance(e, (list, tuple)):
        return [f for v in e for f in _input_files(v)]
    return []


def _unreadable(e):
    """(path, reason) of the first input file that is missing or that GDAL cannot open, else None. Header-level
    check only (cheap); decode errors inside the scene are caught around get_prediction_dataset."""
    from osgeo import gdal
    for f in _input_files(e):
        if not os.path.isfile(f):
            return f, "missing"
        if os.path.splitext(f)[1].lower() in (".tif", ".tiff") and gdal.Open(f, gdal.GA_ReadOnly) is None:
            return f, "GDAL cannot open (truncated / not a GeoTIFF)"
    return None


# ----------------------------------------------------------------------------- export
def cmd_export(a):
    from sit_fuse.datasets.dataset_utils import get_prediction_dataset
    from sit_fuse.inference.generate_output import prep_model
    try:                                          # split layout (sitfuse-habs); pre-split path via the shim
        from sitfuse_habs.followon.embed_views import embed_scene, embed_scene_tiled, select_tile_pixels
    except ImportError:
        from sit_fuse.pipelines.habs.followon.embed_views import embed_scene, embed_scene_tiled, select_tile_pixels
    sf_yaml = _sf_yaml(a.yaml)
    _use_trained_scaler(sf_yaml)
    tiled = bool(sf_yaml["data"].get("tile", False))
    L = pd.read_parquet(Path(a.layers) / "layers.parquet", columns=["pair_id", "row", "col", "lat", "lon", "time"])
    if a.splits:
        S = pd.read_parquet(Path(a.layers) / "layers.parquet", columns=["pair_id", "classifier_split"])
        L = L[S.classifier_split.isin(a.splits).to_numpy()]
    entries = _entries(a.matchup)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, n_done, skipped = None, 0, []
    why = {"not_in_matchup": 0, "no_data": 0, "no_layer_pixels": 0}
    scenes = sorted(L.pair_id.unique())
    if a.every > 1:
        scenes = scenes[::a.every]
    for pid in scenes:
        f = out / f"{a.name}.{pid}.npz"
        if f.exists() and not a.overwrite:
            continue
        if pid not in entries:
            why["not_in_matchup"] += 1
            continue
        g = L[L.pair_id == pid]
        if a.max_per_scene and len(g) > a.max_per_scene:
            g = g.sample(a.max_per_scene, random_state=a.seed)
        want = pd.MultiIndex.from_arrays([g.row.to_numpy(), g.col.to_numpy()])
        bad = _unreadable(entries[pid])
        if bad is not None:
            LOG.warning("%s: scene %s skipped, input %s: %s", a.name, pid, bad[1], bad[0])
            skipped.append({"pair_id": pid, "file": bad[0], "reason": bad[1]})
            continue
        try:
            data = get_prediction_dataset(sf_yaml, entries[pid])[0]
        except Exception as e:  # noqa: BLE001  (unreadable scene: keep going with the scenes that are available)
            LOG.warning("%s: scene %s skipped, read failed: %s: %s", a.name, pid, type(e).__name__, e)
            skipped.append({"pair_id": pid, "file": ";".join(_input_files(entries[pid])),
                            "reason": f"{type(e).__name__}: {e}"[:300]})
            continue
        if data is None or data.data_full is None:
            why["no_data"] += 1
            continue
        if model is None:
            model = prep_model(sf_yaml)
            model.eval()
        coord = np.asarray(data.targets_full)
        li, si = (1, 2) if coord.shape[1] > 2 else (0, 1)
        if tiled:
            from sit_fuse.train.export_head_outputs import _scene_hw, _valid_tiles, tile_margin
            thw = tuple(int(v) for v in data.data_full.shape[2:4])
            fi, r, c = select_tile_pixels(coord, thw, 1, 0, a.seed, margin=tile_margin(sf_yaml, thw),
                                          valid=_valid_tiles(data, thw), scene_hw=_scene_hw(data, thw))
            k = pd.MultiIndex.from_arrays([r, c]).isin(want)
            if not k.any():
                why["no_layer_pixels"] += 1
                continue
            fi, r, c = fi[k], r[k], c[k]
            E, lab, mp = embed_scene_tiled(model, data, fi, thw, a.batch_size)
        else:
            rr, cc = coord[:, li].astype(int), coord[:, si].astype(int)
            idx = np.flatnonzero(pd.MultiIndex.from_arrays([rr, cc]).isin(want))
            if idx.size == 0:
                why["no_layer_pixels"] += 1
                continue
            E, lab, mp = embed_scene(model, data, idx, False, a.batch_size)
            r, c = rr[idx], cc[idx]
        geo = g.set_index(["row", "col"]).loc[list(zip(r, c))]
        t = pd.Timestamp(g.time.iloc[0]).isoformat() if pd.notna(g.time.iloc[0]) else ""
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, pair_id=pid, time=t, row=r.astype(np.int32), col=c.astype(np.int32),
                            lat=geo.lat.to_numpy(np.float32), lon=geo.lon.to_numpy(np.float32),
                            embed=E.astype(np.float16), parent=lab, maxprob=mp)
        os.replace(tmp, f)
        n_done += 1
    with open(out / f"{a.name}.meta.json", "w") as fh:
        json.dump({"name": a.name, "model_yaml": a.yaml, "model_dir": sf_yaml["output"]["out_dir"], "tiled": tiled,
                   "layers": a.layers, "n_scenes": len(scenes), "max_per_scene": a.max_per_scene,
                   "n_skipped": len(skipped), "n_empty": why}, fh, indent=1)
    if skipped:
        pd.DataFrame(skipped).to_csv(out / f"{a.name}.skipped.csv", index=False)
    LOG.info("%s: %d new scenes, %d skipped (unreadable input%s), no output: %s", a.name, n_done, len(skipped),
             f"; see {a.name}.skipped.csv" if skipped else "", why)
    n_have = sum(1 for x in out.glob(f"{a.name}.*.npz") if not x.name.endswith(".tmp.npz"))
    if n_have == 0:                               # fail here, not later in pair: the view would be empty
        raise SystemExit(f"{a.name}: no scene written to {out} ({len(scenes)} layer scenes, "
                         f"{len(entries)} matchup entries, {len(skipped)} unreadable, no output: {why})")


def _embed_pixels(model, data, sf_yaml, tiled, want, seed, batch):
    """(row, col, E, parent, maxprob) of the dataset pixels whose (row, col) are in the MultiIndex want (same pixel
    selection as cmd_export), or None if none of them is in the scene."""
    try:
        from sitfuse_habs.followon.embed_views import embed_scene, embed_scene_tiled, select_tile_pixels
    except ImportError:
        from sit_fuse.pipelines.habs.followon.embed_views import embed_scene, embed_scene_tiled, select_tile_pixels
    coord = np.asarray(data.targets_full)
    li, si = (1, 2) if coord.shape[1] > 2 else (0, 1)
    if tiled:
        from sit_fuse.train.export_head_outputs import _scene_hw, _valid_tiles, tile_margin
        thw = tuple(int(v) for v in data.data_full.shape[2:4])
        fi, r, c = select_tile_pixels(coord, thw, 1, 0, seed, margin=tile_margin(sf_yaml, thw),
                                      valid=_valid_tiles(data, thw), scene_hw=_scene_hw(data, thw))
        k = pd.MultiIndex.from_arrays([r, c]).isin(want)
        if not k.any():
            return None
        fi, r, c = fi[k], r[k], c[k]
        E, lab, mp = embed_scene_tiled(model, data, fi, thw, batch)
    else:
        rr, cc = coord[:, li].astype(int), coord[:, si].astype(int)
        idx = np.flatnonzero(pd.MultiIndex.from_arrays([rr, cc]).isin(want))
        if idx.size == 0:
            return None
        E, lab, mp = embed_scene(model, data, idx, False, batch)
        r, c = rr[idx], cc[idx]
    return np.asarray(r), np.asarray(c), E, lab, mp


def _grid(path):
    """rasterio profile (crs, transform, height, width) of a georeferenced raster."""
    import rasterio
    with rasterio.open(path) as ds:
        return {"crs": ds.crs, "transform": ds.transform, "height": ds.height, "width": ds.width}


def _to_grid(prof, lon, lat):
    """(row, col, km to the pixel centre, inside) of lon / lat on the raster grid prof."""
    from pyproj import Transformer
    from rasterio.crs import CRS
    from rasterio.transform import rowcol, xy
    crs = CRS.from_user_input(prof["crs"])
    tr = None if crs.is_geographic else Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = (lon, lat) if tr is None else tr.transform(lon, lat)
    r, c = rowcol(prof["transform"], np.asarray(x, float), np.asarray(y, float))
    r, c = np.asarray(r, int), np.asarray(c, int)
    ok = (r >= 0) & (c >= 0) & (r < prof["height"]) & (c < prof["width"]) & np.isfinite(lon) & np.isfinite(lat)
    km = np.full(len(r), np.inf)
    if ok.any():
        px, py = xy(prof["transform"], r[ok], c[ok], offset="center")
        px, py = np.asarray(px, float), np.asarray(py, float)
        if tr is not None:
            px, py = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(px, py)
        la1, lo1, la2, lo2 = (np.deg2rad(v) for v in (np.asarray(lat)[ok], np.asarray(lon)[ok], py, px))
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        km[ok] = 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return r, c, km, ok


def _parse_time(s):
    """Scene time from an ABI `_sYYYYJJJHHMMSS` or ISO `YYYYMMDDTHHMMSS` name (geo_layers.parse_time patterns,
    without importing geo_layers' UQ stack)."""
    import re
    m = re.search(r"_s(\d{13})", s)
    if m:
        return pd.to_datetime(m.group(1), format="%Y%j%H%M%S", utc=True)
    m = re.search(r"(\d{8}T\d{6})", s)
    return pd.to_datetime(m.group(1), format="%Y%m%dT%H%M%S", utc=True) if m else None


def _rec_time(rec):
    parse_time = _parse_time
    v = rec.get("sit_fuse_timestamp")
    if v:
        try:
            t = pd.Timestamp(str(v))
            return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        except ValueError:
            pass
    for k in ("scene_id", "pair_id", "head_outputs", "sit_fuse_input", "sit_fuse_context_free"):
        x = rec.get(k)
        x = x[0] if isinstance(x, (list, tuple)) and x else x
        t = parse_time(os.path.basename(str(x or "")))
        if t is not None:
            return t
    return None


def cmd_export_cross(a):
    """Other-sensor embeddings at the first sensor's export pixels (see module doc)."""
    from sit_fuse.datasets.dataset_utils import get_prediction_dataset
    from sit_fuse.inference.generate_output import prep_model
    from sit_fuse.train.classifier_utils import load_yaml
    sf_yaml = _sf_yaml(a.yaml)
    _use_trained_scaler(sf_yaml)
    tiled = bool(sf_yaml["data"].get("tile", False))
    L = pd.read_parquet(Path(a.layers) / "layers.parquet", columns=["pair_id", "row", "col", "lat", "lon", "time"])
    if a.splits:                                  # same pixel selection as `export` of the first sensor
        S = pd.read_parquet(Path(a.layers) / "layers.parquet", columns=["pair_id", "classifier_split"])
        L = L[S.classifier_split.isin(a.splits).to_numpy()]
    scenes = sorted(L.pair_id.unique())
    if a.every > 1:
        scenes = scenes[::a.every]
    recs = []                                     # other-sensor scans: any split
    for r in load_yaml(a.matchup).get("matchups", []):
        e = r.get("sit_fuse_input") or r.get("sit_fuse_context_free")
        t = _rec_time(r)
        if e is None or t is None:
            continue
        recs.append({"pid": str(r.get("scene_id") or r.get("pair_id")), "t": t, "entry": e,
                     "grid": [g for g in [r.get("head_outputs")] + list(_input_files(e)) if g],
                     "split": str(r.get("classifier_split") or r.get("split") or "")})
    if not recs:
        raise SystemExit(f"{a.name}: no timed records in {a.matchup}")
    ot = pd.Series([x["t"] for x in recs])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = {}                                     # other pid -> [(first pid, selected rows, dt)]
    why = {"no_scan_in_time": 0, "exists": 0}
    for pid in scenes:
        f = out / f"{a.name}.{pid}.npz"
        if f.exists() and not a.overwrite:
            why["exists"] += 1
            continue
        g = L[L.pair_id == pid]
        if a.max_per_scene and len(g) > a.max_per_scene:
            g = g.sample(a.max_per_scene, random_state=a.seed)
        t = pd.to_datetime(g.time.iloc[0], utc=True)
        if pd.isna(t):
            why["no_scan_in_time"] += 1
            continue
        dt = (ot - t).dt.total_seconds().abs() / 60
        j = int(dt.idxmin())
        if dt[j] > a.max_dt_minutes:
            why["no_scan_in_time"] += 1
            continue
        todo.setdefault(j, []).append((pid, g, float(dt[j])))
    LOG.info("%s: %d first-sensor scenes, %d matched to %d other-sensor scans within %.1f min (%s)", a.name,
             len(scenes), sum(len(v) for v in todo.values()), len(todo), a.max_dt_minutes, why)
    model, n_done, skipped = None, 0, []
    for j, items in sorted(todo.items(), key=lambda kv: recs[kv[0]]["t"]):
        rec = recs[j]
        bad = _unreadable(rec["entry"])
        if bad is not None:
            LOG.warning("%s: scan %s skipped, input %s: %s", a.name, rec["pid"], bad[1], bad[0])
            skipped.append({"other_pair_id": rec["pid"], "file": bad[0], "reason": bad[1]})
            continue
        prof, err = None, None                    # pixel grid: head outputs if exported, else the input raster
        for gp in rec["grid"]:                    # (head outputs are written on the input grid)
            if not os.path.exists(gp):
                continue
            try:
                prof = _grid(gp)
                break
            except Exception as e:  # noqa: BLE001
                err = f"{gp}: {e}"
        if prof is None:
            LOG.warning("%s: scan %s skipped, no readable georeferenced grid (%s)", a.name, rec["pid"],
                        err or "files missing: " + ", ".join(rec["grid"]))
            skipped.append({"other_pair_id": rec["pid"], "file": ";".join(rec["grid"]),
                            "reason": f"grid: {err or 'missing'}"[:300]})
            continue
        mapped = []
        for pid, g, dtm in items:
            r, c, km, ok = _to_grid(prof, g.lon.to_numpy(float), g.lat.to_numpy(float))
            ok &= km <= a.max_km
            if ok.any():
                mapped.append((pid, g[ok], r[ok], c[ok], km[ok], dtm))
        if not mapped:
            continue
        want = pd.MultiIndex.from_arrays([np.concatenate([m[2] for m in mapped]),
                                          np.concatenate([m[3] for m in mapped])]).unique()
        try:
            data = get_prediction_dataset(sf_yaml, rec["entry"])[0]
        except Exception as e:  # noqa: BLE001
            LOG.warning("%s: scan %s skipped, read failed: %s: %s", a.name, rec["pid"], type(e).__name__, e)
            skipped.append({"other_pair_id": rec["pid"], "file": ";".join(_input_files(rec["entry"])),
                            "reason": f"{type(e).__name__}: {e}"[:300]})
            continue
        if data is None or data.data_full is None:
            continue
        if model is None:
            model = prep_model(sf_yaml)
            model.eval()
        res = _embed_pixels(model, data, sf_yaml, tiled, want, a.seed, a.batch_size)
        if res is None:
            continue
        rr, cc, E, lab, mp = res
        pos = pd.Series(np.arange(len(rr)), index=pd.MultiIndex.from_arrays([rr, cc]))
        pos = pos[~pos.index.duplicated()]
        for pid, g, r, c, km, dtm in mapped:
            k = pos.reindex(pd.MultiIndex.from_arrays([r, c])).to_numpy()
            ok = np.isfinite(k)
            if not ok.any():
                continue
            k = k[ok].astype(int)
            gg = g[ok]
            t0 = pd.Timestamp(gg.time.iloc[0]).isoformat() if pd.notna(gg.time.iloc[0]) else ""
            f = out / f"{a.name}.{pid}.npz"
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, pair_id=pid, time=t0, row=gg.row.to_numpy(np.int32),
                                col=gg.col.to_numpy(np.int32), lat=gg.lat.to_numpy(np.float32),
                                lon=gg.lon.to_numpy(np.float32), embed=E[k].astype(np.float16),
                                parent=np.asarray(lab)[k], maxprob=np.asarray(mp)[k], other_pair_id=rec["pid"],
                                other_split=rec["split"], other_dt_minutes=np.float32(dtm),
                                other_km=km[ok].astype(np.float32))
            os.replace(tmp, f)
            n_done += 1
    with open(out / f"{a.name}.meta.json", "w") as fh:
        json.dump({"name": a.name, "model_yaml": a.yaml, "layers": a.layers, "matchup": a.matchup, "cross": True,
                   "n_scenes": len(scenes), "n_matched": sum(len(v) for v in todo.values()), "n_written": n_done,
                   "max_dt_minutes": a.max_dt_minutes, "max_km": a.max_km, "n_skipped": len(skipped), "why": why},
                  fh, indent=1)
    if skipped:
        pd.DataFrame(skipped).to_csv(out / f"{a.name}.skipped.csv", index=False)
    n_have = sum(1 for x in out.glob(f"{a.name}.*.npz") if not x.name.endswith(".tmp.npz"))
    LOG.info("%s: %d new scenes, %d on disk, %d scans skipped", a.name, n_done, n_have, len(skipped))
    if n_have == 0:
        raise SystemExit(f"{a.name}: no first-sensor scene had an other-sensor scan within {a.max_dt_minutes} min "
                         f"and {a.max_km} km ({why}; {len(skipped)} scans unreadable)")


def _load_views(specs, kind):
    """{name: view} for 'name=dir' specs; views without exported scenes are left out with a warning."""
    out, missing = {}, []
    for n, d in (s.split("=", 1) for s in specs):
        try:
            out[n] = load_view(d, n)
        except FileNotFoundError as e:
            LOG.warning("%s %s left out: %s", kind, n, e)
            missing.append(n)
    return out, missing


def load_view(d, name):
    parts = []
    for f in sorted(Path(d).glob(f"{name}.*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as z:
            pid = str(z["pair_id"])
            df = pd.DataFrame({"key": [f"{pid}|{r}|{c}" for r, c in zip(z["row"], z["col"])],
                               "pair_id": pid, "time": str(z["time"]), "lat": z["lat"], "lon": z["lon"],
                               "parent": z["parent"], "maxprob": z["maxprob"],
                               "embed": list(z["embed"].astype(np.float32))})
            if "other_pair_id" in z.files:            # export-cross views
                df["other_pair_id"] = str(z["other_pair_id"])
                df["other_split"] = str(z["other_split"])
                df["other_dt_minutes"] = float(z["other_dt_minutes"])
                df["other_km"] = z["other_km"]
            parts.append(df)
    if not parts:
        raise FileNotFoundError(f"no {name}.*.npz in {d}")
    return pd.concat(parts, ignore_index=True).drop_duplicates("key").set_index("key")


def _targets(layer_dir, keys, prefix="", min_cov=0.98):
    from sit_fuse.train.classifier_utils import load_json
    L = pd.read_parquet(Path(layer_dir) / "layers.parquet")
    cols = load_json(Path(layer_dir) / "layers_meta.json").get("columns", {})
    L.index = L.pair_id.astype(str) + "|" + L.row.astype(str) + "|" + L.col.astype(str)
    L = L.loc[keys]
    cand = {c: L[c].to_numpy(float) for c, m in cols.items() if c in L and not m.get("categorical")}
    cand.update({c: np.where(L[c].to_numpy(float) >= 0, L[c].to_numpy(float), np.nan)
                 for c in L.columns if c.startswith("ref_")})
    out, cov = {}, {}
    for c, v in cand.items():                     # probes need complete targets: keep >= min_cov, fill the rest
        v = np.where(np.isfinite(v), v, np.nan)
        cov[c] = float(np.isfinite(v).mean())
        if cov[c] >= min_cov:
            out[f"{prefix}{c}"] = np.where(np.isfinite(v), v, np.nanmedian(v))
    return out, L, cov


def cmd_pair(a):
    if a.rep_taxonomy:
        sys.path.insert(0, a.rep_taxonomy)
    from reptaxonomy.intercompare.paired_views import save_bundle
    try:
        from sitfuse_habs.followon.embed_views import block_groups
    except ImportError:
        from sit_fuse.pipelines.habs.followon.embed_views import block_groups
    views, missing = _load_views(a.view, "view")
    if len(views) < (1 if a.cross else 2):
        raise SystemExit(f"too few views with exported scenes ({list(views)}; missing {missing})")
    common = None
    for v in views.values():
        common = v.index if common is None else common.intersection(v.index, sort=False)
    if common is None or len(common) == 0:
        raise ValueError("views share no (scene, row, col) rows")
    first = next(iter(views.values())).loc[common]
    if a.cross:
        from sklearn.neighbors import BallTree
        other, miss_b = _load_views(a.cross, "cross")
        missing += miss_b
        if not other:
            raise SystemExit(f"no cross views with exported scenes (missing {miss_b})")
        oc = None
        for v in other.values():
            oc = v.index if oc is None else oc.intersection(v.index, sort=False)
        o0 = next(iter(other.values())).loc[oc]
        ot = pd.to_datetime(o0.groupby("pair_id").time.first(), utc=True)
        rows_a, rows_b = [], []
        for pid, g in first.groupby("pair_id"):
            t = pd.to_datetime(g.time.iloc[0], utc=True)
            if pd.isna(t) or ot.empty:
                continue
            dt = np.abs((ot - t).dt.total_seconds()) / 60
            if dt.min() > a.max_dt_minutes:
                continue
            ob = o0[o0.pair_id == dt.idxmin()]
            tree = BallTree(np.deg2rad(ob[["lat", "lon"]].to_numpy(float)), metric="haversine")
            d, i = tree.query(np.deg2rad(g[["lat", "lon"]].to_numpy(float)), k=1)
            ok = d[:, 0] * R_EARTH <= a.max_km
            rows_a += list(g.index[ok])
            rows_b += list(ob.index[i[ok, 0]])
        if not rows_a:
            raise ValueError("no cross-sensor pixel pairs within the time / distance tolerance")
        keep = ~pd.Index(rows_b).duplicated()
        rows_a, rows_b = list(np.asarray(rows_a)[keep]), list(np.asarray(rows_b)[keep])
        common, first = pd.Index(rows_a), first.loc[rows_a]
        for n, v in other.items():
            views[n] = v.loc[rows_b].set_axis(common)
    if a.max_rows and len(common) > a.max_rows:
        scenes = first.pair_id.drop_duplicates().sample(frac=1.0, random_state=a.seed)
        n_per = first.groupby("pair_id").size()
        keep = scenes[np.cumsum(n_per.loc[scenes].to_numpy()) <= a.max_rows]
        common = first.index[first.pair_id.isin(keep)]
        first = first.loc[common]
    targets, L, cov = _targets(a.layers, common, min_cov=a.min_target_coverage)
    dates = pd.Series(pd.to_datetime(first.time.to_numpy(), utc=True, errors="coerce").strftime("%Y%m%d"))  # UTC observing day
    groups = block_groups(pd.Series(dates.to_numpy()), first.lat.to_numpy(), first.lon.to_numpy(), 1, a.tile_deg)
    arr = {n: np.stack(v.loc[common, "embed"].to_numpy()).astype(np.float32) for n, v in views.items()}
    labels = {n: v.loc[common, "parent"].to_numpy().astype(np.int64) for n, v in views.items()}
    targets.update({f"maxprob_{n}": v.loc[common, "maxprob"].to_numpy(float) for n, v in views.items()})
    save_bundle(a.out, np.asarray(common), groups, arr, labels, targets, domain=None)
    meta = {"views": list(views), "missing_views": missing, "n_rows": int(len(common)), "n_groups": int(len(set(groups))),
            "n_scenes": int(first.pair_id.nunique()), "targets": sorted(targets), "cross": bool(a.cross),
            "target_coverage": cov, "dropped_targets": sorted(k for k, v in cov.items() if v < a.min_target_coverage)}
    xv = [n for n, v in views.items() if "other_pair_id" in v.columns]
    if xv:                                        # cross rows: which other-sensor scan / split each row came from
        rows = views[xv[0]].loc[common, ["pair_id", "other_pair_id", "other_split", "other_dt_minutes", "other_km"]]
        rows.reset_index().to_parquet(str(a.out) + ".rows.parquet", index=False)
        meta["cross_views"] = xv
        meta["other_split_rows"] = {str(k): int(v) for k, v in rows.other_split.value_counts().items()}
    with open(str(a.out) + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)
    LOG.info("bundle %s: %s", a.out, meta)


# ----------------------------------------------------------------------------- cost
def cmd_cost(a):
    import torch
    from sit_fuse.datasets.dataset_utils import get_prediction_dataset
    from sit_fuse.inference.generate_output import prep_model
    try:
        from sitfuse_habs.followon.encoder_cost import _encoder_part, _flops, _params
        from sitfuse_habs.hab_inference_pipeline import _device
        from sitfuse_habs.uq.hab_head_export import _embed
    except ImportError:
        from sit_fuse.pipelines.habs.followon.encoder_cost import _encoder_part, _flops, _params
        from sit_fuse.pipelines.habs.hab_inference_pipeline import _device
        from sit_fuse.pipelines.habs.uq.hab_head_export import _embed
    sf_yaml = _sf_yaml(a.yaml)
    _use_trained_scaler(sf_yaml)
    tiled = bool(sf_yaml["data"].get("tile", False))
    data = None
    for pid, e in _entries(a.matchup).items():
        bad = _unreadable(e)
        if bad is not None:
            LOG.warning("%s: scene %s skipped, input %s: %s", a.name, pid, bad[1], bad[0])
            continue
        try:
            data = get_prediction_dataset(sf_yaml, e)[0]
        except Exception as ex:  # noqa: BLE001  (unreadable scene: try the next one)
            LOG.warning("%s: scene %s skipped, read failed: %s: %s", a.name, pid, type(ex).__name__, ex)
            data = None
            continue
        if data is not None and data.data_full is not None:
            break
    if data is None or data.data_full is None:
        raise SystemExit("no readable scene")
    model = prep_model(sf_yaml)
    model.eval()
    dev = _device(model)

    class _Enc(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, xx):
            return _embed(self.m, xx)

    nb = max(1, int(a.batch))
    while True:                                   # CUDA OOM (e.g. a shared GPU): halve the batch; per-pixel cost is unchanged
        try:
            x = torch.as_tensor(np.asarray(data.data_full[:nb]), dtype=torch.float32, device=dev)
            with torch.no_grad():
                f_enc, m_enc = _flops(_Enc(model), x)
                f_all, m_all = _flops(model, x)
                e = _embed(model, x)
            break
        except torch.OutOfMemoryError:
            x = None
            torch.cuda.empty_cache()
            if nb == 1:
                raise
            LOG.warning("%s: CUDA out of memory at batch %d, retrying with %d", a.name, nb, nb // 2)
            nb //= 2
    pix = int(x.shape[0]) * (int(x.shape[2]) * int(x.shape[3]) if tiled and x.ndim == 4 else 1)
    enc = _encoder_part(model)
    rec = {"arm": a.name, "model_yaml": a.yaml, "model_dir": sf_yaml["output"]["out_dir"], "tiled": tiled,
           "input_shape": list(x.shape), "batch": nb, "pixels_in_batch": pix, "embed_dim": int(e.reshape(e.shape[0], -1).shape[1]),
           "params_total": _params(model), "params_encoder": _params(enc) if enc is not None else None,
           "flops_encoder_batch": f_enc, "flops_total_batch": f_all,
           "flops_per_pixel": (f_enc / pix) if f_enc else None, "macs_per_pixel": (m_enc / pix) if m_enc else None,
           "flops_total_per_pixel": (f_all / pix) if f_all else None,
           "macs_total_per_pixel": (m_all / pix) if m_all else None}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.name}.flops.json"), "w") as f:
        json.dump(rec, f, indent=1)
    LOG.info("%s", rec)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("-y", "--yaml", required=True)
    e.add_argument("--matchup", required=True)
    e.add_argument("--layers", required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--splits", nargs="*", default=None)
    e.add_argument("--max-per-scene", type=int, default=5000)
    e.add_argument("--every", type=int, default=1, help="every n-th scene")
    e.add_argument("--batch-size", type=int, default=None)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--overwrite", action="store_true")
    x = sub.add_parser("export-cross")
    x.add_argument("-y", "--yaml", required=True, help="other-sensor arm model YAML")
    x.add_argument("--matchup", required=True, help="other-sensor arm matchup (any split is used)")
    x.add_argument("--layers", required=True, help="geo_layers dir of the first sensor (pixels)")
    x.add_argument("--name", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--splits", nargs="*", default=None)
    x.add_argument("--max-per-scene", type=int, default=5000)
    x.add_argument("--every", type=int, default=1)
    x.add_argument("--max-dt-minutes", type=float, default=10.0)
    x.add_argument("--max-km", type=float, default=3.0)
    x.add_argument("--batch-size", type=int, default=None)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--overwrite", action="store_true")
    q = sub.add_parser("pair")
    q.add_argument("--view", action="append", required=True)
    q.add_argument("--cross", action="append", default=None, help="other-sensor views name=dir")
    q.add_argument("--layers", required=True, help="geo_layers dir of the first sensor (targets)")
    q.add_argument("--out", required=True)
    q.add_argument("--max-rows", type=int, default=60000)
    q.add_argument("--max-dt-minutes", type=float, default=10.0)
    q.add_argument("--max-km", type=float, default=3.0)
    q.add_argument("--tile-deg", type=float, default=1.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--rep-taxonomy", default=None)
    q.add_argument("--min-target-coverage", type=float, default=0.98,
                   help="layers with fewer non-missing rows are left out of the bundle targets (probes)")
    c = sub.add_parser("cost")
    c.add_argument("-y", "--yaml", required=True)
    c.add_argument("--matchup", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--out", required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd in ("export", "export-cross", "cost"):     # encoder forward passes: same cuDNN check as training /
        _cudnn_check()                                  # head export (SIT_FUSE_CUDNN=0 disables cuDNN)
    {"export": cmd_export, "export-cross": cmd_export_cross, "pair": cmd_pair, "cost": cmd_cost}[a.cmd](a)


def _cudnn_check():
    """sit_fuse.compute_resources.check_cudnn when a GPU is visible: honours SIT_FUSE_CUDNN (0 = cuDNN off) and
    otherwise disables cuDNN if a test convolution fails (e.g. cuDNN >= 9.11 on V100 / SM 7.0)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return
        from sit_fuse.compute_resources import check_cudnn
    except ImportError:
        return
    check_cudnn()


if __name__ == "__main__":
    main()
