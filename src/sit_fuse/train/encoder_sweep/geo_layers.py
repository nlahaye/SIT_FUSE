"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Geophysical layers for the smoke / fire encoder sweep, sampled once per scene on a fixed pixel lattice of the head
grid, so every encoder arm is scored on the same pixels with the same covariates (arm-independent).

    python -m sit_fuse.train.encoder_sweep.geo_layers build --spec layers_spec.yaml --uq <dbn_prod uq config> \
        --matchup <window matchup> --out <dir> [--shard i/N]
    python -m sit_fuse.train.encoder_sweep.geo_layers merge --out <dir>

Per scene (scenes/<pair_id>.parquet): pair_id, date, split_group, classifier_split, time, row, col, lat, lon, w
(inverse sampling fraction per reference class), ref_primary, ref_<additional reference>, ref_consensus, and one
column per layer. merge writes layers.parquet and layers_meta.json (column -> role / categorical).

Lattice: head-valid pixels with row % stride == 0 and col % stride == 0 (and a valid primary reference when
sampling.require_reference), capped per scene with positives kept up to sampling.positive_fraction of the cap.

Layer kinds (spec.layers[*].kind; role: predictor (default) | stratum | reference_derived):
  solar         solar_zenith (deg), local_solar_hour (h) from scene time and pixel lon / lat
  no2_l3        TEMPO NO2 L3 (no2_smoke_cloud_mask.no2_files / read_no2): <name>_vcd (main_data_quality_flag
                <= qa_max, else NaN), <name>_ecf (support_data/eff_cloud_fraction); scan nearest in time
  raster        time-indexed GeoTIFFs (dir, glob, time_regex, time_format, max_dt_minutes, nodata, value_map;
                daily: true matches the file of the scene's UTC day)
  raster_static one GeoTIFF (land / water mask, elevation, ...)
  vector        time-filtered polygons (HMS smoke: attribute Density, Light / Medium / Heavy -> 1 / 2 / 3, max)
  vector_static polygons, 1 inside (e.g. an ocean / water polygon file -> water = 1)
  points        FIRMS CSVs: <name>_dist_km (nearest detection within +-window_hours), <name>_frp_max_mw
                (max FRP within radius_km)
  ref_edge      signed distance (km) to the primary reference positive edge (< 0 inside); reference-derived,
                used for strata only, never as a predictor
Scene time: ABI _sYYYYJJJHHMMSS or YYYYMMDDTHHMMSS in the head-output name / pair_id.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # train/: sf_uq_utils, evaluate_uq

from sf_uq_utils import (align_reference, head_valid_mask, load_matchups, pixel_area_km2,  # noqa: E402
                         read_head_outputs, reference_target_cfg)
from sit_fuse.train.classifier_utils import load_yaml, read_raster  # noqa: E402

LOG = logging.getLogger("geo_layers")
_ABI = re.compile(r"_s(\d{13})")
_ISO = re.compile(r"(\d{8}T\d{6})")
R_EARTH = 6371.0088


# ----------------------------------------------------------------------------- time / geometry
def parse_time(text, regex=None, fmt=None):
    s = str(text)
    if regex:
        m = re.search(regex, s)
        return pd.to_datetime(m.group(1), format=fmt, utc=True) if m else None
    m = _ABI.search(s)
    if m:
        return pd.to_datetime(m.group(1), format="%Y%j%H%M%S", utc=True)
    m = _ISO.search(s)
    return pd.to_datetime(m.group(1), format="%Y%m%dT%H%M%S", utc=True) if m else None


def scene_time(scene):
    for k in ("head_outputs", "pair_id", "sit_fuse_input"):
        t = parse_time(os.path.basename(str(scene.get(k, ""))))
        if t is not None:
            return t
    return None


def pixel_lonlat(profile, rows, cols):
    from pyproj import Transformer
    from rasterio.crs import CRS
    from rasterio.transform import xy
    x, y = xy(profile["transform"], rows, cols, offset="center")
    x, y = np.asarray(x, float), np.asarray(y, float)
    crs = CRS.from_user_input(profile["crs"])
    if crs.is_geographic:
        return x, y
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    return np.asarray(lon), np.asarray(lat)


def solar_geometry(t, lat, lon):
    """NOAA approximation: (solar zenith deg, local solar hour)."""
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (t.dayofyear - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hour * 60 + eqt + 4 * np.asarray(lon)
    ha = np.deg2rad(tst / 4 - 180)
    la = np.deg2rad(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)
    return np.rad2deg(np.arccos(np.clip(cz, -1, 1))), np.mod(tst / 60, 24)


def sample_raster(arr, prof, lon, lat, nodata=None):
    """Nearest value of a georeferenced raster at lon / lat (NaN outside / nodata)."""
    from pyproj import Transformer
    from rasterio.crs import CRS
    from rasterio.transform import rowcol
    crs = CRS.from_user_input(prof["crs"])
    x, y = (lon, lat) if crs.is_geographic else Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    r, c = rowcol(prof["transform"], np.asarray(x), np.asarray(y))
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (c >= 0) & (r < arr.shape[0]) & (c < arr.shape[1]) & np.isfinite(lon) & np.isfinite(lat)
    out = np.full(lon.shape, np.nan, np.float32)
    out[ok] = arr[r[ok], c[ok]]
    nod = prof.get("nodata") if nodata is None else nodata
    for v in np.atleast_1d(nod if nod is not None else []):
        out[out == float(v)] = np.nan
    return out


def _map_values(v, value_map):
    if not value_map:
        return v
    out = np.full(v.shape, np.nan, np.float32)
    for k, val in value_map.items():
        out[v == float(k)] = val
    return out


class _TimeIndex:
    def __init__(self, files, regex=None, fmt=None):
        rows = [(parse_time(os.path.basename(f), regex, fmt), f) for f in files]
        rows = [r for r in rows if r[0] is not None]
        self.t = pd.DatetimeIndex([r[0] for r in rows]) if rows else pd.DatetimeIndex([], tz="UTC")
        self.f = [r[1] for r in rows]

    def nearest(self, t, max_dt_minutes, daily=False):
        if not self.f or t is None:
            return None, None
        if daily:                                    # daily files (e.g. HMS day rasters): same UTC day only
            hit = [i for i, x in enumerate(self.t) if x.normalize() == t.normalize()]
            return (self.f[hit[0]], 0.0) if hit else (None, None)
        dt = np.abs((self.t - t).total_seconds().to_numpy())
        i = int(np.argmin(dt))
        return (self.f[i], dt[i] / 60) if dt[i] <= 60 * float(max_dt_minutes) else (None, None)


# ----------------------------------------------------------------------------- layer providers
class Layer:
    def __init__(self, spec):
        self.spec, self.name = spec, spec["name"]
        self.role = spec.get("role", "predictor")
        self.categorical = bool(spec.get("categorical", False))

    def columns(self):
        return {self.name: {"role": self.role, "categorical": self.categorical}}


class Solar(Layer):
    def columns(self):
        return {"solar_zenith": {"role": self.role, "categorical": False},
                "local_solar_hour": {"role": self.role, "categorical": False}}

    def sample(self, ctx):
        if ctx["t"] is None:
            return {}
        sza, lsh = solar_geometry(ctx["t"], ctx["lat"], ctx["lon"])
        return {"solar_zenith": sza, "local_solar_hour": lsh}


class NO2L3(Layer):
    def __init__(self, spec):
        super().__init__(spec)
        import no2_smoke_cloud_mask as nm                          # reuse the NO2 L3 reader (train/)
        self.nm = nm
        self.files = nm.no2_files({"no2": {"dir": spec["dir"], "glob": spec.get("glob", "TEMPO_NO2_L3_*.nc"),
                                           "versions": spec.get("versions", ["V04", "V03"])}})
        self.vars = dict(spec.get("vars") or {"vcd": "product/vertical_column_troposphere",
                                               "ecf": "support_data/eff_cloud_fraction"})
        self.vars.setdefault("qa", "product/main_data_quality_flag")

    def columns(self):
        return {f"{self.name}_{k}": {"role": self.role, "categorical": False} for k in self.vars if k != "qa"}

    def sample(self, ctx):
        if self.files is None or self.files.empty or ctx["t"] is None:
            return {}
        dt = np.abs((self.files.file_time - ctx["t"]).dt.total_seconds().to_numpy()) / 60
        i = int(np.argmin(dt))
        if dt[i] > float(self.spec.get("max_dt_minutes", 45)):
            return {}
        pad = 0.1
        ok = np.isfinite(ctx["lon"]) & np.isfinite(ctx["lat"])
        bbox = [ctx["lon"][ok].min() - pad, ctx["lon"][ok].max() + pad, ctx["lat"][ok].min() - pad,
                ctx["lat"][ok].max() + pad]
        r = self.nm.read_no2(self.files.path.iloc[i], bbox, self.vars)
        if r is None:
            return {}
        arrs, prof = r[0], r[1]
        qa = arrs.get("qa")
        out = {}
        for k, a in arrs.items():
            if k == "qa" or a is None:
                continue
            if k == "vcd" and qa is not None:
                a = np.where(qa <= float(self.spec.get("qa_max", 0)), a, np.nan)
            out[f"{self.name}_{k}"] = sample_raster(a, prof, ctx["lon"], ctx["lat"], nodata=[])
        return out


class Raster(Layer):
    def __init__(self, spec, static=False):
        super().__init__(spec)
        self.static = static
        if static:
            self.arr, self.prof = read_raster(Path(spec["path"]))
        else:
            files = sorted(glob.glob(os.path.join(spec["dir"], spec.get("glob", "*.tif"))))
            self.idx = _TimeIndex(files, spec.get("time_regex"), spec.get("time_format"))
            self._cache = (None, None, None)

    def sample(self, ctx):
        if self.static:
            arr, prof = self.arr, self.prof
        else:
            f, _ = self.idx.nearest(ctx["t"], self.spec.get("max_dt_minutes", 30), bool(self.spec.get("daily")))
            if f is None:
                return {}
            if self._cache[0] != f:
                self._cache = (f, *read_raster(Path(f)))
            _, arr, prof = self._cache
        v = sample_raster(np.asarray(arr, np.float32), prof, ctx["lon"], ctx["lat"], self.spec.get("nodata"))
        return {self.name: _map_values(v, self.spec.get("value_map"))}


class Vector(Layer):
    """Polygons rasterized on the head grid: max of value_map[attribute] (or 1) over overlapping shapes."""

    def __init__(self, spec, static=False):
        super().__init__(spec)
        self.static = static
        self.categorical = bool(spec.get("categorical", True))
        self._gdf = self._read(spec["path"]) if static else None    # missing file: layer disabled at build

    def _read(self, path):
        import geopandas as gpd
        return gpd.read_file(path)

    def _shapes(self, ctx):
        s = self.spec
        if self.static:
            if self._gdf is None:
                self._gdf = self._read(s["path"])
            gdf = self._gdf
        else:
            if ctx["t"] is None:
                return None
            days = {ctx["t"].normalize() + pd.Timedelta(days=d) for d in (-1, 0)}
            parts = []
            for d in sorted(days):
                p = os.path.join(s["dir"], s["pattern"].format(date=d))
                for f in glob.glob(p):
                    parts.append(self._read(f))
            if not parts:
                return None
            gdf = pd.concat(parts, ignore_index=True)
            tc = s.get("time") or {}
            if tc:
                fmt = tc.get("format", "%Y%j %H%M")
                st = pd.to_datetime(gdf[tc.get("start_col", "Start")].astype(str).str.strip(), format=fmt,
                                    utc=True, errors="coerce")
                en = pd.to_datetime(gdf[tc.get("end_col", "End")].astype(str).str.strip(), format=fmt,
                                    utc=True, errors="coerce")
                tol = pd.Timedelta(minutes=float(tc.get("tolerance_minutes", 60)))
                gdf = gdf[(st - tol <= ctx["t"]) & (en + tol >= ctx["t"])]
        if gdf is None or gdf.empty:
            return []
        gdf = gdf.to_crs(ctx["profile"]["crs"]) if gdf.crs is not None else gdf
        vm, att = s.get("value_map"), s.get("attribute")
        vals = (gdf[att].astype(str).str.strip().map(lambda x: (vm or {}).get(x, np.nan)) if att
                else pd.Series(1.0, index=gdf.index))
        keep = np.isfinite(vals.to_numpy(float))
        order = np.argsort(vals.to_numpy(float)[keep], kind="stable")             # largest burned last = max
        geoms = gdf.geometry.to_numpy()[keep][order]
        return list(zip(geoms, vals.to_numpy(float)[keep][order]))

    def sample(self, ctx):
        from rasterio.features import rasterize
        shapes = self._shapes(ctx)
        if shapes is None:
            return {}
        H, W = ctx["shape"]
        grid = (rasterize(shapes, out_shape=(H, W), transform=ctx["profile"]["transform"], fill=0, dtype="float32")
                if shapes else np.zeros((H, W), np.float32))
        return {self.name: grid[ctx["rows"], ctx["cols"]].astype(np.float32)}


class Points(Layer):
    def __init__(self, spec):
        super().__init__(spec)
        files = sorted(f for g in np.atleast_1d(spec["files"]) for f in glob.glob(g))
        cols = dict({"lat": "latitude", "lon": "longitude", "frp": "frp", "date": "acq_date", "time": "acq_time"},
                    **(spec.get("columns") or {}))
        parts = []
        for f in files:
            d = pd.read_csv(f, usecols=lambda c: c in cols.values())
            parts.append(d)
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(cols.values()))
        hhmm = df[cols["time"]].astype(int).astype(str).str.zfill(4) if len(df) else pd.Series(dtype=str)
        self.t = pd.to_datetime(df[cols["date"]].astype(str) + " " + hhmm, format="%Y-%m-%d %H%M", utc=True,
                                errors="coerce") if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
        self.lat = df[cols["lat"]].to_numpy(float) if len(df) else np.zeros(0)
        self.lon = df[cols["lon"]].to_numpy(float) if len(df) else np.zeros(0)
        self.frp = df[cols["frp"]].to_numpy(float) if cols["frp"] in df else np.full(len(df), np.nan)
        LOG.info("%s: %d detections from %d files", self.name, len(df), len(files))

    def columns(self):
        return {f"{self.name}_dist_km": {"role": self.role, "categorical": False},
                f"{self.name}_frp_max_mw": {"role": self.role, "categorical": False}}

    def sample(self, ctx):
        from sklearn.neighbors import BallTree
        if ctx["t"] is None or not len(self.lat):
            return {}
        w = pd.Timedelta(hours=float(self.spec.get("window_hours", 12)))
        m = ((self.t >= ctx["t"] - w) & (self.t <= ctx["t"] + w)).to_numpy()
        n = ctx["lat"].shape[0]
        dist, frp = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
        ok = np.isfinite(ctx["lat"]) & np.isfinite(ctx["lon"])
        if m.any() and ok.any():
            tree = BallTree(np.deg2rad(np.c_[self.lat[m], self.lon[m]]), metric="haversine")
            q = np.deg2rad(np.c_[ctx["lat"][ok], ctx["lon"][ok]])
            d, _ = tree.query(q, k=1)
            dist[ok] = d[:, 0] * R_EARTH
            rad = float(self.spec.get("radius_km", 10)) / R_EARTH
            fr = self.frp[m]
            nb = tree.query_radius(q, r=rad)
            frp[ok] = [np.nanmax(fr[i]) if len(i) and np.isfinite(fr[i]).any() else 0.0 for i in nb]
        else:
            frp[ok] = 0.0
        return {f"{self.name}_dist_km": dist, f"{self.name}_frp_max_mw": frp}


class RefEdge(Layer):
    def __init__(self, spec):
        spec = dict(spec, role=spec.get("role", "reference_derived"))
        super().__init__(spec)

    def sample(self, ctx):
        from scipy.ndimage import distance_transform_edt
        ref = ctx["refs"].get("primary")
        if ref is None:
            return {}
        pos = ref >= 1
        a = pixel_area_km2(ctx["profile"])
        km = np.sqrt(a) if a is not None else np.ones(ref.shape)
        cap = float(self.spec.get("max_km", 500.0))
        if not pos.any():
            out = np.full(ref.shape, cap, np.float32)
        else:
            out = np.clip(np.where(pos, -distance_transform_edt(pos), distance_transform_edt(~pos)) * km, -cap, cap)
        v = out[ctx["rows"], ctx["cols"]].astype(np.float32)
        v[ref[ctx["rows"], ctx["cols"]] < 0] = np.nan
        return {self.name: v}


KINDS = {"solar": Solar, "no2_l3": NO2L3, "raster": Raster, "raster_static": lambda s: Raster(s, static=True),
         "vector": Vector, "vector_static": lambda s: Vector(s, static=True), "points": Points, "ref_edge": RefEdge}


def build_layers(spec):
    out = []
    for s in spec.get("layers") or []:
        if s.get("enabled", True) is False:
            continue
        try:
            out.append(KINDS[s["kind"]](s))
        except Exception as e:                                       # noqa: BLE001
            LOG.warning("layer %s (%s) disabled: %s", s.get("name"), s.get("kind"), e)
    return out


def layer_columns(layers):
    cols = {}
    for L in layers:
        cols.update(L.columns())
    return cols


# ----------------------------------------------------------------------------- lattice
def lattice(valid, ref, samp, key):
    s = int(samp.get("stride", 4))
    H, W = valid.shape
    m = valid.copy()
    m[np.arange(H) % s != 0, :] = False
    m[:, np.arange(W) % s != 0] = False
    if samp.get("require_reference", True) and ref is not None:
        m &= ref >= 0
    r, c = np.nonzero(m)
    w = np.ones(r.size)
    cap = int(samp.get("max_per_scene", 20000) or 0)
    if cap and r.size > cap:
        rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16) + int(samp.get("seed", 0)))
        y = ref[r, c] >= 1 if ref is not None else np.zeros(r.size, bool)
        npos = min(int(y.sum()), int(cap * float(samp.get("positive_fraction", 0.5))))
        pi = np.flatnonzero(y)
        ni = np.flatnonzero(~y)
        pk = rng.choice(pi, npos, replace=False) if npos < pi.size else pi
        nk = rng.choice(ni, min(cap - pk.size, ni.size), replace=False)
        w = np.ones(r.size)
        w[pk] = pi.size / max(pk.size, 1)
        w[nk] = ni.size / max(nk.size, 1)
        keep = np.sort(np.r_[pk, nk])
        r, c, w = r[keep], c[keep], w[keep]
    return r, c, w


# ----------------------------------------------------------------------------- commands
def cmd_build(a):
    spec = load_yaml(a.spec)
    cfg = load_yaml(a.uq)
    samp = dict(spec.get("sampling") or {})
    layers = build_layers(spec)
    scenes = load_matchups(a.matchup, require_truth=True, splits=spec.get("splits"))
    scenes = sorted(scenes, key=lambda s: s["pair_id"])
    i, n = (int(x) for x in a.shard.split("/"))
    scenes = scenes[i::n]
    out = Path(a.out) / "scenes"
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for sc in scenes:
        f = out / f"{sc['pair_id']}.parquet"
        if f.exists() and not a.overwrite:
            continue
        if not os.path.exists(sc["head_outputs"]):
            LOG.warning("%s: head outputs missing, skipped", sc["pair_id"])
            continue
        bands, prof, _ = read_head_outputs(sc["head_outputs"])
        valid = head_valid_mask(bands)
        refs = {"primary": align_reference(sc["truth"], prof, reference_target_cfg(cfg))}
        for name, p in (sc.get("additional_references") or {}).items():
            try:
                refs[name] = align_reference(p, prof, reference_target_cfg(cfg, name))
            except Exception as e:                                    # noqa: BLE001
                LOG.warning("%s: reference %s not aligned (%s)", sc["pair_id"], name, e)
        r, c, w = lattice(valid, refs["primary"], samp, sc["pair_id"])
        if r.size == 0:
            continue
        lon, lat = pixel_lonlat(prof, r, c)
        t = scene_time(sc)
        ctx = {"t": t, "lon": lon, "lat": lat, "rows": r, "cols": c, "profile": prof, "shape": valid.shape,
               "refs": refs}
        df = pd.DataFrame({"pair_id": sc["pair_id"], "date": sc["date"], "split_group": sc["split_group"],
                           "classifier_split": sc["classifier_split"], "split_stratum": sc["split_stratum"],
                           "time": t, "row": r.astype(np.int32), "col": c.astype(np.int32),
                           "lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "w": w})
        for k, ref in refs.items():
            df[f"ref_{k}"] = ref[r, c].astype(np.int16)
        if len(refs) > 1:
            from evaluate_uq import consensus                       # >= 2 valid references agree, else -1
            df["ref_consensus"] = consensus({k: v[r, c] for k, v in refs.items()})[0].astype(np.int16)
        cols = layer_columns(layers)
        for L in layers:
            try:
                vals = L.sample(ctx)
            except Exception as e:                                    # noqa: BLE001
                LOG.warning("%s: layer %s failed (%s)", sc["pair_id"], L.name, e)
                vals = {}
            for k in L.columns():
                df[k] = np.asarray(vals.get(k, np.full(r.size, np.nan)), np.float32)
        tmp = f.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, f)
        done += 1
    with open(Path(a.out) / "layers_meta.json", "w") as fh:
        json.dump({"columns": layer_columns(layers), "sampling": samp, "splits": spec.get("splits")}, fh, indent=1)
    LOG.info("shard %s: %d new scenes of %d", a.shard, done, len(scenes))


def cmd_merge(a):
    files = sorted((Path(a.out) / "scenes").glob("*.parquet"))
    files = [f for f in files if not f.name.endswith(".tmp.parquet")]
    if not files:
        raise SystemExit(f"no scene layers in {a.out}/scenes")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df.to_parquet(Path(a.out) / "layers.parquet", index=False)
    cov = {c: float(df[c].notna().mean()) for c in df.columns if df[c].dtype.kind == "f"}
    with open(Path(a.out) / "layers_coverage.json", "w") as fh:
        json.dump({"n_rows": len(df), "n_scenes": int(df.pair_id.nunique()), "non_missing": cov}, fh, indent=1)
    LOG.info("merged %d rows from %d scenes", len(df), len(files))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--spec", required=True)
    b.add_argument("--uq", required=True, help="UQ config (target / reference settings)")
    b.add_argument("--matchup", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--shard", default="0/1")
    b.add_argument("--overwrite", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    {"build": cmd_build, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
