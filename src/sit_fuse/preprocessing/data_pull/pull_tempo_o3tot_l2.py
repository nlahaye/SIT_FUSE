#!/usr/bin/env python
"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

TEMPO total ozone and UV aerosol index (TEMPO_O3TOT_L2, V04) on a 0.02 deg grid, one small file per scan.

    python pull_tempo_o3tot_l2.py --start 2024-07-24 --end 2024-08-03 --bbox -125 -114 32 42.5 \\
        --out-dir /data/nlahaye/remoteSensing/TEMPO_O3TOT --threads 8

The gridded L3 file (TEMPO_O3TOT_L3) has no quality flag, so smoke pixels lost to quality screening cannot be counted
there. This script grids the L2 granules itself and keeps the flag. Each grid cell takes the nearest pixel centre within
--max-km; nothing is averaged, so flags stay valid.

Output: TEMPO_O3TOT_L2G_V04_<YYYYMMDDTHHMMSSZ>_S<scan>.nc with the L3 layout (latitude, longitude, product/,
support_data/, geolocation/, time_coverage_start / _end), read by train/no2_smoke_cloud_mask.py.
  product/main_data_quality_flag  0 best:     quality_flag 0, solar and viewing zenith angle < 80 deg
                                  1 usable:   glint, 360 nm residual or SO2 code, or climatological cloud pressure
                                  2 rejected: everything else
  product/quality_flag            the flag as delivered (bits 0-3 error code, bit 7 climatological cloud pressure,
                                  bits 8-15 bad input; O3TOT user guide V2.3)

Granules are downloaded, gridded and deleted --batch scans at a time; gridded scans that cover --bbox are kept as they are.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pull_tempo_no2_l3 import covers, subset_box, union_box  # noqa: E402
from pull_tempo_rad_l1 import download_all, granule_name, parse_utc  # noqa: E402

LOG = logging.getLogger("pull-tempo-o3tot")
NAME_RE = re.compile(r"TEMPO_O3TOT_L2_(V\d+)_(\d{8}T\d{6}Z)_S(\d{3})G(\d{2})\.nc$")
STEP = 0.02
VARS = ["product/column_amount_o3", "product/uv_aerosol_index", "product/fc", "product/radiative_cloud_frac",
        "product/so2_index", "support_data/cloud_pressure", "support_data/terrain_height",
        "geolocation/solar_zenith_angle", "geolocation/viewing_zenith_angle"]


def name_time(name):
    return dt.datetime.strptime(NAME_RE.search(name).group(2), "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)


def search(start, end, bbox, version="V04"):
    """{(observing day, scan): [(time, name, granule)]}; a scan keeps one key when it crosses midnight UTC."""
    import earthaccess
    w, e, s, n = bbox
    res = earthaccess.search_data(short_name="TEMPO_O3TOT_L2", version=version, bounding_box=(w, s, e, n), count=-1,
                                  temporal=(start.strftime("%Y-%m-%dT%H:%M:%SZ"), end.strftime("%Y-%m-%dT%H:%M:%SZ")))
    scans = defaultdict(list)
    for g in res:
        name = granule_name(g)
        if NAME_RE.search(name) and start <= name_time(name) < end:
            t = name_time(name)
            scans[((t - dt.timedelta(hours=6)).date(), NAME_RE.search(name).group(3))].append((t, name, g))
    return {k: sorted(v, key=lambda x: x[:2]) for k, v in sorted(scans.items())}


def quality(flag, sza, vza):
    """0 best, 1 usable, 2 rejected (see the module description)."""
    f = np.asarray(flag).astype(np.int64)
    code, bad = f & 15, (f >> 8) & 255
    q = np.full(f.shape, 2, np.int16)
    q[np.isin(code, (0, 1, 3, 5)) & (bad == 0)] = 1
    q[f == 0] = 0
    q[~((np.nan_to_num(sza, nan=99) < 80) & (np.nan_to_num(vza, nan=99) < 80))] = 2
    return q


def _read(ds, path):
    g, v = path.split("/")
    if g not in ds.groups or v not in ds.groups[g].variables:
        return None
    a = np.ma.masked_invalid(np.ma.asarray(ds.groups[g].variables[v][:], dtype=np.float64)).filled(np.nan)
    a[np.abs(a) > 1e20] = np.nan
    return a


def grid_scan(files, bbox, out: Path, max_km=3.5):
    """Nearest-pixel grid of the granules of one scan over bbox; returns out, or None without pixels in the box."""
    import netCDF4
    from scipy.spatial import cKDTree
    w, e, s, n = bbox
    lon = np.round(np.arange(np.floor(w / STEP), np.ceil(e / STEP)) * STEP + STEP / 2, 4)
    lat = np.round(np.arange(np.floor(s / STEP), np.ceil(n / STEP)) * STEP + STEP / 2, 4)
    P, units, times, version = defaultdict(list), {}, [], "V04"
    for f in files:
        with netCDF4.Dataset(f) as ds:
            la, lo = _read(ds, "geolocation/latitude"), _read(ds, "geolocation/longitude")
            m = np.isfinite(la) & np.isfinite(lo) & (la > s - .1) & (la < n + .1) & (lo > w - .1) & (lo < e + .1)
            if not m.any():
                continue
            P["lat"].append(la[m]), P["lon"].append(lo[m])
            for v in VARS:
                a = _read(ds, v)
                P[v].append(a[m] if a is not None else np.full(int(m.sum()), np.nan))
                if a is not None:
                    units[v] = getattr(ds.groups[v.split("/")[0]].variables[v.split("/")[1]], "units", "")
            g = ds.groups["product"].variables["quality_flag"]
            P["flag"].append(np.ma.filled(np.ma.asarray(g[:]), 65535)[m].astype(np.int64))
            tm = _read(ds, "geolocation/time")
            if tm is not None and np.isfinite(tm).any():                  # mirror steps that see the box
                k = np.isfinite(tm) & m.any(axis=1)
                times += [float(x) for x in tm[k]]
            version = NAME_RE.search(Path(f).name).group(1)
    if not P["lat"]:
        return None
    P = {k: np.concatenate(v) for k, v in P.items()}
    c = np.cos(np.radians((s + n) / 2)) * 111.32
    tree = cKDTree(np.c_[P["lon"] * c, P["lat"] * 110.57])
    X, Y = np.meshgrid(lon, lat)
    d, j = tree.query(np.c_[X.ravel() * c, Y.ravel() * 110.57], distance_upper_bound=max_km, workers=1)
    ok = np.isfinite(d)
    if not ok.any():
        return None

    def put(v, fill, dtype):
        a = np.full(d.size, fill, dtype)
        a[ok] = np.where(np.isfinite(v[j[ok]]), v[j[ok]], fill)
        return a.reshape(1, lat.size, lon.size)
    t0 = name_time(Path(files[0]).name)
    epoch = dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)
    a, b = (epoch + dt.timedelta(seconds=x) for x in (min(times), max(times))) if times else \
        (t0, name_time(Path(files[-1]).name) + dt.timedelta(minutes=7))
    if abs((a - t0).total_seconds()) > 7200:                              # unexpected time units: use the file names
        a, b = t0, name_time(Path(files[-1]).name) + dt.timedelta(minutes=7)
    tmp = out.with_name(out.name + ".part")
    with netCDF4.Dataset(tmp, "w") as o:
        o.setncatts({"time_coverage_start": a.strftime("%Y-%m-%dT%H:%M:%SZ"), "processing_version": version,
                     "time_coverage_end": b.strftime("%Y-%m-%dT%H:%M:%SZ"), "sitfuse_subset_bbox": json.dumps(list(bbox)),
                     "sitfuse_gridding": f"nearest pixel centre within {max_km} km",
                     "sitfuse_sources": json.dumps([Path(f).name for f in files])})
        for k, v in (("time", [0]), ("latitude", lat), ("longitude", lon)):
            o.createDimension(k, len(v))
            o.createVariable(k, "f8" if k == "time" else "f4", (k,))[:] = v
        dim = ("time", "latitude", "longitude")
        groups = {x: o.createGroup(x) for x in ("product", "support_data", "geolocation")}
        for v in VARS:
            x = groups[v.split("/")[0]].createVariable(v.split("/")[1], "f4", dim, zlib=True, complevel=4, fill_value=-1e30)
            x.units = units.get(v, "")
            x[:] = put(P[v], -1e30, np.float32)
        q = quality(P["flag"], P["geolocation/solar_zenith_angle"], P["geolocation/viewing_zenith_angle"])
        for k, v, ty, fill in (("main_data_quality_flag", q, "i2", -9999), ("quality_flag", P["flag"], "i4", -9999)):
            groups["product"].createVariable(k, ty, dim, zlib=True, complevel=4, fill_value=fill)[:] = put(v, fill, ty)
    tmp.replace(out)
    return out


def run(start, end, out_dir: Path, bbox, threads=4, access="https", timeout=(30, 600), retries=4, batch=6, max_km=3.5,
        keep_l2=False, dry_run=False, version="V04"):
    scans = search(start, end, bbox, version)
    LOG.info("%d scan(s), %d granule(s)", len(scans), sum(map(len, scans.values())))
    if dry_run:
        print("\n".join(x[1] for v in scans.values() for x in v))
        return []
    out_dir = Path(out_dir)
    raw = out_dir / "l2"
    raw.mkdir(parents=True, exist_ok=True)
    todo, files, failed, empty = [], [], [], out_dir / "no_pixels_in_box.json"
    none = json.loads(empty.read_text()) if empty.exists() else {}
    for (_, sc), gr in scans.items():
        out = out_dir / f"TEMPO_O3TOT_L2G_{version}_{gr[0][0]:%Y%m%dT%H%M%SZ}_S{sc}.nc"
        box = subset_box(out) if out.exists() else None
        if covers(box, bbox):
            files.append(out)
        elif not covers(none.get(out.name), bbox):
            todo.append((out, gr, union_box(box, bbox)))
    LOG.info("%d scan(s) to fetch and grid, %d present", len(todo), len(files))
    if todo:
        import earthaccess
        if not getattr(earthaccess.login(), "authenticated", False):
            raise RuntimeError("Earthdata login failed (set up ~/.netrc or EARTHDATA_USERNAME / EARTHDATA_PASSWORD)")
    for i in range(0, len(todo), max(batch, 1)):
        part = todo[i:i + max(batch, 1)]
        need = [g for _, gr, _ in part for _, name, g in gr if not (raw / name).exists()]
        failed += download_all(need, raw, access, threads, timeout, retries) if need else []
        for out, gr, box in part:
            have = [raw / name for _, name, _ in gr if (raw / name).exists()]
            if len(have) < len(gr):
                LOG.warning("%s: %d of %d granules on disk; not gridded, rerun to retry", out.name, len(have), len(gr))
                continue
            try:
                if grid_scan(have, box, out, max_km):
                    files.append(out)
                else:
                    none[out.name] = list(box)
                    empty.write_text(json.dumps(none))
            except Exception as e:  # noqa: BLE001
                LOG.error("%s: gridding failed: %s: %s", out.name, type(e).__name__, e)
                failed.append(f"{out.name}: {e}")
            if not keep_l2:                                               # a broken file is fetched again next time
                for f in have:
                    f.unlink(missing_ok=True)
    (out_dir / f"pull_tempo_o3tot_{start:%Y%m%dT%H%M%SZ}_{end:%Y%m%dT%H%M%SZ}.json").write_text(json.dumps(
        {"bbox": list(bbox), "scans": len(scans), "files": [str(f) for f in sorted(files)], "errors": failed}, indent=1))
    if failed:
        LOG.warning("%d error(s); rerun to retry", len(failed))
    return sorted(files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="UTC start (inclusive)")
    ap.add_argument("--end", required=True, help="UTC end (exclusive)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("W", "E", "S", "N"))
    ap.add_argument("--version", default="V04")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--access", choices=["https", "s3"], default="https")
    ap.add_argument("--batch", type=int, default=6, help="scans held on disk as L2 at one time")
    ap.add_argument("--max-km", type=float, default=3.5, help="largest distance from a cell to its pixel centre")
    ap.add_argument("--keep-l2", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(parse_utc(a.start), parse_utc(a.end), a.out_dir, a.bbox, a.threads, a.access, batch=a.batch, max_km=a.max_km,
        keep_l2=a.keep_l2, dry_run=a.dry_run, version=a.version)


if __name__ == "__main__":
    main()
