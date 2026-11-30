#!/usr/bin/env python
"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Pull GOES ABI L1b radiances (default ABI-L1b-RadC, GOES-18, bands 1-16) from the public NOAA S3 buckets for a UTC
range, clip each band file to the GeoTIFF grid of a colocate_and_resample template while reading it, and convert
the clipped scenes to GeoTIFF with preprocessing/colocate_and_resample.py (same template, same file names as the
archive: <archive-dir>/OR_ABI-L1b-RadC-M6C01_G18_s..._e..._c....tif).

    python -m sit_fuse.preprocessing.data_pull.pull_goes_abi_l1b --start 2025-01-07 --end 2025-01-08 \
        --archive-dir /data/nlahaye/remoteSensing/GOES_TEMPO/new_data \
        --clip-dir /data/nlahaye/remoteSensing/GOES_TEMPO/clip_nc \
        --template .../fuse_goes_tempo_3.yaml --every-minutes 30 --workers 8 --convert --delete-nc
    ... --dry-run            # local check + listing only; prints what would be pulled

Existing data is checked first, before any request:
  1. GeoTIFFs already in --archive-dir (band-1 name, non-zero size) cover their scene; with --every-minutes, a
     range whose every cadence bin already has a GeoTIFF is skipped without listing S3 at all.
  2. After listing, scenes with a GeoTIFF (same satellite / product / start time, any e / c stamp) are dropped.
  3. Band files whose clipped NetCDF already exists in --clip-dir are not read again (resume).

Clipping (efficient pull): the fixed-grid window covering the template lon_bounds / lat_bounds (+ --buffer-deg for
the resampling radius) is computed once per sector from the 2 km grid (sit_fuse.utils.calculate_degrees) and cached
in <clip-dir>/_windows.json. With --method ranged (default when s3fs and h5py are importable) only the HDF5 chunks of
Rad inside that window are read from S3; --method download fetches the full file, clips it locally and deletes it.
Each clipped file keeps Rad (packed values and all attributes: scale_factor, add_offset, _FillValue, _Unsigned), the
x / y subsets and goes_imager_projection, which is everything read_goes_netcdf / read_goes_netcdf_geo use, so the
GeoTIFFs match a conversion of the full files. Band resolutions (0.5 / 1 / 2 km) share the CONUS extent, so the fine
band windows are exact multiples of the 2 km window.

Reuses: pull_goes_abi_fdcc (anonymous S3 client, bucket names, hourly prefixes, start-time parsing),
build_goes_colocate_config (scene grouping and colocate config writing), colocate_and_resample.py (conversion).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from sit_fuse.preprocessing.data_pull.pull_goes_abi_fdcc import (GOES_BUCKETS, get_unsigned_s3_client, hour_range,
                                                                  parse_goes_start_time)
from sit_fuse.preprocessing.build_goes_colocate_config import DEFAULT, find_scenes, parse_bands, write_config

LOG = logging.getLogger("pull-goes-abi-l1b")
NAME_RE = re.compile(r"OR_ABI-(?P<product>[A-Za-z0-9]+-[A-Za-z0-9]+)-M(?P<mode>\d)C(?P<band>\d{2})_(?P<sat>G\d{2})"
                     r"_s(?P<start>\d{14})_e\d{14}_c\d{14}\.(?P<ext>nc|tif)$")
H5_SKIP = {"DIMENSION_LIST", "REFERENCE_LIST", "CLASS", "NAME", "_Netcdf4Dimid", "_Netcdf4Coordinates",
           "_nc3_strict", "_NCProperties"}


def parse_utc(s):
    t = dt.datetime.fromisoformat(str(s).replace("Z", ""))
    return t.replace(tzinfo=None)


def sat_tag(satellite):
    """goes18 -> G18."""
    return "G" + re.sub(r"\D", "", satellite)[-2:]


def cadence_bin(t, every):
    return (t.date().isoformat(), (t.hour * 60 + t.minute) // every) if every else (t.isoformat(),)


def expected_bins(start, end, every):
    out, t = set(), start
    while t < end:
        out.add(cadence_bin(t, every))
        t += dt.timedelta(minutes=every)
    return out


# ----------------------------------------------------------------------------- existing data (checked first)
def existing_tifs(archive_dir, sat, product, first_band, start, end):
    """{start token: path} of non-empty band-1-named GeoTIFFs in archive_dir with start time in [start, end)."""
    out = {}
    pat = f"OR_ABI-{product}-M*C{first_band:02d}_{sat}_s*.tif"
    for p in Path(archive_dir).glob(pat):
        m = NAME_RE.fullmatch(p.name)
        if not m or m["ext"] != "tif":
            continue
        t = parse_goes_start_time(p.name)
        if t is not None and start <= t < end and p.stat().st_size > 0:
            out[m["start"]] = p
    return out


def range_covered(have, start, end, every):
    """True when every cadence bin of [start, end) already has a GeoTIFF (no S3 listing needed)."""
    if not every:
        return False
    got = {cadence_bin(parse_goes_start_time(p.name), every) for p in have.values()}
    return expected_bins(start, end, every) <= got


# ----------------------------------------------------------------------------- listing
def list_scenes(s3, bucket, product, start, end, bands, mode=None):
    """{start token: {band: key}} of complete scenes (all bands) starting in [start, end)."""
    pag = s3.get_paginator("list_objects_v2")
    scenes = {}
    for hour in hour_range(start, end - dt.timedelta(seconds=1)):
        for page in pag.paginate(Bucket=bucket, Prefix=f"ABI-{product}/{hour:%Y}/{hour:%j}/{hour:%H}/"):
            for it in page.get("Contents", []):
                m = NAME_RE.search(it["Key"])
                if not m or int(m["band"]) not in bands or (mode and m["mode"] != str(mode)):
                    continue
                t = parse_goes_start_time(Path(it["Key"]).name)
                if t is None or not (start <= t < end):
                    continue
                prev = scenes.setdefault(m["start"], {}).get(int(m["band"]))
                scenes[m["start"]][int(m["band"])] = max(prev or it["Key"], it["Key"])   # latest c-stamp
    return {k: v for k, v in scenes.items() if all(b in v for b in bands)}


def thin(tokens, every):
    """First scene per cadence bin (as the sweep's matchup thinning)."""
    keep, seen = [], set()
    for k in sorted(tokens):
        b = cadence_bin(parse_goes_start_time(f"_s{k}"), every)
        if b not in seen:
            seen.add(b)
            keep.append(k)
    return keep


# ----------------------------------------------------------------------------- clipping
def _attrs(obj):
    out = {}
    for k, v in obj.attrs.items():
        if k in H5_SKIP:
            continue
        if isinstance(v, bytes):
            v = v.decode()
        elif isinstance(v, np.ndarray):
            if v.dtype.kind == "S":
                v = b"".join(v.ravel()).decode() if v.size else ""
            elif v.size == 1:
                v = v.reshape(()).item() if v.dtype.kind in "OU" else v.reshape(())[()]
        out[k] = v
    return out


def _scaled(var):
    a = _attrs(var)
    v = var[()].astype("f8")
    return v * float(a.get("scale_factor", 1.0)) + float(a.get("add_offset", 0.0))


class _Shim:
    """Minimal netCDF4-like view (variables[...][:], projection attributes) for sit_fuse.utils.calculate_degrees."""

    def __init__(self, x, y, proj):
        p = type("Proj", (), dict(proj))()
        self.variables = {"x": x, "y": y, "goes_imager_projection": p}


STEP_2KM = 56e-6                                         # ABI 2 km fixed-grid step (rad)


def grid_factor(h5):
    """Resolution factor of this band relative to the 2 km grid (1, 2 or 4)."""
    x = _scaled(h5["x"])
    return max(1, int(round(STEP_2KM / abs(float(np.median(np.diff(x)))))))


def compute_window(h5, bbox, buffer_deg):
    """([r0, r1, c0, c1], [ny, nx]) on the 2 km grid of this sector covering bbox (W, E, S, N) + buffer, from the
    2 km subsample of this band's x / y (sit_fuse.utils.calculate_degrees, as read_goes_netcdf_geo)."""
    from sit_fuse.utils import calculate_degrees
    f = grid_factor(h5)
    x, y = _scaled(h5["x"])[::f], _scaled(h5["y"])[::f]
    with np.errstate(all="ignore"):
        lat, lon = calculate_degrees(_Shim(x, y, _attrs(h5["goes_imager_projection"])))
    w, e, s, n = bbox
    m = np.isfinite(lat) & np.isfinite(lon) & (lon >= w - buffer_deg) & (lon <= e + buffer_deg) & \
        (lat >= s - buffer_deg) & (lat <= n + buffer_deg)
    if not m.any():
        raise ValueError(f"bbox {bbox} is outside this sector")
    rr, cc = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
    return [int(rr[0]), int(rr[-1]) + 1, int(cc[0]), int(cc[-1]) + 1], [len(y), len(x)]


def write_clipped(h5, out_path, win2km, n2km):
    """Clipped NetCDF (Rad, x, y, goes_imager_projection + global attrs) of one band; atomic (.part -> .nc)."""
    import netCDF4
    ny, nx = h5["Rad"].shape
    f = nx // n2km[1]
    if f * n2km[1] != nx or f * n2km[0] != ny:
        raise ValueError(f"{out_path.name}: grid {ny}x{nx} is not a multiple of the 2 km grid {n2km}")
    r0, r1, c0, c1 = (v * f for v in win2km)
    tmp = out_path.with_suffix(".nc.part")
    with netCDF4.Dataset(tmp, "w") as o:
        o.setncatts({k: v for k, v in _attrs(h5).items()})
        o.createDimension("y", r1 - r0)
        o.createDimension("x", c1 - c0)
        for name, dims, data in (("Rad", ("y", "x"), h5["Rad"][r0:r1, c0:c1]),
                                 ("y", ("y",), h5["y"][r0:r1]), ("x", ("x",), h5["x"][c0:c1])):
            a = _attrs(h5[name])
            fv = a.pop("_FillValue", None)
            v = o.createVariable(name, data.dtype, dims, fill_value=fv, zlib=True, complevel=1)
            v.set_auto_maskandscale(False)
            v.setncatts(a)
            v[...] = data
        pv = h5["goes_imager_projection"]
        v = o.createVariable("goes_imager_projection", pv.dtype, ())
        v.setncatts(_attrs(pv))
    tmp.replace(out_path)
    return out_path


class Clipper:
    """Clips one band file per call. Instances are created per worker process (HDF5 / netCDF4 are not thread-safe,
    and h5py serialises I/O under one lock, so parallel S3 reads need processes)."""

    def __init__(self, bucket, clip_dir, bbox, buffer_deg, method, s3=None):
        self.bucket, self.dir, self.bbox, self.buf, self.method = bucket, Path(clip_dir), bbox, buffer_deg, method
        self.cache_path = self.dir / "_windows.json"
        self.windows = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self._s3, self._fs = s3, None

    def s3(self):
        if self._s3 is None:
            self._s3 = get_unsigned_s3_client()
        return self._s3

    def fs(self):
        if self._fs is None:
            import s3fs
            self._fs = s3fs.S3FileSystem(anon=True)
        return self._fs

    def _window(self, h5, key):
        m = NAME_RE.search(key)
        ck = f"{m['product']}|M{m['mode']}|{m['sat']}|{self.bbox}|{self.buf}"
        if ck not in self.windows:                       # computed once (first file, main process) and cached
            win, n2 = compute_window(h5, self.bbox, self.buf)
            self.windows[ck] = {"win": win, "n2km": n2}
            self.dir.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.windows, indent=1))
            LOG.info("clip window %s: 2 km rows %d-%d cols %d-%d of %dx%d", ck, *win, *n2)
        return self.windows[ck]["win"], self.windows[ck]["n2km"]

    def clip(self, key):
        """(clipped path, 1 if read from S3 else 0)."""
        out = self.dir / Path(key).name
        if out.exists() and out.stat().st_size > 0:
            return out, 0
        import h5py
        self.dir.mkdir(parents=True, exist_ok=True)
        if self.method == "ranged":
            with self.fs().open(f"{self.bucket}/{key}", "rb", block_size=2 ** 20, cache_type="readahead") as fh, \
                    h5py.File(fh, "r") as h5:
                write_clipped(h5, out, *self._window(h5, key))
            return out, 1
        full = self.dir / (Path(key).name + f".{os.getpid()}.full")
        try:
            self.s3().download_file(self.bucket, key, str(full))
            with h5py.File(full, "r") as h5:
                write_clipped(h5, out, *self._window(h5, key))
        finally:
            full.unlink(missing_ok=True)
        return out, 1


_WORKER = {}


def _clip_worker(key, init):
    if "c" not in _WORKER:
        _WORKER["c"] = Clipper(*init)
    return _WORKER["c"].clip(key)


def template_bbox(tpl):
    f = tpl.get("fusion") or {}
    return [float(f["lon_bounds"][0]), float(f["lon_bounds"][1]), float(f["lat_bounds"][0]), float(f["lat_bounds"][1])]


def run_convert(cfg_path, python=sys.executable):
    script = Path(__file__).resolve().parents[1] / "colocate_and_resample.py"
    LOG.info("running %s -y %s", script, cfg_path)
    return subprocess.call([python, str(script), "-y", str(cfg_path)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="UTC start (inclusive), e.g. 2025-01-07")
    ap.add_argument("--end", required=True, help="UTC end (exclusive), e.g. 2025-01-08")
    ap.add_argument("--archive-dir", required=True, type=Path, help="GeoTIFF archive (checked first; outputs go here)")
    ap.add_argument("--clip-dir", required=True, type=Path, help="clipped per-band NetCDFs")
    ap.add_argument("--template", type=Path, required=True, help="GOES colocate_and_resample config (grid, readers)")
    ap.add_argument("--satellite", default="goes18", choices=sorted(GOES_BUCKETS))
    ap.add_argument("--product", default="L1b-RadC", help="ABI product without the ABI- prefix")
    ap.add_argument("--mode", default=None, help="scan mode filter, e.g. 6")
    ap.add_argument("--bands", default="1-16")
    ap.add_argument("--every-minutes", type=int, default=30, help="keep the first scene per bin (0 = all scenes)")
    ap.add_argument("--buffer-deg", type=float, default=0.5, help="clip margin beyond the template bounds")
    ap.add_argument("--method", choices=["auto", "ranged", "download"], default="auto")
    ap.add_argument("--workers", type=int, default=8, help="parallel clip processes (S3 reads + clipping)")
    ap.add_argument("--convert", action="store_true", help="write GeoTIFFs with colocate_and_resample.py")
    ap.add_argument("--delete-nc", action="store_true", help="remove clipped NetCDFs once their GeoTIFF exists")
    ap.add_argument("--allow-failures", action="store_true",
                    help="exit 0 when some band files failed (logged in the JSON report; a rerun retries them), so "
                         "dependent jobs go ahead with what is available")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    start, end = parse_utc(a.start), parse_utc(a.end)
    bands = parse_bands(a.bands)
    sat = sat_tag(a.satellite)
    tag = f"{start:%Y%m%dT%H%M}_{end:%Y%m%dT%H%M}"
    report = {"start": start.isoformat(), "end": end.isoformat(), "satellite": a.satellite, "product": a.product}

    # 1. local GeoTIFFs first: nothing is listed or read when the range is already covered
    have = existing_tifs(a.archive_dir, sat, a.product, bands[0], start, end)
    LOG.info("%d GeoTIFF(s) already in %s for [%s, %s)", len(have), a.archive_dir, start, end)
    if range_covered(have, start, end, a.every_minutes):
        LOG.info("every %d-min bin already has a GeoTIFF; nothing to pull", a.every_minutes)
        report.update(status="covered", existing=len(have))
        if not a.dry_run:
            a.clip_dir.mkdir(parents=True, exist_ok=True)
            (a.clip_dir / f"pull_goes_{sat}_{tag}.json").write_text(json.dumps(report, indent=1))
        return 0

    # 2. listing, thinning, and dropping scenes (and cadence bins) that already have a GeoTIFF
    s3 = get_unsigned_s3_client()
    bucket = GOES_BUCKETS[a.satellite]
    scenes = list_scenes(s3, bucket, a.product, start, end, bands, a.mode)
    have_bins = {cadence_bin(parse_goes_start_time(p.name), a.every_minutes) for p in have.values()}
    cand = [k for k in scenes if k not in have]
    if a.every_minutes:
        cand = [k for k in thin(cand, a.every_minutes)
                if cadence_bin(parse_goes_start_time(f"_s{k}"), a.every_minutes) not in have_bins]
    LOG.info("%d complete scene(s) listed, %d to pull (%d bins already have a GeoTIFF)", len(scenes), len(cand),
             len(have_bins))
    report.update(listed=len(scenes), existing=len(have), to_pull=len(cand))
    if a.dry_run:
        for k in cand:
            print(Path(scenes[k][bands[0]]).name)
        return 0

    # 3. clip while reading (ranged) or download + clip, a process pool over band files; resumes from clip-dir
    method = a.method
    if method == "auto":
        try:
            import h5py  # noqa: F401
            import s3fs  # noqa: F401
            method = "ranged"
        except ImportError:
            method = "download"
    tpl = yaml.safe_load(a.template.read_text())
    for k in ("low_res", "high_res", "fusion"):
        tpl.setdefault(k, DEFAULT[k])
    init = (bucket, a.clip_dir, template_bbox(tpl), a.buffer_deg, method)
    clip = Clipper(*init, s3=s3)
    keys = [scenes[k][b] for k in cand for b in bands]
    failed, read = [], 0
    first = 0                                             # first file(s) in this process: compute and cache the window
    while first < min(3, len(keys)) and not clip.windows:
        try:
            read += clip.clip(keys[first])[1]
        except Exception as e:                            # noqa: BLE001
            failed.append([keys[first], repr(e)])
            LOG.warning("clip failed %s: %r", keys[first], e)
        first += 1
    if keys[first:] and clip.windows:
        with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
            futs = {ex.submit(_clip_worker, k, init): k for k in keys[first:]}
            for fu in as_completed(futs):
                try:
                    read += fu.result()[1]
                except Exception as e:                    # noqa: BLE001
                    failed.append([futs[fu], repr(e)])
                    LOG.warning("clip failed %s: %r", futs[fu], e)
    LOG.info("%s: %d band file(s) read, %d already clipped, %d failed", method, read, len(keys) - read - len(failed),
             len(failed))
    report.update(method=method, band_files=len(keys), read=read, failed=failed)

    # 4. GeoTIFFs for the clipped scenes that still have none (same names as the archive)
    if a.convert:
        todo = []
        for k in cand:
            if all((a.clip_dir / Path(scenes[k][b]).name).exists() for b in bands):
                todo.append([str(a.clip_dir / Path(scenes[k][b]).name) for b in bands])
        todo = [s for s in todo if not (a.archive_dir / (Path(s[0]).stem + ".tif")).exists()]
        if todo:
            a.archive_dir.mkdir(parents=True, exist_ok=True)
            cfg = a.clip_dir / f"fuse_goes_{sat}_{tag}.yaml"
            outs = write_config(tpl, todo, str(a.archive_dir), str(cfg))
            rc = run_convert(cfg)
            ok = [o for o in outs if Path(o).exists() and Path(o).stat().st_size > 0]
            report.update(convert_config=str(cfg), converted=len(ok), convert_rc=rc)
            LOG.info("%d of %d GeoTIFF(s) written (rc=%d)", len(ok), len(outs), rc)
        if a.delete_nc:
            n = 0
            for k in cand:
                if (a.archive_dir / (Path(scenes[k][bands[0]]).stem + ".tif")).exists():
                    for b in bands:
                        (a.clip_dir / Path(scenes[k][b]).name).unlink(missing_ok=True)
                        n += 1
            report["deleted_nc"] = n
    a.clip_dir.mkdir(parents=True, exist_ok=True)
    (a.clip_dir / f"pull_goes_{sat}_{tag}.json").write_text(json.dumps(report, indent=1))
    return 1 if failed and not a.allow_failures else 0


if __name__ == "__main__":
    sys.exit(main())
