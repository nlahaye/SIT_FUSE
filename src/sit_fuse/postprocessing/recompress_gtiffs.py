"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Recompress existing GeoTIFFs in place, losslessly, to free disk space.

For each *.tif under the roots: skip files that are already compressed, younger than --min-age-min (may still be
being written) or matched by --exclude; write <file>.recompress.tmp with the SIT_FUSE default options
(sit_fuse.inference.geo_output.gtiff_options: tiled, DEFLATE / ZSTD + predictor), check that every band is
identical (NaN-aware, block by block), keep georeferencing / GCPs / nodata / metadata (gdal.Translate), then
replace the original atomically. A failed check leaves the original untouched. Resumable: compressed files are
skipped, so rerunning after an interruption only does the rest.

Dry run by default (lists files and the current size); --apply rewrites. --shard i --n-shards N splits the file
list for a local-launcher plan; --write-plan writes that plan.

    python -m sit_fuse.postprocessing.recompress_gtiffs ROOT [ROOT ...] [--apply] [--compress DEFLATE|ZSTD]
        [--min-age-min 30] [--exclude GLOB ...] [--log CSV] [--shard I --n-shards N]
    python -m sit_fuse.postprocessing.recompress_gtiffs ROOT ... --write-plan plan.yaml --n-shards 8 \
        --state-dir /data/x/plan/state_recompress
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import os
import sys
import time

import numpy as np


def _gdal():
    from osgeo import gdal
    gdal.UseExceptions()
    return gdal


def list_tifs(roots, exclude=()):
    out = []
    for r in roots:
        if os.path.isfile(r):
            out.append(os.path.abspath(r))
            continue
        for d, _, fs in os.walk(r):
            for f in fs:
                if f.lower().endswith((".tif", ".tiff")):
                    p = os.path.join(d, f)
                    if not any(fnmatch.fnmatch(p, g) for g in exclude):
                        out.append(os.path.abspath(p))
    return sorted(out)


def shard_of(path, n):
    return int(hashlib.md5(path.encode()).hexdigest(), 16) % n


def compression(path):
    gdal = _gdal()
    ds = gdal.Open(path)
    c = (ds.GetMetadata("IMAGE_STRUCTURE") or {}).get("COMPRESSION", "")
    floating = ds.GetRasterBand(1).DataType in (gdal.GDT_Float32, gdal.GDT_Float64)
    ds = None
    return c, floating


def _same(a_path, b_path, rows=1024):
    gdal = _gdal()
    a, b = gdal.Open(a_path), gdal.Open(b_path)
    if (a.RasterXSize, a.RasterYSize, a.RasterCount) != (b.RasterXSize, b.RasterYSize, b.RasterCount):
        return False
    if a.GetGeoTransform() != b.GetGeoTransform() or a.GetGCPCount() != b.GetGCPCount():
        return False
    W, H = a.RasterXSize, a.RasterYSize
    for k in range(1, a.RasterCount + 1):
        ba, bb = a.GetRasterBand(k), b.GetRasterBand(k)
        if ba.GetNoDataValue() != bb.GetNoDataValue() and not (
                ba.GetNoDataValue() is not None and bb.GetNoDataValue() is not None
                and np.isnan(ba.GetNoDataValue()) and np.isnan(bb.GetNoDataValue())):
            return False
        for y in range(0, H, rows):
            n = min(rows, H - y)
            x1, x2 = ba.ReadAsArray(0, y, W, n), bb.ReadAsArray(0, y, W, n)
            if not np.array_equal(x1, x2, equal_nan=np.issubdtype(x1.dtype, np.floating)):
                return False
    return True


def recompress(path, compress="DEFLATE", apply=False, min_age_min=30.0):
    """Returns dict(path, status, bytes_before, bytes_after)."""
    from sit_fuse.inference.gtiff_options import gtiff_options
    gdal = _gdal()
    before = os.path.getsize(path)
    row = dict(path=path, status="", bytes_before=before, bytes_after=before)
    if time.time() - os.path.getmtime(path) < 60 * min_age_min:
        row["status"] = "skip_recent"
        return row
    try:
        c, floating = compression(path)
    except Exception as e:  # noqa: BLE001  (unreadable: warn and continue)
        row["status"] = f"skip_unreadable: {e}"
        return row
    if c:
        row["status"] = f"skip_compressed ({c})"
        return row
    if not apply:
        row["status"] = "would_recompress"
        return row
    tmp = path + ".recompress.tmp"
    try:
        gdal.Translate(tmp, path, format="GTiff", creationOptions=gtiff_options(compress, floating=floating))
        if not _same(path, tmp):
            os.remove(tmp)
            row["status"] = "failed_verify (original kept)"
            return row
        after = os.path.getsize(tmp)
        if after >= before:
            os.remove(tmp)
            row["status"] = "kept_original (no saving)"
            return row
        os.replace(tmp, path)
        row.update(status="recompressed", bytes_after=after)
    except Exception as e:  # noqa: BLE001
        if os.path.exists(tmp):
            os.remove(tmp)
        row["status"] = f"failed: {e}"
    return row


def write_plan(path, roots, n, state_dir, compress, min_age_min, exclude, log_dir, cpus=1):
    import yaml
    roots_s = " ".join(roots)
    ex = " ".join(f"--exclude '{g}'" for g in exclude)
    plan = dict(launcher=dict(state_dir=state_dir, gpus=0, cpus="auto"),
                vars=dict(py=sys.executable, roots=roots_s, log_dir=log_dir, n=n),
                jobs=[dict(name="recompress",
                           cmd=(f"{{py}} -m sit_fuse.postprocessing.recompress_gtiffs {{roots}} --apply "
                                f"--compress {compress} --min-age-min {min_age_min} {ex} "
                                f"--shard {{shard}} --n-shards {{n}} --log {{log_dir}}/recompress_{{shard}}.csv"),
                           grid=dict(shard=f"range({n})"), cpus=cpus, gpu=0)])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(plan, f, sort_keys=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--compress", default="DEFLATE")
    ap.add_argument("--min-age-min", type=float, default=30.0)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--log", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--write-plan", default=None)
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args(argv)
    if a.write_plan:
        sd = a.state_dir or os.path.join(os.path.dirname(os.path.abspath(a.write_plan)), "state_recompress")
        write_plan(a.write_plan, [os.path.abspath(r) for r in a.roots], a.n_shards, sd, a.compress, a.min_age_min,
                   a.exclude, a.log_dir or os.path.join(sd, "csv"))
        os.makedirs(a.log_dir or os.path.join(sd, "csv"), exist_ok=True)
        print(f"wrote {a.write_plan} ({a.n_shards} shards)")
        return
    files = [p for p in list_tifs(a.roots, a.exclude) if shard_of(p, a.n_shards) == a.shard]
    rows = [recompress(p, a.compress, a.apply, a.min_age_min) for p in files]
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        with open(a.log, "w", newline="") as f:
            w = csv.DictWriter(f, ["path", "status", "bytes_before", "bytes_after"])
            w.writeheader()
            w.writerows(rows)
    by = {}
    for r in rows:
        k = r["status"].split(" ")[0].split(":")[0]
        by[k] = by.get(k, 0) + 1
    tb = sum(r["bytes_before"] for r in rows) / 1e9
    ta = sum(r["bytes_after"] for r in rows) / 1e9
    todo = sum(r["bytes_before"] for r in rows if r["status"] == "would_recompress") / 1e9
    print(f"{len(rows)} GeoTIFFs: {by}")
    print(f"size {tb:.2f} GB -> {ta:.2f} GB" + ("" if a.apply else f"; {todo:.2f} GB uncompressed (dry run)"))
    if any(r["status"].startswith("failed") for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
