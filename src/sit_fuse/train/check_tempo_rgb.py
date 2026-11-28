#!/usr/bin/env python
"""
Why are the TEMPO RGB panels empty? For each animation config, count the TEMPO files the overlay reader would use,
stage by stage (same rules as uq_viz/overlay.py TempoRGB): base GeoTIFFs and RGB / UV_RGB files in observations.<name>.dir
(top level, or recursive), with a parsable time inside time_range, and overlapping bbox. Lists the UTC days that have
base GeoTIFFs but no RGB, and prints the pull_tempo_rad_l1.py --rgb-only command that builds them.

    python check_tempo_rgb.py configs/animations/anim_ts_park_2024.yaml configs/animations/anim_ts_la_2025.yaml \
        configs/animations/anim_ts_oregon_2026.yaml [--no-bbox]
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uq_viz import overlay as O  # noqa: E402

def obs_sensor(name, oc):           # as make_overlay_animations.obs_sensor
    return oc.get("sensor") or ("goes" if "goes" in name.lower() or "abi" in name.lower() else "tempo")


BASE_RE = re.compile(r"TEMPO_RAD_L1_V\d+_\d{8}T\d{6}Z_S\d{3}G\d{2}\.tif$")


def check(cfg_path, use_bbox=True):
    cfg = yaml.safe_load(open(cfg_path))
    t0, t1 = (O.utc(t) for t in cfg["time_range"])
    w, e, s, n = cfg["bbox"]
    grid = O.Grid(w, e, s, n, float(cfg.get("resolution", 0.01)))
    print(f"\n== {cfg_path}  {t0:%Y-%m-%d %H:%M} -> {t1:%Y-%m-%d %H:%M} UTC  bbox {cfg['bbox']}")
    for name, oc in (cfg.get("observations") or {}).items():
        if obs_sensor(name, oc) != "tempo":
            continue
        suffix = oc.get("suffix", ".UV_RGB.tif" if "uv" in name.lower() else ".RGB.tif")
        rec = bool(oc.get("recursive", False))
        dirs = oc["dir"] if isinstance(oc["dir"], (list, tuple)) else [oc["dir"]]
        for d in dirs:
            if not Path(d).is_dir():
                print(f"  {name}: directory {d} does not exist")
        top = O._list(oc["dir"], f"*{suffix}", False)
        deep = O._list(oc["dir"], f"*{suffix}", True)
        files = deep if rec else top
        files = [p for p in files if p.endswith(suffix) and not (suffix == ".RGB.tif" and p.endswith(".UV_RGB.tif"))]
        rows = [(p, O.time_from_name(p)) for p in files]
        timed = [(p, t) for p, t in rows if t is not None]
        inr = [(p, t) for p, t in timed if t0 <= t < t1]
        inbox = [(p, t) for p, t in inr if O.intersects(O.file_bounds_4326(p), grid)] if use_bbox else inr
        print(f"  {name} ({suffix}, recursive={rec}): {len(files)} files | time parsed {len(timed)} | "
              f"in time_range {len(inr)} | in bbox {len(inbox)}")
        if not rec and len(deep) > len(top):
            print(f"    note: {len(deep) - len(top)} more {suffix} files in subfolders: add recursive: true")
        if timed and not inr:
            ts = sorted(t for _, t in timed)
            print(f"    {suffix} files on disk span {ts[0]:%Y-%m-%d} .. {ts[-1]:%Y-%m-%d} (none in this time_range)")
        # base GeoTIFFs of the same range: days that could get RGBs with --rgb-only
        base = [p for p in O._list(oc["dir"], "TEMPO_RAD_L1_*.tif", rec) if BASE_RE.search(p)]
        bt = pd.Series([O.time_from_name(p) for p in base], dtype="datetime64[ns, UTC]")
        bt = bt[(bt >= t0) & (bt < t1)]
        have = {t.strftime("%Y-%m-%d") for _, t in inbox}
        miss = sorted({t.strftime("%Y-%m-%d") for t in bt} - have)
        print(f"    base TEMPO GeoTIFFs in time_range: {len(bt)} on {bt.dt.strftime('%Y-%m-%d').nunique()} day(s); "
              f"days with base GeoTIFFs but no {suffix} in the box: {miss or 'none'}")
        if miss and len(dirs) == 1:
            prod = "uv" if "UV" in suffix else "rgb"
            print(f"    build: python ../preprocessing/data_pull/pull_tempo_rad_l1.py --start {miss[0]} "
                  f"--end {(pd.Timestamp(miss[-1]) + pd.Timedelta(days=1)):%Y-%m-%d} --out-dir {dirs[0]} "
                  f"--rgb-only --rgb {prod} --rgb-procs 16")
        if not len(bt) and not inbox:
            print(f"    no base TEMPO GeoTIFFs for these dates in {oc['dir']}: the RGBs have to be built where the "
                  f"evaluation GeoTIFFs are (see the TEMPO product manifest / matchup sit_fuse_input paths)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--no-bbox", action="store_true", help="skip the bbox test (faster: no file opens)")
    a = ap.parse_args()
    for c in a.configs:
        check(c, not a.no_bbox)


if __name__ == "__main__":
    main()
