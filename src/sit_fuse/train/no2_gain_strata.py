#!/usr/bin/env python
"""Percent gain in usable TEMPO NO2 from the smoke-aware cloud screen, by stratum.

Reads the per-scan rasters that no2_smoke_cloud_mask.py already wrote (<output_dir>/rasters/<case>/*.tif); nothing is
refitted and no NO2 file is read again. Those rasters store the classes for one effective-cloud-fraction (ECF) limit (0.1
for V04 when no2.cloud_threshold is auto); they are re-derived here for --ecf-threshold (default 0.2, the limit used for
the published areas). Strata:

  all, land, water            sf_uq_utils.water_mask on the NO2 grid (ocean and lakes)
  viirs_*, adp_*              smoke / clear / not observed in the reference raster closest to the TEMPO observation
  urban, rural                land cells with at least --urban-fraction of their area in a 2020 Census urban area /
                              other US land; land_outside_us is the rest of the land (no Census data there)
  morning, midday, afternoon  local mean solar time (UTC + longitude / 15) before 10, 10 to 14, from 14; lst_HH by hour
  *_smoke_land, *_smoke_water, *_smoke_urban, *_smoke_rural   confirmed smoke split by surface
  adp_smoke_morning, ...      ADP smoke by time of day (not VIIRS: its daytime overpasses are all near midday)
  confirmed_any, confirmed_both   smoke in VIIRS or ADP / in both
  near_fire, far_fire         within fire.buffer_km of the fire products as they are on disk now, so after
                              export_geo_products.py --water-mask the false fires over water no longer count
  near_fire_published         the near_fire band stored in the NO2 raster (fire products of the original run)
  smoke_p_*, fused_smoke      fused smoke probability bins and, with --smoke-threshold, mask (partly by
                              construction: the screen uses them)
  near_fire_*, far_fire_*, fused_smoke_*   those strata split by surface and by time of day
  urban_morning, ...          urban and rural by time of day
  no2_*                       tropospheric NO2 column bins, molecules cm-2

VIIRS is the independent check but sees only scans near an overpass. ADP comes from TEMPO itself and the fused smoke was
fitted to it, so agreement with ADP is weaker evidence.

Output in <output_dir>/strata: strata_by_scan.csv, strata_summary.csv (day-block bootstrap intervals),
recovered_confirmation.csv (of the recovered area a reference observed, the share it calls smoke), strata_summary.md.

    python no2_gain_strata.py -c no2_mask_eval.yaml --viirs "<dir>/viirs_smoke_*.tif" --adp "<dir>/smoke_*.tif" -n 16
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio

import sf_uq_utils as U
from no2_smoke_cloud_mask import fire_index, fire_layers
from sit_fuse.train.classifier_utils import load_yaml

LOG = logging.getLogger("no2-strata")
P_BINS = [0, 0.15, 0.3, 0.5, 0.7, 1.0001]
NO2_BINS = [-np.inf, 2e15, 5e15, 1e16, np.inf]
NO2_NAMES = ["no2_below_2e15", "no2_2e15_5e15", "no2_5e15_1e16", "no2_above_1e16"]
PERIODS = {"morning": (-np.inf, 10), "midday": (10, 14), "afternoon": (14, np.inf)}   # local mean solar hours
_REF: dict = {}
_URBAN: dict = {}


def reference(name, pattern):
    """uq_viz.data.RasterReference (cached per process): its file times and its warp are reused here."""
    if name not in _REF:
        from uq_viz.data import RasterReference
        r = RasterReference(name, {"match": "time", "glob": pattern}) if pattern else None
        _REF[name] = r if r is not None and r.times is not None and len(r.times) else None
    return _REF[name]


def mosaic(ref, grid, t0, t1, centre=None):
    """First valid value over the rasters in [t0, t1], nearest to `centre` first; and the times that had data."""
    out, used = np.full(grid.shape, np.nan, np.float32), []
    if ref is None:
        return out, used
    t = ref.times[(ref.times >= t0) & (ref.times <= t1)]
    if centre is not None:
        t = t.iloc[np.argsort(np.abs((t - centre).dt.total_seconds().values), kind="stable")]
    for p, tt in t.items():
        try:
            a = ref._warp(p, grid)
        except Exception as e:  # noqa: BLE001
            LOG.warning("unreadable reference %s (%s)", p, e)
            continue
        if np.isfinite(a).any():
            out = np.where(np.isnan(out), a, out)
            used.append(tt)
    return out, used


def urban_rural(prof, wet, min_fraction):
    """{urban, rural, land_outside_us} masks on the grid (cached per process); {} when the Census files are missing."""
    from rasterio.features import rasterize
    from rasterio.transform import array_bounds
    from rasterio.warp import transform_bounds
    from uq_viz.data import load_basemap
    H, W, tr, k = prof["height"], prof["width"], prof["transform"], 8
    key = (str(prof["crs"]), tuple(tr)[:6], H, W, min_fraction)
    if key not in _URBAN:
        w, s, e, n = transform_bounds(prof["crs"], "EPSG:4326", *array_bounds(H, W, tr))
        G = load_basemap(Path("~/.cache/sit_fuse/natural_earth").expanduser(), (w, e, s, n), ("us_urban", "us_nation"))
        share = {}
        for m, g in G.items():
            g = [(x, 1) for x in g.to_crs(prof["crs"]).geometry if x is not None and not x.is_empty]
            b = rasterize(g, (H * k, W * k), transform=tr * tr.scale(1 / k, 1 / k), dtype="uint8") if g \
                else np.zeros((H * k, W * k), np.uint8)
            share[m] = b.reshape(H, k, W, k).mean((1, 3))
        if len(share) < 2:
            _URBAN[key] = {}
        else:
            urban, us = ~wet & (share["us_urban"] >= min_fraction), share["us_nation"] > 0   # the outline is generalized
            _URBAN[key] = {"urban": urban, "rural": ~wet & us & ~urban, "land_outside_us": ~wet & ~us & ~urban}
    return _URBAN[key]


def solar_hour(prof, t):
    """Local mean solar time in hours (0 to 24) of every cell at UTC time t."""
    from rasterio.warp import transform
    c, r = np.meshgrid(np.arange(prof["width"]) + 0.5, np.arange(prof["height"]) + 0.5)
    x, y = prof["transform"] * (c, r)
    if not prof["crs"].is_geographic:
        x = np.reshape(transform(prof["crs"], "EPSG:4326", x.ravel(), y.ravel())[0], c.shape)
    return (t.hour + t.minute / 60 + t.second / 3600 + x / 15) % 24


def scan_rows(cfg, a, case, path):
    with rasterio.open(path) as s:
        d = list(s.descriptions)
        tags = s.tags()
        rd = lambda n: np.where((x := s.read(d.index(n) + 1).astype(np.float32)) == s.nodata, np.nan, x) \
            if n in d else np.full(s.shape, np.nan, np.float32)  # noqa: E731
        cls, vcd, pub = np.nan_to_num(rd("mask_class")), rd("vertical_column_troposphere"), rd("near_fire")
        ecf = rd("eff_cloud_fraction")
        p = rd(f"{tags.get('smoke_variant', 'fused_p')}_smoke_p")
        prof = {"crs": s.crs, "transform": s.transform, "height": s.height, "width": s.width}
    t0, t1 = (pd.Timestamp(tags[k]) for k in ("scan_start", "scan_end"))
    t0, t1 = (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC") for t in (t0, t1))
    stored = float(tags["cloud_threshold"])
    if a.ecf_threshold < stored - 1e-6:          # which clear pixels are under smoke is not stored
        raise ValueError(f"raster uses ECF limit {stored:g}; rerun the mask stage for {a.ecf_threshold:g}")
    cls = np.where(np.isin(cls, (2, 3, 4)) & (ecf < np.float32(a.ecf_threshold)), 1, cls)
    grid = SimpleNamespace(transform=prof["transform"], crs=prof["crs"], shape=cls.shape)
    obs, base, rec = cls > 0, cls == 1, cls == 3
    cloudy = np.isin(cls, (2, 3, 4))
    area = U.pixel_area_km2(prof)
    wet = U.water_mask(prof, {"min_water_fraction": a.water_mask})
    adp, granules = mosaic(reference("adp", a.adp), grid, t0 - pd.Timedelta(minutes=1), t1)
    # TEMPO reaches this domain at the ADP granule times; without ADP use the middle of the scan
    tc = pd.Series(granules).median() if granules else t0 + (t1 - t0) / 2
    w = pd.Timedelta(minutes=a.viirs_minutes)
    viirs, over = mosaic(reference("viirs", a.viirs), grid, tc - w, tc + w, tc)
    town = urban_rural(prof, wet, a.urban_fraction)
    surf = {"land": ~wet, "water": wet, **{k: m for k, m in town.items() if k != "land_outside_us"}}
    lst = solar_hour(prof, tc)
    when = {k: (lst >= lo) & (lst < hi) for k, (lo, hi) in PERIODS.items()}
    cross = lambda name, m, by: {f"{name}_{k}": m & x for k, x in by.items()}  # noqa: E731
    S = {"all": obs, **surf, **{k: m for k, m in town.items() if k not in surf}, **when}
    S.update({f"lst_{h:02d}": np.floor(lst) == h for h in range(24)})
    for k in ("urban", "rural"):
        if k in surf:
            S.update(cross(k, surf[k], when))
    for n, r in (("viirs", viirs), ("adp", adp)):
        S.update({f"{n}_smoke": r == 1, f"{n}_clear": r == 0, f"{n}_not_observed": np.isnan(r),
                  **cross(f"{n}_smoke", r == 1, surf), **cross(f"{n}_clear", r == 0, surf)})
    S.update({**cross("adp_smoke", adp == 1, when), **cross("adp_clear", adp == 0, when)})
    S["confirmed_any"], S["confirmed_both"] = (viirs == 1) | (adp == 1), (viirs == 1) & (adp == 1)
    fc = cfg.get("fire") or {}
    F = fire_layers(fire_index(cfg), t0, t1, prof, fc) if fc.get("sources") and fc.get("enabled", True) else None
    if F:
        near, far = F["near_fire"] == 1, F["near_fire"] == 0
        S.update({"near_fire": near, "far_fire": far})
        for k, m in (("near_fire", near), ("far_fire", far)):
            S.update({**cross(k, m, surf), **cross(k, m, when)})
        for n, r in (("viirs", viirs), ("adp", adp)):
            S[f"near_fire_{n}_smoke"] = near & (r == 1)
    S["near_fire_published"] = pub == 1
    if a.smoke_threshold is not None:
        sm = p >= a.smoke_threshold
        S.update({"fused_smoke": sm, **cross("fused_smoke", sm, surf), **cross("fused_smoke", sm, when)})
    S.update({f"smoke_p_{lo:g}_{min(hi, 1):g}": (p >= lo) & (p < hi) for lo, hi in zip(P_BINS[:-1], P_BINS[1:])})
    S.update({n: (vcd >= lo) & (vcd < hi) for n, lo, hi in zip(NO2_NAMES, NO2_BINS[:-1], NO2_BINS[1:])})
    A = lambda m: float(area[m].sum())  # noqa: E731
    meta = {"case": case, "scan_start": t0.isoformat(), "day": str((tc + pd.Timedelta(hours=a.utc_offset)).date()),
            "viirs_dt_minutes": min((abs((x - tc).total_seconds()) / 60 for x in over), default=np.nan)}
    return [{**meta, "stratum": k, "observed_km2": A(obs & m), "standard_km2": A(base & m), "recovered_km2": A(rec & m),
             "cloud_screened_km2": A(cloudy & m)} for k, m in S.items()]


def job(cfg, a, case, path):
    try:
        return scan_rows(cfg, a, case, Path(path))
    except Exception as e:  # noqa: BLE001
        LOG.warning("%s skipped: %s", path, e)
        return []


def ci(D, f, B, rng, min_days):
    """f(sums) with a day-block bootstrap 90% interval; D is days x columns."""
    est = f(D.sum(0)[None])[0]
    if len(D) < min_days:
        return est, np.nan, np.nan
    v = f(D[rng.integers(0, len(D), (B, len(D)))].sum(1))
    return (est, *np.nanpercentile(v, [5, 95])) if np.isfinite(v).any() else (est, np.nan, np.nan)


def summarize(df, B, min_days):
    C = ["observed_km2", "standard_km2", "recovered_km2", "cloud_screened_km2"]
    div = lambda x, y: np.divide(100 * x, y, out=np.full(len(x), np.nan), where=y > 0)  # noqa: E731
    F = {"standard_pct": lambda s: div(s[:, 1], s[:, 0]), "smoke_aware_pct": lambda s: div(s[:, 1] + s[:, 2], s[:, 0]),
         "relative_gain_pct": lambda s: div(s[:, 2], s[:, 1]), "of_cloud_screened_pct": lambda s: div(s[:, 2], s[:, 3])}
    rows = []
    for (case, st), g in df.groupby(["case", "stratum"], sort=False):
        D = g.groupby("day")[C].sum()
        D = D[D.observed_km2 > 0].values
        if not len(D):
            continue
        r = {"case": case, "stratum": st, "n_days": len(D), "n_scans": int((g.observed_km2 > 0).sum()),
             **dict(zip(C, D.sum(0).round()))}
        for k, f in F.items():
            r[k], r[k + "_lo"], r[k + "_hi"] = ci(D, f, B, np.random.default_rng(0), min_days)
        rows.append(r)
    conf = []
    W = df.pivot_table(index=["case", "day"], columns="stratum", values="recovered_km2", aggfunc="sum").fillna(0)
    for case, g in W.groupby(level="case"):
        for ref in ("viirs", "adp"):
            for dom in ("all", "land", "water", "urban", "rural", *PERIODS):
                yes, no = (f"{ref}_{k}" + ("" if dom == "all" else f"_{dom}") for k in ("smoke", "clear"))
                if yes not in g or no not in g:
                    continue
                D = g[[yes, no]].values
                D = D[D.sum(1) > 0]
                if len(D):
                    e = ci(D, lambda s: div(s[:, 0], s.sum(1)), B, np.random.default_rng(0), min_days)
                    conf.append({"case": case, "reference": ref, "subset": dom, "n_days": len(D),
                                 "recovered_and_observed_km2": round(D.sum()),
                                 "recovered_total_km2": round(g["all" if dom == "all" else dom].sum()),
                                 "confirmed_pct": e[0], "confirmed_pct_lo": e[1], "confirmed_pct_hi": e[2]})
    return pd.DataFrame(rows), pd.DataFrame(conf)


def markdown(s, c):
    f = lambda r, k: f"{r[k]:.0f}%" + (f" ({r[k + '_lo']:.0f} to {r[k + '_hi']:.0f})" if np.isfinite(r[k + "_lo"]) else "")  # noqa: E731
    L = ["| Case | Stratum | Days | Observed (km2) | Standard | Smoke-aware | Relative gain | "
         "Of cloud-screened |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['case']} | {r['stratum']} | {r['n_days']} | {r['observed_km2']:,.0f} | {r['standard_pct']:.0f}% | {r['smoke_aware_pct']:.0f}% | "
          f"{f(r, 'relative_gain_pct')} | {f(r, 'of_cloud_screened_pct')} |" for r in s.to_dict("records")]
    L += ["", "| Case | Reference | Subset | Days | Recovered area observed (km2) | Called smoke |", "|---|---|---|---|---|---|"]
    L += [f"| {r['case']} | {r['reference']} | {r['subset']} | {r['n_days']} | {r['recovered_and_observed_km2']:,} | "
          f"{f(r, 'confirmed_pct')} |" for r in c.to_dict("records")]
    return "\n".join(L) + "\n"


def main(argv=None):
    from sit_fuse.parallel_utils import cpu_map
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-c", "--config", required=True, help="configuration of no2_smoke_cloud_mask.py")
    ap.add_argument("--viirs", default=None, help="glob of VIIRS smoke rasters (1 smoke, 0 clear)")
    ap.add_argument("--adp", default=None, help="glob of TEMPO ADP smoke rasters")
    ap.add_argument("--fire-sources", nargs="*", default=None, help="names under fire.sources to use (default: all)")
    ap.add_argument("--viirs-minutes", type=float, default=30)
    ap.add_argument("--ecf-threshold", type=float, default=0.2, help="effective cloud fraction limit of the screen")
    ap.add_argument("--water-mask", type=float, default=0.5, help="water share that makes a cell water")
    ap.add_argument("--urban-fraction", type=float, default=0.5, help="urban-area share that makes a land cell urban")
    ap.add_argument("--smoke-threshold", type=float, default=None, help="also report inside the fused smoke mask")
    ap.add_argument("--utc-offset", type=float, default=-8, help="hours added to UTC for the bootstrap day")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--min-days", type=int, default=3, help="no interval below this many days")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    if a.fire_sources is not None and cfg.get("fire"):
        src = [s for s in cfg["fire"]["sources"] if s.get("name") in a.fire_sources]
        if len(src) != len(set(a.fire_sources)):
            ap.error(f"fire sources in the config: {[s.get('name') for s in cfg['fire']['sources']]}")
        cfg["fire"]["sources"] = src
    root = Path(cfg["output_dir"])
    todo = [(cfg, a, c, str(f)) for c in cfg["cases"] for f in sorted((root / "rasters" / c).glob("*.tif"))]
    if not todo:
        raise SystemExit(f"no NO2 rasters under {root / 'rasters'}; run no2_smoke_cloud_mask.py first")
    for n in ("viirs", "adp"):
        if getattr(a, n) and reference(n, getattr(a, n)) is None:
            LOG.warning("%s: no rasters match %s", n, getattr(a, n))
    with rasterio.open(todo[0][3]) as s:          # fetch the polygons once, before the workers start
        prof = {"crs": s.crs, "transform": s.transform, "height": s.height, "width": s.width}
        if not urban_rural(prof, U.water_mask(prof, {"min_water_fraction": a.water_mask}), a.urban_fraction):
            LOG.warning("Census urban areas unavailable: urban and rural strata are left out")
    LOG.info("%d scans", len(todo))
    df = pd.DataFrame([r for x in cpu_map(job, todo, a.n, 1) for r in x])
    if df.empty:
        raise SystemExit("no scan could be read")
    s, c = summarize(df, a.bootstrap, a.min_days)
    out = Path(a.out) if a.out else root / "strata"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "strata_by_scan.csv", index=False)
    s.to_csv(out / "strata_summary.csv", index=False)
    c.to_csv(out / "recovered_confirmation.csv", index=False)
    (out / "strata_summary.md").write_text(markdown(s, c))
    print(markdown(s, c))
    print(f"written to {out}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
