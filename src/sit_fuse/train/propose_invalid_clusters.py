#!/usr/bin/env python3
"""
Propose the `invalid_clusters` list (artifact / non-physical clusters) of a SIT-FUSE UQ config from the
full_geo cluster rasters and their input GeoTIFFs, instead of choosing cluster IDs by eye.

For every joint cluster (value * geotiff_scale in the *.full_geo.tif rasters) over all scenes it measures only
non-physical evidence:
    fill      fraction of its pixels where any input channel is fill / nodata / NaN (off-disk, space, gaps)
    edge      fraction within edge_px of the valid-data boundary (scan / subset edges, resampling seams)
    extreme   fraction with any channel outside its physical range (band_ranges; calibrated inputs only)
    stripe    fraction of its pixels in image rows (or columns) that hold >= stripe_row_frac of the cluster in
              that scene while covering < stripe_cover of the row's neighbours (detector striping)
and writes
    <out_dir>/invalid_clusters_report.csv   one row per cluster: pixels, scenes, fractions, decision, reason
    <out_dir>/invalid_clusters.proposed.yaml  accept (>= auto_accept) + review (>= review) lists
    <out_dir>/invalid_clusters.accepted.yaml  `invalid_clusters:` block with the accepted joint values; written
                                              only when absent (your edits are never overwritten; --force rewrites)
Point the UQ config at the accepted file:   invalid_clusters: {from_uq_config: <out_dir>/invalid_clusters.accepted.yaml}
The matchup configs already inherit it via from_uq_config. Ambiguous physical clusters (thin smoke vs cloud,
low-contrast fire) are never flagged: no rule looks at the radiometry of valid in-range pixels. Changing the
accepted list changes the feature signature (retraining), so review before the matchups / UQ runs.

    python propose_invalid_clusters.py goes15/g15_invalid_clusters.yaml [--force] [--max-scenes 400]

YAML:
    full_geo_config: ./goes15/g15_full_geo.yaml   # scene pairs from make_full_geo.collect (inputs + out_dir)
    out_dir: /data/firex2019/uq/goes15_imager/invalid_clusters
    geotiff_scale: 1000
    fill_value: -9999          # in addition to the input GeoTIFF nodata / NaN
    edge_px: 2
    min_pixels: 200            # smaller clusters are reported, never proposed
    band_ranges: {1: [-5, 150], 2: [150, 420]}  # 1-based input band -> [min, max]; omit for counts inputs
    auto_accept: {fill: 0.95, edge: 0.95, extreme: 0.95, stripe: 0.9}
    review: {fill: 0.5, edge: 0.5, extreme: 0.5, stripe: 0.5}
    stripe_row_frac: 0.05
    stripe_cover: 0.2
Scenes whose input or cluster raster is missing / unreadable / of another shape are skipped with a warning.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys

import numpy as np
import yaml

LOG = logging.getLogger("propose-invalid-clusters")
RULES = ("fill", "edge", "extreme", "stripe")


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def scene_pairs(cfg):
    """(cluster full_geo tif, input tif) pairs: explicit `pairs`, else make_full_geo.collect of full_geo_config."""
    if cfg.get("pairs"):
        return [tuple(p) for p in cfg["pairs"]]
    try:
        from sit_fuse.train.make_full_geo import collect
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from make_full_geo import collect
    fg = dict(load_yaml(cfg["full_geo_config"]))
    fg["skip_existing"] = False
    clust, gtiff, _ = collect(fg)
    return [(c + ".full_geo.tif", g) for c, g in zip(clust, gtiff)]


def _edge_mask(valid, edge_px):
    from scipy.ndimage import binary_erosion
    if edge_px <= 0:
        return np.zeros_like(valid)
    pad = np.pad(valid, edge_px, constant_values=False)
    er = binary_erosion(pad, structure=np.ones((2 * edge_px + 1,) * 2, bool))[edge_px:-edge_px, edge_px:-edge_px]
    return valid & ~er


def _stripe_mask(lab, valid, row_frac, cover):
    """Pixels of clusters concentrated in isolated rows / columns of this scene (detector striping)."""
    out = np.zeros(lab.shape, bool)
    for axis in (1, 0):                                  # rows, then columns
        ids = np.unique(lab[valid])
        for c in ids:
            m = valid & (lab == c)
            tot = m.sum()
            if tot < 20:
                continue
            per = m.sum(axis=axis).astype(float)        # count per row (axis=1) or column (axis=0)
            nb = np.convolve(per, [1, 0, 1], mode="same") / 2.0
            line = (per >= row_frac * tot) & (nb < cover * np.maximum(per, 1))
            if line.any():
                sel = np.where(line)[0]
                if axis == 1:
                    out[sel, :] |= m[sel, :]
                else:
                    out[:, sel] |= m[:, sel]
    return out


def scene_stats(clust_tif, input_tif, cfg, acc):
    import rasterio
    scale = float(cfg.get("geotiff_scale", 1000))
    with rasterio.open(clust_tif) as ds:
        lab = ds.read(1).astype(np.float64)
        cnd = ds.nodata
    with rasterio.open(input_tif) as ds:
        x = ds.read().astype(np.float64)
        ind = ds.nodata
    if x.shape[1:] != lab.shape:
        raise ValueError(f"shape {x.shape[1:]} != {lab.shape}")
    fv = cfg.get("fill_value", -9999)
    bad = ~np.isfinite(x)
    for v in (fv, ind):
        if v is not None:
            bad |= x == v
    fill = bad.any(axis=0)
    lv = np.isfinite(lab) & (lab >= 0) & ((lab != cnd) if cnd is not None else True)
    j = np.where(lv, np.round(lab * scale), -1).astype(np.int64)
    extreme = np.zeros(lab.shape, bool)
    for b, (lo, hi) in (cfg.get("band_ranges") or {}).items():
        bi = int(b) - 1
        if 0 <= bi < x.shape[0]:
            xb = x[bi]
            extreme |= ~bad[bi] & ((xb < lo) | (xb > hi))
    valid_in = ~fill
    edge = _edge_mask(valid_in, int(cfg.get("edge_px", 2)))
    stripe = _stripe_mask(j, lv & valid_in, float(cfg.get("stripe_row_frac", 0.05)), float(cfg.get("stripe_cover", 0.2)))
    flags = dict(fill=fill, edge=edge, extreme=extreme, stripe=stripe)
    jj = j[lv]
    ids, cnt = np.unique(jj, return_counts=True)
    for c, n in zip(ids, cnt):
        a = acc.setdefault(int(c), dict(pixels=0, scenes=0, **{k: 0 for k in RULES}))
        a["pixels"] += int(n)
        a["scenes"] += 1
    for k, m in flags.items():
        ids_k, cnt_k = np.unique(j[lv & m], return_counts=True)
        for c, n in zip(ids_k, cnt_k):
            acc[int(c)][k] += int(n)


def decide(acc, cfg):
    aa = {**dict(fill=0.95, edge=0.95, extreme=0.95, stripe=0.9), **(cfg.get("auto_accept") or {})}
    rv = {**dict(fill=0.5, edge=0.5, extreme=0.5, stripe=0.5), **(cfg.get("review") or {})}
    mp = int(cfg.get("min_pixels", 200))
    rows = []
    for c, a in sorted(acc.items()):
        fr = {k: a[k] / a["pixels"] if a["pixels"] else 0.0 for k in RULES}
        hit = [k for k in RULES if fr[k] >= aa[k]]
        rev = [k for k in RULES if fr[k] >= rv[k]]
        if a["pixels"] < mp:
            dec, why = "keep", "too_small" if (hit or rev) else ""
        elif hit:
            dec, why = "accept", "+".join(hit)
        elif rev:
            dec, why = "review", "+".join(rev)
        else:
            dec, why = "keep", ""
        rows.append(dict(joint_label=c, pixels=a["pixels"], scenes=a["scenes"],
                         **{f"frac_{k}": round(fr[k], 4) for k in RULES}, decision=dec, reason=why))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--force", action="store_true", help="rewrite the accepted file too")
    ap.add_argument("--max-scenes", type=int, default=None, help="evenly subsample scenes (speed)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_yaml(a.config)
    out = cfg["out_dir"]
    os.makedirs(out, exist_ok=True)
    acc_path = os.path.join(out, "invalid_clusters.accepted.yaml")
    pairs = scene_pairs(cfg)
    if a.max_scenes and len(pairs) > a.max_scenes:
        pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, a.max_scenes).astype(int)]
    acc, used = {}, 0
    for ct, it in pairs:
        if not (os.path.exists(ct) and os.path.exists(it)):
            LOG.warning("missing %s or %s; skipped", ct, it)
            continue
        try:
            scene_stats(ct, it, cfg, acc)
            used += 1
        except Exception as ex:  # noqa: BLE001 - warn and continue
            LOG.warning("%s: %s; skipped", os.path.basename(ct), ex)
    if not used:
        LOG.warning("no readable scene pairs (run make_full_geo first); nothing proposed")
        return 0
    rows = decide(acc, cfg)
    scale = float(cfg.get("geotiff_scale", 1000))
    with open(os.path.join(out, "invalid_clusters_report.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    accept = [r["joint_label"] for r in rows if r["decision"] == "accept"]
    review = [r for r in rows if r["decision"] == "review"]
    prop = dict(scenes=used, clusters=len(rows), geotiff_scale=scale,
                accept=dict(joint_labels=accept, reasons={r["joint_label"]: r["reason"] for r in rows
                                                          if r["decision"] == "accept"}),
                review=dict(joint_labels=[r["joint_label"] for r in review],
                            reasons={r["joint_label"]: r["reason"] for r in review}),
                config=os.path.abspath(a.config))
    with open(os.path.join(out, "invalid_clusters.proposed.yaml"), "w") as f:
        yaml.safe_dump(prop, f, sort_keys=False)
    if os.path.exists(acc_path) and not a.force:
        LOG.info("%s exists (kept; --force rewrites). Proposed accept=%s review=%s", acc_path, accept,
                 prop["review"]["joint_labels"])
    else:
        with open(acc_path, "w") as f:
            f.write("# Auto-accepted artifact clusters (propose_invalid_clusters.py). Edit freely: add reviewed IDs\n"
                    "# from invalid_clusters.proposed.yaml `review`, remove false hits. Not overwritten on rerun.\n")
            yaml.safe_dump(dict(invalid_clusters=dict(joint_labels=accept, joint=[], parent=[], geotiff_scale=scale)),
                           f, sort_keys=False)
        LOG.info("wrote %s (%d accepted, %d to review)", acc_path, len(accept), len(review))
    return 0


if __name__ == "__main__":
    sys.exit(main())
