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
            parts.append(pd.DataFrame({"key": [f"{pid}|{r}|{c}" for r, c in zip(z["row"], z["col"])],
                                       "pair_id": pid, "time": str(z["time"]), "lat": z["lat"], "lon": z["lon"],
                                       "parent": z["parent"], "maxprob": z["maxprob"],
                                       "embed": list(z["embed"].astype(np.float32))}))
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
    {"export": cmd_export, "pair": cmd_pair, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    main()
