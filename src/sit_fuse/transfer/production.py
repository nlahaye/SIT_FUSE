"""
Write a build_production_run.py config that applies a source-platform pipeline (frozen encoder, heads, classifier,
calibrators, thresholds, excluded clusters) to a target platform's inputs.

    cfg = production_config(output_root, start, end, bbox, inputs, pattern, pipelines={"smoke": {...}}, ...)

Every pipeline keeps its source uq_config / export_config (paths relative to SIT_FUSE/src/sit_fuse/train or
absolute), so the target run reuses the trained models exactly; only the scene list changes. heads_from is left
empty by default: target inputs have no head outputs anywhere yet, and a source-platform head output must never be
linked to a target scene (build_production_run links by input name and tag only).
"""
from __future__ import annotations

import os

import yaml


def production_config(output_root, start, end, bbox, inputs, pattern, pipelines: dict, every_minutes=None,
                      launcher=None, resources=None, shards=None, export=None, sensor="goes", bbox_filter=True,
                      heads_from=(), python="python") -> dict:
    sens = {"inputs": inputs, "pattern": pattern, "bbox_filter": bool(bbox_filter)}
    if every_minutes:
        sens["every_minutes"] = int(every_minutes)
    if heads_from:
        sens["heads_from"] = list(heads_from)
    pipes = {}
    for name, p in pipelines.items():
        pipes[name] = {"sensor": sensor, "uq_config": p["uq_config"], "export_config": p["export_config"],
                       "models": list(p.get("models") or ["hist_gradient_boosting"])}
    return {
        "output_root": output_root, "start": str(start), "end": str(end), "bbox": [float(x) for x in bbox],
        "python": python, "resume": True,
        "launcher": launcher or {"cpus": 8, "gpus": [0], "state_dir": os.path.join(output_root, "launch")},
        "resources": resources or {"infer": 2, "infer_merge": 1, "geo": 2},
        "shards": shards or {"inference": 4},
        "export": export or {"shards": 1, "cpus": 4, "gpu": 1},
        "sensors": {sensor: sens},
        "pipelines": pipes,
    }


def write_production_config(path, cfg: dict) -> str:
    """Write only when the content changed (an unchanged config keeps the launcher markers valid)."""
    txt = yaml.safe_dump(cfg, sort_keys=False)
    if os.path.exists(path):
        with open(path) as f:
            if f.read() == txt:
                return "exists"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(txt)
    return "ok"


def geo_rasters(output_root, pipeline) -> list[str]:
    """Geo product rasters of one production pipeline (<output_root>/<pipeline>/geo/**.tif with a p_1 band)."""
    import glob
    import rasterio
    out = []
    for p in sorted(glob.glob(os.path.join(output_root, pipeline, "geo", "**", "*.tif"), recursive=True)):
        try:
            with rasterio.open(p) as s:
                if "p_1" in (s.descriptions or ()):
                    out.append(p)
        except Exception:  # noqa: BLE001
            continue
    return out
