"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Lineage and reproducibility for staged releases.

    python -m sit_fuse.staging.lineage manifest --root <out> --include 'products/**/*.tif' ... \
        --config cfg1.yaml --config cfg2.yaml --out release_manifest.json
    python -m sit_fuse.staging.lineage verify --manifest release_manifest.json [--rehash]
    python -m sit_fuse.staging.lineage compare --manifest a.json --other b.json --tolerance 1e-6

manifest   sha256 of every included file and config, package versions (sit_fuse, sitfuse_firesmoke, eo_data_pull,
           local_launcher, numpy, ...), git commits when the packages are git checkouts, gate reports included,
           and the input acquisition manifest hashes -> one JSON
verify     every file present with the recorded hash; every gate report recorded as passed
compare    two manifests (e.g. original vs. rerun from configs): identical hashes for deterministic outputs;
           for rasters, max |difference| per band within tolerance (floating-point non-determinism on GPUs)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

PACKAGES = ("sit_fuse", "sitfuse_firesmoke", "eo_data_pull", "local_launcher", "numpy", "pandas", "scipy",
            "sklearn", "rasterio", "torch")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def package_versions():
    out = {}
    for p in PACKAGES:
        try:
            m = importlib.import_module(p)
        except Exception:  # noqa: BLE001
            continue
        d = dict(version=getattr(m, "__version__", ""))
        src = os.path.dirname(getattr(m, "__file__", "") or "")
        try:
            c = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
            if c.returncode == 0:
                d["git_commit"] = c.stdout.strip()
                s = subprocess.run(["git", "-C", src, "status", "--porcelain"], capture_output=True, text=True,
                                   timeout=5)
                d["git_dirty"] = bool(s.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
        out[p] = d
    return out


def build_manifest(root, includes, configs=(), gates_dir=None, extra=None):
    files = {}
    for pat in includes:
        for f in sorted(glob.glob(os.path.join(root, pat), recursive=True)):
            if os.path.isfile(f):
                files[os.path.relpath(f, root)] = dict(sha256=sha256(f), bytes=os.path.getsize(f))
    cfgs = {c: sha256(c) for c in configs if os.path.exists(c)}
    gates = {}
    if gates_dir and os.path.isdir(gates_dir):
        for g in sorted(glob.glob(os.path.join(gates_dir, "*.json"))):
            with open(g) as fh:
                r = json.load(fh)
            gates[r.get("gate", os.path.basename(g))] = dict(passed=r.get("passed"), time=r.get("time"),
                                                            sha256=sha256(g))
    return dict(created=datetime.now(timezone.utc).isoformat(timespec="seconds"), root=os.path.abspath(root),
                python=sys.version.split()[0], packages=package_versions(), configs=cfgs, gates=gates,
                n_files=len(files), files=files, **(extra or {}))


def verify(manifest, rehash=True):
    problems = []
    root = manifest["root"]
    for rel, d in manifest["files"].items():
        p = os.path.join(root, rel)
        if not os.path.exists(p):
            problems.append(f"missing {rel}")
        elif rehash and sha256(p) != d["sha256"]:
            problems.append(f"hash changed {rel}")
    for g, d in manifest.get("gates", {}).items():
        if not d.get("passed"):
            problems.append(f"gate {g} not passed")
    for c, h in manifest.get("configs", {}).items():
        if os.path.exists(c) and sha256(c) != h:
            problems.append(f"config changed {c}")
    return problems


def _raster_diff(a, b):
    import numpy as np
    import rasterio
    with rasterio.open(a) as s, rasterio.open(b) as t:
        if s.count != t.count or s.shape != t.shape:
            return float("inf")
        x, y = s.read().astype(float), t.read().astype(float)
    both = np.isfinite(x) & np.isfinite(y)
    if (np.isfinite(x) != np.isfinite(y)).any():
        return float("inf")
    return float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0


def compare(m1, m2, tolerance=0.0):
    out = dict(only_first=sorted(set(m1["files"]) - set(m2["files"])),
               only_second=sorted(set(m2["files"]) - set(m1["files"])), identical=0, within_tolerance=[],
               different=[])
    for rel in sorted(set(m1["files"]) & set(m2["files"])):
        if m1["files"][rel]["sha256"] == m2["files"][rel]["sha256"]:
            out["identical"] += 1
            continue
        if rel.endswith((".tif", ".tiff")) and tolerance > 0:
            try:
                d = _raster_diff(os.path.join(m1["root"], rel), os.path.join(m2["root"], rel))
            except Exception:  # noqa: BLE001
                d = float("inf")
            (out["within_tolerance"] if d <= tolerance else out["different"]).append(dict(file=rel, max_abs=d))
        else:
            out["different"].append(dict(file=rel))
    out["reproducible"] = not (out["only_first"] or out["only_second"] or out["different"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="release lineage / reproducibility")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("manifest")
    a.add_argument("--root", required=True)
    a.add_argument("--include", action="append", default=[])
    a.add_argument("--config", action="append", default=[])
    a.add_argument("--gates-dir")
    a.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--no-rehash", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--manifest", required=True)
    c.add_argument("--other", required=True)
    c.add_argument("--tolerance", type=float, default=0.0)
    c.add_argument("--out")
    args = ap.parse_args(argv)
    if args.cmd == "manifest":
        m = build_manifest(args.root, args.include or ["**/*"], args.config, args.gates_dir)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(m, f, indent=1)
        print(f"{m['n_files']} files -> {args.out}")
        return 0
    with open(args.manifest) as f:
        m = json.load(f)
    if args.cmd == "verify":
        p = verify(m, not args.no_rehash)
        for x in p:
            print(x)
        print("verified" if not p else f"{len(p)} problem(s)")
        return 0 if not p else 2
    with open(args.other) as f:
        m2 = json.load(f)
    r = compare(m, m2, args.tolerance)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(r, f, indent=2)
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in r.items()}))
    return 0 if r["reproducible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
