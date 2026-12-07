"""
Reset one encoder-sweep arm so the launcher plan rebuilds it from a chosen stage (dry run unless --apply).

Moves (default) or deletes everything downstream of the reset point that a rerun would otherwise skip:
  --from heir      (default) child heads: <model_dir>/**/full_model_heir (heir_fc.ckpt, parent_assignment.npy,
                   child_heads_manifest.*); encoder and root cluster head are kept
  --from cluster   also the root cluster head: <model_dir>/**/full_model (deep_cluster checkpoints)
  --from encoder   the whole <model_dir> (encoder pretraining reruns)
  always           scene head outputs (<sw>/<arm>/products), fold UQ / derived-cDA dirs (<sw>/<arm>_{rep,env}_y*/uq*),
                   pooled variants (<sw>/pooled/<arm>_*), embeddings (<sw>/embeds/<arm>_*), composites
                   (<sw>/composites/<arm>), FLOPs json and the run_ledger records of the arm
                   (<sw>/resources/ledger/<arm>.*.json; a ledger record makes the meter skip the stage).
                   With --from heir / cluster the train record is kept as <arm>.train.pre_reset.json (tag
                   pre_reset; still summed into the arm's train stage, since the encoder is not retrained)
Launcher markers are not touched: rerun with `--only '*<arm>*' <aggregates> --force` (see the runbook).
--mode move puts everything under <sw>/_reset/<arm>_<UTC stamp>/ (same filesystem: instant, reversible);
--mode delete removes it. Missing paths are reported and skipped.

  python -m sit_fuse.pipelines.habs.followon.arm_reset --sw {sw} --arm ijepa \
      --model-dir /mnt/data1/HAB_MODEL_WEIGHTS/FOLLOWON/ENC_SWEEP/IJEPA/VIIRS_no_trop/ [--from heir] [--apply]
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import time
from pathlib import Path


def targets(sw: str, arm: str, model_dir: str, start: str, products: str | None) -> list[Path]:
    swp, md = Path(sw), Path(model_dir)
    out: list[Path] = []
    if start == "encoder":
        out.append(md)
    else:
        for p in sorted(md.rglob("*")):
            if p.is_dir() and (p.name == "full_model_heir" or (start == "cluster" and p.name == "full_model")):
                out.append(p)
        if not out:            # heir_fc.ckpt written elsewhere (output.heir_model_dir)
            out += sorted({Path(f).parent for f in glob.glob(str(md / "**" / "heir_fc.ckpt"), recursive=True)})
    out.append(Path(products) if products else swp / arm / "products")
    for fs in ("rep", "env"):
        out += [Path(p) for p in sorted(glob.glob(str(swp / f"{arm}_{fs}_y*" / "uq*")))]
    # only <arm>_<rep|env|platform>... (never another arm with the same prefix, e.g. dbn vs dbn_seed1)
    for sub, nxt in (("pooled", ("rep", "env")), ("embeds", ("snpp", "jpss1", "jpss2", "s3a", "s3b"))):
        out += [Path(p) for p in sorted(glob.glob(str(swp / sub / f"{arm}_*")))
                if Path(p).name[len(arm) + 1:].split("_")[0] in nxt]
    out.append(swp / "composites" / arm)
    out.append(swp / "resources" / "flops" / f"{arm}.flops.json")
    out += [Path(p) for p in sorted(glob.glob(str(swp / "resources" / "ledger" / f"{arm}.*.json")))
            if not (start != "encoder" and Path(p).name == f"{arm}.train.json")]
    seen, keep = set(), []
    for p in out:
        if str(p) not in seen:
            seen.add(str(p))
            keep.append(p)
    return keep


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sw", required=True, help="encoder-sweep root ({root}/followon/encoder_sweep)")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model-dir", required=True, help="instruments.viirs.no_trop.model_dir of the arm")
    ap.add_argument("--products", help="scene head-output dir (default <sw>/<arm>/products)")
    ap.add_argument("--from", dest="start", choices=["heir", "cluster", "encoder"], default="heir")
    ap.add_argument("--mode", choices=["move", "delete"], default="move")
    ap.add_argument("--exclude", action="append", default=[], help="glob of targets to keep (repeatable)")
    ap.add_argument("--apply", action="store_true", help="without it: list only")
    a = ap.parse_args(argv)
    import fnmatch
    tg = [p for p in targets(a.sw, a.arm, a.model_dir, a.start, a.products)
          if not any(fnmatch.fnmatch(str(p), x) for x in a.exclude)]
    dest = Path(a.sw) / "_reset" / f"{a.arm}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    total = 0
    for p in tg:
        if not p.exists():
            print(f"  missing  {p}")
            continue
        n = _size(p)
        total += n
        print(f"  {'move' if a.mode == 'move' else 'delete':7s}  {p}  ({n / 1e9:.2f} GB)")
        if not a.apply:
            continue
        if a.mode == "delete":
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        else:
            rel = Path(str(p).lstrip(os.sep))
            d = dest / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(d))
    led = Path(a.sw) / "resources" / "ledger" / f"{a.arm}.train.json"
    if a.start != "encoder" and led.exists():
        print(f"  retag    {led} -> {led.with_name(a.arm + '.train.pre_reset.json')}")
        if a.apply:
            import json
            r = json.load(open(led))
            r["tag"] = "pre_reset"
            with open(led.with_name(a.arm + ".train.pre_reset.json"), "w") as fh:
                json.dump(r, fh, indent=1)
            dl = dest / Path(str(led).lstrip(os.sep))
            dl.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(led), str(dl))
    print(f"{'moved to ' + str(dest) if a.apply and a.mode == 'move' else 'deleted' if a.apply else 'dry run'}: "
          f"{total / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
