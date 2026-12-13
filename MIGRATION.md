# Migration: SIT_FUSE 2.0 repository split (2026-12)

Nothing you run today has to change. Every moved module keeps a forwarding shim at its old path and every moved
config keeps a relative symlink, so `python -m sit_fuse...`, `cd src/sit_fuse/train && python X.py -c Y.yaml`,
absolute config paths in launcher plans and done-marker hashes all stay the same. The shims and symlinks are removed
in SIT_FUSE 3.0; switch at your own pace using the table below (full file list: `migration_map.csv`).

| Was (SIT_FUSE) | Now | Import name |
|---|---|---|
| `sit_fuse.local_launcher`, CPU presets in `sit_fuse.compute_resources` | local-launcher | `local_launcher`, `local_launcher.cpus` |
| `sit_fuse.pipelines.habs.*` (followon, uq, insitu), `train/pin_matchup_splits.py`, HAB configs | sitfuse-habs | `sitfuse_habs.*` |
| fire/smoke `train/*.py` (matchups, production run, fusion visuals, overlays, NO2 mask, ...), all `train/*.yaml`, `train/goes18/`, `train/configs/`, `misc_scripts/tempo_rgb*`, `preprocessing/bin_goes_fire_gtiffs.py`, fire/smoke configs | sitfuse-firesmoke | `sitfuse_firesmoke.*` |
| `preprocessing/data_pull/*`, `preprocessing/find_missing.py`, `preprocessing/build_goes_colocate_config.py` | eo-data-pull | `eo_data_pull.*` |
| `viz/FiftyOne/*` | sitfuse-fiftyone | `sitfuse_fiftyone.*` |
| genetics / microscopy configs | sitfuse-microscopy | (configs) |
| whale / shark configs | naturenet-marine-studies (`sitfuse_config/`) | (configs) |
| GitBook (`.gitbook/`, `SUMMARY.md`, `readme/`, `user-guide/`, `sitfuse-use-cases/`, `sit-fuse-comparison/`, PDF) | sitfuse-docs | - |
| ERDA code, inference/training/setup/validation/context_assign/data_transform pipelines (except the GOES clip helpers HABs use), review postprocessing, one-off scripts, notebooks, legacy instrument configs, `docs/` | sitfuse-archive (original paths) | - |

Notes
* `pipelines/data_transform_and_prep/goes_combine_and_clip_*`, `postprocessing/{class_compare,merge_datasets,zonal_histogram,contour_and_fill}.py`
  and `datasets/sf_dataset_module_multi.py` stayed in core because kept code (HAB pipeline, `pretrain_late_fusion`) imports them.
* `train/encoder_sweep/embed_views.py` (core) lazily imports HAB follow-on helpers from `sitfuse_habs`; moving those
  shared embedding helpers into core is a follow-up (they are general, not HAB-specific).
* YAML-relative paths are resolved against the directory you passed the config from (`absolute().parent.resolve()`),
  which equals the old `resolve().parent` for regular files and keeps symlinked configs working.
* `SITFUSE_WARN_MOVED=1` prints a line to stderr whenever a shim is used: run your plans once with it to find
  callers to update before 3.0.

Switching a caller
```
sed -i 's/sit_fuse\.pipelines\.habs\./sitfuse_habs./; s/sit_fuse\.local_launcher/local_launcher/' <files>
python tools/check_split.py          # all sibling repos found, symlinks resolve, shim targets importable
```
