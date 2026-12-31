# Changelog

All notable changes to this project will be documented in this file. 

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2026-12-17
### Fixed
- `train/simple_classifiers_uq.py` (`split.mode: matchup`): a `split_group` with rows in several partitions (e.g. a
  held-out event on a training day, both grouped by date) is split per partition (`<group>|holdout`, `|dev`,
  `|calibration`) with a warning, instead of stopping training with "Groups (split_group) in both development and
  holdout". `split.mixed_groups: error` keeps the old behaviour. Tests in `tests/test_split_mixed_groups.py`.
- `train/plan_uq_jobs.py`: per-stage `resources` above the launcher pool (`launcher.cpus`) are lowered to it, with a
  note on stderr. A nested plan with `train: 16` inside an 8-core outer job was rejected before any job ran
  ("needs 16 cpus, pool has 8"). A bare `python` (or other interpreter name) that is not on PATH is
  replaced by the planner's own interpreter; jobs failed with exit 127 in the launcher's non-activated shell. Tests in `tests/test_plan_uq_pool_cap.py`.
- `evaluation.reference_eval.paired_difference`: `fallback_group_col` / `min_groups`. With fewer than `min_groups` groups
  (e.g. one held-out day) the bootstrap resamples the finer unit (scene) instead; returns `group_level`, `n_pos`, `n_neg`.
- `weak.run_weak_assign` evaluate: the size-bin teacher is the first teacher of the variant that has a pair for the
  scene (a teacher without granules, e.g. FDCC, left every size bin empty).
- `weak.run_weak_assign` summary: `gate.ci_fallback_group` (default `key`, scene|reference; `none` to switch off),
  `gate.min_positives` (default 30, positives and negatives); comparisons below the floor or on `role:
  validation_only` references are reported with `counts: false` and not judged; `ci_group_levels` recorded;
  `synthetic_passed` is reported for cases without evaluation pixels too (was always false there).
- `inference/generate_output.py`: a scene with no valid samples (e.g. AirMSPI over open ocean with a channel all fill) is skipped with a warning instead of stopping inference with `AttributeError: 'NoneType' object has no attribute 'shape'`; the other scenes are still written and `make_full_geo` counts it as no_output.

### Added
- `encoder_type: eofm`: Prithvi-EO-2.0 and DOFA encoders, frozen or with LoRA, in the deep-cluster pipeline
  (`models/encoders/eofm_encoder.py`, `models/deep_cluster/eofm_dc.py`). Reads the official checkpoints without extra
  dependencies. Based on the Prithvi / SIT-FUSE work of Ruoyan Gong (https://github.com/ryG02/Prithvi_SIT-FUSE).
- `weak.run_weak_assign`: per-reference `cluster_weight_cap` (dense fine teachers), `report_only` variants and references
  (scored against E3, never judged, never an E0 baseline) and `strip` (regex removed from a product's file name before it
  is matched to a scene). Evaluations and diversity made with another reference list are refreshed. Tests in
  `tests/test_weak_report_only.py`.
- `sit_fuse.weak.run_weak_assign`: an empty scene list no longer fails `index` / `fit` / `evaluate`; the stages warn and
  report `no_scenes`, and the index is rebuilt when it was empty or `scenes_csv` is newer.
- `sit_fuse.evaluation.point_obs`: point observations (ground networks, in-situ monitors) against probability
  rasters: `label_points` (OR-of-AND threshold rules -> tri-state), `sample_rasters` (nearest product in time,
  center / max / mean within a radius, any CRS), `monotonic_skill` (Spearman / Kendall with a grouped bootstrap,
  binned mean p, monotonicity violations), `point_skill_table`. Tests in `tests/test_point_obs.py`.
- `sit_fuse.transfer`: reuse of a trained SIT-FUSE expert on another platform with the same spectral design (e.g.
  GOES-18 ABI -> GOES-17 / GOES-16 ABI). `spectral` (bands used by a model from its config, nominal / SRF band
  equivalence, missing-band check), `domain_shift` (input SMD / KS / out-of-range fraction, cluster-head JS
  divergence and unseen-cluster fraction, per-stratum reports, low / moderate / high level), `recalibrate`
  (Platt / temperature / isotonic on the target calibration split, identity when too few pixels or a non-positive
  slope; raster application keeps tags), `skill_card` (transfer_ok / recalibrate / not_transferable / unscored,
  JSON + Markdown card), `production` (build_production_run config for the target inputs, geo raster listing).
- `sit_fuse.qc.channel_periods`: known channel-degradation periods as QC rules (absolute ranges, daily windows with
  per-band half-widths, block or flag), checked against the bands a model uses (GOES-17 loop-heat-pipe 2019).
- `sit_fuse.weak`: weak supervision of fine-scale cluster maps from fallible coarse products. Footprint operators
  (PSF, coverage, sub-pixel fraction channel), per-reference error models with presets (ABI FDC, VIIRS / MODIS /
  Landsat active fire, HMS, ADP, pixel labels), footprint-consistent Dawid-Skene assignment with a Beta prior
  (`assign`), registration / parallax shift search, label super-resolution (`lsr`), persistence self-training
  (`self_train`), synthetic known-error recovery (`synthetic`) and reference-aware evaluation (size-bin skill,
  calibration by regime, risk-coverage, disagreement audit). CLI `run_weak_assign` with stages
  index / fit / apply (sharded) / synthetic / evaluate / summary, variants E0 (resampled, majority, previous labels),
  E1-E3, E4 patch model, E5 self-training, teacher-drop ablations; finished outputs are skipped.
- Context assignment `method: weak` (`context_assign_utils.weak_class_compare`): the weak-supervision assignment
  replaces zonal_hist + class_compare; config from `context_assignment.config`, `context_file` or `$WP9_CONTEXT`.
- `sit_fuse.tracking`: probabilistic object tracking across experts and scales. Superlevel objects with split-tree
  persistence (`objects`), cross-expert cluster crosswalk with Sinkhorn / Gromov-Wasserstein couplings
  (`correspond`), motion providers none / ot / wind / ot+wind (optical_flow is a placeholder) with GEO parallax
  (`motion`), track association with split / merge / unobserved / reappear events (`associate`), and
  fire_spread_compare-compatible metrics and exports (`metrics`, `run_tracking`). Tests in `tests/test_tracking.py`.

### Changed
- `matchup_splits`: event windows take an optional `pattern` (regex on the scene name) for events that overlap in time;
  `stratify.group_by_event` makes one split group per event and day; `assign_groups` entries can name a whole event or
  `event@day`. Tests in `tests/test_matchup_splits_events.py`.
- `datasets/scene_split`: `split.pin_space` pins whole spatial units (e.g. held-out events) to a role. Tests in
  `tests/test_scene_split_pin_space.py`.

### Added
- `train/propose_invalid_clusters.py`: proposes the UQ `invalid_clusters` list from full_geo cluster rasters and their
  inputs (fill / off-disk, edge, out-of-range, striping fractions per joint cluster); writes a report, a proposal
  (accept + review) and, once, an accepted `invalid_clusters` file for `from_uq_config`. Tests in
  `tests/test_propose_invalid_clusters.py`.

- `sit_fuse.qc`: scene QC with a shared accepted / restricted / rejected status model (`status`), channel QC
  (saturation, dead / striped detectors, SNR, spectral-shape checks; `channel_qc`), polarization QC (DoLP range,
  angular consistency, unpolarized-target checks; `polarization_qc`), registration and geolocation QC with withheld
  tie-point error (`registration`, `geolocation_qc`), and an acceptance ledger (`ledger`: X.csv, X_scenes.csv,
  X_summary.json).
- `sit_fuse.matchups.footprint`: footprint-aware matchups (sensor footprint, time offset, unknown vs negative labels).
- `sit_fuse.evaluation.reference_eval`: per-reference Brier / ECE / AUPRC / recall with grouped bootstrap intervals,
  reliability curves, paired differences.
- `sit_fuse.uq_experiments.sensitivity`: registration-shift, timing, reference and model sensitivity with ranked
  limitation sources.
- `sit_fuse.fusion`: instrument experts across spectral / spatial / temporal lenses (`experts`), grid alignment
  (`align`), N-expert fusion with a gated log pool and mixture, scored together (`run_expert_fusion`, stages
  times / align / sample / fit / apply / evaluate), and product experts: isotonic calibration of existing products with
  grouped-bootstrap q05 / q95 (`product_expert`).
- `sit_fuse.staging`: gate evaluation from YAML checks; writes `<gate>.passed` only when every blocking check passes
  (`gates`); file-level lineage and hashes (`lineage`).
- Tests: `tests/test_expert_fusion_pipeline.py`, `tests/test_product_expert.py`.

## [X.Y.Z] - 2022-MM-DD

### Added 

- 
-
-

## Teacher diversity diagnostic
- New `sit_fuse/weak/diversity.py` (pairwise kappa, mixed-call share, error correlation against an independent anchor, effective number of teachers).
- `run_weak_assign --stage diversity` (also in `all`); per-reference `alignment` honoured in shift search.
