# Smoke / fire encoder sweep pilot (TEMPO + GOES-18)

A small, extensible encoder comparison for the TEMPO and GOES-18 smoke and fire products, laid out like the HAB
encoder sweep. A single registry (`encoder_sweep.smoke_pilot.yaml`) drives the whole study, which runs as one
resumable `sit_fuse.local_launcher` plan on the local node (8 A100s, 48 CPUs). The plan covers encoder training,
head export, the production UQ protocol for every arm, geophysical interpretation, Rep_Taxonomy paired-view
comparisons, FLOPs, an exclusive timing benchmark and an energy/water ledger summary.

## Window

The pilot uses the Park Fire, 25–31 July 2024. Seven days give day and night scenes, plume growth and decay, and
active-fire and smoke-only pixels. The window must contain dev, calibration and holdout scenes from the pinned
production splits (observing days at least one day apart), or the plan stops. GOES matchups are thinned to one
scene per 30 min. The LA fires (9–12 January 2025) are set up but disabled. Turning them on adds a winter, coastal
regime and gives intervals between events. With Park only, intervals come from blocks within the window
(3 h × 1° tiles).

## Arms

| Arm | Kind | Role |
|---|---|---|
| dbn_prod | production | Production `GOES_TEMPO_UPDATED` encoders with their existing head outputs; nothing is retrained |
| dbn_win | retrain, seed 0 | Same DBN trained on window data only: the fair baseline for the other retrained arms |
| dbn_seed1 | retrain, seed 1 | dbn_seed1 vs dbn_win is the retraining floor (difference from the seed alone) |
| pca, conv_dbn, byol, ijepa, mae | retrain | Alternative encoders (HAB sweep settings adapted to TEMPO/GOES tiles) |
| rtdbn | disabled | Placeholder |

Every arm gets the same matchups, UQ configs (output_dir per arm), UQ models (`hist_gradient_boosting`,
`hard_assignment`) and evaluation pixels.

## Adding encoders

Add a block under `arms:` in one of two forms:

- `kind: retrain` with `model_overrides`, merged into each sensor's model YAML.
- `kind: external` with `model_yaml: {goes: ..., tempo: ...}` pointing to an already trained model.

Then run `plan` and the launcher again. Jobs that already finished for existing arms are skipped (launcher
markers, existing head outputs, UQ resume). The cross-arm jobs (stratify, conditional, pair, rep_taxonomy,
summaries) run again because their commands now include the new arm.

## Job graph

```
enc_train -> enc_smoke (one-scene-per-split export check) -> enc_heads (export-shard) -> check -> UQ features/train/infer/evaluate (plan_uq_jobs)
          -> layers -> layers_merge -> phys_sample -> phys_stratify / phys_composites / phys_conditional -> phys_summary
          -> embed -> pair -> rep_taxonomy
          -> flops, bench (exclusive, last) -> resources_summary
```

## Physical / geophysical interpretation

The design follows the HAB interpretation work. Files: `geo_layers.py` and `physical_interpret.py`.

- Layers per pixel (`analysis.layers`):
  - Solar zenith and local solar hour.
  - TEMPO NO2 L3 tropospheric VCD (QA 0) and effective cloud fraction, within 45 min.
  - HMS smoke density, same UTC day. Used for strata only, since it is an analyst product.
  - FIRMS distance to fire and nearby FRP. A predictor for smoke; strata only for fire, because FIRMS sits close
    to the fire reference.
  - ABI FDC fire-mask category (fire only).
  - Water (water = no fire/smoke contrast).
  - Signed distance to the reference edge (`edge_km`).
- Stratified skill (`stratify`): ROC AUC, PR AUC, Brier score and ECE by stratum on the holdout split. Strata
  include day / low sun / twilight / night, clear / partly / cloudy, NO2 background / elevated / plume, HMS
  density, distance to fire, plume core / edge / far, and land / water. Each arm is differenced against dbn_prod
  with block-bootstrap intervals.
- Cluster composites (`composites`): physical signature of each cluster (layer means and quantiles, reference
  rate). This shows which clusters carry the smoke and fire signal and whether they sit on clouds, water, night
  or NO2 plumes.
- Skill beyond geophysics (`conditional`): cross-fitted gradient boosting on the physical layers alone, compared
  with the layers plus each arm's calibrated probability, using log-loss differences and permutation importance.
  This tests whether the representation adds information beyond solar geometry, cloud, NO2 and fire proximity.
- Report: `analysis/<sensor>_<product>/physical_summary.md`.

Caveats:

- The ADP / FDCC / VIIRS references are not exact truth, so stratum results describe agreement with the
  reference, not accuracy.
- `conditional` pools holdout and calibration pixels, and the arm probabilities are in-sample on the calibration
  days.
- Strata with few positives (night, water) have wide intervals.

## Representation comparison (Rep_Taxonomy)

The comparison uses `embed_views.py` and Rep_Taxonomy `intercompare/paired_views.py`.

- Embeddings come from the smoke holdout lattice (up to 3,000 pixels per scene) for every arm and sensor. Rows
  are matched across arms, and also across sensors (TEMPO vs GOES within 10 min and 3 km).
- Each bundle stores views, cluster labels and probe targets (physical layers with at least 98% coverage, plus
  the reference).
- Metrics: linear CKA (plain and debiased), kNN Jaccard, Procrustes, ridge R² in both directions, ARI / AMI of
  cluster labels across sensors, linear probes of the physical layers, and contrasts. Each arm-to-dbn_win
  distance is compared with the seed floor, and each arm's cross-sensor consistency with dbn_prod's.
- `rt-config` writes the paired-views YAML from the bundles that actually exist. Missing arms and dropped
  targets are left out. The expected layout is in
  `Rep_Taxonomy/reptaxonomy/config/sample/paired_views_smoke_encoder_sweep.yaml`.
- Bundle groups are UTC day × 1° tile. With one holdout day, intervals reflect spatial blocks only.

## Run

```
cd /home/nlahaye/SIT_FUSE/src/sit_fuse/train
python -m sit_fuse.train.encoder_sweep.plan_encoder_sweep plan encoder_sweep/encoder_sweep.smoke_pilot.yaml
python -m sit_fuse.local_launcher list /data/nlahaye/output/Learnergy/ENC_SWEEP_SMOKE_PILOT/plan/encoder_sweep.plan.yaml
python -m sit_fuse.local_launcher run  /data/nlahaye/output/Learnergy/ENC_SWEEP_SMOKE_PILOT/plan/encoder_sweep.plan.yaml
```

`plan` prints split counts per pipeline and the training state of each arm. `--no-resume` forces all work to run
again.

## Outputs (`sweep_root`)

```
arms/<arm>/<sensor>/      model.yaml, export.yaml, <product>/uq/ (UQ outputs per arm)
weights/<arm>/<sensor>/   trained encoders / heads
analysis/<sensor>_<product>/  layers/, samples/, stratify/skill.csv, composites/, conditional/, physical_summary.md
embed/, bundles/          per-scene embeddings, paired-view bundles (+ .json metadata)
rep_taxonomy/             pairwise.csv, label_agreement.csv, probes.csv, contrasts.csv, bootstrap_draws.npz
resources/                ledger/, flops/, summary_<sensor>_<product>.csv (energy, water, skill per kWh)
plan/, launch/            launcher plan and state
```

## Before the first run

- Check the lines marked `CHECK` in the registry: recalibrated GOES smoke config name, NO2 L3 directory, HMS
  raster directory, and the water polygon file. If the water file is missing, that layer is disabled.
- Prerequisites:
  - HAB follow-on code (`sit_fuse/pipelines/habs/followon/embed_views.py`, `encoder_cost.py`) and
    `sit_fuse/train/export_head_outputs.py`.
  - Rep_Taxonomy `intercompare/paired_views.py` and `resources/run_ledger.py`.
  - `tabulate` and `calflops`.
- Storage: the retrained arms write full head-output rasters for the window scenes of both sensors. Size this
  from one production arm before running everything.
