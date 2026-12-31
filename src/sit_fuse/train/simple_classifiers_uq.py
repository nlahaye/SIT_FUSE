#!/usr/bin/env python3
"""
Train calibrated SIT-FUSE context classifiers with soft targets from cluster
agreement and an assignment-procedure ensemble.

Pipeline (all leakage-sensitive steps are refit inside every CV fold):
  1. Split explicit holdout dates; group all CV by date.
  2. Per fold: fit ContextEncoder (agreement fractions, best-agreement
     assignment, assignment ensemble) on training-fold dates only. Training-row
     features use inner out-of-fold encoders; validation rows use the
     training-fold encoder.
  3. Soft targets (target.mode), no ambiguity masking. Fit with the
     soft-label expansion trick.
  4. Cross-fitted (or calibration-date) predictions -> prior correction +
     temperature/Platt/isotonic calibration, decision threshold.
     calibration.label_level (option A): primary (all primary-reference
     labels) or consensus (negatives only where the consensus references
     confirm them; target.label_levels). calibration.noise_correction
     (option C): calibrate against a primary-label transition matrix
     (fixed, or estimated against the consensus references).
  5. Final fit on development dates; holdout evaluation at natural
     prevalence (population weights); bootstrap ensembles.

Baselines evaluated alongside the classifiers (no fitting beyond the encoder):
  hard_assignment, soft_assignment, assignment_ensemble

Usage:
    python simple_classifiers_uq.py uq_config.yaml [-n THREADS] [--workers W]
    python simple_classifiers_uq.py uq_config.yaml --recalibrate [SRC_TRAINING_DIR]
--recalibrate reuses the fitted encoder, classifiers, bootstrap members and out-of-fold predictions
(SRC_TRAINING_DIR, default <output_dir>/training) and refits only the calibration stage: calibrator
(calibration.method), decision thresholds (threshold_rows / threshold_label_level / threshold_groups /
threshold_overrides) and selective cutoffs. With a new output_dir the original models are referenced,
not copied; with the same output_dir the previous calibration is moved to training/previous_calibration_<time>/.
--workers (or compute.num_workers) runs the fold encoders and all classifier fits (CV folds x models, final
models, bootstrap members) in W worker processes, each with THREADS / W BLAS / OpenMP threads; bootstrap
draws are made before dispatch, so results match a serial run.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from sit_fuse.train.classifier_utils import (
    build_cv_splitter,
    build_models as _build_models,
    holdout_split,
    load_json,
    load_yaml,
    normalize_holdout_dates,
)

from sf_uq_utils import (
    EPS,
    ContextEncoder,
    LabelLevels,
    ProbabilityCalibrator,
    bootstrap_member_probabilities,
    build_targets,
    decide,
    effective_training_prior,
    ensemble_decomposition,
    expand_soft_targets,
    forest_member_probabilities,
    frame_group_keys,
    full_proba,
    margin_uncertainty,
    predictive_entropy_norm,
    probability_metrics,
    read_table,
    resolve_transition,
    save_json,
    select_feature_columns,
    select_selective_threshold,
    select_threshold,
    select_threshold_by_group,
    select_threshold_multiclass,
    threshold_grid,
    uq_feature_signature,
    write_table,
)

LOG = logging.getLogger("simple-classifiers-uq")
BASELINES = ("hard_assignment", "soft_assignment", "assignment_ensemble")


# ---------------------------------------------------------------------------
# Models (classifier_utils.build_models)
# ---------------------------------------------------------------------------

def build_models(cfg):
    """
    classifier_utils.build_models, restricted to the requested classifiers.
    Oversampling is rejected: soft targets and population weights already
    define the training distribution, and prior correction assumes it.
    class_weight settings (default 'balanced') are allowed; their effect is
    removed by prior correction via effective_training_prior().
    """
    if cfg.get("oversampling", {}).get("enabled", False):
        raise ValueError("oversampling.enabled must be false for soft-target training.")
    requested = cfg.get("models", ["logistic_regression", "random_forest"])
    models = _build_models(cfg)
    unknown = set(requested) - set(models) - set(BASELINES)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    return models


def fit_soft(model, X, T, cfg, return_prior=False, base_weight=None):
    """Fit on soft targets via row expansion; optionally return effective prior.
    Rows with non-finite targets or weights (e.g. NaN head probabilities) are dropped; they would otherwise be
    removed silently by expand_soft_targets, and an all-NaN table reached SimpleImputer as a (0, F) array."""
    ok = np.isfinite(T).all(axis=1)
    if base_weight is not None:
        base_weight = np.asarray(base_weight, dtype=np.float64)
        ok &= np.isfinite(base_weight)
    if not ok.all():
        LOG.warning("fit_soft: dropping %d of %d rows with non-finite soft targets or weights", (~ok).sum(), ok.size)
        X, T = X.iloc[np.where(ok)[0]], T[ok]
        base_weight = None if base_weight is None else base_weight[ok]
    Xe, ye, we = expand_soft_targets(X, T, base_weight=base_weight,
                                     min_weight=float(cfg.get("soft_target_min_weight", 1e-4)))
    if len(ye) == 0:
        raise ValueError(f"fit_soft: no training rows left ({ok.sum()} of {ok.size} rows have finite targets; "
                         f"all weights <= soft_target_min_weight otherwise). See the target check in the log.")
    model.fit(Xe, ye, clf__sample_weight=we)
    if return_prior:
        return model, effective_training_prior(model, ye, we, T.shape[1])
    return model


def baseline_proba(name, frame, enc):
    if name == "hard_assignment":
        P = enc.soft_matrix(frame, "assign_hard")
    elif name == "soft_assignment":
        P = enc.soft_matrix(frame, "sa_joint")
    elif name == "assignment_ensemble":
        P = enc.soft_matrix(frame, "assign_vote_soft")
    else:
        raise ValueError(name)
    P = np.clip(P, EPS, 1.0)
    return P / P.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Encoders (fold-dependent features)
# ---------------------------------------------------------------------------

class EncoderFactory:
    """Fits ContextEncoders on the full-scene counts of a set of groups (G column)."""

    def __init__(self, counts, n_classes, num_child, cfg, group_col="date"):
        self.counts = counts
        self.G = group_col
        self.C = n_classes
        self.num_child = num_child
        self.cfg = cfg
        self.seed = int(cfg.get("random_state", 42))

    def fit(self, dates, members=None):
        ecfg = dict(self.cfg.get("context_encoder", {}))
        if members is not None:
            ecfg["assignment_ensemble"] = dict(ecfg.get("assignment_ensemble", {}), n_members=members)
        sub = self.counts[self.counts[self.G].isin(set(dates))]
        return ContextEncoder(self.C, self.num_child, ecfg).fit(sub, seed=self.seed)

    def encode_training(self, df, dates):
        """Inner out-of-fold encoding for training rows (target-encoding hygiene)."""
        k = int(self.cfg.get("context_encoder", {}).get("inner_oof_folds", 3))
        dates = np.array(sorted(set(dates)))
        feats = self.cfg.get("features", {})
        if k < 2 or dates.size < 2:
            LOG.warning("Inner OOF encoding disabled (folds=%d, groups=%d).", k, dates.size)
            return self.fit(dates).transform(df, feats)
        k = min(k, dates.size)
        inner_members = self.cfg.get("context_encoder", {}).get("inner_oof_ensemble_members")
        parts = []
        for f, held in enumerate(np.array_split(dates, k)):
            enc = self.fit(sorted(set(dates) - set(held)), members=inner_members)
            rows = df[df[self.G].isin(set(held))]
            parts.append(enc.transform(rows, feats))
        return pd.concat(parts).loc[df.index]


# ---------------------------------------------------------------------------
# Parallel pieces (module level so worker processes can run them)
# ---------------------------------------------------------------------------

def _prepare_fold(factory, cfg, C, baselines, df_tr, df_va, G):
    """Fold encoder, inner-OOF training encoding and targets; validation encoding when df_va is given."""
    fcfg = cfg.get("features", {})
    dates_tr = sorted(df_tr[G].unique())
    enc = factory.fit(dates_tr)
    out = {"enc": enc, "X_tr": factory.encode_training(df_tr, dates_tr),
           "T_tr": build_targets(enc.transform(df_tr, fcfg), enc, cfg["target"])}
    if df_va is not None:
        X_va = enc.transform(df_va, fcfg)
        out.update(X_va=X_va, T_va=calibration_targets(X_va, enc, cfg, C),
                   base={b: baseline_proba(b, X_va, enc) for b in baselines})
        del out["enc"]
    return out


def _fit_task(model, X, idx, T, feats, cfg, levels, X_pred, C, path, return_prior, threads):
    """
    One soft-target fit: rows idx of X (all when None). Returns predicted probabilities on X_pred (CV fold),
    (model, prior) when return_prior (final fit), or the saved path (bootstrap member).
    threads: inside a worker, the model's own n_jobs is capped at the worker's share and restored afterwards.
    """
    m = clone(model)
    nj = m.get_params().get("clf__n_jobs", "absent") if threads else "absent"
    if nj != "absent":
        m.set_params(clf__n_jobs=threads)
    if idx is not None:
        X, T = X.iloc[idx], T[idx]
    res = fit_soft(m, X[feats], T, cfg, return_prior=return_prior, base_weight=level_weights(levels, X))
    m, prior = res if return_prior else (res, None)
    if nj != "absent":
        m.set_params(clf__n_jobs=nj)
    if path:
        joblib.dump(m, path)
    if X_pred is not None:
        return full_proba(m, X_pred[feats], C)
    return (m, prior) if return_prior else path


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def group_column(table, cfg):
    """split.group_column; default split_group (matchup generator) when present."""
    g = cfg.get("split", {}).get("group_column")
    if g:
        return g
    return "split_group" if "split_group" in table.columns and table["split_group"].astype(str).ne("").all() else "date"


def _separate_mixed_groups(df, G, how="separate"):
    """split.mode=matchup: the generator's classifier_split is authoritative. A group (G) whose rows sit in more than
    one partition (e.g. a held-out event on a training day, both grouped by date) becomes one group per partition
    (G|holdout, G|dev, G|calibration), in place, with a warning. split.mixed_groups: error keeps the old hard failure."""
    if G == "date" or G not in df.columns or str(how).lower() == "error":
        return []
    n = df["classifier_split"].astype(str).groupby(df[G]).nunique()
    mixed = sorted(map(str, n[n > 1].index))
    if mixed:
        m = df[G].astype(str).isin(mixed)
        df.loc[m, G] = df.loc[m, G].astype(str) + "|" + df.loc[m, "classifier_split"].astype(str)
        LOG.warning(
            "%d %s group(s) span several partitions (e.g. %s); split per partition as the matchup generator "
            "assigned them. Rows of one group in different partitions may share a day.", len(mixed), G, mixed[:5])
    return mixed


def split_holdout(df, cfg, G="date"):
    """
    Returns (development rows, holdout rows, calibration groups).

    split.mode
      matchup         classifier_split from the matchup generator
                      (holdout -> holdout, calibration -> calibration groups)
      explicit_dates  split.holdout_dates (classifier_utils.normalize_holdout_dates)
      other           classifier_utils.holdout_split (split.enabled + strategy)
    calibration.calibration_dates, if given, adds calibration groups by date.
    Groups (G) are never split across partitions.
    """
    sc = cfg.get("split", {})
    mode = str(sc.get("mode", "")).lower()
    cal_list = cfg.get("calibration", {}).get("calibration_dates") or []
    cal_dates = normalize_holdout_dates(cal_list) if cal_list else set()

    if mode == "matchup":
        if "classifier_split" not in df.columns or df["classifier_split"].eq("").all():
            raise ValueError("split.mode=matchup needs classifier_split from the matchup generator.")
        _separate_mixed_groups(df, G, sc.get("mixed_groups", "separate"))
        ho = df[df["classifier_split"] == "holdout"].copy()
        dev = df[df["classifier_split"].isin(["dev", "calibration"])].copy()
        cal = set(df.loc[df["classifier_split"] == "calibration", G])
    elif mode == "explicit_dates":
        hold = normalize_holdout_dates(sc.get("holdout_dates"))
        missing = hold - set(df["date"])
        if missing:
            raise ValueError(f"Holdout dates not in table: {sorted(missing)}")
        hg = set(df.loc[df["date"].isin(hold), G])
        dev, ho = df[~df[G].isin(hg)].copy(), df[df[G].isin(hg)].copy()
        cal = set()
    else:
        c2 = copy.deepcopy(cfg)
        c2.setdefault("split", {})
        c2["split"].setdefault("date_column", "date")
        c2["split"].setdefault("label_column", "ref_label")
        c2["split"]["group_column"] = G
        dev, ho = holdout_split(df, c2)
        cal = set()

    if cal_dates:
        cal |= set(dev.loc[dev["date"].isin(cal_dates), G])
        if cal_dates - set(dev["date"]):
            raise ValueError(f"Calibration dates not in development table: {sorted(cal_dates - set(dev['date']))}")
    if not ho.empty and set(dev[G]) & set(ho[G]):
        raise ValueError(f"Groups ({G}) in both development and holdout.")
    return dev, ho, cal


def grouped_folds(df, cfg, G="date"):
    """classifier_utils.build_cv_splitter, required to return grouped CV on G."""
    n_groups = df[G].nunique()
    if n_groups < 2:
        raise ValueError(f"Grouped CV needs at least two development groups ({G}).")
    c2 = copy.deepcopy(cfg)
    cv = c2.setdefault("cross_validation", {})
    n_splits = int(cv.get("n_splits", 5))
    if n_groups < n_splits:
        LOG.warning("Reducing CV folds from %d to %d (number of groups).", n_splits, n_groups)
    cv["n_splits"] = min(n_splits, n_groups)
    cv["grouped"] = True
    splitter, kind = build_cv_splitter(df[G], c2)
    if kind != "group":
        raise RuntimeError("Grouped CV is required; got a non-grouped splitter.")
    return list(splitter.split(df, groups=df[G])), cv["n_splits"]


def check_targets(T, frame, where):
    """
    Log the share of rows whose soft targets are non-finite and, when there are any, the head-output columns
    that carry the NaNs (parent_top*/r*_child_top* probabilities from export_head_outputs). Raises when no row is
    usable, so a broken encoder arm fails here with a clear cause instead of inside SimpleImputer.
    """
    bad = ~np.isfinite(T).all(axis=1)
    if not bad.any():
        return
    cols = [c for c in frame.columns if c.endswith("_prob") or c.startswith(("sa_joint_", "sa_parent_"))]
    nan = {c: float(frame[c].isna().mean()) for c in cols if frame[c].isna().any()}
    top = ", ".join(f"{c}={v:.1%}" for c, v in sorted(nan.items(), key=lambda kv: -kv[1])[:6]) or "none"
    LOG.warning("%s: %d of %d rows (%.1f%%) have non-finite soft targets; NaN share by column: %s",
                where, bad.sum(), bad.size, 100 * bad.mean(), top)
    if bad.all():
        raise ValueError(f"{where}: every soft target is non-finite. The head outputs of this encoder arm contain "
                         f"NaN probabilities ({top}); check the arm's heads (training loss / NaN weights) and "
                         f"re-export them before training the classifiers.")


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------

def calibration_targets(frame, enc, cfg, C):
    mode = str(cfg.get("calibration", {}).get("target", "training_target")).lower()
    if mode == "reference":
        return np.eye(C)[frame["ref_label"].to_numpy().astype(int)]
    return build_targets(frame, enc, cfg["target"])


def fit_calibrator(name, P, Y, w, pi_train, cfg, noise_T=None):
    method = cfg.get("calibration", {}).get("method", "temperature")
    pi_true = None
    if name in BASELINES or not cfg.get("calibration", {}).get("prior_correction", True):
        pi_train = None
    else:
        pi_true = (w[:, None] * Y).sum(axis=0) / w.sum()
    return ProbabilityCalibrator(method, pi_train, pi_true, noise_T=noise_T).fit(P, Y, w)


def level_weights(levels, frame):
    """Training weights by negative level (target.label_levels.training_weights), or None."""
    if not levels or "label_level" not in frame.columns:
        return None
    return levels.training_weights(frame["ref_label"].to_numpy(), frame["label_level"].to_numpy())


def calibration_rows(frame, levels, level):
    """Boolean mask of calibration rows at calibration.label_level (option A)."""
    ref = frame["ref_label"].to_numpy()
    if str(level).lower() == "primary":
        return ref >= 0
    if not levels or "label_level" not in frame.columns:
        raise ValueError("calibration.label_level: consensus needs target.label_levels.consensus_references "
                         "and a feature table built with them (label_level column); rebuild the table.")
    return levels.level_mask(ref, frame["label_level"].to_numpy(), level)


def uncertainty_maps(P, frame, members=None):
    u = {"predictive_entropy": predictive_entropy_norm(P),
         "margin_uncertainty": margin_uncertainty(P),
         "assignment_vote_variance": frame["assign_vote_var"].to_numpy(),
         "parent_entropy": frame["parent_entropy"].to_numpy(),
         "child_entropy": frame["child_entropy"].to_numpy()}
    if members is not None:
        _, _, _, mi, var = ensemble_decomposition(members)
        u["ensemble_mutual_information"] = mi
        u["ensemble_variance"] = var
    return u


def _sub(thr, mask):
    """Row subset of a per-row threshold array (scalars pass through)."""
    return thr[mask] if isinstance(thr, np.ndarray) else thr


def summarize(P, frame, T, C, threshold, members=None):
    return probability_metrics(P, frame["ref_label"].to_numpy().astype(int), T,
                               frame["pop_weight"].to_numpy(), C, threshold,
                               uncertainty_maps(P, frame, members))


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def selective_rules(name, Pc, ref, w, frame, thr, calibrator, final_models, boot_paths,
                    feats, C, cal_mode, model_paths, sel_cfg):
    """
    Uncertainty thresholds for the selective discrete product, chosen on the
    calibration rows (calibration groups, or grouped OOF rows under
    cross_fit). Ensemble measures need held-out member predictions, so they
    are only available with calibration groups.
    """
    err = (decide(Pc, thr) != ref).astype(float)
    u = {"predictive_entropy": predictive_entropy_norm(Pc),
         "margin_uncertainty": margin_uncertainty(Pc)}
    if "assign_vote_var" in frame.columns:
        u["assignment_vote_variance"] = frame["assign_vote_var"].to_numpy()
    if cal_mode == "calibration_dates" and name in final_models:
        members = None
        if name == "random_forest":
            members = forest_member_probabilities(final_models[name], frame[feats], C)
        elif name in boot_paths:
            members = bootstrap_member_probabilities(model_paths[name], frame[feats], boot_paths[name], C)
        if members is not None:
            _, tot, exp_, mi, var = ensemble_decomposition(calibrator.transform_members(members))
            u.update(ensemble_total_entropy=tot, ensemble_expected_entropy=exp_,
                     ensemble_mutual_information=mi, ensemble_variance=var)
    want = sel_cfg.get("measures") or list(u)
    rules = {m: select_selective_threshold(u[m], err, w, sel_cfg.get("target_error", 0.05),
                                           sel_cfg.get("target_coverage"))
             for m in want if m in u}
    primary = sel_cfg.get("measure", "predictive_entropy")
    if primary not in rules:
        LOG.warning("%s: selective measure %s unavailable; using predictive_entropy.", name, primary)
        primary = "predictive_entropy"
        rules.setdefault(primary, select_selective_threshold(u[primary], err, w,
                                                             sel_cfg.get("target_error", 0.05),
                                                             sel_cfg.get("target_coverage")))
    LOG.info("%s selective (%s): threshold=%.4f coverage=%.3f retained error=%s", name, primary,
             rules[primary]["threshold"], rules[primary]["coverage"], rules[primary]["retained_error"])
    return {"measure": primary, "target_error": sel_cfg.get("target_error", 0.05),
            "target_coverage": sel_cfg.get("target_coverage"), "rules": rules}


def _signature_json(sig):
    return json.dumps(json.loads(json.dumps(sig, default=str)), sort_keys=True)


def load_fitted(src, cfg, models, names, table, G, C):
    """
    Fitted pieces of a previous simple_classifiers_uq.py run (src = its training dir) for
    --recalibrate: final classifiers, effective training priors, bootstrap members, final context
    encoder, feature columns and out-of-fold predictions. The feature signature must match cfg.
    """
    src = Path(src)
    summ = load_json(src / "training_summary.json")
    meta = summ["metadata"]
    if meta.get("feature_signature") is not None and \
            _signature_json(meta["feature_signature"]) != _signature_json(uq_feature_signature(cfg)):
        raise ValueError(f"--recalibrate: feature settings (features / context_encoder / target classes / "
                         f"invalid_clusters) differ from the run in {src}; retrain instead.")
    missing = [n for n in models if n not in (meta.get("model_paths") or {})]
    if missing:
        raise ValueError(f"--recalibrate: {src} has no fitted model(s) {missing}; retrain or drop them from models.")
    model_paths = {n: str(meta["model_paths"][n]) for n in models}
    final_models = {n: joblib.load(model_paths[n]) for n in models}
    pri = meta.get("effective_training_priors") or {}
    train_priors = {n: (None if pri.get(n) is None else np.asarray(pri[n], dtype=float)) for n in models}
    boot_paths = {n: list(v) for n, v in (meta.get("bootstrap_manifest") or {}).items() if n in models}
    enc_final = joblib.load(meta["context_encoder_path"])
    feats = list(meta["feature_columns"])
    oof_df = read_table(src / "oof_predictions.parquet")
    absent = [n for n in names if f"{n}_p0" not in oof_df.columns]
    if absent:
        raise ValueError(f"--recalibrate: no out-of-fold predictions for {absent} in {src}.")
    oof = {n: oof_df[[f"{n}_p{c}" for c in range(C)]].to_numpy(dtype=float) for n in names}
    oof_T = oof_df[[f"soft_target_p{c}" for c in range(C)]].to_numpy(dtype=float)
    oof_frame = oof_df[[c for c in oof_df.columns if not c.endswith(tuple(f"_p{k}" for k in range(C)))]].copy()
    oof_frame["date"] = oof_frame["date"].astype(str)
    # scene-level columns used by threshold groups / breakdowns (not stored with the predictions)
    scene_cols = [c for c in ("split_stratum", "encoder_split", "classifier_split", G)
                  if c in table.columns and c not in oof_frame.columns]
    if scene_cols:
        lut = table[["pair_id"] + scene_cols].drop_duplicates("pair_id")
        oof_frame = oof_frame.merge(lut, on="pair_id", how="left")
    LOG.info("Recalibrating from %s: %d models, %d bootstrap sets, %d OOF rows", src, len(final_models),
             len(boot_paths), len(oof_frame))
    return dict(model_paths=model_paths, final_models=final_models, train_priors=train_priors,
                boot_paths=boot_paths, enc_final=enc_final, feats=feats, oof=oof, oof_T=oof_T,
                oof_frame=oof_frame, metrics=summ.get("metrics", {}), meta=meta)


def _summary_or_previous(fn, previous, what):
    """summarize() needs encoder columns that stored OOF predictions lack: keep the previous value."""
    try:
        return fn()
    except KeyError as e:
        LOG.info("%s not recomputed under --recalibrate (stored OOF predictions lack column %s); %s.", what, e,
                 "kept from the source run" if previous is not None else "left empty")
        return previous


def parse_threshold_overrides(spec, names, tg_cfg):
    """
    calibration.threshold_overrides: {model: t} or {model: {pooled: t, groups: {group: t}}}.
    Fixed cutoffs (e.g. chosen from evaluate_uq.py threshold_diagnostics) that replace the selected
    ones for that model; groups not listed use the pooled cutoff (pooled: null keeps the selected one).
    """
    out = {}
    for n, v in (spec or {}).items():
        n = str(n)
        if n not in names:
            LOG.warning("threshold_overrides: no such model %s (available: %s)", n, list(names))
            continue
        if isinstance(v, dict):
            groups = {str(k): float(x) for k, x in (v.get("groups") or {}).items()}
            if groups and not tg_cfg:
                raise ValueError(f"threshold_overrides.{n}.groups needs calibration.threshold_groups.")
            out[n] = {"pooled": None if v.get("pooled") is None else float(v["pooled"]), "groups": groups}
        else:
            out[n] = {"pooled": float(v), "groups": {}}
    return out


def run(cfg, n_workers=1, threads=1, recalibrate_from=None):
    from sit_fuse.parallel_utils import cpu_map
    out = Path(cfg["output_dir"])
    tdir = out / "training"
    tdir.mkdir(parents=True, exist_ok=True)
    recal = recalibrate_from is not None
    src = Path(recalibrate_from) if recal and str(recalibrate_from) else tdir
    if recal:
        if not (src / "training_summary.json").exists():
            raise FileNotFoundError(f"--recalibrate: no training_summary.json in {src}.")
        bm = out / "build_manifest.json"
        if not bm.exists() and (src.parent / "build_manifest.json").exists():
            shutil.copy2(src.parent / "build_manifest.json", bm)
        if src.resolve() == tdir.resolve():
            bak = tdir / f"previous_calibration_{time.strftime('%Y%m%dT%H%M%S')}"
            bak.mkdir()
            for f in ("calibrators.joblib", "training_summary.json", "holdout_predictions.parquet"):
                if (tdir / f).exists():
                    shutil.copy2(tdir / f, bak / f)
            LOG.info("Previous calibration copied to %s", bak)
    manifest = load_json(out / "build_manifest.json")
    table = read_table(manifest["pixel_features"])
    C_cfg = len(cfg["target"]["classes"])
    have = set(int(v) for v in table["ref_label"].unique())
    if any(c not in have for c in range(C_cfg)):
        raise ValueError(
            f"Feature table {manifest['pixel_features']} has reference classes {sorted(have)} but the "
            f"config defines {C_cfg}. It may be stale from an earlier run; rerun build_uq_feature_table.py "
            "and fix the error it reports before training.")
    counts = read_table(manifest["cluster_counts"])
    table["date"] = table["date"].astype(str)
    counts["date"] = counts["date"].astype(str)
    G = group_column(table, cfg)
    for df_ in (table, counts):
        if G not in df_.columns:
            raise KeyError(f"Group column {G!r} missing; rebuild the feature table.")
        df_[G] = df_[G].astype(str)
    LOG.info("Grouping unit for CV, encoders, bootstrap and splits: %s", G)

    C = len(cfg["target"]["classes"])
    num_child = int(manifest["head_settings"]["num_child_classes"])
    factory = EncoderFactory(counts, C, num_child, cfg, group_col=G)
    models = build_models(cfg)
    baselines = [b for b in cfg.get("models", []) if b in BASELINES]
    names = list(models) + baselines

    levels = LabelLevels(cfg)
    if levels and "label_level" not in table.columns:
        raise ValueError("target.label_levels.consensus_references is set but the feature table has no "
                         "label_level column; rerun build_uq_feature_table.py.")
    if levels and level_weights(levels, table) is not None:
        LOG.info("Training weights by label level: %s", levels.describe()["training_weights"])
    dev, hold, cal_groups = split_holdout(table, cfg, G)
    cal_mode = str(cfg.get("calibration", {}).get("mode", "cross_fit")).lower()
    if cal_mode == "calibration_groups":
        cal_mode = "calibration_dates"
    if cal_mode == "calibration_dates" and not cal_groups:
        mode = str(cfg.get("split", {}).get("mode", "")).lower() or "(not set)"
        in_table = (table["classifier_split"].replace("", "unassigned").value_counts().to_dict()
                    if "classifier_split" in table.columns else "column missing")
        hint = []
        if mode != "matchup" and not cfg.get("calibration", {}).get("calibration_dates"):
            hint.append("split.mode is not 'matchup', so matchup calibration labels are ignored; "
                        "set split.mode: matchup or list calibration.calibration_dates")
        elif mode == "matchup":
            sel = cfg.get("data", {}).get("include_splits")
            if sel and "calibration" not in sel:
                hint.append(f"data.include_splits={sel} drops calibration scenes from the feature table")
            hint.append("no feature-table rows have classifier_split=calibration: check the generator log "
                        "for 'No eligible groups were assigned to calibration' (calibration_fraction, "
                        "buffer_days, encoder_train_policy, strata with < 3 groups, excluded-cluster drops), "
                        "that data.matchup_file is the split-annotated file, and the build_uq_feature_table "
                        "log for skipped calibration scenes")
        raise ValueError("calibration.mode=calibration_groups needs calibration groups. "
                         f"split.mode={mode}; classifier_split rows in feature table: {in_table}. "
                         + " ".join(hint) + ". Or use calibration.mode: cross_fit.")
    if recal and cal_mode != "calibration_dates":
        LOG.info("--recalibrate with calibration.mode=cross_fit: calibrating on the stored out-of-fold predictions "
                 "(development groups); the %d calibration groups are not used.", len(cal_groups))
    elif cal_mode != "calibration_dates" and cal_groups:
        LOG.warning("calibration.mode=cross_fit: %d calibration groups are used as development data.",
                    len(cal_groups))
    dev_fit = dev[~dev[G].isin(cal_groups)] if cal_mode == "calibration_dates" else dev
    dev_cal = dev[dev[G].isin(cal_groups)] if cal_mode == "calibration_dates" else None
    LOG.info("Rows: dev=%d (fit=%d), holdout=%d; groups dev=%d calibration=%d holdout=%d",
             len(dev), len(dev_fit), len(hold), dev[G].nunique(),
             len(cal_groups) if cal_mode == "calibration_dates" else 0, hold[G].nunique() if len(hold) else 0)

    if recal:
        F = load_fitted(src, cfg, models, names, table, G, C)
        model_paths, final_models, train_priors = F["model_paths"], F["final_models"], F["train_priors"]
        boot_paths, enc_final, feats = F["boot_paths"], F["enc_final"], F["feats"]
        oof, oof_T, oof_frame, prev_metrics = F["oof"], F["oof_T"], F["oof_frame"], F["metrics"]
        n_splits = int((cfg.get("cross_validation") or {}).get("n_splits", 5))
        if not (tdir / "oof_predictions.parquet").exists():
            shutil.copy2(src / "oof_predictions.parquet", tdir / "oof_predictions.parquet")
    else:
        prev_metrics = {}
        model_paths = {n: str(tdir / f"{n}.joblib") for n in models}
        # ---------------- grouped CV with fold-refit encoders ----------------
        # Independent pieces (fold encoders, then every fold x model fit, final fit and bootstrap member) run in
        # worker processes when n_workers > 1; draws and seeds are fixed beforehand, so results match a serial run.
        folds, n_splits = grouped_folds(dev_fit, cfg, G)
        folds = list(folds)
        oof = {n: np.zeros((len(dev_fit), C)) for n in names}
        oof_T = np.zeros((len(dev_fit), C))
        oof_frames = []
        for k, (tr, va) in enumerate(folds, 1):
            LOG.info("Fold %d/%d: %d train groups, %d validation groups", k, n_splits,
                     dev_fit.iloc[tr][G].nunique(), dev_fit.iloc[va][G].nunique())
        dates_fit = sorted(dev_fit[G].unique())
        LOG.info("Fitting %d fold encoders + final encoder (%d workers)", len(folds), n_workers)
        preps = cpu_map(_prepare_fold, [(factory, cfg, C, baselines, dev_fit.iloc[tr], dev_fit.iloc[va], G)
                                        for tr, va in folds] + [(factory, cfg, C, [], dev_fit, None, G)],
                        n_workers, threads)
        final_prep = preps.pop()
        for k, pr in enumerate(preps):
            check_targets(pr["T_tr"], pr["X_tr"], f"CV fold {k + 1} training targets")
        check_targets(final_prep["T_tr"], final_prep["X_tr"], "final training targets")
        feats = select_feature_columns(preps[0]["X_va"], cfg.get("features", {}))
        LOG.info("Using %d features", len(feats))
        for (tr, va), pr in zip(folds, preps):
            oof_T[va] = pr["T_va"]
            oof_frames.append(pr["X_va"].assign(_pos=va))
            for b in baselines:
                oof[b][va] = pr["base"][b]

        # final encoder + models, bootstrap ensembles (grouped by date): the same fit tasks as the CV folds
        enc_final = final_prep["enc"]
        X_fit_frame, T_fit = final_prep["X_tr"], final_prep["T_tr"]
        bs = cfg.get("bootstrap_ensemble", {})
        boot_draws = {}
        if bs.get("enabled", False):
            rng = np.random.default_rng(int(cfg.get("random_state", 42)))
            dates_arr = np.array(dates_fit)
            gvals = X_fit_frame[G].to_numpy()
            for name in bs.get("models", ["logistic_regression"]):
                if name not in models:
                    continue
                boot_draws[name] = []
                for b in range(int(bs.get("n_models", 10))):
                    draw = rng.choice(dates_arr, size=dates_arr.size, replace=True)
                    boot_draws[name].append(np.concatenate([np.where(gvals == d)[0] for d in draw]))
        par = threads if n_workers > 1 else None
        tasks, keys = [], []
        for k, pr in enumerate(preps):
            for n, m in models.items():
                tasks.append((m, pr["X_tr"], None, pr["T_tr"], feats, cfg, levels, pr["X_va"], C, None, False, par))
                keys.append(("oof", k, n))
        for n, m in models.items():
            tasks.append((m, X_fit_frame, None, T_fit, feats, cfg, levels, None, C, str(tdir / f"{n}.joblib"), True, par))
            keys.append(("final", None, n))
        for n, draws in boot_draws.items():
            for b, idx in enumerate(draws):
                tasks.append((models[n], X_fit_frame, idx, T_fit, feats, cfg, levels, None, C,
                              str(tdir / f"{n}_bootstrap_{b:03d}.joblib"), False, par))
                keys.append(("boot", b, n))
        LOG.info("Fitting %d classifier tasks (%d CV, %d final, %d bootstrap) with %d workers x %d threads",
                 len(tasks), sum(k[0] == "oof" for k in keys), len(models), sum(k[0] == "boot" for k in keys),
                 n_workers, threads)
        results = cpu_map(_fit_task, tasks, n_workers, threads)
        final_models, train_priors, boot_paths = {}, {}, {}
        for (kind, k, n), r in zip(keys, results):
            if kind == "oof":
                oof[n][folds[k][1]] = r
            elif kind == "final":
                final_models[n], train_priors[n] = r
            else:
                boot_paths.setdefault(n, []).append(r)

        oof_frame = pd.concat(oof_frames).sort_values("_pos").drop(columns="_pos")
    w_oof = oof_frame["pop_weight"].to_numpy()

    # ---------------- calibration ----------------
    calibrators, thresholds, metrics = {}, {}, {}
    if cal_mode == "calibration_dates":
        X_cal_frame = enc_final.transform(dev_cal, cfg.get("features", {}))
        Y_cal = calibration_targets(X_cal_frame, enc_final, cfg, C)
        w_cal = X_cal_frame["pop_weight"].to_numpy()
        P_cal = {n: full_proba(final_models[n], X_cal_frame[feats], C) for n in models}
        P_cal.update({b: baseline_proba(b, X_cal_frame, enc_final) for b in baselines})
        cal_frame = X_cal_frame
    else:
        Y_cal, w_cal, P_cal, cal_frame = oof_T, w_oof, oof, oof_frame

    # option C: label-noise transition matrix, estimated on all calibration rows
    ccfg = cfg.get("calibration", {}) or {}
    nc_cfg = ccfg.get("noise_correction") or {}
    noise_T, noise_info = None, None
    if nc_cfg.get("enabled", False):
        if str(ccfg.get("target", "training_target")).lower() != "reference":
            raise ValueError("calibration.noise_correction needs calibration.target: reference (the noise "
                             "model describes the primary reference labels, not soft training targets).")
        cons = cal_frame["cons_ref_label"].to_numpy() if "cons_ref_label" in cal_frame.columns else None
        noise_T, noise_info = resolve_transition(nc_cfg, cal_frame["ref_label"].to_numpy(), cons, w_cal, C)
        LOG.info("Noise correction: transition P(primary | true) = %s (%s)",
                 np.round(noise_T, 3).tolist(), noise_info["source"])

    # option A: calibration label level
    cal_level = str(ccfg.get("label_level", "primary")).lower()
    cal_all = (cal_frame, w_cal, P_cal)            # before label-level filtering (threshold_label_level)
    keep = calibration_rows(cal_frame, levels, cal_level)
    if noise_T is not None and cal_level != "primary":
        LOG.warning("noise_correction with label_level=%s: the transition matrix describes primary labels "
                    "but calibration uses consensus-filtered rows.", cal_level)
    if not keep.all():
        n_before = len(keep)
        cal_frame = cal_frame[keep]
        Y_cal, w_cal = Y_cal[keep], w_cal[keep]
        P_cal = {n: P[keep] for n, P in P_cal.items()}
        LOG.info("Calibration label level %s: %d of %d calibration rows (negatives limited to consensus)",
                 cal_level, int(keep.sum()), n_before)
    present = set(cal_frame["ref_label"].astype(int).unique())
    if len(present) < C:
        raise ValueError(f"Calibration rows at label_level={cal_level} contain classes {sorted(present)} only; "
                         "use label_level: primary or add calibration groups with consensus coverage.")

    thr_metric = ccfg.get("threshold_metric", "iou")
    # Per-model override, e.g. {hard_assignment: iou}: discrete-score baselines
    # cannot match prevalence (few distinct score levels).
    thr_overrides = {str(k): str(v) for k, v in (ccfg.get("threshold_metric_overrides") or {}).items()}
    unknown = sorted(set(thr_overrides) - set(names))
    if unknown:
        LOG.warning("threshold_metric_overrides: no such model(s) %s (available: %s)", unknown, list(names))
    threshold_metrics = {}
    thr_grid = threshold_grid(ccfg.get("threshold_grid"))
    LOG.info("Threshold grid: %d values in [%.2g, %.2g]", thr_grid.size, thr_grid.min(), thr_grid.max())
    sel_cfg = cfg.get("selective", {}) or {}
    selective = {}
    # Group-specific thresholds (e.g. per event or season), chosen on the
    # calibration rows of each group; groups without enough calibration
    # positives keep the pooled threshold. null = one pooled threshold.
    tg_cfg = ccfg.get("threshold_groups") or None
    thresholds_by_group, threshold_group_info = {}, {}
    # Rows the cutoffs are chosen on (the calibrator is always fit on the calibration rows):
    #   calibration (default) | holdout | calibration+holdout. Holdout-chosen cutoffs make the
    #   discrete holdout metrics (IoU / F1 / areas) optimistic; probabilistic metrics are unaffected.
    thr_rows = str(ccfg.get("threshold_rows", "calibration")).lower().replace(" ", "")
    if thr_rows not in ("calibration", "holdout", "calibration+holdout"):
        raise ValueError(f"calibration.threshold_rows={thr_rows!r}: use calibration | holdout | calibration+holdout")
    thr_level = str(ccfg.get("threshold_label_level") or cal_level).lower()
    if "holdout" in thr_rows and hold.empty:
        raise ValueError("calibration.threshold_rows uses holdout rows but there are no holdout scenes.")
    X_ho = enc_final.transform(hold, cfg.get("features", {})) if not hold.empty else None
    P_ho_raw = {}

    def holdout_proba(n):
        if n not in P_ho_raw:
            P_ho_raw[n] = (full_proba(final_models[n], X_ho[feats], C) if n in models
                           else baseline_proba(n, X_ho, enc_final))
        return P_ho_raw[n]

    def threshold_rows(n):
        """(P, ref, w, group keys, dates) of the cutoff-selection rows for model n."""
        parts = []
        if "calibration" in thr_rows:
            fr, ww, PP = (cal_frame, w_cal, calibrators[n].transform(P_cal[n])) if thr_level == cal_level else \
                (cal_all[0], cal_all[1], calibrators[n].transform(cal_all[2][n]))
            if thr_level != cal_level:
                mk = calibration_rows(fr, levels, thr_level)
                fr, ww, PP = fr[mk], ww[mk], PP[mk]
            parts.append((fr, ww, PP))
        if "holdout" in thr_rows:
            mk = calibration_rows(X_ho, levels, thr_level)
            parts.append((X_ho[mk], X_ho["pop_weight"].to_numpy()[mk], calibrators[n].transform(holdout_proba(n))[mk]))
        Pt = np.concatenate([p[2] for p in parts])
        rt = np.concatenate([p[0]["ref_label"].to_numpy() for p in parts]).astype(int)
        wt = np.concatenate([p[1] for p in parts])
        kt = np.concatenate([frame_group_keys(p[0], tg_cfg) for p in parts]) if tg_cfg else None
        dt = np.concatenate([p[0]["date"].astype(str).to_numpy() for p in parts])
        return Pt, rt, wt, kt, dt

    thr_fixed = parse_threshold_overrides(ccfg.get("threshold_overrides"), names, tg_cfg)
    threshold_source = {}
    if thr_rows != "calibration" or thr_level != cal_level:
        LOG.info("Cutoffs chosen on %s rows at label level %s (calibrator: calibration rows, %s)",
                 thr_rows, thr_level, cal_level)

    def row_thresholds(frame, n):
        """Per-row decision threshold (group threshold, else pooled)."""
        if not thresholds_by_group.get(n):
            return thresholds.get(n)
        keys = frame_group_keys(frame, tg_cfg)
        return np.array([thresholds_by_group[n].get(k, thresholds[n]) for k in keys], dtype=float)
    for n in names:
        calibrators[n] = fit_calibrator(n, P_cal[n], Y_cal, w_cal, train_priors.get(n), cfg, noise_T)
        LOG.info("Calibrator %s: %s", n, {k: v for k, v in calibrators[n].describe().items()
                                          if k in ("method", "temperature", "platt_a", "platt_b")})
        Pc = calibrators[n].transform(P_cal[n])
        ref_cal = cal_frame["ref_label"].to_numpy()
        Pt, rt, wt, kt, dt = threshold_rows(n)
        m_n = threshold_metrics[n] = thr_overrides.get(n, thr_metric)
        if C == 2:
            thresholds[n], _ = select_threshold(Pt[:, 1], rt, wt, m_n, grid=thr_grid)
        else:
            thresholds[n], _ = select_threshold_multiclass(Pt, rt, wt, m_n, grid=thr_grid)
        threshold_source[n] = thr_rows
        LOG.info("Threshold %s: %.4g (%s, %s rows)", n, thresholds[n], m_n, thr_rows)
        if thresholds[n] <= thr_grid.min() * (1 + 1e-9):
            LOG.warning("Threshold %s is at the grid floor (%.2g): the optimum may lie lower. Set "
                        "calibration.threshold_grid: {scale: log, min: <smaller>} (e.g. prevalence / 10).",
                        n, thr_grid.min())
        if tg_cfg:
            thresholds_by_group[n], threshold_group_info[n] = select_threshold_by_group(
                Pt, rt, wt, kt, m_n, thr_grid, thresholds[n], tg_cfg, dates=dt)
            for g, gi in threshold_group_info[n].items():
                LOG.info("Threshold %s [%s]: %.4g (%s; positive weight %.0f, %s dates)", n, g,
                         gi["threshold"], gi["source"], gi["positive_weight"], gi["n_dates"])
        if n in thr_fixed:
            fx = thr_fixed[n]
            if fx["pooled"] is not None:
                thresholds[n] = fx["pooled"]
            # an override is the model's full cutoff specification: groups not listed use the pooled cutoff
            thresholds_by_group[n] = dict(fx["groups"])
            threshold_group_info[n] = {g: {"threshold": t, "source": "override"} for g, t in fx["groups"].items()}
            threshold_source[n] = "override"
            LOG.info("Threshold %s: override pooled=%s groups=%s", n, fx["pooled"], fx["groups"] or None)
        if sel_cfg.get("enabled", True):
            selective[n] = selective_rules(n, Pc, ref_cal, w_cal, cal_frame, thresholds.get(n),
                                           calibrators[n], final_models, boot_paths, feats, C,
                                           cal_mode, model_paths, sel_cfg)
        metrics[n] = {
            "cv_type": f"GroupKFold(n_splits={n_splits}) by {G}",
            "selective_calibration": selective.get(n),
            "calibration_mode": cal_mode,
            "calibration_label_level": cal_level,
            "calibrator": calibrators[n].describe(),
            "threshold": thresholds.get(n),
            "threshold_by_group": thresholds_by_group.get(n),
            "threshold_group_calibration": threshold_group_info.get(n),
            "threshold_grid": {"n": int(thr_grid.size), "min": float(thr_grid.min()), "max": float(thr_grid.max())},
            "threshold_source": threshold_source.get(n),
            "oof_uncalibrated": _summary_or_previous(
                lambda: summarize(oof[n], oof_frame, oof_T, C, 0.5),
                (prev_metrics.get(n) or {}).get("oof_uncalibrated"), f"{n} oof_uncalibrated"),
            "oof_calibrated": _summary_or_previous(
                lambda: summarize(calibrators[n].transform(oof[n]), oof_frame, oof_T, C, thresholds.get(n)),
                None, f"{n} oof_calibrated"),
        }

    # ---------------- holdout ----------------
    holdout_preds = None
    if not hold.empty:
        T_ho = calibration_targets(X_ho, enc_final, cfg, C)
        holdout_preds = X_ho[["pair_id", "date", "row", "col", "ref_label", "pop_weight"]
                         + [c for c in ("label_level", "cons_ref_label") if c in X_ho.columns]].copy()
        for n in names:
            members = None
            if n in models:
                P = holdout_proba(n)
                if n == "random_forest":
                    members = calibrators[n].transform_members(
                        forest_member_probabilities(final_models[n], X_ho[feats], C))
                elif n in boot_paths:
                    members = calibrators[n].transform_members(bootstrap_member_probabilities(
                        model_paths[n], X_ho[feats], boot_paths[n], C))
            else:
                P = holdout_proba(n)
            Pc = calibrators[n].transform(P)
            thr_ho = row_thresholds(X_ho, n)
            metrics[n]["holdout_calibrated"] = summarize(Pc, X_ho, T_ho, C, thr_ho, members)
            if thresholds_by_group.get(n):
                metrics[n]["holdout_calibrated_pooled_threshold"] = summarize(
                    Pc, X_ho, T_ho, C, thresholds.get(n))["hard_vs_reference"]
            if levels:
                km = calibration_rows(X_ho, levels, "consensus")
                if km.any() and len(set(X_ho.loc[km, "ref_label"].astype(int))) == C:
                    metrics[n]["holdout_calibrated_consensus_level"] = summarize(
                        Pc[km], X_ho[km], T_ho[km], C, _sub(thr_ho, km),
                        None if members is None else members[:, km])
            metrics[n]["holdout_by_date"] = {
                d: summarize(Pc[(X_ho["date"] == d).to_numpy()], g, T_ho[(X_ho["date"] == d).to_numpy()],
                             C, _sub(thr_ho, (X_ho["date"] == d).to_numpy()))["hard_vs_reference"]
                for d, g in X_ho.groupby("date")}
            for col in ("split_stratum", "encoder_split"):
                if col in X_ho.columns and X_ho[col].astype(str).ne("").any():
                    metrics[n][f"holdout_by_{col}"] = {
                        str(v): summarize(Pc[(X_ho[col] == v).to_numpy()], g, T_ho[(X_ho[col] == v).to_numpy()],
                                          C, _sub(thr_ho, (X_ho[col] == v).to_numpy()))["hard_vs_reference"]
                        for v, g in X_ho.groupby(col)}
            for c in range(C):
                holdout_preds[f"{n}_p{c}"] = Pc[:, c].astype(np.float32)

    # ---------------- save ----------------
    joblib.dump(enc_final, tdir / "context_encoder.joblib")
    joblib.dump(calibrators, tdir / "calibrators.joblib")
    oof_out = oof_frame[["pair_id", "date", "row", "col", "ref_label", "pop_weight"]
                         + [c for c in ("label_level", "cons_ref_label") if c in oof_frame.columns]].copy()
    for n in names:
        for c in range(C):
            oof_out[f"{n}_p{c}"] = oof[n][:, c].astype(np.float32)
        for c in range(C):
            oof_out[f"soft_target_p{c}"] = oof_T[:, c].astype(np.float32)
    if not recal:
        write_table(oof_out, tdir / "oof_predictions.parquet")
    if holdout_preds is not None:
        write_table(holdout_preds, tdir / "holdout_predictions.parquet")

    save_json(tdir / "training_summary.json", {
        "metadata": {
            "feature_columns": feats,
            "feature_signature": uq_feature_signature(cfg),
            "head_settings": manifest["head_settings"],
            "classes": cfg["target"]["classes"],
            "target": cfg["target"],
            "models": list(models),
            "baselines": baselines,
            "model_paths": model_paths,
            "recalibrated_from": str(src) if recal else None,
            "context_encoder_path": str(tdir / "context_encoder.joblib"),
            "calibrators_path": str(tdir / "calibrators.joblib"),
            "bootstrap_manifest": boot_paths,
            "thresholds": thresholds,
            "threshold_metrics": threshold_metrics,
            "threshold_groups": tg_cfg,
            "thresholds_by_group": thresholds_by_group,
            "threshold_group_calibration": threshold_group_info,
            "threshold_rows": thr_rows,
            "threshold_label_level": thr_level,
            "threshold_source": threshold_source,
            "threshold_overrides": {n: v for n, v in thr_fixed.items()} or None,
            "label_levels": levels.describe() if levels else None,
            "calibration_label_level": cal_level,
            "noise_correction": noise_info,
            "selective": selective,
            "effective_training_priors": train_priors,
            "development_dates": sorted(dev["date"].unique()),
            "group_column": G,
            "calibration_groups": sorted(cal_groups),
            "calibration_dates": sorted(dev_cal["date"].unique()) if dev_cal is not None else [],
            "development_groups": sorted(dev[G].unique()),
            "holdout_groups": sorted(hold[G].unique()) if len(hold) else [],
            "holdout_dates": sorted(hold["date"].unique()),
            "n_dev_rows": int(len(dev)),
            "n_holdout_rows": int(len(hold)),
        },
        "metrics": metrics,
    })
    LOG.info("Training complete. Outputs in %s", tdir)


def main():
    from sit_fuse.parallel_utils import add_parallel_args, setup_compute
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml_config", type=Path)
    ap.add_argument("--recalibrate", nargs="?", const="", default=None, metavar="SRC_TRAINING_DIR",
                    help="refit only calibrators / thresholds / selective cutoffs, reusing the fitted models "
                         "in SRC_TRAINING_DIR (default <output_dir>/training)")
    add_parallel_args(ap, shard=False, merge=False)
    a = ap.parse_args()
    cfg = load_yaml(a.yaml_config)
    run(cfg, *setup_compute(cfg, a.num_threads, a.workers), recalibrate_from=a.recalibrate)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
