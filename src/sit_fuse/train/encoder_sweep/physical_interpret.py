"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Physical / geophysical interpretation of the smoke / fire encoder sweep (counterpart of the HAB follow-on
compare_env / composites analyses). Every arm is scored on the same pixels (geo_layers lattice) with the same
covariates; differences are paired and block-bootstrapped.

    sample       per arm x pipeline x model: calibrated probabilities, decision, uncertainty and cluster labels
                 at the lattice pixels (reuses evaluate_uq.load_scene and sf_uq_utils.read_head_outputs)
    stratify     ROC-AUC, PR-AUC, Brier, ECE (sf_uq_utils.reliability_table), IoU / F1 (hard_metrics), mean
                 predictive entropy per stratum of each geophysical layer (solar zenith, local solar hour, land /
                 water, HMS density, NO2 cloud fraction / column, distance to fire, FRP, distance to the reference
                 edge); paired differences vs the baseline arm with a block bootstrap. Stratum "all" = the overall
                 sweep comparison; skill.csv feeds run_ledger summary.
    composites   per arm: parent cluster -> geophysical signature (Mann-Whitney AUC vs the other clusters, BH q via
                 sit_fuse.xai.cluster_interpret.bh_adjust); share of clusters with |AUC - 0.5| >= 0.2 and q < 0.05,
                 correlation ratio (eta^2) / NMI of clusters with each layer, against a shuffled-label baseline
    conditional  does each representation add skill beyond the geophysics? HGB(physics) vs HGB(physics +
                 logit p_arm), cross-fitted with leave-one-split-group-out (observing days), delta log-loss /
                 Brier / AUC, paired bootstrap vs the baseline arm, grouped permutation importance
    summary      one markdown + CSV table per pipeline

Reference: --reference primary (default; ADP / FDCC, not treated as error-free) or consensus (pixels where >= 2
references agree), so conclusions can be checked against reference noise.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import pickle
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # train/: sf_uq_utils, evaluate_uq

from sf_uq_utils import hard_metrics, read_head_outputs, reliability_table  # noqa: E402
from sit_fuse.train.classifier_utils import load_json, load_yaml  # noqa: E402

LOG = logging.getLogger("physical_interpret")
KEY = ["pair_id", "row", "col"]
BOOT_METRICS = ("roc_auc", "pr_auc", "brier", "ece", "iou")
LOWER_BETTER = {"brier", "ece", "log_loss", "mean_entropy", "error_rate"}


# ----------------------------------------------------------------------------- io
def _arm_specs(specs):
    out = {}
    for s in specs or []:
        k, v = s.split("=", 1)
        out[k] = v
    return out


def read_layers(layer_dir):
    df = pd.read_parquet(Path(layer_dir) / "layers.parquet")
    meta = load_json(Path(layer_dir) / "layers_meta.json")
    return df, meta.get("columns", {})


def joined(layer_dir, samples, reference="primary"):
    """Layers + every arm's sample, inner-joined on (pair_id, row, col) with finite p in all arms."""
    L, cols = read_layers(layer_dir)
    ref = f"ref_{reference}"
    if ref not in L:
        raise KeyError(f"{ref} not in layers (available: {[c for c in L if c.startswith('ref_')]})")
    L = L[L[ref] >= 0].copy()
    L["y"] = (L[ref] >= 1).astype(int)
    for arm, path in samples.items():
        S = pd.read_parquet(path)
        S = S[KEY + ["p", "pred", "entropy", "parent", "joint"]].rename(
            columns={c: f"{c}__{arm}" for c in ("p", "pred", "entropy", "parent", "joint")})
        L = L.merge(S, on=KEY, how="inner")
        L = L[np.isfinite(L[f"p__{arm}"])]
    if L.empty:
        raise ValueError("no pixels shared by all arms")
    return L.reset_index(drop=True), cols


def block_ids(df, hours=3, tile_deg=1.0):
    """Bootstrap blocks: split group (observing day) x hour block x lat / lon tile."""
    t = pd.to_datetime(df["time"], utc=True, errors="coerce")
    hb = (t.dt.hour // max(int(hours), 1)).fillna(-1).astype(int).astype(str) if hours else "0"
    ti = np.floor(df["lat"].to_numpy() / tile_deg).astype(int).astype(str)
    tj = np.floor(df["lon"].to_numpy() / tile_deg).astype(int).astype(str)
    return pd.factorize(df["split_group"].astype(str) + "|" + hb + "|" + ti + "_" + tj)[0]


# ----------------------------------------------------------------------------- metrics
def binary_metrics(p, y, w, pred, ent):
    from sklearn.metrics import average_precision_score, roc_auc_score
    p, y, w = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7), np.asarray(y, int), np.asarray(w, float)
    o = {"n": int(np.count_nonzero(w > 0)), "n_pos": int(np.count_nonzero((y == 1) & (w > 0))),
         "prevalence": float(np.average(y, weights=w)) if w.sum() > 0 else np.nan}
    if w.sum() <= 0:
        return o
    two = 0 < o["n_pos"] < o["n"]
    o["roc_auc"] = float(roc_auc_score(y, p, sample_weight=w)) if two else np.nan
    o["pr_auc"] = float(average_precision_score(y, p, sample_weight=w)) if two else np.nan
    o["brier"] = float(np.average((p - y) ** 2, weights=w))
    o["log_loss"] = float(-np.average(y * np.log(p) + (1 - y) * np.log(1 - p), weights=w))
    keep = w > 0
    o["ece"] = reliability_table(p[keep], y[keep].astype(float), w[keep])[1] if keep.sum() > 15 else np.nan
    hm = hard_metrics((np.asarray(pred) >= 1).astype(int), y, w, 2)
    o.update({"iou": hm["class_1"]["iou"], "f1": hm["class_1"]["f1"], "precision": hm["class_1"]["precision"],
              "recall": hm["class_1"]["recall"],
              "error_rate": float(np.average((np.asarray(pred) >= 1).astype(int) != y, weights=w))})
    if ent is not None and np.isfinite(ent).any():
        o["mean_entropy"] = float(np.nansum(w * ent) / w[np.isfinite(ent)].sum())
    return o


def _date_strata(df, ranges):
    """{name: [start, end]} (inclusive UTC days) -> (name, mask) from the pixel time."""
    d = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
    for name, (lo, hi) in (ranges or {}).items():
        yield str(name), ((d >= pd.Timestamp(str(lo))) & (d <= pd.Timestamp(str(hi)))).to_numpy()


def strata(df, cols, spec, _all=True):
    """(layer, bin label, mask) per stratum; spec[layer] = {bins | quantiles | categorical, labels},
    {dates: {name: [start, end]}} (e.g. event from the scene day) or {cross: [layer_a, layer_b]} (every pair of
    bins of two other strata, e.g. event x water)."""
    if _all:
        yield "all", "all", np.ones(len(df), bool)
    for layer, s in (spec or {}).items():
        s = s or {}
        if s.get("dates"):
            for name, m in _date_strata(df, s["dates"]):
                yield layer, name, m
            continue
        if s.get("cross"):
            la, lb = s["cross"][:2]
            A = list(strata(df, cols, {la: spec.get(la)}, _all=False))
            B = list(strata(df, cols, {lb: spec.get(lb)}, _all=False))
            for _, na, ma in A:
                for _, nb, mb in B:
                    yield layer, f"{na}|{nb}", ma & mb
            continue
        if layer not in df:
            continue
        v = df[layer].to_numpy(float)
        if s.get("categorical") or (cols.get(layer) or {}).get("categorical"):
            labels = {float(k): str(n) for k, n in (s.get("labels") or {}).items()}
            for u in np.unique(v[np.isfinite(v)]):
                yield layer, labels.get(float(u), f"{u:g}"), v == u
        else:
            qs = s.get("quantiles")
            if qs is not None and np.isfinite(v).any():           # int (equal-count bins) or list of probabilities
                qs = np.linspace(0, 1, int(qs) + 1) if np.isscalar(qs) else np.asarray(qs, float)
                edges = np.nanquantile(v, qs)
            elif s.get("bins") is not None:
                edges = np.asarray(s["bins"], float)
            elif np.isfinite(v).any():
                edges = np.nanquantile(v, [0, .25, .5, .75, 1])
            else:
                edges = np.zeros(0)
            names = list(s.get("labels") or [])
            if len(names) != max(len(edges) - 1, 0) or len(np.unique(edges)) != len(edges):
                names = []                                         # tied quantiles: numeric bin names
            edges_u = np.unique(edges)
            for i, (a, b) in enumerate(zip(edges_u[:-1], edges_u[1:])):
                m = (v >= a) & ((v < b) | ((b == edges_u[-1]) & (v <= b)))
                yield layer, names[i] if names else f"[{a:g},{b:g})", m
        if np.isnan(v).any():
            yield layer, "missing", np.isnan(v)


_BOOT = {}                    # per-stratum arrays shared by the bootstrap threads


def bootstrap_metrics(p, y, w0, pred, g, D):
    """BOOT_METRICS of binary_metrics for every block-count draw in D (draws x blocks): p is sorted once, the additive
    metrics come from per-block sums, and roc_auc / pr_auc only need the cumulative weight at the positives' ties."""
    nd, G = D.shape
    o = {k: np.full(nd, np.nan) for k in BOOT_METRICS}
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y, w0, pos = np.asarray(y, int), np.asarray(w0, float), np.asarray(pred) >= 1

    def per_draw(v):
        return D @ np.bincount(g, weights=v, minlength=G)

    W, n, npos = per_draw(w0), per_draw((w0 > 0).astype(float)), per_draw(((w0 > 0) & (y == 1)).astype(float))
    ok = W > 0
    o["brier"][ok] = per_draw(w0 * (p - y) ** 2)[ok] / W[ok]
    tp, un = per_draw(w0 * ((y == 1) & pos)), per_draw(w0 * ((y == 1) | pos))
    hit = ok & (un > 0)
    o["iou"][hit] = tp[hit] / un[hit]

    order = np.argsort(p)
    p, y, w0, g = p[order], y[order], w0[order], g[order]
    ip = np.flatnonzero(y == 1)
    pu, inv = np.unique(p[ip], return_inverse=True)
    lo, hi = np.searchsorted(p, pu, "left"), np.searchsorted(p, pu, "right")
    for i in np.flatnonzero(ok):
        w = w0 * D[i].astype(float)[g]
        cw = np.concatenate([[0.0], np.cumsum(w)])
        tot = cw[-1]
        if 0 < npos[i] < n[i]:
            dp = np.bincount(inv, weights=w[ip], minlength=pu.size)          # positive weight per distinct p
            cp = np.concatenate([[0.0], np.cumsum(dp)])
            neg_below, neg_tie = cw[lo] - cp[:-1], (cw[hi] - cw[lo]) - dp
            o["roc_auc"][i] = (dp * (neg_below + 0.5 * neg_tie)).sum() / (cp[-1] * (tot - cp[-1]))
            above = tot - cw[lo]
            m = dp > 0
            o["pr_auc"][i] = (dp[m] * (cp[-1] - cp[:-1][m]) / above[m]).sum() / cp[-1]
        if n[i] > 15:                                                        # reliability_table's equal-weight bins
            e = np.searchsorted(cw[1:], np.linspace(0, tot, 16)[1:-1])
            e = np.concatenate([[0], e, [p.size]])
            cwp = np.concatenate([[0.0], np.cumsum(w * p)])
            cwy = np.concatenate([[0.0], np.cumsum(w[ip])])[np.searchsorted(ip, e)]
            o["ece"][i] = np.abs(np.diff(cwp[e]) - np.diff(cwy)).sum() / tot
    return o


def _arm_metrics(arm):
    B = _BOOT
    m = B["m"]
    p, pred, ent = (B["df"][f"{c}__{arm}"].to_numpy()[m] for c in ("p", "pred", "entropy"))
    y, w = B["y"][m], B["w"][m]
    return (binary_metrics(p, y, w, pred, ent),
            bootstrap_metrics(p, y, w, pred, B["groups"][m], B["draws"]) if B["draws"] is not None else {})


def _run_arms(arms, workers):
    """_arm_metrics per arm, in threads: numpy releases the GIL in the sorts / sums, the arrays are shared, and there
    is no fork (a fork after BLAS / OpenMP threads have started in this process can deadlock the children)."""
    if workers <= 1:
        return [_arm_metrics(arm) for arm in arms]
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(_arm_metrics, arms))


def cmd_stratify(a):
    samples = _arm_specs(a.sample)
    df, cols = joined(a.layers, samples, a.reference)
    if a.splits:
        df = df[df.classifier_split.isin(a.splits)].reset_index(drop=True)
    spec = load_yaml(a.strata).get("strata", {}) if a.strata else {}
    groups = block_ids(df, a.block_hours, a.tile_deg)
    G = groups.max() + 1
    rng = np.random.default_rng(a.seed)
    draws = [np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(a.bootstrap)]
    rows = []
    y, w0 = df["y"].to_numpy(), df["w"].to_numpy(float)
    workers = min(max(int(os.environ.get("STRATIFY_WORKERS", 4)), 1), len(samples))
    _BOOT.update(df=df, y=y, w=w0, groups=groups,
                 draws=np.stack(draws) if a.bootstrap and a.baseline in samples else None)
    parts = Path(a.out) / "_partial"                                          # finished strata, reused after a restart
    parts.mkdir(parents=True, exist_ok=True)
    src = [Path(a.layers) / "layers.parquet", *map(Path, samples.values())]
    key = json.dumps([[str(f), f.stat().st_mtime_ns, f.stat().st_size] for f in src]
                     + [list(samples), a.baseline, a.reference, a.splits, a.bootstrap, a.block_hours, a.tile_deg,
                        a.seed, spec], default=str)
    LOG.info("stratify: %d pixels, %d scenes, %d blocks, %d threads", len(df), df.pair_id.nunique(), G, workers)
    for layer, label, m in strata(df, cols, spec):
        if m.sum() < a.min_n:
            continue
        t0 = time.time()
        part = parts / (hashlib.md5(f"{key}|{layer}|{label}|{m.sum()}".encode()).hexdigest() + ".pkl")
        if part.exists():
            got = pickle.loads(part.read_bytes())
        else:
            _BOOT["m"] = m
            got = _run_arms(list(samples), workers if m.sum() > 20000 else 1)
            tmp = part.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(got))
            os.replace(tmp, part)
        res = {arm: x[0] for arm, x in zip(samples, got)}
        boots = {arm: x[1] for arm, x in zip(samples, got)}
        LOG.info("stratum %s / %s: %d pixels, %.0f s", layer, label, m.sum(), time.time() - t0)
        for arm, o in res.items():
            for k, v in o.items():
                if k in ("n", "n_pos"):
                    continue
                r = {"arm": arm, "arm_sensor": f"{arm}_{a.sensor}", "sensor": a.sensor, "product": a.product,
                     "reference": a.reference, "layer": layer, "bin": label, "n": o["n"], "n_pos": o["n_pos"],
                     "metric": k, "value": v}
                if a.baseline in res and arm != a.baseline and k in res[a.baseline]:
                    r["diff_vs_baseline"] = v - res[a.baseline][k]
                    if k in BOOT_METRICS and k in boots[arm]:
                        dd = np.asarray(boots[arm][k]) - np.asarray(boots[a.baseline][k])
                        dd = dd[np.isfinite(dd)]
                        if dd.size:
                            r["diff_lo"], r["diff_hi"] = np.quantile(dd, [0.05, 0.95])
                            r["p_worse"] = float(np.mean(dd > 0) if k in LOWER_BETTER else np.mean(dd < 0))
                rows.append(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "stratified_metrics.csv", index=False)
    R[R.layer == "all"].to_csv(out / "skill.csv", index=False)
    with open(out / "stratify_meta.json", "w") as fh:
        json.dump({"n_rows": len(df), "n_blocks": int(G), "n_scenes": int(df.pair_id.nunique()),
                   "split_groups": sorted(df.split_group.astype(str).unique()), "arms": list(samples),
                   "baseline": a.baseline, "bootstrap": a.bootstrap, "block_hours": a.block_hours,
                   "tile_deg": a.tile_deg}, fh, indent=1)
    shutil.rmtree(parts, ignore_errors=True)
    LOG.info("stratify: %d rows, %d blocks -> %s", len(df), G, out)


# ----------------------------------------------------------------------------- composites
def _eta2(v, lab):
    ok = np.isfinite(v)
    v, lab = v[ok], lab[ok]
    if v.size < 3 or v.var() == 0:
        return np.nan
    s = pd.Series(v).groupby(lab)
    return float((s.count() * (s.mean() - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum())


def _nmi(v, lab):
    from sklearn.metrics import normalized_mutual_info_score
    ok = np.isfinite(v)
    return float(normalized_mutual_info_score(v[ok].astype(int), lab[ok])) if ok.sum() > 2 else np.nan


def cmd_composites(a):
    from scipy.stats import mannwhitneyu
    from sit_fuse.xai.cluster_interpret import bh_adjust
    L, cols = read_layers(a.layers)
    S = pd.read_parquet(a.sample)
    df = L.merge(S[KEY + [a.label]], on=KEY, how="inner")
    df = df[np.isfinite(df[a.label])]
    lab = df[a.label].to_numpy().astype(int)
    rng = np.random.default_rng(a.seed)
    feats = [c for c, m in cols.items() if c in df and m.get("role") != "reference_derived"] + \
            [c for c, m in cols.items() if c in df and m.get("role") == "reference_derived"]
    counts = pd.Series(lab).value_counts()
    clusters = counts[counts >= a.min_n].index.to_numpy()
    rows, summ = [], []
    for f in feats:
        v = df[f].to_numpy(float)
        cat = (cols.get(f) or {}).get("categorical", False)
        assoc = _nmi(v, lab) if cat else _eta2(v, lab)
        null = [(_nmi if cat else _eta2)(v, rng.permutation(lab)) for _ in range(a.shuffles)]
        crow = []
        if not cat:
            for k in clusters:
                inn, out = v[(lab == k) & np.isfinite(v)], v[(lab != k) & np.isfinite(v)]
                if inn.size < a.min_n // 4 or out.size < a.min_n // 4:
                    continue
                if inn.size > a.max_test:
                    inn = rng.choice(inn, a.max_test, replace=False)
                if out.size > a.max_test:
                    out = rng.choice(out, a.max_test, replace=False)
                u, p = mannwhitneyu(inn, out, alternative="two-sided")
                crow.append({"arm": a.arm, "pipe": a.pipe, "layer": f, "cluster": int(k), "n": int(counts[k]),
                             "median_in": float(np.median(inn)), "median_out": float(np.median(out)),
                             "auc": float(u / (inn.size * out.size)), "p": float(p)})
            bh_adjust(crow, "p")
            rows += crow
        sig = [r for r in crow if abs(r["auc"] - 0.5) >= a.effect and r["q_bh"] < a.alpha]
        summ.append({"arm": a.arm, "pipe": a.pipe, "layer": f, "role": (cols.get(f) or {}).get("role"),
                     "categorical": cat, "association": assoc, "association_kind": "nmi" if cat else "eta2",
                     "shuffled_mean": float(np.nanmean(null)) if null else np.nan,
                     "shuffled_p95": float(np.nanquantile(null, 0.95)) if null else np.nan,
                     "n_clusters_tested": len(crow), "share_signature": (len(sig) / len(crow)) if crow else np.nan,
                     "coverage": float(np.isfinite(v).mean())})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"composites_{a.arm}.csv", index=False)
    pd.DataFrame(summ).to_csv(out / f"composites_summary_{a.arm}.csv", index=False)
    LOG.info("composites %s: %d clusters (n >= %d), %d layers", a.arm, len(clusters), a.min_n, len(feats))


# ----------------------------------------------------------------------------- conditional
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _folds(df, min_groups=2):
    g = df["split_group"].astype(str).to_numpy()
    if len(set(g)) >= min_groups:
        return g, "split_group"
    t = pd.to_datetime(df["time"], utc=True, errors="coerce")
    LOG.warning("one split group only: folds are 3-h blocks within the day (within-day leakage possible)")
    return (t.dt.hour // 3).astype(str).to_numpy(), "hour_block"


def _hgb(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0,
                                          early_stopping=False, random_state=seed)


def _crossfit(X, y, w, folds, seed, perm_cols=None, rng=None):
    P = np.full(len(y), np.nan)
    imp = {}
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        Xtr, Xte = X[tr].copy(), X[te].copy()
        dead = ~np.isfinite(Xtr).any(axis=0)          # layer missing on every training row (e.g. one-day FIRMS)
        Xtr[:, dead], Xte[:, dead] = 0.0, 0.0
        m = _hgb(seed).fit(Xtr, y[tr], sample_weight=w[tr])
        P[te] = m.predict_proba(Xte)[:, 1]
        if perm_cols:
            base = _ll(P[te], y[te], w[te])
            for name, idx in perm_cols.items():
                Xp = Xte.copy()
                Xp[:, idx] = Xp[rng.permutation(Xp.shape[0])][:, idx]
                imp.setdefault(name, []).append((_ll(m.predict_proba(Xp)[:, 1], y[te], w[te]) - base, w[te].sum()))
    return P, {k: float(np.average([d for d, _ in v], weights=[s for _, s in v])) for k, v in imp.items()}


def _ll(p, y, w):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.average(y * np.log(p) + (1 - y) * np.log(1 - p), weights=w))


def cmd_conditional(a):
    samples = _arm_specs(a.sample)
    df, cols = joined(a.layers, samples, a.reference)
    if a.splits:
        df = df[df.classifier_split.isin(a.splits)].reset_index(drop=True)
    phys = [c for c, m in cols.items() if c in df and m.get("role", "predictor") == "predictor"]
    phys = [c for c in phys if df[c].notna().mean() >= a.min_coverage]
    y, w = df["y"].to_numpy(), df["w"].to_numpy(float)
    folds, fold_kind = _folds(df)
    rng = np.random.default_rng(a.seed)
    Xp = df[phys].to_numpy(float)
    P_base, imp_base = _crossfit(Xp, y, w, folds, a.seed, {c: [i] for i, c in enumerate(phys)}, rng)
    preds = {"physics": P_base}
    imps = [{"model": "physics", "feature": k, "delta_log_loss": v} for k, v in imp_base.items()]
    for arm in samples:
        z = _logit(df[f"p__{arm}"].to_numpy())
        X = np.c_[Xp, z]
        perm = {c: [i] for i, c in enumerate(phys)}
        perm["representation"] = [X.shape[1] - 1]
        perm["physics_all"] = list(range(len(phys)))
        P, imp = _crossfit(X, y, w, folds, a.seed, perm, rng)
        preds[f"physics+{arm}"] = P
        preds[f"{arm}_only"] = df[f"p__{arm}"].to_numpy()
        imps += [{"model": f"physics+{arm}", "feature": k, "delta_log_loss": v} for k, v in imp.items()]
    ok = np.all([np.isfinite(v) for v in preds.values()], axis=0)
    groups = block_ids(df[ok], a.block_hours, a.tile_deg)
    G = groups.max() + 1
    draws = [np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(a.bootstrap)]

    def losses(p):
        p = np.clip(p[ok], 1e-7, 1 - 1e-7)
        yy = y[ok]
        return -(yy * np.log(p) + (1 - yy) * np.log(1 - p)), (p - yy) ** 2

    L = {k: losses(v) for k, v in preds.items()}
    ww = w[ok]
    rows = []
    for k, p in preds.items():
        o = binary_metrics(p[ok], y[ok], ww, (p[ok] >= 0.5).astype(int), None)
        r = {"model": k, "sensor": a.sensor, "product": a.product, "reference": a.reference, "n": o["n"],
             "roc_auc": o.get("roc_auc"), "pr_auc": o.get("pr_auc"), "log_loss": o["log_loss"], "brier": o["brier"],
             "folds": fold_kind, "n_folds": int(len(np.unique(folds))), "n_physics": len(phys)}
        comps = [("physics", "gain_over_physics")]
        if k.startswith("physics+") and k != f"physics+{a.baseline}" and f"physics+{a.baseline}" in L:
            comps.append((f"physics+{a.baseline}", "vs_baseline"))
        if k.startswith("physics+"):
            for ref, tag in comps:
                for j, met in enumerate(("log_loss", "brier")):
                    d = L[k][j] - L[ref][j]                         # < 0: better than the comparison model
                    r[f"{tag}_{met}"] = float(np.average(d, weights=ww))
                    bs = [np.average(d, weights=ww * dr[groups]) for dr in draws if (ww * dr[groups]).sum() > 0]
                    if bs:
                        r[f"{tag}_{met}_lo"], r[f"{tag}_{met}_hi"] = np.quantile(bs, [0.05, 0.95])
        rows.append(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "conditional_skill.csv", index=False)
    pd.DataFrame(imps).to_csv(out / "conditional_importance.csv", index=False)
    with open(out / "conditional_meta.json", "w") as fh:
        json.dump({"physics_features": phys, "folds": fold_kind, "n_rows": int(ok.sum()), "n_blocks": int(G),
                   "splits": a.splits, "arms": list(samples)}, fh, indent=1)
    LOG.info("conditional: %d rows, %d physics features, folds=%s", ok.sum(), len(phys), fold_kind)


# ----------------------------------------------------------------------------- sample
def cmd_sample(a):
    from evaluate_uq import load_scene
    cfg = load_yaml(a.uq)
    ev = cfg.get("evaluation", {}) or {}
    layer_dir = Path(ev.get("inference_dir_template", str(Path(cfg["output_dir"]) / "inference" / "{model}"))
                     .format(model=a.model))
    man = load_json(layer_dir / "inference_manifest.json")
    C = int(man.get("n_classes", len(cfg["target"]["classes"])))
    prefix = man.get("layer_prefix", a.model)
    L = pd.read_parquet(Path(a.layers) / "layers.parquet", columns=KEY)
    want = {k: g for k, g in L.groupby("pair_id")}
    parts = []
    for s in man["scenes"]:
        if s.get("skipped") or s["pair_id"] not in want:
            continue
        g = want[s["pair_id"]]
        r, c = g["row"].to_numpy(), g["col"].to_numpy()
        try:
            sc = load_scene(s, prefix, layer_dir, C, cfg, with_refs=False)
            bands, _, _ = read_head_outputs(s["head_outputs"])
        except Exception as e:                                        # noqa: BLE001
            LOG.warning("%s: %s", s["pair_id"], e)
            continue
        H, W = sc["P"].shape[:2]
        ok = (r < H) & (c < W)
        r, c = r[ok], c[ok]
        P = sc["P"][r, c]
        P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
        ent = sc["unc"].get("predictive_entropy")
        d = pd.DataFrame({"pair_id": s["pair_id"], "row": r, "col": c,
                          "p": P[:, a.positive_class:].sum(axis=1) if a.positive_class else P[:, 1],
                          "pred": sc["pred"][r, c], "entropy": ent[r, c] if ent is not None else np.nan,
                          "parent": bands["parent_label"][r, c], "child": bands["child_label"][r, c],
                          "joint": bands["joint_label"][r, c]})
        for u, arr in sc["unc"].items():
            d[f"unc_{u}"] = arr[r, c]
        for k in range(C):
            d[f"p_{k}"] = P[:, k]
        parts.append(d)
    if not parts:
        raise SystemExit(f"no lattice scenes in {layer_dir}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    LOG.info("sample %s: %d scenes -> %s", a.model, len(parts), out)


# ----------------------------------------------------------------------------- summary
def cmd_summary(a):
    d = Path(a.dir)
    lines = [f"# Physical interpretation: {a.title}", ""]
    st = d / "stratify" / "stratified_metrics.csv"
    if st.exists():
        S = pd.read_csv(st)
        al = S[(S.layer == "all") & S.metric.isin(["roc_auc", "pr_auc", "brier", "ece", "iou", "mean_entropy"])]
        t = al.pivot_table(index="arm", columns="metric", values="value")
        lines += ["## Overall (shared pixels)", "", t.round(4).to_markdown(), ""]
        dd = S[(S.layer != "all") & (S.metric == a.metric) & S.diff_vs_baseline.notna()]
        if not dd.empty:
            t2 = dd.pivot_table(index=["layer", "bin"], columns="arm", values="diff_vs_baseline")
            lines += [f"## {a.metric}: difference vs baseline by stratum", "", t2.round(4).to_markdown(), ""]
    comp = sorted(glob.glob(str(d / "composites" / "composites_summary_*.csv")))
    if comp:
        C = pd.concat([pd.read_csv(f) for f in comp], ignore_index=True)
        C["excess"] = C["association"] - C["shuffled_p95"]
        lines += ["## Cluster geophysical signatures (share of clusters with |AUC-0.5| >= 0.2, q < 0.05)", "",
                  C.pivot_table(index="layer", columns="arm", values="share_signature").round(3).to_markdown(), "",
                  "## Cluster-layer association (eta^2 / NMI) above the shuffled 95th percentile", "",
                  C.pivot_table(index="layer", columns="arm", values="excess").round(4).to_markdown(), ""]
    cs = d / "conditional" / "conditional_skill.csv"
    if cs.exists():
        lines += ["## Skill beyond geophysics (cross-fitted; negative = better)", "",
                  pd.read_csv(cs).round(5).to_markdown(index=False), ""]
    (d / "physical_summary.md").write_text("\n".join(lines))
    LOG.info("wrote %s", d / "physical_summary.md")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--uq", required=True)
    s.add_argument("--model", default="hist_gradient_boosting")
    s.add_argument("--layers", required=True, help="geo_layers output dir")
    s.add_argument("--positive-class", type=int, default=1, help="p = sum of class probabilities >= this")
    s.add_argument("--out", required=True)
    for name in ("stratify", "conditional"):
        q = sub.add_parser(name)
        q.add_argument("--layers", required=True)
        q.add_argument("--sample", action="append", required=True, help="arm=<sample parquet> (repeatable)")
        q.add_argument("--baseline", default="dbn_prod")
        q.add_argument("--reference", default="primary")
        q.add_argument("--sensor", default="")
        q.add_argument("--product", default="")
        q.add_argument("--bootstrap", type=int, default=200)
        q.add_argument("--block-hours", type=int, default=3)
        q.add_argument("--tile-deg", type=float, default=1.0)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--splits", nargs="*", default=None, help="classifier_split values kept (default: all)")
        q.add_argument("--out", required=True)
    st = sub.choices["stratify"]
    st.add_argument("--strata", help="YAML with a strata: {layer: {bins | quantiles | categorical, labels}} block")
    st.add_argument("--min-n", type=int, default=200)
    cd = sub.choices["conditional"]
    cd.add_argument("--min-coverage", type=float, default=0.2, help="drop physics layers missing more than this")
    c = sub.add_parser("composites")
    c.add_argument("--layers", required=True)
    c.add_argument("--sample", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--pipe", default="")
    c.add_argument("--label", default="parent", choices=["parent", "joint", "child"])
    c.add_argument("--min-n", type=int, default=200)
    c.add_argument("--max-test", type=int, default=5000)
    c.add_argument("--effect", type=float, default=0.2)
    c.add_argument("--alpha", type=float, default=0.05)
    c.add_argument("--shuffles", type=int, default=20)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    m = sub.add_parser("summary")
    m.add_argument("--dir", required=True)
    m.add_argument("--title", default="")
    m.add_argument("--metric", default="roc_auc")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    {"sample": cmd_sample, "stratify": cmd_stratify, "composites": cmd_composites, "conditional": cmd_conditional,
     "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
