"""
Test-time prior update for pooled HAB UQ predictions (interannual base-rate shift).

The year-held-out heads are calibrated to the training years' class frequencies. When the base rate moves between
years (pDA >= class 1: 1.9 % of 2023 samples vs 30 % of 2025 samples) the class ranking within a year is still
informative (within-year AUC 0.55-0.69) but the pooled probabilities are not. This post-processor re-weights each
prediction by the class frequencies of recent in-situ samples that would have been available at the time
(label-shift / prior-update correction, Saerens et al. 2002), without retraining.

For each prediction row at date t:
  window   in-situ samples with date in [t - lag - window, t - lag)  (lag = reporting latency, default 7 days)
  n_c      class counts of those samples (ref_label; --soft: sum of ref_soft_c)
  m_c      mean predicted probability of the same samples (the model's own prior on the window)
  q_c      (n_c + k * m_c) / (N + k)       shrinkage toward the model with strength k (pseudo-samples)
  r_c      clip(q_c / m_c, 1 / r_max, r_max) ** alpha
  p'_c     p_c * r_c / sum_c p_c * r_c,  pred_label = argmax p'
  N = 0    row unchanged (flag prior_n = 0)
--scope site uses the same Location_Code first and falls back to all sites when that window has fewer than
--min-site samples. Persistence reference (--persistence): p' = q (recent observed frequencies, shrunk toward the
model mean on the window); rows with N = 0 keep the model probabilities.

Inputs  <pooled>/<variant>/uq/evaluation/hab_uq_test_predictions_<token>.csv  (year_holdout pool output)
Outputs <pooled>/<variant>_<suffix>/uq/evaluation/hab_uq_test_predictions_<token>.csv (same columns; the interval
        columns are copied unchanged and flagged stale), + prior_update_<token>.json and
        prior_prevalence_<token>.csv (observed vs predicted exceedance rate by year and month, before and after).
Skips outputs newer than their input unless --overwrite; missing variants / tokens are warned about and skipped.

  python -m sit_fuse.pipelines.habs.followon.prior_update --pooled {sw}/pooled --variant dbn_prod_rep \
      --lag 7 --window 60 --k 10 [--persistence] [--tokens particulate_domoic_acid,cellular_domoic_acid]
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger("prior_update")
EPS = 1e-9
STALE = ("log10_lo90", "log10_hi90", "log10_lo90_recal", "log10_hi90_recal")


def _pcols(df: pd.DataFrame) -> list[str]:
    return sorted((c for c in df.columns if c.startswith("p_") and c[2:].isdigit()), key=lambda c: int(c[2:]))


def _window_stats(day: np.ndarray, Y: np.ndarray, P: np.ndarray, t: int, lag: int, win: int):
    """Counts (C,), model mean (C,), N for samples with day in [t - lag - win, t - lag)."""
    m = (day >= t - lag - win) & (day < t - lag)
    n = int(m.sum())
    if n == 0:
        return None, None, 0
    return Y[m].sum(0), P[m].mean(0), n


def update(df: pd.DataFrame, lag: int = 7, window: int = 60, k: float = 10.0, alpha: float = 1.0,
           r_max: float = 20.0, soft: bool = False, scope: str = "region", min_site: int = 5,
           persistence: bool = False) -> pd.DataFrame:
    pc = _pcols(df)
    C = len(pc)
    out = df.copy()
    d = pd.to_datetime(out["date"])
    day_all = ((d - d.min()).dt.days).to_numpy()
    # one observation per in-situ sample (rows repeat per sensor); model prior = mean over that sample's rows
    g = out.assign(_day=day_all).groupby("sample_uid", sort=False)
    smp = g.agg(_day=("_day", "first"), ref_label=("ref_label", "first"),
                site=("Location_Code", "first"), **{c: (c, "mean") for c in pc})
    sc = [f"ref_soft_{c}" for c in range(C)]
    if soft and all(c in out.columns for c in sc):
        Ys = g[sc].first().to_numpy(float)
        Ys = Ys / np.maximum(Ys.sum(1, keepdims=True), EPS)
    else:
        Ys = np.eye(C)[np.clip(smp["ref_label"].to_numpy(int), 0, C - 1)]
    Ps = smp[pc].to_numpy(float)
    sday, ssite = smp["_day"].to_numpy(), smp["site"].astype(str).to_numpy()

    P = out[pc].to_numpy(float)
    newP = P.copy()
    n_used = np.zeros(len(out), int)
    used_scope = np.full(len(out), "none", dtype=object)
    site = out["Location_Code"].astype(str).to_numpy()
    cache: dict = {}
    for i in range(len(out)):
        t = int(day_all[i])
        key = (t, site[i]) if scope == "site" else (t, "")
        if key not in cache:
            res, sc_name = (None, None, 0), "none"
            if scope == "site":
                ms = ssite == site[i]
                res = _window_stats(sday[ms], Ys[ms], Ps[ms], t, lag, window)
                sc_name = "site"
                if res[2] < min_site:
                    res, sc_name = (None, None, 0), "none"
            if res[2] == 0:
                res = _window_stats(sday, Ys, Ps, t, lag, window)
                sc_name = "region" if res[2] else "none"
            cache[key] = (res, sc_name)
        (cnt, mod, n), sc_name = cache[key]
        if n == 0:
            continue
        q = (cnt + k * mod) / (n + k)
        if persistence:
            newP[i] = q / q.sum()
        else:
            r = np.clip(q / np.maximum(mod, EPS), 1.0 / r_max, r_max) ** alpha
            v = P[i] * r
            newP[i] = v / max(v.sum(), EPS)
        n_used[i], used_scope[i] = n, sc_name
    out[pc] = newP
    if "pred_label" in out.columns:
        out["pred_label_before"] = out["pred_label"]
    out["pred_label"] = newP.argmax(1)
    out["prior_n"], out["prior_scope"] = n_used, used_scope
    out["prior_adjusted"] = (n_used > 0).astype(int)
    for c in STALE:
        if c in out.columns:
            out[c + "_stale"] = 1
    return out


def prevalence_table(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Observed vs mean predicted P(class >= k), by year and by year-month, before / after the update."""
    pc = _pcols(before)
    rows = []
    for lab, df in (("before", before), ("after", after)):
        d = pd.to_datetime(df["date"])
        w = df["weight"].to_numpy(float) if "weight" in df else np.ones(len(df))
        P, y = df[pc].to_numpy(float), df["ref_label"].to_numpy(int)
        for per, key in (("year", d.dt.year.astype(str)), ("month", d.dt.strftime("%Y-%m"))):
            for kv, ix in df.groupby(key.to_numpy()).indices.items():
                for k in range(1, len(pc)):
                    ww = w[ix]
                    rows.append({"version": lab, "period": per, "key": kv, "k": k, "n": len(ix),
                                 "obs_rate_ge": float(np.average(y[ix] >= k, weights=ww)),
                                 "mean_p_ge": float(np.average(P[ix, k:].sum(1), weights=ww))})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pooled", required=True, help="{sw}/pooled")
    ap.add_argument("--variant", required=True, action="append", help="pooled variant name (repeatable)")
    ap.add_argument("--tokens", default="", help="comma list (default: every test-prediction CSV)")
    ap.add_argument("--lag", type=int, default=7, help="days between sampling and label availability")
    ap.add_argument("--window", type=int, default=60, help="window length, days")
    ap.add_argument("--k", type=float, default=10.0, help="shrinkage strength toward the model prior (samples)")
    ap.add_argument("--alpha", type=float, default=1.0, help="tempering of the prior ratio")
    ap.add_argument("--r-max", type=float, default=20.0)
    ap.add_argument("--soft", action="store_true", help="window counts from ref_soft_* instead of ref_label")
    ap.add_argument("--scope", choices=["region", "site"], default="region")
    ap.add_argument("--min-site", type=int, default=5)
    ap.add_argument("--persistence", action="store_true", help="write the persistence reference instead")
    ap.add_argument("--suffix", default=None, help="output variant suffix (default prior_l<lag>w<win>k<k>[_site])")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    kk = f"{a.k:g}".replace(".", "p")
    suffix = a.suffix or (("persist" if a.persistence else "prior") + f"_l{a.lag}w{a.window}k{kk}"
                          + ("_site" if a.scope == "site" else "") + ("_soft" if a.soft else ""))
    toks = [t for t in a.tokens.split(",") if t]
    n_written = 0
    for v in a.variant:
        src = Path(a.pooled) / v / "uq" / "evaluation"
        files = [src / f"hab_uq_test_predictions_{t}.csv" for t in toks] if toks else \
            [Path(p) for p in sorted(glob.glob(str(src / "hab_uq_test_predictions_*.csv")))]
        if not files:
            LOG.warning("%s: no test predictions in %s; skipped", v, src)
            continue
        dst = Path(a.pooled) / f"{v}_{suffix}" / "uq" / "evaluation"
        for f in files:
            if not f.exists():
                LOG.warning("%s: missing; skipped", f)
                continue
            tok = f.stem.replace("hab_uq_test_predictions_", "")
            o = dst / f.name
            if o.exists() and not a.overwrite and o.stat().st_mtime >= f.stat().st_mtime:
                LOG.info("%s exists; skipped", o)
                continue
            df = pd.read_csv(f)
            new = update(df, a.lag, a.window, a.k, a.alpha, a.r_max, a.soft, a.scope, a.min_site, a.persistence)
            dst.mkdir(parents=True, exist_ok=True)
            tmp = o.with_suffix(".tmp.csv")
            new.to_csv(tmp, index=False)
            os.replace(tmp, o)
            prevalence_table(df, new).to_csv(dst / f"prior_prevalence_{tok}.csv", index=False)
            meta = {"variant": v, "token": tok, "lag": a.lag, "window": a.window, "k": a.k, "alpha": a.alpha,
                    "r_max": a.r_max, "soft": a.soft, "scope": a.scope, "persistence": a.persistence,
                    "rows": int(len(new)), "rows_adjusted": int(new["prior_adjusted"].sum()),
                    "median_window_n": float(np.median(new.loc[new["prior_n"] > 0, "prior_n"]))
                    if new["prior_adjusted"].any() else 0.0,
                    "interval_columns": "copied unchanged (stale after the update)"}
            with open(dst / f"prior_update_{tok}.json", "w") as fh:
                json.dump(meta, fh, indent=1)
            n_written += 1
            LOG.info("%s -> %s (%d / %d rows adjusted)", f.name, dst, meta["rows_adjusted"], meta["rows"])
    LOG.info("%d files written", n_written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
