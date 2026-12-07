"""
Check that the <arm>_env variants of the encoder sweep actually used the environmental (anc_*) and standard-product
(phys_*) features, and how much the classifier relied on them.

Per arm x fold year x target (reads only finished outputs; anything missing is warned about and skipped):
  features   from <sw>/<arm>_{rep,env}_y<yr>/uq/models/hab_uq_<token>.joblib (feature_columns, uq_cfg.features)
             n_rep, n_env, n_anc, n_phys, env_minus_rep (columns only in env), groups requested in the YAML
  coverage   from matchups_<token>.parquet (or .csv.gz) next to the bundle, per anc_/phys_ column: non-missing
             fraction, fraction equal to the configured fill value (uq.ancillary.fill_values), n unique, std;
             summarised as the share of anc / phys columns that are informative (>= --min-valid valid, > 1 unique)
  reliance   share of the fitted model's importance on anc_/phys_ columns: impurity importances or |coef| of the
             estimators found inside bundle["fits"] (random forest / gradient boosting / logistic); n/a otherwise
  effect     pooled rep vs env test predictions (<sw>/pooled/<arm>_{rep,env}/uq/evaluation), rows matched on
             sample_uid + sensor and restricted to the fold's held-out year: mean / max |p_env - p_rep| and the
             share of identical rows (identical_frac 1.0 = the env fold produced the rep predictions exactly)
Writes <out>/env_feature_check.csv (one row per arm, year, target), env_feature_columns.csv (per column coverage)
and prints the verdict per arm: OK, MISSING (no anc/phys columns), EMPTY (columns present but all fill / constant),
UNUSED (present and valid, < --min-share of the importance) or IDENTICAL (predictions equal to rep).
rerun_jobs.txt lists the launcher job ids of the MISSING / EMPTY / IDENTICAL folds (for --only ... --force).

  python -m sit_fuse.pipelines.habs.followon.env_feature_check --sw {sw} --out {sw}/diagnostics/env_check \
      [--arms dbn_prod,phys,pca,conv_dbn,ijepa,byol,dbn_seed1,mae,rtdbn] [--years 2023,2025]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger("env_feature_check")
TOKENS = ["pseudo_nitzschia_seriata_bloom", "pseudo_nitzschia_delicatissima_bloom", "pseudo_nitzschia_total_bloom",
          "particulate_domoic_acid", "cellular_domoic_acid"]
ARMS = ["dbn_prod", "pca", "conv_dbn", "ijepa", "byol", "dbn_seed1", "mae", "rtdbn"]
ENV_PREFIX = ("anc_", "phys_")
SPECIES = dict(zip(TOKENS, ["Pseudo_nitzschia_seriata_group", "Pseudo_nitzschia_delicatissima_group",
                            "Pseudo_nitzschia_total", "pDA", "cDA"]))


def job_id(arm: str, yr: str, tok: str) -> str:
    """Launcher id of the UQ job that wrote <arm>_env_y<yr> / <token> (hab_followon_encoder_sweep_launch.yaml)."""
    sp = SPECIES.get(tok, tok)
    if arm in ("dbn_prod", "phys"):
        v = "phys" if arm == "phys" else "dbn_prod_env"
        return f"train_eval_ref.v{v}_yr{yr}_sp{sp}"
    return f"train_eval.arm{arm}_fsenv_yr{yr}_sp{sp}"


def _estimators(obj, depth=0, seen=None):
    """Fitted sklearn-like estimators with importances / coefficients inside nested containers."""
    seen = set() if seen is None else seen
    if obj is None or depth > 6 or id(obj) in seen:
        return
    seen.add(id(obj))
    if hasattr(obj, "feature_importances_") or hasattr(obj, "coef_"):
        yield obj
        return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _estimators(v, depth + 1, seen)
        return
    if isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _estimators(v, depth + 1, seen)
        return
    for att in ("steps", "estimators_", "calibrated_classifiers_", "estimator", "base_estimator", "model",
                "clf", "classifier", "final_estimator_", "best_estimator_", "models", "members"):
        if hasattr(obj, att):
            v = getattr(obj, att)
            if att == "steps":
                v = [s[1] for s in v]
            yield from _estimators(v, depth + 1, seen)


def importance_share(fits, cols: list[str]) -> dict:
    tot = np.zeros(len(cols))
    n = 0
    for e in _estimators(fits):
        if hasattr(e, "feature_importances_"):
            v = np.asarray(e.feature_importances_, float)
        else:
            v = np.abs(np.asarray(e.coef_, float))
            v = v.mean(0) if v.ndim > 1 else v
        if v.size != len(cols) or not np.isfinite(v).all() or v.sum() <= 0:
            continue
        tot += v / v.sum()
        n += 1
    if n == 0:
        return {"n_estimators": 0, "share_anc": np.nan, "share_phys": np.nan, "top_env": ""}
    tot /= n
    c = np.asarray(cols)
    anc, phys = np.char.startswith(c.astype(str), "anc_"), np.char.startswith(c.astype(str), "phys_")
    env_idx = np.where(anc | phys)[0]
    top = env_idx[np.argsort(-tot[env_idx])][:5]
    return {"n_estimators": n, "share_anc": float(tot[anc].sum()), "share_phys": float(tot[phys].sum()),
            "top_env": ";".join(f"{cols[i]}={tot[i]:.3f}" for i in top)}


def coverage(df: pd.DataFrame, cols: list[str], fill: dict | None, min_valid: float) -> pd.DataFrame:
    rows = []
    for c in cols:
        if c not in df:
            rows.append({"column": c, "present": False})
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        fv = None
        if fill:
            fv = fill.get(c, fill.get(c.replace("anc_", "", 1), fill.get("default")))
        valid = x.notna()
        is_fill = (x == fv) if fv is not None and np.isfinite(float(fv)) else pd.Series(False, index=x.index)
        good = valid & ~is_fill
        rows.append({"column": c, "present": True, "valid_frac": float(valid.mean()),
                     "fill_frac": float(is_fill.mean()), "good_frac": float(good.mean()),
                     "n_unique": int(x[good].nunique()), "std": float(x[good].std()) if good.any() else np.nan,
                     "informative": bool(good.mean() >= min_valid and x[good].nunique() > 1)})
    return pd.DataFrame(rows)


def _matchups(models: Path, tok: str) -> pd.DataFrame | None:
    for f in (models / f"matchups_{tok}.parquet", models / f"matchups_{tok}.csv.gz"):
        if f.exists():
            return pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
    return None


def prediction_effect(sw: Path, arm: str, tok: str, year: str | None = None) -> dict:
    rep_name = "phys" if arm == "phys" else f"{arm}_rep"
    env_name = "phys" if arm == "phys" else f"{arm}_env"
    if arm == "phys":
        return {}
    fr, fe = (sw / "pooled" / n / "uq" / "evaluation" / f"hab_uq_test_predictions_{tok}.csv"
              for n in (rep_name, env_name))
    if not (fr.exists() and fe.exists()):
        return {}
    r, e = pd.read_csv(fr), pd.read_csv(fe)
    pc = sorted((c for c in r.columns if c.startswith("p_") and c[2:].isdigit()), key=lambda c: int(c[2:]))
    m = r[["sample_uid", "sensor"] + pc].merge(e[["sample_uid", "sensor"] + pc], on=["sample_uid", "sensor"],
                                               suffixes=("_r", "_e"))
    if year is not None:          # rows scored by the fold that held out this year
        yc = "holdout_year" if "holdout_year" in r else "year"
        keep = r.set_index(["sample_uid", "sensor"])[yc].astype(str)
        m = m[m.set_index(["sample_uid", "sensor"]).index.map(keep.to_dict()).astype(str) == str(year)]
    if m.empty:
        return {"n_matched": 0}
    d = np.abs(m[[c + "_e" for c in pc]].to_numpy() - m[[c + "_r" for c in pc]].to_numpy()).max(1)
    return {"n_matched": int(len(m)), "mean_abs_dp": float(d.mean()), "max_abs_dp": float(d.max()),
            "identical_frac": float((d < 1e-9).mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ARMS + ["phys"]))
    ap.add_argument("--years", default="2023,2025")
    ap.add_argument("--tokens", default=",".join(TOKENS))
    ap.add_argument("--min-valid", type=float, default=0.5, help="good fraction for an informative column")
    ap.add_argument("--min-share", type=float, default=0.02, help="importance share below which env is UNUSED")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import joblib
    sw, out = Path(a.sw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, cov_rows = [], []
    for arm in [x for x in a.arms.split(",") if x]:
        for yr in [y for y in a.years.split(",") if y]:
            env_v = "phys" if arm == "phys" else f"{arm}_env"
            rep_v = None if arm == "phys" else f"{arm}_rep"
            for tok in [t for t in a.tokens.split(",") if t]:
                me = sw / f"{env_v}_y{yr}" / "uq" / "models"
                be = me / f"hab_uq_{tok}.joblib"
                if not be.exists():
                    LOG.warning("missing %s; skipped", be)
                    continue
                b = joblib.load(be)
                cols = list(b["feature_columns"])
                uq = b.get("uq_cfg") or {}
                rec = {"arm": arm, "year": yr, "token": tok, "variant": env_v,
                       "groups": ",".join(map(str, (uq.get("features") or {}).get("groups") or [])),
                       "n_env": len(cols), "n_anc": sum(c.startswith("anc_") for c in cols),
                       "n_phys": sum(c.startswith("phys_") for c in cols),
                       "ancillary_cfg": bool(uq.get("ancillary")), "model": b.get("model_name")}
                if rep_v:
                    br = sw / f"{rep_v}_y{yr}" / "uq" / "models" / f"hab_uq_{tok}.joblib"
                    if br.exists():
                        rc = list(joblib.load(br)["feature_columns"])
                        rec["n_rep"] = len(rc)
                        extra = [c for c in cols if c not in set(rc)]
                        rec["env_minus_rep"] = len(extra)
                        rec["env_minus_rep_non_env"] = sum(not c.startswith(ENV_PREFIX) for c in extra)
                envc = [c for c in cols if c.startswith(ENV_PREFIX)]
                mu = _matchups(me, tok)
                if mu is not None and envc:
                    fill = (uq.get("ancillary") or {}).get("fill_values")
                    cv = coverage(mu[mu["split"] == "train"] if "split" in mu else mu, envc, fill, a.min_valid)
                    cv.insert(0, "token", tok)
                    cv.insert(0, "year", yr)
                    cv.insert(0, "arm", arm)
                    cov_rows.append(cv)
                    rec["n_env_informative"] = int(cv.get("informative", pd.Series(dtype=bool)).fillna(False).sum())
                    rec["median_good_frac"] = float(cv["good_frac"].median()) if "good_frac" in cv else np.nan
                elif envc:
                    rec["n_env_informative"] = np.nan
                    LOG.warning("%s: no matchup cache next to the bundle; coverage not checked", me)
                rec.update(importance_share(b.get("fits"), cols))
                rec.update(prediction_effect(sw, arm, tok, yr))
                n_env = rec["n_anc"] + rec["n_phys"]
                if n_env == 0:
                    v = "MISSING"
                elif rec.get("n_env_informative") == 0:
                    v = "EMPTY"
                elif rec.get("identical_frac", 0) > 0.99:
                    v = "IDENTICAL"
                elif np.isfinite(rec.get("share_anc", np.nan)) and \
                        rec["share_anc"] + rec["share_phys"] < a.min_share:
                    v = "UNUSED"
                else:
                    v = "OK"
                rec["verdict"] = v
                rows.append(rec)
    if not rows:
        raise SystemExit("no bundles found")
    df = pd.DataFrame(rows)
    df["job_id"] = [job_id(r.arm, r.year, r.token) for r in df.itertuples()]
    df.to_csv(out / "env_feature_check.csv", index=False)
    bad = df[df["verdict"].isin(["MISSING", "EMPTY", "IDENTICAL"])]
    (out / "rerun_jobs.txt").write_text("".join(j + "\n" for j in bad["job_id"]))
    LOG.info("%d env folds to rerun -> %s", len(bad), out / "rerun_jobs.txt")
    if cov_rows:
        pd.concat(cov_rows, ignore_index=True).to_csv(out / "env_feature_columns.csv", index=False)
    cols = [c for c in ["arm", "year", "token", "n_rep", "n_env", "n_anc", "n_phys", "n_env_informative",
                        "share_anc", "share_phys", "mean_abs_dp", "identical_frac", "verdict"] if c in df]
    print(df[cols].to_string(index=False))
    print(df.groupby("arm")["verdict"].agg(lambda s: ",".join(sorted(set(s)))).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
