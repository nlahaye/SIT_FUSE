"""
Derived cellular domoic acid: cDA predicted from the pDA and total Pseudo-nitzschia predictions.

The direct cDA stream (species cDA) trains its own classifier on the in-situ ratio pDA / PN. This module instead
combines the calibrated test-sample distributions of the pDA and Pseudo_nitzschia_total models of one UQ run, so the
cDA product is consistent with the two maps it is defined from:

    log10 cDA [pg/cell] = log10 pDA [ng/mL] + 6 - log10 PN [cells/L],      conditional on PN >= min_pn_cells

(the same definition and PN floor as the in-situ target, hab_insitu.add_derived_target). Within each bin the
concentration is log-uniform (as in exceedance_probability). The joint draw of (pDA, PN) uses a Gaussian copula on a
fixed scrambled-Sobol sample (n points per sample, deterministic):

  copula        rho = sin(pi tau_b / 2) from training-split in-situ pairs (log pDA, log PN; PN >= min_pn_cells,
                pDA detected), by season with an all-season fallback (hab_pn_combine.fit_rho)
  independence  rho = 0
  comonotonic   rho = 1 (pDA and PN quantiles at the same rank)

The cDA bin probabilities on the cDA edges get a 0.5-sample pseudo-count (spread evenly over bins) so no bin is 0.

Reference: the in-situ cDA of every test sample with both predictions (pDA and PN of the same sample_uid / sensor),
built with the cDA species spec of the run, so values, censored non-detects, labels and sample keys match the
direct cDA stream and variant_compare pairs the two.

Output, per method, a UQ-like directory next to uq.out_dir (default <uq.out_dir>_cda_<method>):
  evaluation/hab_uq_test_predictions_<cDA token>.csv      (same columns as the direct stream: p_<k>, ref_label, ...)
  evaluation/hab_uq_evaluation_<cDA token>.json           (score_block + rho table; error "no test matchups" when the
                                                            fold has no cDA reference samples, which pool skips)
so year_holdout pool and variant_compare work on it unchanged. Finished outputs newer than both inputs are skipped.

    python -m sit_fuse.pipelines.habs.uq.hab_cda_derived -y <hab yaml> [--methods copula,independence,comonotonic]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sit_fuse.pipelines.habs.uq.hab_pn_combine import _normal_pairs, _quantiles, fit_rho, rho_for, season_of
from sit_fuse.pipelines.habs.uq.hab_uq_common import _log_edges, exceedance_probability, species_spec

LOG = logging.getLogger(__name__)
METHODS = ("copula", "independence", "comonotonic")
PDA, PN, CDA = "pDA", "Pseudo_nitzschia_total", "cDA"
META = ("sample_uid", "sensor", "date", "Location_Code", "split_group", "weight", "source", "method", "fold",
        "day_offset", "hours_offset", "n_pixels", "match_fallback", "min_dist_km", "mean_dist_km")


def _load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _specs(uq: dict[str, Any]):
    sp = uq.get("species") or {}
    a, n = species_spec(PDA, sp.get(PDA)), species_spec(PN, sp.get(PN))
    c = species_spec(CDA, sp.get(CDA))
    d = dict(c.derived or {})
    d.update({"kind": "cellular_da", "pda": PDA, "pn": [PN]})     # PN = the total-PN reference value
    c = species_spec(CDA, {"derived": d, **{k: v for k, v in (sp.get(CDA) or {}).items() if k != "derived"}})
    return a, n, c


def _read_table(p: Path) -> pd.DataFrame | None:
    if p.exists():
        return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    return None


def _matchups(uq_dir: Path, token: str) -> pd.DataFrame | None:
    for p in (uq_dir / "models" / f"matchups_{token}.parquet", uq_dir / "models" / f"matchups_{token}.csv.gz"):
        if p.exists():
            return _read_table(p)
    return None


def reference_frame(pa: pd.DataFrame, pn: pd.DataFrame, cspec) -> pd.DataFrame:
    """Test samples with both predictions + their in-situ cDA (value, censored, ref_label, log10_value)."""
    from sit_fuse.pipelines.habs.uq.hab_insitu import species_frame
    keys = ["sample_uid", "sensor"]
    pa = pa.copy()
    pn = pn.copy()
    for d in (pa, pn):
        d["sample_uid"] = d["sample_uid"].astype(str)
        d["sensor"] = d["sensor"].astype(str)
    j = pa.merge(pn, on=keys, suffixes=("_a", "_n"))
    if j.empty:
        return j
    base = pd.DataFrame({PDA: j["value_a"].to_numpy(), PN: j["value_n"].to_numpy(), "_row": np.arange(len(j))})
    ref = species_frame(base, cspec)
    out = j.iloc[ref["_row"].to_numpy()].reset_index(drop=True)
    for c in ("value", "censored", "ref_class", "log10_value"):
        out[c] = ref[c].to_numpy()
    out["ref_label"] = out.pop("ref_class").astype(int)
    for c in META:
        if c not in keys and f"{c}_a" in out.columns:
            out[c] = out[f"{c}_a"]
    return out


def train_pairs(uq_dir: Path, aspec, nspec, cspec) -> pd.DataFrame | None:
    """Training-split in-situ (pDA, PN) pairs from the run's matchup tables (one row per sample)."""
    ma, mn = _matchups(uq_dir, aspec.fname_token), _matchups(uq_dir, nspec.fname_token)
    if ma is None or mn is None:
        return None
    cols = ["sample_uid", "split", "date", "value"]
    a = ma[[c for c in cols if c in ma]].drop_duplicates("sample_uid")
    n = mn[[c for c in cols if c in mn]].drop_duplicates("sample_uid")
    j = a.merge(n, on="sample_uid", suffixes=("_a", "_n"))
    j = j[(j["split_a"] == "train") & (j["split_n"] == "train")]
    j = j.assign(date=j["date_a"])
    pnmin = float((cspec.derived or {}).get("min_pn_cells", 1000.0))
    return j[(j["value_n"] >= pnmin)].reset_index(drop=True)


def derive_probs(Pa, Pn, aspec, nspec, cspec, rho, n: int = 256, chunk: int = 4000, seed: int = 0,
                 pseudo: float = 0.5) -> np.ndarray:
    """(N, C_cDA) probabilities of log10 pDA + 6 - log10 PN | PN >= min_pn_cells under a Gaussian copula."""
    from scipy.stats import norm
    Pa = np.asarray(Pa, float)
    Pn = np.asarray(Pn, float)
    Pa = Pa / np.clip(Pa.sum(1, keepdims=True), 1e-12, None)
    Pn = Pn / np.clip(Pn.sum(1, keepdims=True), 1e-12, None)
    N, C = Pa.shape[0], cspec.n_classes
    la = _log_edges(aspec.edges, aspec.detection_floor)
    ln = _log_edges(nspec.edges, nspec.detection_floor)
    lc = _log_edges(cspec.edges, cspec.detection_floor)
    pnmin = float((cspec.derived or {}).get("min_pn_cells", 1000.0))
    scale = np.log10(float((cspec.derived or {}).get("scale", 1e6)))
    # PN conditional on PN >= min_pn_cells: u -> F(t) + u (1 - F(t))
    Ft = 1.0 - exceedance_probability(Pn, nspec.edges, pnmin, nspec.detection_floor)
    Ft = np.clip(Ft, 0.0, 1.0 - 1e-9)
    z1, z2 = _normal_pairs(n, seed)
    r = np.broadcast_to(np.clip(np.asarray(rho, float), -0.999, 0.9999), (N,))
    u1 = np.clip(norm.cdf(z1), 1e-9, 1 - 1e-9)[None, :]
    out = np.empty((N, C))
    for a0 in range(0, N, chunk):
        b0 = min(a0 + chunk, N)
        rr = r[a0:b0, None]
        u2 = norm.cdf(rr * z1[None, :] + np.sqrt(1 - rr ** 2) * z2[None, :])
        u2 = Ft[a0:b0, None] + np.clip(u2, 1e-9, 1 - 1e-9) * (1.0 - Ft[a0:b0, None])
        qa = _quantiles(Pa[a0:b0], la, np.broadcast_to(u1, (b0 - a0, n)))
        qn = _quantiles(Pn[a0:b0], ln, np.clip(u2, 1e-9, 1 - 1e-9))
        qn = np.maximum(qn, np.log10(pnmin))
        k = np.clip(np.searchsorted(lc[1:-1], qa + scale - qn, side="right"), 0, C - 1)
        cnt = np.zeros((b0 - a0, C))
        np.add.at(cnt, (np.repeat(np.arange(b0 - a0), n), k.ravel()), 1.0)
        out[a0:b0] = (cnt + pseudo / C) / (n + pseudo)
    return out


def _pcols(df, suffix):
    cols = sorted((c for c in df.columns if c.startswith("p_") and c.endswith(suffix)
                   and c[2:len(c) - len(suffix)].isdigit()), key=lambda c: int(c[2:len(c) - len(suffix)]))
    return cols


def _fresh(out: Path, inputs) -> bool:
    if not out.exists():
        return False
    t = out.stat().st_mtime
    return all(not p.exists() or p.stat().st_mtime <= t for p in inputs)


def run(yml: dict[str, Any], methods=METHODS, n: int = 256, out_fmt: str | None = None, force: bool = False):
    uq = yml["uq"]
    uq_dir = Path(uq.get("out_dir") or os.path.join(yml["final_product_dir"], "uq"))
    aspec, nspec, cspec = _specs(uq)
    ev = uq_dir / "evaluation"
    fa = ev / f"hab_uq_test_predictions_{aspec.fname_token}.csv"
    fn = ev / f"hab_uq_test_predictions_{nspec.fname_token}.csv"
    out_fmt = out_fmt or (str(uq_dir).rstrip("/") + "_cda_{method}")
    tok = cspec.fname_token
    summary = {}
    missing = [str(p) for p in (fa, fn) if not p.exists()]
    for m in methods:
        od = Path(out_fmt.format(method=m)) / "evaluation"
        od.mkdir(parents=True, exist_ok=True)
        fp, fj = od / f"hab_uq_test_predictions_{tok}.csv", od / f"hab_uq_evaluation_{tok}.json"
        if missing:
            # a fold without pDA or PN test samples writes no predictions CSV (pool skips it via the JSON error)
            ej = [ev / f"hab_uq_evaluation_{t}.json" for t in (aspec.fname_token, nspec.fname_token)]
            empty = any(p.exists() and json.loads(p.read_text()).get("error") == "no test matchups" for p in ej)
            if not empty:
                raise FileNotFoundError(f"derived cDA needs the pDA and Pseudo_nitzschia_total test predictions: "
                                        f"{missing} (run train,evaluate for both species first)")
            fj.write_text(json.dumps({"species": "cDA_derived", "method": m, "error": "no test matchups"}))
            fp.unlink(missing_ok=True)
            summary[m] = {"n": 0}
            continue
        if not force and _fresh(fp, (fa, fn)) and _fresh(fj, (fa, fn)):
            LOG.info("%s: up to date", fp)
            summary[m] = {"skipped": True}
            continue
        ref = reference_frame(pd.read_csv(fa), pd.read_csv(fn), cspec)
        if ref.empty:
            fj.write_text(json.dumps({"species": "cDA_derived", "method": m, "error": "no test matchups"}))
            fp.unlink(missing_ok=True)
            summary[m] = {"n": 0}
            continue
        tp = train_pairs(uq_dir, aspec, nspec, cspec)
        rho_tab: dict[str, Any] = {"all": None}
        if m == "copula":
            if tp is not None and len(tp):
                det = tp[tp["value_a"] > 0]
                det = det.assign(la=np.log10(det["value_a"]), ln=np.log10(det["value_n"]))
                rho_tab = fit_rho(det, "la", "ln")
            if rho_tab.get("all") is None:
                LOG.warning("copula: < 30 detected training pairs to fit rho; using rho = 0 (independence)")
            rho = rho_for(ref["date"], rho_tab)
        else:
            rho = np.full(len(ref), 0.0 if m == "independence" else 1.0)
        P = derive_probs(ref[_pcols(ref, "_a")].to_numpy(), ref[_pcols(ref, "_n")].to_numpy(),
                         aspec, nspec, cspec, rho, n=n)
        keep = [c for c in ("sample_uid", "sensor", "date", "Location_Code", "split_group", "weight", "source",
                            "method", "fold", "day_offset", "hours_offset", "n_pixels", "match_fallback",
                            "min_dist_km", "mean_dist_km", "value", "log10_value", "censored", "ref_label")
                if c in ref.columns]
        tab = ref[keep].copy()
        if "weight" not in tab:
            tab["weight"] = 1.0
        for k in range(P.shape[1]):
            tab[f"p_{k}"] = P[:, k]
        tab["pred_label"] = P.argmax(1)
        for t in cspec.alert_thresholds or []:
            tab[f"p_exceed_{t:g}"] = exceedance_probability(P, cspec.edges, float(t), cspec.detection_floor)
        tab["pda_value"], tab["pn_value"] = ref["value_a"].to_numpy(), ref["value_n"].to_numpy()
        tab["rho"] = rho
        tab["derivation"] = m
        rep: dict[str, Any] = {"species": "cDA_derived", "method": m, "n_samples": int(len(tab)),
                               "rho": rho_tab if m == "copula" else float(rho[0]),
                               "inputs": {"pDA": str(fa), "Pseudo_nitzschia_total": str(fn)},
                               "n_train_pairs": None if tp is None else int(len(tp)), "copula_points": n}
        try:
            from sit_fuse.pipelines.habs.uq.hab_uq_evaluate import score_block
            if tp is not None and len(tp):
                pr = reference_frame(
                    tp.rename(columns={"value_a": "value"})[["sample_uid", "value"]].assign(sensor="_"),
                    tp.rename(columns={"value_n": "value"})[["sample_uid", "value"]].assign(sensor="_"), cspec)
                pi = np.bincount(pr["ref_label"], minlength=cspec.n_classes)[:cspec.n_classes].astype(float)
                pi = (pi + 1.0 / cspec.n_classes) / (pi.sum() + 1.0)
            else:
                pi = np.full(cspec.n_classes, 1.0 / cspec.n_classes)
            rep["train_climatology"] = pi.tolist()
            rep["overall"] = score_block(P, tab, cspec, pi)
            rep["by_sensor"] = {str(s): score_block(P[ix], tab.iloc[ix], cspec, pi)
                                for s, ix in tab.groupby("sensor").indices.items() if len(ix) >= 5}
        except Exception as e:                                   # scoring is a summary; the CSV is the product
            LOG.warning("score_block failed (%s); predictions written without the score summary", e)
            rep["score_error"] = str(e)
        tab.to_csv(str(fp) + ".tmp", index=False)
        Path(str(fp) + ".tmp").replace(fp)
        fj.write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        summary[m] = {"n": int(len(tab)), "out": str(fp)}
        LOG.info("cDA derived (%s): %d samples -> %s", m, len(tab), fp)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", required=True, help="HAB yaml of a finished UQ run (pDA + total PN evaluated)")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--n", type=int, default=256, help="copula points per sample")
    ap.add_argument("--out", default=None, help="output UQ dir pattern with {method} (default <uq.out_dir>_cda_{method})")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = run(_load_yaml(a.yaml), [m for m in a.methods.split(",") if m], a.n, a.out, a.force)
    print(json.dumps(s, default=str))


if __name__ == "__main__":
    main()
