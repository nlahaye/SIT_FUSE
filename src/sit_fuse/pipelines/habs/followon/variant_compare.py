"""Paired comparison of HAB UQ variants on shared test samples.

Reads <uq.out_dir>/evaluation/hab_uq_test_predictions_<token>.csv of every variant, pairs rows on
(pair_key, sensor) (or pair_key only with --pool-sensors: per-sample mean probabilities), and
scores each variant and its difference from the baseline with a block bootstrap over split_group.

Pairing (--pair-on): sample_uid hashes the row position after the in-situ date/window filter, so runs
with different date windows (production 2023-2026 vs a pilot window) give the same sample different
uids. "content" (default) pairs on (source, method, Location_Code, date, value, k), k the occurrence
of that tuple; "uid" pairs on sample_uid. Pairwise overlaps are written to the json; an empty
intersection is reported per variant instead of failing in the bootstrap.

Weights (--weights): "baseline" (default) scores every variant with the baseline's sample weights on the
paired rows, so variants are weighted identically; "own" keeps each variant's weights.
Climatology (--climatology): adds variant clim_loyo, a leave-one-year-out label distribution from the
paired baseline rows: for a row in year Y, the weighted ref_label histogram of the other years at the same
Location_Code and season (>= --clim-min samples), else the same season, else all other years; one
pseudo-sample spread over the bins.

Scores (sample weights from the 'weight' column when present)
  rps                  ranked probability score
  rpss_vs_baseline     1 - RPS_variant / RPS_baseline
  nll                  -log p(observed bin)
  brier_ge<k>, auc_ge<k>   exceedance P(bin >= k), k = 1..C-1
  rate_ge<k>, mean_p_ge<k> observed rate and mean forecast probability (calibration in the large)
Strata: overall, year, season, sensor (and Location_Code with --by-site).
Also: test-sample counts per variant and, when models/matchups_<token>.parquet exists, matchup
row counts and median match distance per sensor.

  python -m sit_fuse.pipelines.habs.followon.variant_compare \
      --variant baseline=/mnt/.../uq_full_2023_2026_ifcb --variant anc_all=/mnt/.../followon/ancillary/anc_all/uq \
      --baseline baseline --token pseudo_nitzschia_seriata_bloom --out /mnt/.../followon/ancillary/compare
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)


CONTENT_KEY = ("source", "method", "Location_Code", "date", "value")


def add_pair_key(df: pd.DataFrame, how: str = "content") -> pd.DataFrame:
    """pair_key: sample_uid ('uid') or a window-independent content key ('content')."""
    if how == "uid" or df.empty:
        df["pair_key"] = df["sample_uid"]
        return df
    cols = [c for c in CONTENT_KEY if c in df.columns]
    if "Location_Code" not in cols or "date" not in cols:
        raise ValueError(f"content pairing needs Location_Code and date; have {list(df.columns)}")
    k = pd.DataFrame({c: df[c] for c in cols})
    k["date"] = pd.to_datetime(k["date"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    if "value" in k:
        k["value"] = pd.to_numeric(k["value"], errors="coerce").round(6)
    k = k.astype(str)
    base = k.agg("|".join, axis=1)
    # occurrence index among identical tuples, counted once per sample (rows repeat per sensor)
    first = df.assign(_b=base).drop_duplicates("sample_uid").sort_values(["_b", "sample_uid"])
    occ = first.groupby("_b").cumcount().astype(str)
    uid2key = pd.Series((first["_b"] + "|" + occ).to_numpy(), index=first["sample_uid"].to_numpy())
    df["pair_key"] = df["sample_uid"].map(uid2key)
    return df


def load_predictions(uq_dir: str, token: str, pair_on: str = "content") -> pd.DataFrame:
    p = Path(uq_dir) / "evaluation" / f"hab_uq_test_predictions_{token}.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_csv(p)
    df["sample_uid"] = df["sample_uid"].astype(str)
    return add_pair_key(df, pair_on)


def prob_cols(df: pd.DataFrame) -> list[str]:
    cols = sorted((c for c in df.columns if c.startswith("p_") and c[2:].isdigit()), key=lambda c: int(c[2:]))
    if not cols:
        raise ValueError("no p_<k> columns")
    return cols


def pool_sensors(df: pd.DataFrame) -> pd.DataFrame:
    pc = prob_cols(df)
    meta = df.groupby("pair_key").first().drop(columns=pc)
    P = df.groupby("pair_key")[pc].mean()
    out = meta.join(P).reset_index()
    out["sensor"] = "pooled"
    return out


def align(frames: dict[str, pd.DataFrame], keys=("pair_key", "sensor")) -> dict[str, pd.DataFrame]:
    idx = None
    for df in frames.values():
        k = pd.MultiIndex.from_frame(df[list(keys)].astype(str))
        idx = k if idx is None else idx.intersection(k)
    out = {}
    for n, df in frames.items():
        d = df.set_index(pd.MultiIndex.from_frame(df[list(keys)].astype(str)))
        d = d[~d.index.duplicated()].loc[idx]
        out[n] = d.reset_index(drop=True)
    return out


def rps(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """RPS normalized by C-1 (as hab_uq_common.ranked_probability_score)."""
    C = P.shape[1]
    Ocdf = (np.arange(C)[None, :] >= y[:, None]).astype(float)
    return np.sum((np.cumsum(P, 1)[:, :-1] - Ocdf[:, :-1]) ** 2, 1) / max(C - 1, 1)


def auc(score: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    w = np.ones_like(score) if w is None else w
    order = np.argsort(score, kind="mergesort")
    s, yy, ww = score[order], y[order], w[order]
    # weighted Mann-Whitney with ties
    uniq, inv = np.unique(s, return_inverse=True)
    wp = np.bincount(inv, weights=ww * (yy == 1), minlength=uniq.size)
    wn = np.bincount(inv, weights=ww * (yy == 0), minlength=uniq.size)
    cn = np.cumsum(wn) - wn
    return float(np.sum(wp * (cn + 0.5 * wn)) / (wp.sum() * wn.sum()))


def scores(P: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict[str, float]:
    C = P.shape[1]
    out = {"n": int(len(y)), "rps": float(np.average(rps(P, y), weights=w)),
           "nll": float(np.average(-np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)), weights=w))}
    for k in range(1, C):
        pe = P[:, k:].sum(1)
        ye = (y >= k).astype(int)
        out[f"brier_ge{k}"] = float(np.average((pe - ye) ** 2, weights=w))
        out[f"auc_ge{k}"] = auc(pe, ye, w)
        out[f"rate_ge{k}"] = float(np.average(ye, weights=w))
        out[f"mean_p_ge{k}"] = float(np.average(pe, weights=w))
    return out


def _arrays(df):
    pc = prob_cols(df)
    P = df[pc].to_numpy(float)
    P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    y = df["ref_label"].to_numpy().astype(int)
    w = df["weight"].to_numpy(float) if "weight" in df else np.ones(len(df))
    return P, y, w


def climatology_frame(base: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    """Leave-one-year-out site x season climatology on the paired baseline rows (see module doc)."""
    pc = prob_cols(base)
    K = len(pc)
    y = base["ref_label"].to_numpy().astype(int)
    w = base["weight"].to_numpy(float) if "weight" in base else np.ones(len(base))
    yr = pd.to_datetime(base["date"]).dt.year.to_numpy()
    season = base["season"].astype(str).to_numpy() if "season" in base else np.full(len(base), "all")
    site = base["Location_Code"].astype(str).to_numpy() if "Location_Code" in base else np.full(len(base), "all")
    P = np.zeros((len(base), K))

    def hist(m):
        return np.bincount(y[m], weights=w[m], minlength=K)[:K], int(m.sum())

    for Y in np.unique(yr):
        rows, other = yr == Y, yr != Y
        h_all, _ = hist(other)
        for s_ in np.unique(season[rows]):
            os_ = other & (season == s_)
            h_s, n_s = hist(os_)
            for l_ in np.unique(site[rows & (season == s_)]):
                ix = rows & (season == s_) & (site == l_)
                h_l, n_l = hist(os_ & (site == l_))
                h, n = (h_l, n_l) if n_l >= min_n else ((h_s, n_s) if n_s >= min_n else (h_all, int(other.sum())))
                p = h / h.sum() if h.sum() > 0 else np.full(K, 1.0 / K)
                P[ix] = (n * p + 1.0 / K) / (n + 1)          # one pseudo-sample spread over the bins
    out = base.copy()
    out[pc] = P
    return out


def paired_block(frames: dict[str, pd.DataFrame], base: str, n_boot: int, seed: int) -> list[dict]:
    arr = {n: _arrays(d) for n, d in frames.items()}
    groups = frames[base]["split_group"].astype(str).to_numpy() if "split_group" in frames[base] else \
        frames[base]["pair_key"].astype(str).to_numpy()
    codes, ug = pd.factorize(groups)
    if len(ug) == 0:
        return []
    members = [np.flatnonzero(codes == g) for g in range(len(ug))]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(n_boot)]
    pb = {n: scores(*a) for n, a in arr.items()}
    rows = []
    for n, a in arr.items():
        rec = {"variant": n, **pb[n]}
        rec["rpss_vs_baseline"] = 1 - pb[n]["rps"] / pb[base]["rps"] if pb[base]["rps"] > 0 else np.nan
        if n != base and n_boot > 0 and len(ug) > 3:
            keys = [k for k in pb[n] if k.startswith(("rps", "nll", "brier_ge", "auc_ge"))]
            dd = {k: [] for k in keys}
            Pb, yb, wb = arr[base]
            Pv, yv, wv = a
            for ix in draws:
                sv, sb = scores(Pv[ix], yv[ix], wv[ix]), scores(Pb[ix], yb[ix], wb[ix])
                for k in keys:
                    dd[k].append(sv[k] - sb[k])
            for k, v in dd.items():
                v = np.asarray(v, float)
                v = v[np.isfinite(v)]
                rec[f"d_{k}"] = pb[n][k] - pb[base][k]
                if v.size >= 10:
                    rec[f"d_{k}_lo95"], rec[f"d_{k}_hi95"] = np.quantile(v, [0.025, 0.975])
                    rec[f"d_{k}_p"] = float(min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0))))
        rec["n_groups"] = int(len(ug))
        rows.append(rec)
    return rows


def matchup_summary(uq_dir: str, token: str) -> pd.DataFrame | None:
    p = Path(uq_dir) / "models" / f"matchups_{token}.parquet"
    if not p.exists():
        return None
    try:
        df = pd.read_parquet(p, columns=None)
    except Exception as e:  # pragma: no cover
        LOG.warning("matchups %s: %s", p, e)
        return None
    agg = {"sample_uid": "nunique"}
    if "match_dist_km" in df:
        agg["match_dist_km"] = "median"
    out = df.groupby(["sensor", "split"]).agg(agg).rename(columns={"sample_uid": "n_samples"})
    out["n_rows"] = df.groupby(["sensor", "split"]).size()
    return out.reset_index()


def compare(variants: dict[str, str], baseline: str, token: str, out: str, n_boot: int = 500, seed: int = 0,
            pool: bool = False, by_site: bool = False, pair_on: str = "content", weights: str = "baseline",
            climatology: bool = False, clim_min: int = 10) -> pd.DataFrame:
    if baseline not in variants:
        raise ValueError(f"baseline {baseline!r} not among variants {list(variants)}")
    raw = {n: load_predictions(d, token, pair_on) for n, d in variants.items()}
    counts = {n: {"n_rows": len(d), "n_samples": int(d["sample_uid"].nunique()),
                  "sensors": sorted(d["sensor"].astype(str).unique().tolist()),
                  "date_range": [str(d["date"].min()), str(d["date"].max())] if len(d) else None}
              for n, d in raw.items()}
    bk = set(raw[baseline]["pair_key"])
    overlap = {n: {"shared_with_baseline": len(bk & set(d["pair_key"])),
                   "shared_uid_with_baseline": len(set(raw[baseline]["sample_uid"]) & set(d["sample_uid"]))}
               for n, d in raw.items()}
    if pool:
        raw = {n: pool_sensors(d) for n, d in raw.items()}
    al = align(raw, ("pair_key", "sensor"))
    base = al[baseline]
    if weights == "baseline" and "weight" in base:
        for n in al:
            al[n]["weight"] = base["weight"].to_numpy()
    if climatology and len(base):
        al["clim_loyo"] = climatology_frame(base, clim_min)
    os.makedirs(out, exist_ok=True)
    tag = token + ("_pooled" if pool else "")
    meta = {"variants": variants, "baseline": baseline, "pair_on": pair_on, "weights": weights,
            "climatology": bool(climatology), "counts": counts,
            "overlap": overlap, "n_paired": int(len(base))}
    if len(base) == 0:
        with open(Path(out) / f"variant_compare_{tag}.json", "w") as f:
            json.dump(meta, f, indent=1)
        raise RuntimeError(f"{token}: no test samples shared by all variants "
                           f"({'pooled' if pool else 'per sensor'}); per-variant counts/overlap: "
                           f"{json.dumps({n: {**counts[n], **overlap[n]} for n in counts})}")
    base["year"] = pd.to_datetime(base["date"]).dt.year.astype(str)
    strata = ["year", "season", "sensor"] + (["Location_Code"] if by_site else [])
    rows = [dict(stratum="overall", level="all", **r) for r in paired_block(al, baseline, n_boot, seed)]
    for col in strata:
        if col not in base:
            continue
        for lev, ix in base.groupby(col).indices.items():
            if len(ix) < 20:
                continue
            sub = {n: d.iloc[ix].reset_index(drop=True) for n, d in al.items()}
            rows += [dict(stratum=col, level=str(lev), **r)
                     for r in paired_block(sub, baseline, n_boot if col != "Location_Code" else 0, seed)]
    res = pd.DataFrame(rows)
    res.to_csv(Path(out) / f"variant_compare_{tag}.csv", index=False)
    mus = []
    for n, d in variants.items():
        m = matchup_summary(d, token)
        if m is not None:
            mus.append(m.assign(variant=n))
    if mus:
        pd.concat(mus).to_csv(Path(out) / f"variant_matchups_{token}.csv", index=False)
    with open(Path(out) / f"variant_compare_{tag}.json", "w") as f:
        json.dump(meta, f, indent=1)
    LOG.info("%s: %d paired rows; overall rps %s", token, len(base),
             res[res.stratum == "overall"].set_index("variant")["rps"].round(4).to_dict())
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", action="append", required=True, help="name=uq_out_dir")
    p.add_argument("--baseline", required=True)
    p.add_argument("--token", action="append", required=True, help="species fname token (repeatable)")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--pool-sensors", action="store_true")
    p.add_argument("--by-site", action="store_true")
    p.add_argument("--pair-on", choices=["content", "uid"], default="content")
    p.add_argument("--weights", choices=["baseline", "own"], default="baseline")
    p.add_argument("--climatology", action="store_true", help="add clim_loyo (leave-one-year-out site x season)")
    p.add_argument("--clim-min", type=int, default=10)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    v = dict(x.split("=", 1) for x in a.variant)
    failed = []
    for t in a.token:
        try:
            compare(v, a.baseline, t, a.out, a.n_boot, pool=a.pool_sensors, by_site=a.by_site, pair_on=a.pair_on,
                    weights=a.weights, climatology=a.climatology, clim_min=a.clim_min)
        except FileNotFoundError as e:
            LOG.warning("%s skipped: %s", t, e)
        except RuntimeError as e:
            LOG.error("%s", e)
            failed.append(t)
    if failed:
        raise SystemExit(f"no shared samples for {failed}")


if __name__ == "__main__":
    main()
