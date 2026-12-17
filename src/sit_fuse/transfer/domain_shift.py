"""
Source-vs-target shift of a transferred model's inputs and of its clustering-head outputs.

Inputs  (per used band; pixel samples from the source training stacks and the target stacks)
    smd          standardized mean difference  (mean_t - mean_s) / std_s   (source-std units, as the scaler sees it)
    ks           two-sample Kolmogorov-Smirnov statistic on the samples
    frac_out     fraction of target pixels outside the source [q_lo, q_hi] range (default 0.5 / 99.5 %)
Head outputs (joint_label and confidence bands written by export_head_outputs.py)
    js           Jensen-Shannon divergence (base 2, 0..1) of the joint-cluster occupancy
    unseen_frac  fraction of target pixels in clusters (almost) never used on the source (< min_src_frac)
    d_<band>     shift of the median of parent_maxprob / parent_entropy / joint_prob (confidence shift)
Strata (e.g. local hour, view zenith class) can be passed as a function file -> label; every statistic is then also
reported per stratum. Missing or unreadable files are skipped with a warning.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

LOG = logging.getLogger("sit_fuse.transfer")
CONF_BANDS = ("parent_maxprob", "parent_entropy", "joint_prob")


def _read(path, bands=None, fill=None):
    import rasterio
    with rasterio.open(path) as s:
        idx = [b + 1 for b in bands] if bands is not None else list(range(1, s.count + 1))
        a = s.read(idx).astype(np.float32)
        nd = s.nodata if fill is None else fill
        desc = [s.descriptions[i - 1] for i in idx]
    if nd is not None:
        a[a == nd] = np.nan
    return a, desc


def sample_pixels(files, channels, n_per_file=20000, fill=None, valid_min=None, valid_max=None, seed=0):
    """(N, len(channels)) pixel sample over files (rows with any invalid channel dropped)."""
    rng = np.random.default_rng(seed)
    out = []
    for f in files:
        try:
            a, _ = _read(f, channels, fill)
        except Exception as ex:  # noqa: BLE001
            LOG.warning("shift: cannot read %s: %s", f, ex)
            continue
        x = a.reshape(a.shape[0], -1).T
        ok = np.isfinite(x).all(1)
        if valid_min is not None:
            ok &= (x >= valid_min).all(1)
        if valid_max is not None:
            ok &= (x <= valid_max).all(1)
        x = x[ok]
        if len(x) > n_per_file:
            x = x[rng.choice(len(x), n_per_file, replace=False)]
        out.append(x)
    return np.concatenate(out) if out else np.zeros((0, len(channels)), np.float32)


def ks_stat(a, b) -> float:
    a, b = np.sort(a[np.isfinite(a)]), np.sort(b[np.isfinite(b)])
    if not len(a) or not len(b):
        return np.nan
    g = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b))))


def input_shift(src, tgt, names=None, q=(0.5, 99.5)) -> pd.DataFrame:
    """Per-column smd, ks, frac_out between source and target samples (N, C)."""
    rows = []
    for j in range(src.shape[1]):
        s, t = src[:, j], tgt[:, j]
        s, t = s[np.isfinite(s)], t[np.isfinite(t)]
        if not len(s) or not len(t):
            rows.append(dict(channel=names[j] if names else j, n_src=len(s), n_tgt=len(t)))
            continue
        sd = float(np.std(s)) or 1e-12
        lo, hi = np.percentile(s, q)
        rows.append(dict(channel=names[j] if names else j, n_src=len(s), n_tgt=len(t), mean_src=float(s.mean()),
                         mean_tgt=float(t.mean()), smd=float((t.mean() - s.mean()) / sd),
                         sd_ratio=float(np.std(t) / sd), ks=ks_stat(s, t),
                         frac_out=float(((t < lo) | (t > hi)).mean())))
    return pd.DataFrame(rows)


def js_divergence(p, q) -> float:
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / max(p.sum(), 1e-12), q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)

    def kl(a, b):
        k = a > 0
        return float(np.sum(a[k] * np.log2(a[k] / b[k])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def head_stats(files, max_pixels_per_file=200000, seed=0):
    """Joint-label counts and confidence-band samples from head-output rasters."""
    rng = np.random.default_rng(seed)
    counts: dict[int, int] = {}
    conf = {b: [] for b in CONF_BANDS}
    n_files = 0
    for f in files:
        try:
            a, desc = _read(f)
        except Exception as ex:  # noqa: BLE001
            LOG.warning("shift: cannot read head outputs %s: %s", f, ex)
            continue
        if "joint_label" not in desc:
            LOG.warning("shift: %s has no joint_label band (not an export_head_outputs.py file)", f)
            continue
        n_files += 1
        lab = a[desc.index("joint_label")].ravel()
        ok = np.isfinite(lab) & (lab >= 0)
        ii = np.flatnonzero(ok)
        if len(ii) > max_pixels_per_file:
            ii = rng.choice(ii, max_pixels_per_file, replace=False)
        u, c = np.unique(lab[ii].astype(np.int64), return_counts=True)
        for k, v in zip(u.tolist(), c.tolist()):
            counts[k] = counts.get(k, 0) + v
        for b in CONF_BANDS:
            if b in desc:
                conf[b].append(a[desc.index(b)].ravel()[ii])
    return dict(counts=counts, conf={b: np.concatenate(v) if v else np.zeros(0) for b, v in conf.items()},
                n_files=n_files)


def head_shift(src_stats, tgt_stats, min_src_frac=1e-4) -> dict:
    ks = sorted(set(src_stats["counts"]) | set(tgt_stats["counts"]))
    if not ks:
        return dict(js=np.nan, unseen_frac=np.nan, n_clusters_src=0, n_clusters_tgt=0)
    ps = np.array([src_stats["counts"].get(k, 0) for k in ks], float)
    pt = np.array([tgt_stats["counts"].get(k, 0) for k in ks], float)
    fs = ps / max(ps.sum(), 1)
    out = dict(js=js_divergence(ps, pt), unseen_frac=float(pt[fs < min_src_frac].sum() / max(pt.sum(), 1)),
               n_clusters_src=int((ps > 0).sum()), n_clusters_tgt=int((pt > 0).sum()),
               n_files_src=src_stats.get("n_files", 0), n_files_tgt=tgt_stats.get("n_files", 0))
    for b in CONF_BANDS:
        s, t = src_stats["conf"].get(b, np.zeros(0)), tgt_stats["conf"].get(b, np.zeros(0))
        s, t = s[np.isfinite(s)], t[np.isfinite(t)]
        if len(s) and len(t):
            out[f"d_{b}"] = float(np.median(t) - np.median(s))
            out[f"ks_{b}"] = ks_stat(s, t)
    return out


def shift_report(src_files, tgt_files, channels, names=None, src_heads=(), tgt_heads=(), strata=None,
                 n_per_file=20000, fill=None, valid_min=None, valid_max=None) -> dict:
    """Inputs + heads shift, pooled and per stratum ({stratum: report}); strata: callable(path) -> label."""
    def one(sf, tf, sh, th):
        s = sample_pixels(sf, channels, n_per_file, fill, valid_min, valid_max)
        t = sample_pixels(tf, channels, n_per_file, fill, valid_min, valid_max)
        inp = input_shift(s, t, names) if len(s) and len(t) else pd.DataFrame()
        hd = head_shift(head_stats(sh), head_stats(th)) if sh and th else {}
        return dict(inputs=inp.to_dict("records"), heads=hd,
                    max_abs_smd=float(inp.smd.abs().max()) if "smd" in inp else np.nan,
                    max_frac_out=float(inp.frac_out.max()) if "frac_out" in inp else np.nan,
                    n_src_files=len(sf), n_tgt_files=len(tf))
    rep = dict(pooled=one(list(src_files), list(tgt_files), list(src_heads), list(tgt_heads)), strata={})
    if strata is not None:
        lab_t = {f: strata(f) for f in list(tgt_files) + list(tgt_heads)}
        for k in sorted({v for v in lab_t.values() if v is not None}, key=str):
            tf = [f for f in tgt_files if lab_t.get(f) == k]
            th = [f for f in tgt_heads if lab_t.get(f) == k]
            if tf:
                rep["strata"][str(k)] = one(list(src_files), tf, list(src_heads), th)
    return rep


def shift_level(rep: dict, rules: dict | None = None) -> tuple[str, list[str]]:
    """'low' | 'moderate' | 'high' from the pooled report; reasons listed."""
    r = dict(smd_moderate=0.5, smd_high=1.0, frac_out_moderate=0.05, frac_out_high=0.2, js_moderate=0.1,
             js_high=0.3, unseen_moderate=0.02, unseen_high=0.1) | (rules or {})
    p = rep.get("pooled", rep)
    vals = dict(smd=p.get("max_abs_smd"), frac_out=p.get("max_frac_out"), js=(p.get("heads") or {}).get("js"),
                unseen=(p.get("heads") or {}).get("unseen_frac"))
    level, why = "low", []
    for k, v in vals.items():
        if v is None or not np.isfinite(v):
            continue
        if v >= r[f"{k}_high"]:
            level = "high"
            why.append(f"{k}={v:.3f} >= {r[f'{k}_high']}")
        elif v >= r[f"{k}_moderate"]:
            level = "moderate" if level == "low" else level
            why.append(f"{k}={v:.3f} >= {r[f'{k}_moderate']}")
    return level, why
