"""
Point observations (ground networks, in-situ monitors) against probability rasters.

    label_points(df, rule)                 continuous point values -> tri-state labels (POS / NEG / UNKNOWN) from an
                                           OR-of-AND threshold rule; conflicting or unmatched rows -> UNKNOWN
    sample_rasters(products, points, ...)  per point, the product value at its location (center pixel or max / mean
                                           in a radius) from the product nearest in time within max_dt_min
    monotonic_skill(p, x, groups, ...)     does p rise with the observed quantity (e.g. AOD): Spearman / Kendall with a
                                           grouped-bootstrap interval, binned mean p per x bin, monotonicity violations
    point_skill_table(df, by, ...)         monotonic_skill + tri-state evaluate() per stratum

Point-vs-pixel caveat: a point is one location; the pixel (or radius) is an area. Use a radius comparable to the
point's representativeness and report n per bin. Validation only - nothing here feeds training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sit_fuse.matchups.footprint import NEG, POS, UNKNOWN

OPS = {">=": np.greater_equal, ">": np.greater, "<=": np.less_equal, "<": np.less, "==": np.equal}


def _clause(df, conds):
    m = np.ones(len(df), bool)
    for col, op, val in conds:
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(float) if col in df else np.full(len(df), np.nan)
        with np.errstate(invalid="ignore"):
            m &= np.isfinite(x) & OPS[op](x, float(val))
    return m


def _any(df, clauses):
    if not clauses:
        return np.zeros(len(df), bool)
    if clauses and isinstance(clauses[0][0], str):     # a single AND clause given flat
        clauses = [clauses]
    m = np.zeros(len(df), bool)
    for c in clauses:
        m |= _clause(df, c)
    return m


def label_points(df: pd.DataFrame, rule: dict) -> np.ndarray:
    """rule = {pos: [[[col, op, val], ...], ...], neg: [...]} (OR of AND clauses). Both or neither -> UNKNOWN."""
    pos, neg = _any(df, rule.get("pos")), _any(df, rule.get("neg"))
    lab = np.full(len(df), UNKNOWN, np.uint8)
    lab[pos & ~neg] = POS
    lab[neg & ~pos] = NEG
    return lab


def _pixel_m(src, lat):
    a, e = abs(src.transform.a), abs(src.transform.e)
    if src.crs is None or src.crs.is_geographic:
        return a * 111_320 * max(np.cos(np.radians(lat)), 0.05), e * 110_540
    return a, e


def sample_rasters(products: pd.DataFrame, points: pd.DataFrame, max_dt_min=30.0, radius_m=0.0, band=1, agg="max",
                   nodata_extra=()):
    """
    products: path, time (UTC). points: time, lat, lon (+ any columns). Returns points + p, dt_min, n_px, product.
    The product nearest in time within max_dt_min wins; points without a covering product keep p = NaN.
    agg: center | max | mean over finite pixels within radius_m (center when radius_m <= 0).
    """
    import rasterio
    from rasterio.warp import transform as warp
    pts = points.reset_index(drop=True).copy()
    pts["time"] = pd.to_datetime(pts.time, utc=True, format="mixed")
    out = dict(p=np.full(len(pts), np.nan), dt_min=np.full(len(pts), np.inf), n_px=np.zeros(len(pts), int),
               product=np.full(len(pts), "", object))
    if not len(pts) or not len(products):
        for k, v in out.items():
            pts[k] = v
        pts["dt_min"] = np.nan
        return pts
    prods = products.copy()
    prods["time"] = pd.to_datetime(prods.time, utc=True, format="mixed")
    tp = pts.time.dt.tz_convert(None).values.astype("datetime64[s]").astype(np.int64)
    for _, pr in prods.dropna(subset=["time"]).iterrows():
        dt = np.abs(tp - pr.time.tz_convert(None).to_datetime64().astype("datetime64[s]").astype(np.int64)) / 60.0
        k = np.flatnonzero((dt <= max_dt_min) & (dt < out["dt_min"]))
        if not len(k):
            continue
        try:
            with rasterio.open(pr.path) as s:
                xs, ys = (pts.lon.values[k], pts.lat.values[k]) if s.crs is None or s.crs.to_epsg() == 4326 else \
                    warp("EPSG:4326", s.crs, pts.lon.values[k].tolist(), pts.lat.values[k].tolist())
                rc = [s.index(x, y) for x, y in zip(xs, ys)]
                a = s.read(band).astype(float)
                if s.nodata is not None:
                    a[a == s.nodata] = np.nan
                for v in nodata_extra:
                    a[a == v] = np.nan
                for j, (r, c), lat in zip(k, rc, pts.lat.values[k]):
                    if not (0 <= r < s.height and 0 <= c < s.width):
                        continue
                    if radius_m > 0 and agg != "center":
                        px, py = _pixel_m(s, lat)
                        hr, hc = int(np.ceil(radius_m / py)), int(np.ceil(radius_m / px))
                        rr, cc = np.mgrid[max(r - hr, 0):min(r + hr + 1, s.height),
                                          max(c - hc, 0):min(c + hc + 1, s.width)]
                        disk = ((rr - r) * py) ** 2 + ((cc - c) * px) ** 2 <= radius_m ** 2
                        v = a[rr[disk], cc[disk]]
                    else:
                        v = a[r:r + 1, c:c + 1].ravel()
                    v = v[np.isfinite(v)]
                    if not len(v):
                        continue
                    out["p"][j] = float(v.max() if agg == "max" else v.mean() if agg == "mean" else v[0])
                    out["dt_min"][j], out["n_px"][j], out["product"][j] = dt[j], len(v), pr.path
        except Exception:  # noqa: BLE001 - unreadable product: skip it, other products may still cover the point
            continue
    out["dt_min"][~np.isfinite(out["dt_min"])] = np.nan
    for kk, v in out.items():
        pts[kk] = v
    return pts


def _rank_corr(p, x):
    if len(p) < 3 or np.nanstd(p) == 0 or np.nanstd(x) == 0:
        return np.nan
    return float(pd.Series(p).rank().corr(pd.Series(x).rank()))


def _kendall(p, x):
    try:
        from scipy.stats import kendalltau
        return float(kendalltau(p, x).statistic) if len(p) >= 3 else np.nan
    except Exception:  # noqa: BLE001
        return np.nan


def monotonic_skill(p, x, groups=None, bins=(0, 0.1, 0.2, 0.4, 0.8, 1.5, np.inf), n_boot=200, seed=0,
                    tol=0.02, min_bin=5):
    """Returns (summary dict, per-bin DataFrame). violations: adjacent bins (n >= min_bin) whose mean p drops by
    more than tol."""
    p, x = np.asarray(p, float), np.asarray(x, float)
    k = np.isfinite(p) & np.isfinite(x)
    g = np.zeros(len(p), int) if groups is None else pd.factorize(np.asarray(groups))[0]
    p, x, g = p[k], x[k], g[k]
    s = dict(n=int(k.sum()), n_groups=int(len(np.unique(g))) if len(g) else 0, spearman=_rank_corr(p, x),
             kendall=_kendall(p, x))
    if n_boot and s["n_groups"] >= 3:
        rng = np.random.default_rng(seed)
        ug = np.unique(g)
        mem = {u: np.flatnonzero(g == u) for u in ug}
        bs = []
        for _ in range(n_boot):
            ix = np.concatenate([mem[u] for u in rng.choice(ug, len(ug), replace=True)])
            r = _rank_corr(p[ix], x[ix])
            if np.isfinite(r):
                bs.append(r)
        if len(bs) >= 10:
            s["spearman_lo"], s["spearman_hi"] = float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
    edges = np.asarray(bins, float)
    b = np.digitize(x, edges[1:-1]) if len(x) else np.array([], int)
    rows = []
    for i in range(len(edges) - 1):
        m = b == i
        rows.append(dict(bin=i, x_lo=edges[i], x_hi=edges[i + 1], n=int(m.sum()),
                         mean_p=float(p[m].mean()) if m.any() else np.nan,
                         median_p=float(np.median(p[m])) if m.any() else np.nan,
                         frac_p_ge_05=float((p[m] >= 0.5).mean()) if m.any() else np.nan))
    tb = pd.DataFrame(rows)
    ok = tb[tb.n >= min_bin]
    s["violations"] = int((np.diff(ok.mean_p.values) < -tol).sum()) if len(ok) > 1 else 0
    s["n_bins_used"] = int(len(ok))
    s["monotone"] = bool(len(ok) > 1 and s["violations"] == 0)
    return s, tb


def point_skill_table(df: pd.DataFrame, by=(), value_col="aod_500", p_col="p", label_col="label", group_col="group",
                      bins=(0, 0.1, 0.2, 0.4, 0.8, 1.5, np.inf), n_boot=200, threshold=0.5):
    """Per-stratum monotonic + binary metrics; also returns the stacked per-bin tables."""
    from sit_fuse.evaluation.reference_eval import evaluate
    by = list(by)
    rows, tabs = [], []
    it = df.groupby(by, dropna=False) if by else [((), df)]
    for key, g in it:
        key = key if isinstance(key, tuple) else (key,)
        grp = g[group_col].values if group_col in g else None
        s, tb = monotonic_skill(g[p_col].values, g[value_col].values, grp, bins, n_boot)
        r = {**dict(zip(by, key)), **s}
        if label_col in g:
            m = evaluate(g[p_col].values, g[label_col].values, grp, threshold=threshold, n_boot=n_boot)
            r.update({f"bin_{k}": v for k, v in m.items()})
        rows.append(r)
        tabs.append(tb.assign(**dict(zip(by, key))))
    return pd.DataFrame(rows), (pd.concat(tabs, ignore_index=True) if tabs else pd.DataFrame())
