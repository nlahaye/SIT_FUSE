"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Teacher diversity of a weak-supervision case, on the cluster level: do the fallible teachers give differing
identifications, and are their errors correlated?

Input per source: the positive fraction of its labelled pixels in each cluster and the pixel count (as
assign.count_assignment returns them). Teachers are compared with each other; independent references, when given,
act as a per-cluster anchor so that teacher errors (teacher fraction - reference fraction) can be correlated. The
anchor is used for this diagnostic only, never for fitting.

    pairs:   teacher_a, teacher_b, n_clusters (both observed), pearson (weighted), kappa (tri-state calls),
             contradiction (share of co-observed clusters one calls positive and the other negative),
             error_corr (teacher errors vs the anchor, on clusters all three observe; NaN without an anchor)
    summary: n_teachers, clusters observed per teacher, share of clusters seen by >= 2 teachers, mixed (share of
             co-observed clusters with a contradiction), min / median kappa, max error_corr, effective number of
             teachers (n / (1 + (n - 1) * mean positive error correlation))
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def calls(frac, pos=0.5, neg=0.1):
    """Tri-state call per cluster: 1 positive, 0 negative, -1 ambiguous or unobserved."""
    f = np.asarray(frac, float)
    out = np.full(f.shape, -1, np.int8)
    out[np.isfinite(f) & (f >= pos)] = 1
    out[np.isfinite(f) & (f <= neg)] = 0
    return out


def kappa(a, b):
    """Cohen's kappa of two binary call vectors (NaN when undefined)."""
    a, b = np.asarray(a), np.asarray(b)
    if not len(a):
        return float("nan")
    po = float(np.mean(a == b))
    pa, pb = float(np.mean(a == 1)), float(np.mean(b == 1))
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def _wcorr(x, y, w):
    w = np.asarray(w, float)
    if len(x) < 3 or w.sum() <= 0:
        return float("nan")
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    vx, vy = np.average((x - mx) ** 2, weights=w), np.average((y - my) ** 2, weights=w)
    if vx <= 0 or vy <= 0:
        return float("nan")
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(vx * vy))


def teacher_diversity(teachers: dict, anchor=None, pos=0.5, neg=0.1, min_pixels=20):
    """teachers: {name: (frac, n)} per cluster; anchor: (frac, n) of the independent references or None.
    Returns (pairs DataFrame, summary dict)."""
    names = sorted(teachers)
    obs = {k: np.isfinite(np.asarray(teachers[k][0], float)) & (np.asarray(teachers[k][1], float) >= min_pixels)
           for k in names}
    af = an = None
    if anchor is not None:
        af, an = np.asarray(anchor[0], float), np.asarray(anchor[1], float)
        aok = np.isfinite(af) & (an >= min_pixels)
    rows = []
    for a, b in itertools.combinations(names, 2):
        fa, na = (np.asarray(x, float) for x in teachers[a])
        fb, nb = (np.asarray(x, float) for x in teachers[b])
        m = obs[a] & obs[b]
        ca, cb = calls(fa[m], pos, neg), calls(fb[m], pos, neg)
        sure = (ca >= 0) & (cb >= 0)
        r = dict(teacher_a=a, teacher_b=b, n_clusters=int(m.sum()),
                 pearson=_wcorr(fa[m], fb[m], np.minimum(na[m], nb[m])),
                 kappa=kappa(ca[sure], cb[sure]) if sure.any() else float("nan"),
                 contradiction=float(np.mean((ca == 1) & (cb == 0) | (ca == 0) & (cb == 1))) if m.any() else float("nan"),
                 error_corr=float("nan"), n_anchor=0)
        if af is not None:
            k = m & aok
            r["n_anchor"] = int(k.sum())
            r["error_corr"] = _wcorr(fa[k] - af[k], fb[k] - af[k], np.minimum(np.minimum(na[k], nb[k]), an[k]))
        rows.append(r)
    pairs = pd.DataFrame(rows, columns=["teacher_a", "teacher_b", "n_clusters", "pearson", "kappa", "contradiction",
                                        "error_corr", "n_anchor"])
    n_obs = np.sum([obs[k] for k in names], axis=0) if names else np.zeros(0)
    multi = n_obs >= 2
    any_c = np.zeros(len(n_obs), bool)
    for a, b in itertools.combinations(names, 2):
        ca, cb = calls(teachers[a][0], pos, neg), calls(teachers[b][0], pos, neg)
        any_c |= obs[a] & obs[b] & ((ca == 1) & (cb == 0) | (ca == 0) & (cb == 1))
    ec = pairs.error_corr.dropna() if len(pairs) else pd.Series(dtype=float)
    rho = float(np.clip(ec, 0, None).mean()) if len(ec) else float("nan")
    n = len(names)
    out = dict(n_teachers=n, clusters_observed={k: int(obs[k].sum()) for k in names},
               share_multi_teacher=float(multi.mean()) if len(multi) else float("nan"),
               mixed=float(any_c[multi].mean()) if multi.any() else float("nan"),
               min_kappa=float(pairs.kappa.min()) if len(pairs) and pairs.kappa.notna().any() else float("nan"),
               median_kappa=float(pairs.kappa.median()) if len(pairs) and pairs.kappa.notna().any() else float("nan"),
               max_error_corr=float(ec.max()) if len(ec) else float("nan"),
               effective_teachers=float(n / (1 + (n - 1) * rho)) if n and np.isfinite(rho) else float("nan"),
               anchored=af is not None)
    return pairs, out
