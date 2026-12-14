"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Product experts: turn a continuous geophysical product (e.g. a UV aerosol index, AOD, a fire radiative power field)
into a calibrated probability expert with uncertainty, so it can sit in the instrument-expert fusion next to the
learned per-instrument models.

    cal = ProductCalibrator(direction="increasing").fit(x, y, groups)
    p, q05, q95 = cal.predict(x)
    write_expert_raster(path, p, q05, q95, transform, crs, tags)   # bands p_1, ensemble_p1_q05, ensemble_p1_q95

Calibration is isotonic (monotone in the product value) with grouped bootstrap refits for the 5-95 % band, so
the interval reflects calibration-sample variability (by scene / day group), not pixel noise. Values outside
the fitted range are clipped to the end points. Rasters match the geo-product contract read by
sit_fuse.fusion.align.read_expert.
"""
from __future__ import annotations

import pickle

import numpy as np


class ProductCalibrator:
    def __init__(self, direction="increasing", n_boot=50, seed=0, min_pos=10):
        self.direction = direction
        self.n_boot = n_boot
        self.seed = seed
        self.min_pos = min_pos

    def _fit1(self, x, y):
        from sklearn.isotonic import IsotonicRegression
        m = IsotonicRegression(increasing=self.direction == "increasing", out_of_bounds="clip",
                               y_min=0.0, y_max=1.0)
        m.fit(x, y)
        return m

    def fit(self, x, y, groups=None):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if y.sum() < self.min_pos or (1 - y).sum() < self.min_pos:
            raise ValueError(f"too few positives/negatives to calibrate ({int(y.sum())} / {int((1 - y).sum())})")
        self.base_rate = float(y.mean())
        self.range_ = (float(x.min()), float(x.max()))
        self.model = self._fit1(x, y)
        self.boot = []
        g = np.zeros(len(x), int) if groups is None else np.asarray(groups)[ok]
        ug = np.unique(g)
        rng = np.random.default_rng(self.seed)
        members = {u: np.flatnonzero(g == u) for u in ug}
        for _ in range(self.n_boot):
            if len(ug) >= 3:
                ix = np.concatenate([members[u] for u in rng.choice(ug, len(ug))])
            else:
                ix = rng.integers(0, len(x), len(x))
            if y[ix].sum() >= 2 and (1 - y[ix]).sum() >= 2:
                self.boot.append(self._fit1(x[ix], y[ix]))
        self.n_fit = int(len(x))
        self.n_groups = int(len(ug))
        return self

    def predict(self, x):
        x = np.asarray(x, float)
        shp = x.shape
        xf = x.ravel()
        ok = np.isfinite(xf)
        p = np.full(xf.shape, np.nan, np.float32)
        lo = p.copy()
        hi = p.copy()
        if ok.any():
            p[ok] = self.model.predict(xf[ok])
            if self.boot:
                B = np.stack([b.predict(xf[ok]) for b in self.boot])
                lo[ok], hi[ok] = np.percentile(B, 5, 0), np.percentile(B, 95, 0)
            else:
                lo[ok], hi[ok] = p[ok], p[ok]
        eps = 1e-4
        return (np.clip(p, eps, 1 - eps).reshape(shp), np.clip(lo, eps, 1 - eps).reshape(shp),
                np.clip(hi, eps, 1 - eps).reshape(shp))

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def write_expert_raster(path, p, q05, q95, transform, crs, tags=None, extra_bands=None):
    import os

    import rasterio
    bands = [("p_1", p), ("ensemble_p1_q05", q05), ("ensemble_p1_q95", q95)] + list((extra_bands or {}).items())
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.tif"
    with rasterio.open(tmp, "w", driver="GTiff", height=p.shape[0], width=p.shape[1], count=len(bands),
                       dtype="float32", crs=crs, transform=transform, nodata=np.nan, compress="deflate") as d:
        for i, (n, a) in enumerate(bands, 1):
            d.write(np.asarray(a, np.float32), i)
            d.set_band_description(i, n)
        d.update_tags(**{k: str(v) for k, v in (tags or {}).items()})
    os.replace(tmp, path)
