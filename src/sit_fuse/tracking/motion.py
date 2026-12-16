"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Motion providers for tracking, plus viewing-geometry helpers.

    none        zero displacement (fires: fronts grow in place; also the no-motion ablation)
    ot          unbalanced entropic optimal transport between consecutive probability fields. Each object's
                displacement is the barycentric shift of its transported mass. Untransported mass counts as
                created or destroyed, which suits growing fires and decaying smoke.
    wind        displacement from a wind field (u, v in m/s) sampled at the object's centroid, times dt
    ot+wind     OT displacement where at least `min_transport_frac` of the mass is transported, else wind
    optical_flow  placeholder for dense optical-flow / motion-vector providers (planned later, from the 2026
                Remote Sensing smoke-motion work). Raises NotImplementedError for now.

Providers return {object_id: dict(dx_m, dy_m, sd_m, transported_frac, source)} for the objects at time t0.
Geometry: parallax_shift (GEO view of an elevated plume) and solar_zenith (observability of reflective bands).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

R_EQ = 6378137.0
R_POL = 6356752.31414
GEO_R = 42164160.0

PROVIDERS = {}


def register(name):
    def deco(f):
        PROVIDERS[name] = f
        return f
    return deco


def _subsample(w, X, Y, max_points, rng):
    idx = np.flatnonzero(np.isfinite(w) & (w > 0))
    if idx.size > max_points:
        idx = rng.choice(idx, max_points, replace=False, p=w[idx] / w[idx].sum())
    return idx


def ot_flow(p0, p1, X, Y, floor=0.3, reg=0.05, reg_m=1.0, scale_m=None, max_points=1500, seed=0):
    """Unbalanced Sinkhorn between masses max(p - floor, 0) on two fields over the same grid.

    -> (idx0, dx, dy, transported, mass0): per sampled source pixel, its barycentric displacement and the fraction
    of its mass that was transported.
    """
    import ot
    rng = np.random.default_rng(seed)
    w0 = np.clip(np.nan_to_num(np.asarray(p0, float).ravel(), nan=0.0) - floor, 0, None)
    w1 = np.clip(np.nan_to_num(np.asarray(p1, float).ravel(), nan=0.0) - floor, 0, None)
    Xf, Yf = X.ravel(), Y.ravel()
    i0 = _subsample(w0, Xf, Yf, max_points, rng)
    i1 = _subsample(w1, Xf, Yf, max_points, rng)
    if i0.size == 0 or i1.size == 0:
        return i0, np.zeros(i0.size), np.zeros(i0.size), np.zeros(i0.size), w0[i0]
    a = w0[i0] / w0[i0].sum() * w0.sum() / max(w0.sum(), w1.sum())
    b = w1[i1] / w1[i1].sum() * w1.sum() / max(w0.sum(), w1.sum())
    P0 = np.c_[Xf[i0], Yf[i0]]
    P1 = np.c_[Xf[i1], Yf[i1]]
    M = ot.dist(P0, P1)
    s = scale_m ** 2 if scale_m else max(float(np.median(M)), 1e-9)
    G = ot.unbalanced.sinkhorn_unbalanced(a, b, M / s, reg, reg_m)
    row = G.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tx = (G @ P1[:, 0]) / row
        ty = (G @ P1[:, 1]) / row
    dx = np.where(row > 0, tx - P0[:, 0], 0.0)
    dy = np.where(row > 0, ty - P0[:, 1], 0.0)
    transported = np.clip(row / np.maximum(a, 1e-300), 0, 1)
    return i0, dx, dy, transported, w0[i0]


def _per_object(labels, idx, dx, dy, tr, w):
    lab = np.asarray(labels).ravel()[idx]
    out = {}
    for oid in np.unique(lab[lab > 0]):
        m = lab == oid
        ww = w[m] * tr[m]
        if ww.sum() <= 0:
            out[int(oid)] = dict(dx_m=0.0, dy_m=0.0, sd_m=float("nan"), transported_frac=0.0, source="ot")
            continue
        mx, my = np.average(dx[m], weights=ww), np.average(dy[m], weights=ww)
        sd = math.sqrt(np.average((dx[m] - mx) ** 2 + (dy[m] - my) ** 2, weights=ww))
        out[int(oid)] = dict(dx_m=float(mx), dy_m=float(my), sd_m=float(sd),
                             transported_frac=float(ww.sum() / max(w[m].sum(), 1e-300)), source="ot")
    return out


@register("none")
def motion_none(objects, labels, **_):
    return {int(o): dict(dx_m=0.0, dy_m=0.0, sd_m=0.0, transported_frac=1.0, source="none")
            for o in objects.object_id}


@register("ot")
def motion_ot(objects, labels, p0=None, p1=None, X=None, Y=None, floor=0.3, reg=0.05, reg_m=1.0, scale_m=None,
              max_points=1500, seed=0, **_):
    if p1 is None:
        return motion_none(objects, labels)
    res = _per_object(labels, *ot_flow(p0, p1, X, Y, floor, reg, reg_m, scale_m, max_points, seed))
    base = motion_none(objects, labels)
    base.update(res)
    return base


def sample_wind(u, v, X, Y, x, y):
    """Nearest-pixel u, v at metric coordinates (x, y)."""
    d = (X - x) ** 2 + (Y - y) ** 2
    r, c = np.unravel_index(np.nanargmin(d), d.shape)
    return float(u[r, c]), float(v[r, c])


@register("wind")
def motion_wind(objects, labels, wind=None, X=None, Y=None, dt_s=600.0, wind_sd_frac=0.3, **_):
    if wind is None:
        return motion_none(objects, labels)
    u, v = wind
    out = {}
    for _, o in objects.iterrows():
        uu, vv = sample_wind(u, v, X, Y, o.cx_m, o.cy_m)
        if not (np.isfinite(uu) and np.isfinite(vv)):
            out[int(o.object_id)] = dict(dx_m=0.0, dy_m=0.0, sd_m=float("nan"), transported_frac=float("nan"),
                                         source="wind_missing")
            continue
        sp = math.hypot(uu, vv) * dt_s
        out[int(o.object_id)] = dict(dx_m=uu * dt_s, dy_m=vv * dt_s, sd_m=wind_sd_frac * sp,
                                     transported_frac=float("nan"), source="wind")
    return out


@register("ot+wind")
def motion_ot_wind(objects, labels, min_transport_frac=0.5, **kw):
    a = motion_ot(objects, labels, **kw)
    b = motion_wind(objects, labels, **kw)
    out = {}
    for k in a:
        out[k] = a[k] if a[k]["transported_frac"] >= min_transport_frac or b[k]["source"] != "wind" else b[k]
    return out


@register("optical_flow")
def motion_optical_flow(*_, **__):
    raise NotImplementedError("optical-flow motion vectors are a planned provider (2026 Remote Sensing smoke-motion "
                              "work); use 'ot', 'wind' or 'ot+wind' for now")


def displacements(provider, objects, labels, **kw):
    if provider not in PROVIDERS:
        raise KeyError(f"unknown motion provider {provider!r}; have {sorted(PROVIDERS)}")
    if objects is None or len(objects) == 0:
        return {}
    return PROVIDERS[provider](objects, labels, **kw)


# --------------------------------------------------------------------------------------------------- geometry
def _ecef(lat, lon, h=0.0):
    lat, lon = np.radians(lat), np.radians(lon)
    e2 = 1 - (R_POL / R_EQ) ** 2
    N = R_EQ / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.stack([(N + h) * np.cos(lat) * np.cos(lon), (N + h) * np.cos(lat) * np.sin(lon),
                     (N * (1 - e2) + h) * np.sin(lat)], -1)


def parallax_shift(lat, lon, height_m, sat_lon):
    """Apparent (dlat, dlon) in degrees of a feature at height_m seen from a GEO satellite at sat_lon.

    The feature appears displaced away from the sub-satellite point, where the satellite line of sight through the
    elevated point meets the surface. Subtract the shift from observed positions to correct them.
    """
    lat, lon, h = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float), np.asarray(height_m, float))
    S = _ecef(0.0, sat_lon, GEO_R - R_EQ)
    P = _ecef(lat, lon, h)
    d = P - S
    # intersect S + s d with the ellipsoid x^2/a^2 + y^2/a^2 + z^2/b^2 = 1 (nearest root)
    wa = np.array([1 / R_EQ ** 2, 1 / R_EQ ** 2, 1 / R_POL ** 2])
    A = (d * d * wa).sum(-1)
    B = 2 * (S * d * wa).sum(-1)
    C = (S * S * wa).sum() - 1
    s = (-B - np.sqrt(np.maximum(B * B - 4 * A * C, 0))) / (2 * A)
    G = S + s[..., None] * d
    glat = np.degrees(np.arctan2(G[..., 2] * (R_EQ / R_POL) ** 2, np.hypot(G[..., 0], G[..., 1])))
    glon = np.degrees(np.arctan2(G[..., 1], G[..., 0]))
    return glat - lat, (glon - lon + 180) % 360 - 180


def solar_zenith(time, lat, lon):
    """Solar zenith angle in degrees (NOAA approximation, about 0.5 degree accuracy)."""
    t = pd.Timestamp(time)
    t = t.tz_convert("UTC") if t.tzinfo else t
    doy = t.day_of_year
    hr = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    lon = np.asarray(lon, float)
    lat = np.radians(np.asarray(lat, float))
    tst = hr * 60 + eqt + 4 * lon
    ha = np.radians(tst / 4 - 180)
    cz = np.sin(lat) * math.sin(decl) + np.cos(lat) * math.cos(decl) * np.cos(ha)
    return np.degrees(np.arccos(np.clip(cz, -1, 1)))
