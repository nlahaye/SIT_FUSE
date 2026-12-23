"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Polarimetric and multi-angle QC (e.g. AirMSPI, MISR-like multi-view, any Stokes-vector product).

run_polarization_qc(I, Q, U, ...) per polarized band
  frac_dolp_gt1        DoLP = sqrt(Q^2 + U^2) / I > 1 + tol (physically impossible; calibration / registration)
  frac_neg_I           I < 0
  dolp_supplied_diff   median |DoLP_supplied - DoLP_computed| when a DoLP layer is supplied
  ipol_rel_diff        median |I - IPOL| / I when both intensity channels exist (AirMSPI reports I from the
                       intensity and the polarimetric channels; a large difference flags band-to-band mismatch)
  aolp_range_ok        AoLP within [-90, 90] deg when supplied
  dolp_noise           robust pixel-to-pixel DoLP noise (MAD of differences / sqrt 2)
  mask_frac            fraction flagged by the product's own Q/U mask
multiview_qc(views) across view granules of one acquisition sequence
  time ordering, view-zenith progression, duplicated views, surface registration of each view to the nadir-most
  view on stable pixels (elevated smoke is NOT expected to align: surface registration only).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sit_fuse.qc import registration as R
from sit_fuse.qc.status import ACCEPTED, BAD, GOOD, REJECTED, RESTRICTED


@dataclass
class PolarizationRules:
    dolp_tol: float = 0.02
    max_frac_dolp_gt1: float = 0.01
    max_frac_neg_I: float = 0.01
    max_dolp_supplied_diff: float = 0.01
    max_ipol_rel_diff: float = 0.05
    max_dolp_noise: float = 0.05
    max_mask_frac: float = 0.5
    max_view_shift_px: float = 1.0
    min_registration_ratio: float = 2.5

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _noise(a, ok):
    d = np.diff(a, axis=1)
    okd = ok[:, 1:] & ok[:, :-1]
    if okd.sum() < 16:
        return np.nan
    v = d[okd]
    return float(np.median(np.abs(v - np.median(v))) * 1.4826 / np.sqrt(2))


def run_polarization_qc(bands: dict[str, dict[str, np.ndarray]], rules: PolarizationRules | dict | None = None):
    """
    bands: {band_name: {"I": arr, "Q": arr, "U": arr, optional "DOLP", "AOLP", "IPOL", "mask" (True = good)}}
    Returns {"bands": DataFrame, "scene": {status, reasons, drop_polarization: [band, ...]}}.
    Bands with only I are reported as intensity-only (no polarization checks).
    """
    rules = rules if isinstance(rules, PolarizationRules) else PolarizationRules.from_dict(rules)
    rows = []
    for name, d in bands.items():
        I = np.asarray(d["I"], float)
        ok = np.isfinite(I)
        fp = ok.copy()                       # footprint: terrain-projected L1B2 fills the raster outside the swath
        for k in ("Q", "U"):
            if d.get(k) is not None:
                fp |= np.isfinite(np.asarray(d[k], float))
        if "mask" in d and d["mask"] is not None:
            ok &= np.asarray(d["mask"], bool)
        mfrac = 1 - ok.sum() / fp.sum() if fp.any() else 1.0
        r = dict(band=name, polarized="Q" in d and "U" in d, mask_frac=float(mfrac), frac_neg_I=np.nan,
                 frac_dolp_gt1=np.nan, dolp_supplied_diff=np.nan, ipol_rel_diff=np.nan, aolp_range_ok=True,
                 dolp_noise=np.nan, dolp_median=np.nan)
        r["frac_neg_I"] = float((I[ok] < 0).mean()) if ok.any() else np.nan
        if r["polarized"]:
            Q, U = np.asarray(d["Q"], float), np.asarray(d["U"], float)
            okp = ok & np.isfinite(Q) & np.isfinite(U) & (I > 0)
            dolp = np.full(I.shape, np.nan)
            dolp[okp] = np.hypot(Q[okp], U[okp]) / I[okp]
            r["frac_dolp_gt1"] = float((dolp[okp] > 1 + rules.dolp_tol).mean()) if okp.any() else np.nan
            r["dolp_median"] = float(np.nanmedian(dolp)) if okp.any() else np.nan
            r["dolp_noise"] = _noise(np.nan_to_num(dolp), okp)
            if d.get("DOLP") is not None:
                ds = np.asarray(d["DOLP"], float)
                k = okp & np.isfinite(ds)
                r["dolp_supplied_diff"] = float(np.median(np.abs(ds[k] - dolp[k]))) if k.any() else np.nan
            if d.get("IPOL") is not None:
                # IPOL is the polarized radiance I x DOLP = sqrt(Q^2 + U^2) (AirMSPI L1B2), not I: compare it with
                # the Stokes-derived polarized radiance, relative to I so dark pixels do not blow the ratio up
                ip = np.asarray(d["IPOL"], float)
                k = okp & np.isfinite(ip)
                pol = np.hypot(Q, U)
                r["ipol_rel_diff"] = float(np.median(np.abs(pol[k] - ip[k]) / I[k])) if k.any() else np.nan
            if d.get("AOLP") is not None:
                a = np.asarray(d["AOLP"], float)
                a = a[np.isfinite(a)]
                r["aolp_range_ok"] = bool(a.size == 0 or (a.min() >= -90.5 and a.max() <= 180.5))
        why = []
        if r["mask_frac"] > rules.max_mask_frac:
            why.append(f"masked {r['mask_frac']:.2f}")
        if np.nan_to_num(r["frac_neg_I"]) > rules.max_frac_neg_I:
            why.append(f"negative I {r['frac_neg_I']:.3f}")
        if np.nan_to_num(r["frac_dolp_gt1"]) > rules.max_frac_dolp_gt1:
            why.append(f"DoLP>1 {r['frac_dolp_gt1']:.3f}")
        if np.nan_to_num(r["dolp_supplied_diff"]) > rules.max_dolp_supplied_diff:
            why.append(f"supplied vs computed DoLP {r['dolp_supplied_diff']:.3f}")
        if np.nan_to_num(r["ipol_rel_diff"]) > rules.max_ipol_rel_diff:
            why.append(f"I vs IPOL {r['ipol_rel_diff']:.3f}")
        if not r["aolp_range_ok"]:
            why.append("AoLP out of range")
        if np.nan_to_num(r["dolp_noise"]) > rules.max_dolp_noise:
            why.append(f"DoLP noise {r['dolp_noise']:.3f}")
        r["status"] = BAD if why else GOOD
        r["reason"] = "; ".join(why)
        rows.append(r)
    df = pd.DataFrame(rows)
    bad = df[df.status == BAD] if len(df) else df
    pol_bad = list(bad[bad.polarized].band) if len(bad) else []
    int_bad = list(bad[~bad.polarized].band) if len(bad) else []
    if len(df) and len(bad) == len(df):
        st, why = REJECTED, "all bands failed polarization / intensity QC"
    elif len(bad):
        st, why = RESTRICTED, "failed: " + ",".join(bad.band)
    else:
        st, why = ACCEPTED, ""
    return {"bands": df, "scene": dict(status=st, reasons=why, drop_polarization=pol_bad, drop_intensity=int_bad)}


def multiview_qc(views: list[dict], rules: PolarizationRules | dict | None = None, stable_key="stable"):
    """
    views: [{"id", "time" (datetime-like), "view_zenith" (deg, signed fore/aft if known), "image" (H, W surface
             band on a common map grid, e.g. L1B2 terrain-projected), optional "stable" (H, W bool)}]
    Returns {"views": DataFrame, "scene": {...}}. Views are registered to the nadir-most one over stable pixels.
    """
    rules = rules if isinstance(rules, PolarizationRules) else PolarizationRules.from_dict(rules)
    if not views:
        return {"views": pd.DataFrame(), "scene": dict(status=REJECTED, reasons="no views")}
    df = pd.DataFrame([{k: v.get(k) for k in ("id", "time", "view_zenith")} for v in views])
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    reasons = []
    if df.time.isna().any():
        reasons.append("view(s) without time")
    if not df.time.dropna().is_monotonic_increasing:
        reasons.append("views not time-ordered")
    if df.id.duplicated().any():
        reasons.append("duplicated view ids")
    vz = pd.to_numeric(df.view_zenith, errors="coerce")
    ref = int(np.nanargmin(np.abs(vz.values))) if vz.notna().any() else 0
    shifts = []
    a = views[ref].get("image")
    for i, v in enumerate(views):
        if i == ref or a is None or v.get("image") is None or np.shape(v["image"]) != np.shape(a):
            shifts.append((0.0, 0.0, np.inf if i == ref else 0.0))
            continue
        st = v.get(stable_key)
        if st is not None and views[ref].get(stable_key) is not None:
            st = np.asarray(st, bool) & np.asarray(views[ref][stable_key], bool)
        shifts.append(R.phase_correlation(a, v["image"], st, st, max_shift=16))
    df["reg_dy_px"] = [s[0] for s in shifts]
    df["reg_dx_px"] = [s[1] for s in shifts]
    df["reg_peak_ratio"] = [s[2] for s in shifts]
    df["reg_shift_px"] = np.hypot(df.reg_dy_px, df.reg_dx_px)
    df["reference_view"] = df.id.iloc[ref]
    conf = df.reg_peak_ratio >= rules.min_registration_ratio
    bad = conf & (df.reg_shift_px > rules.max_view_shift_px)
    unconf = ~conf & (df.index != ref)
    df["status"] = np.where(bad, BAD, GOOD)
    if bad.any():
        reasons.append(f"{int(bad.sum())} view(s) misregistered > {rules.max_view_shift_px} px")
    if unconf.any():
        reasons.append(f"{int(unconf.sum())} view(s) with unconfirmed registration")
    st = REJECTED if bad.mean() > 0.5 else (RESTRICTED if reasons else ACCEPTED)
    return {"views": df, "scene": dict(status=st, reasons="; ".join(reasons),
                                       drop_views=list(df.id[bad]), reference_view=df.id.iloc[ref])}
