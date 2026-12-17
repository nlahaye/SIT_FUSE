"""
Band equivalence between a source and a target instrument for the channels a SIT-FUSE model uses.

Nominal band tables are built in (GOES-R ABI, 16 bands; the three flight units on GOES-16 / -17 / -18 share the
nominal design). Platform-specific spectral response functions (SRF) can be given as CSV files
(wavelength_um, response) per band; then the overlap  sum(min(a, b)) / sum(max(a, b))  on a common grid is
reported as well. Without SRFs only centre and width shifts are checked (nominal designs: shift 0, overlap 1).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import yaml

# ABI nominal central wavelength (um), approximate FWHM (um), nominal resolution at nadir (km)
ABI = {
    1: (0.47, 0.04, 1.0), 2: (0.64, 0.10, 0.5), 3: (0.865, 0.039, 1.0), 4: (1.378, 0.015, 2.0),
    5: (1.61, 0.06, 1.0), 6: (2.25, 0.05, 2.0), 7: (3.90, 0.20, 2.0), 8: (6.185, 0.83, 2.0),
    9: (6.95, 0.40, 2.0), 10: (7.34, 0.20, 2.0), 11: (8.50, 0.37, 2.0), 12: (9.61, 0.38, 2.0),
    13: (10.35, 0.50, 2.0), 14: (11.20, 0.80, 2.0), 15: (12.30, 1.00, 2.0), 16: (13.30, 0.60, 2.0),
}
TABLES = {"abi": ABI, "abi_g16": ABI, "abi_g17": ABI, "abi_g18": ABI, "abi_g19": ABI}


def channels_used(number_channels: int, delete_chans=()) -> list[int]:
    """0-based input channels kept by a SIT-FUSE model (data.number_channels minus data.delete_chans)."""
    drop = {int(c) for c in (delete_chans or [])}
    return [c for c in range(int(number_channels)) if c not in drop]


def channels_from_model_yaml(path: str) -> list[int]:
    """Kept 0-based channels from a SIT-FUSE model config (data.number_channels / data.delete_chans)."""
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    data = d.get("data", d)
    return channels_used(data.get("number_channels", 0), data.get("delete_chans") or [])


def band_numbers(channels, first_band: int = 1) -> list[int]:
    """0-based file channel -> instrument band number (ABI GeoTIFF stacks are C01..C16 in order)."""
    return [int(c) + int(first_band) for c in channels]


def _srf(srf_dir, band):
    if not srf_dir:
        return None
    hits = sorted(glob.glob(os.path.join(srf_dir, f"*[Cc]{band:02d}*.csv")) +
                  glob.glob(os.path.join(srf_dir, f"*band{band}[._]*.csv")))
    if not hits:
        return None
    d = pd.read_csv(hits[0])
    cols = [c.lower() for c in d.columns]
    w = d.iloc[:, cols.index("wavelength_um")] if "wavelength_um" in cols else d.iloc[:, 0]
    r = d.iloc[:, cols.index("response")] if "response" in cols else d.iloc[:, 1]
    return np.asarray(w, float), np.clip(np.asarray(r, float), 0, None)


def srf_overlap(a, b, n=2000) -> float:
    """sum(min) / sum(max) of two SRFs on a common wavelength grid (1 = identical)."""
    lo, hi = max(a[0].min(), b[0].min()), min(a[0].max(), b[0].max())
    if hi <= lo:
        return 0.0
    g = np.linspace(min(a[0].min(), b[0].min()), max(a[0].max(), b[0].max()), n)
    ra = np.interp(g, a[0], a[1] / max(a[1].max(), 1e-12), left=0, right=0)
    rb = np.interp(g, b[0], b[1] / max(b[1].max(), 1e-12), left=0, right=0)
    return float(np.minimum(ra, rb).sum() / max(np.maximum(ra, rb).sum(), 1e-12))


def band_equivalence(source: str, target: str, bands, src_srf_dir=None, tgt_srf_dir=None,
                     max_center_shift_frac=0.02, max_width_ratio=1.25, min_overlap=0.8) -> pd.DataFrame:
    """One row per used band: centre shift, width ratio, SRF overlap, resolution ratio, status ok | warn | fail."""
    st, tt = TABLES.get(source), TABLES.get(target)
    rows = []
    for b in bands:
        s, t = (st or {}).get(b), (tt or {}).get(b)
        if s is None or t is None:
            rows.append(dict(band=b, status="fail", reason="band missing on " + ("source" if s is None else "target")))
            continue
        shift = abs(t[0] - s[0]) / s[0]
        wr = max(t[1], s[1]) / max(min(t[1], s[1]), 1e-9)
        sa, sb = _srf(src_srf_dir, b), _srf(tgt_srf_dir, b)
        ov = srf_overlap(sa, sb) if sa is not None and sb is not None else np.nan
        reasons = []
        if shift > max_center_shift_frac:
            reasons.append(f"centre shift {shift:.3f}")
        if wr > max_width_ratio:
            reasons.append(f"width ratio {wr:.2f}")
        if np.isfinite(ov) and ov < min_overlap:
            reasons.append(f"SRF overlap {ov:.2f}")
        status = "fail" if (shift > 2 * max_center_shift_frac or (np.isfinite(ov) and ov < 0.5)) else \
            ("warn" if reasons else "ok")
        rows.append(dict(band=b, src_center_um=s[0], tgt_center_um=t[0], center_shift_frac=shift, width_ratio=wr,
                         srf_overlap=ov, resolution_ratio=t[2] / s[2], status=status,
                         reason="; ".join(reasons) or ("nominal design only" if not np.isfinite(ov) else "")))
    return pd.DataFrame(rows)


def required_bands_present(bands, available) -> list[int]:
    """Bands the model needs that the target inputs do not provide (e.g. a 10-band pull for a 16-band model)."""
    av = {int(b) for b in available}
    return [int(b) for b in bands if int(b) not in av]
