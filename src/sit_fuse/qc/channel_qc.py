"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Per-channel radiometric / spectral QC for one scene cube (C, H, W). Instrument-agnostic: what a channel is
(wavelength, reflective / emissive, detector count, saturation level, whether saturation is an expected signal)
comes from `channels` metadata supplied by the caller (task repos keep instrument tables).

Checks per channel
  fill / non-finite / below valid_min / above valid_max fractions          -> bad if the invalid fraction is high
  saturation fraction (value >= saturation)                               -> bad, or `censored_signal` when the
                                                                             channel lists saturation_is_signal
                                                                             (e.g. MWIR over active fire: keep the
                                                                             pixel, mark it right-censored)
  noise: robust sigma of the pixel-to-pixel difference (MAD / sqrt(2)), SNR = median / sigma
  striping: per-line offsets (line median of the residual from a cross-line running median) for row and column
            lines; anisotropy ratio (~1 for natural scenes) plus FFT power at the detector period (n_detectors)
            for whiskbroom / multi-detector sensors
  spectral discontinuity (cubes with wavelengths): per-band median |second difference| of the scene-median
            spectrum relative to its neighbours, and step size across declared spectrometer joins
  absorption bands: wavelength inside a declared absorption window -> `low_information` (kept, not "bad"), also
            when they fail other checks (water-vapour / CO2 sounding channels see the atmosphere, not the surface)
  removable striping: for channel kinds in `destripe_kinds` (e.g. whiskbroom thermal channels with per-scan
            calibration offsets) the stripes are removed with `destripe_lines` and re-measured; when the residual
            amplitude is at most `max_destriped_amplitude` the channel stays usable and is listed in the scene's
            `destripe_channels` (inputs built from it must apply `destripe_lines` the same way)
  exclude_channels: channel names dropped by configuration (dead / duplicated channels); listed in
            drop_channels but they do not make a scene restricted or count toward rejection
  interband registration: sub-pixel shift of each band to a reference band on stable pixels (gradient
            phase correlation), expressed relative to the consensus of confident bands -> bad when
            |shift| > max_interband_shift_px

Scene status: rejected when a required channel is bad, restricted when any channel is bad / registration is
uncertain, else accepted; every decision carries a reason string so the ledger explains it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sit_fuse.qc import registration as R
from sit_fuse.qc.status import (
    ACCEPTED,
    BAD,
    CENSORED,
    GOOD,
    LOW_INFO,
    REJECTED,
    RESTRICTED,
)


@dataclass
class ChannelRules:
    valid_min: float | None = None
    valid_max: float | None = None
    fill_values: tuple = ()
    max_invalid_frac: float = 0.5          # channel bad when more of the scene than this is invalid
    max_saturated_frac: float = 0.01       # ... or saturated (unless saturation_is_signal)
    min_snr: float | None = 3.0            # bad below this (None: report only)
    max_striping_ratio: float = 4.0        # anisotropy of per-line offsets (row vs column lines)
    min_striping_amplitude: float = 0.5    # ... and line-offset std / pixel noise sigma above this (visible stripes)
    max_detector_power: float = 0.25       # fraction of line-profile spectral power at the detector period
    max_spectral_spike: float = 6.0        # robust z of |second difference| of the median spectrum
    max_join_step: float = 0.15            # relative step across a spectrometer join
    absorption_windows_nm: list = field(default_factory=list)   # [[lo, hi], ...] -> low_information
    max_interband_shift_px: float = 0.5
    min_registration_ratio: float = 2.5
    registration_reference: int | str | None = None   # channel index or name; None: highest-SNR channel
    registration_max_pixels: int = 512                 # centre crop used for interband registration
    required_channels: list = field(default_factory=list)   # names; any bad -> scene rejected
    max_bad_frac_for_restricted: float = 0.5            # more channels bad than this -> rejected
    footprint_relative: bool = True        # fractions over the sensed footprint, not the (map-projected) raster
    max_spectral_spacing_nm: float = 30.0  # spectral spike / join checks only for spectrometer-like sampling
    night_sza_deg: float = 85.0            # reflective channels -> low_information when the scene is this dark
    destripe_kinds: tuple = ()             # e.g. ("emissive",): striping along destripe_axis may be removable
    destripe_axis: str = "rows"
    max_destriped_amplitude: float | None = None   # residual amplitude allowed after destriping (None: min_striping_amplitude)
    destripe_iters: int = 3
    exclude_channels: tuple = ()           # channel names dropped by configuration

    @classmethod
    def from_dict(cls, d: dict | None) -> "ChannelRules":
        d = dict(d or {})
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        for k in ("fill_values", "destripe_kinds", "exclude_channels"):
            if k in known:
                known[k] = tuple(str(x) if k == "exclude_channels" else x for x in (known[k] or ()))
        return cls(**known)


def _line_offsets(band, ok, axis):
    """Per-line offset: median along the line of (band - mean of the 8 neighbouring lines). axis=0 -> row lines."""
    from scipy.ndimage import uniform_filter1d
    b = np.where(ok, band, np.nan)
    if axis == 1:
        b, ok = b.T, ok.T
    okf = ok.astype(float)
    bz = np.where(ok, b, 0.0)
    # mean of the valid pixels among the 8 neighbouring lines (normalised convolution): swath edges and fill
    # outside the footprint do not create line offsets
    s9 = uniform_filter1d(bz, 9, axis=0, mode="nearest") * 9 - bz
    n9 = uniform_filter1d(okf, 9, axis=0, mode="nearest") * 9 - okf
    nb = np.where(n9 > 0.5, s9 / np.maximum(n9, 1e-9), np.nan)
    resid = np.where(ok & np.isfinite(nb), bz - nb, np.nan)
    cnt = ok.sum(axis=1)
    keep = cnt >= max(8, 0.25 * ok.shape[1])
    if keep.sum() < 16:
        return None
    return np.nanmedian(resid[keep], axis=1)


def destripe_lines(band, ok=None, axis="rows", iters=3):
    """
    Remove additive per-line offsets (scan-line / detector striping) from one band.
    band: (H, W). ok: valid mask (default: finite). axis: "rows" (each row line has an offset, e.g. whiskbroom scans)
    or "cols". Offsets are measured against the 8 neighbouring lines, which carry stripes too, so the measurement
    is repeated `iters` times on the corrected band. Returns (corrected band with NaN outside ok, total offset per
    line). Use the same call when building model inputs from a channel listed in `destripe_channels`.
    """
    b = np.asarray(band, float)
    ok = np.isfinite(b) if ok is None else (np.asarray(ok, bool) & np.isfinite(b))
    ax = 0 if axis in ("rows", 0) else 1
    n = b.shape[ax]
    keep = (ok.sum(axis=1 - ax) >= max(8, 0.25 * b.shape[1 - ax]))
    total = np.zeros(n)
    d = np.where(ok, b, np.nan)
    for _ in range(max(1, int(iters))):
        o = _line_offsets(d, ok, ax)
        if o is None:
            break
        step = np.zeros(n)
        step[keep] = np.nan_to_num(o)
        total += step
        d = d - (step[:, None] if ax == 0 else step[None, :])
    return d, total


def _line_profile_stats(band, ok, n_det):
    """
    Striping as anisotropy of per-line offsets: var(row-line offsets) / var(column-line offsets) and the inverse.
    Natural scenes are roughly isotropic (ratio ~1); detector / scan-line striping inflates one direction.
    Detector power = fraction of the line-offset spectrum at the detector period harmonics.
    Returns (ratio, detector_power, striped axis, std of the striped-axis offsets).
    """
    o_r, o_c = _line_offsets(band, ok, 0), _line_offsets(band, ok, 1)
    if o_r is None or o_c is None:
        return 0.0, 0.0, "", 0.0
    vr, vc = np.var(o_r) + 1e-20, np.var(o_c) + 1e-20
    ratio, axis, prof = (vr / vc, "rows", o_r) if vr >= vc else (vc / vr, "cols", o_c)
    det_pow = 0.0
    if n_det and n_det > 1:
        for p in (o_r, o_c):
            if len(p) < 4 * n_det:
                continue
            P = np.abs(np.fft.rfft(p - p.mean())) ** 2
            f = np.fft.rfftfreq(len(p))
            idx = {int(np.argmin(np.abs(f - k / n_det))) for k in range(1, n_det // 2 + 1)}
            idx.discard(0)
            det_pow = max(det_pow, float(sum(P[i] for i in idx) / max(P[1:].sum(), 1e-20)))
    return float(ratio), det_pow, axis, float(np.std(prof))


def _noise_sigma(band, ok):
    d = np.diff(band, axis=1)
    okd = ok[:, 1:] & ok[:, :-1]
    if okd.sum() < 16:
        return np.nan
    v = d[okd]
    return float(np.median(np.abs(v - np.median(v))) * 1.4826 / np.sqrt(2.0))


def _spectral_checks(med_spec, wl, joins_nm, rules, kinds=None):
    """Spikes / join steps of the scene-median spectrum. Only over reflective channels and only when their
    sampling is spectrometer-like (median spacing <= max_spectral_spacing_nm): for discrete-band imagers
    (MASTER / eMAS / ABI) the second difference across band gaps and radiance units is not a defect."""
    n = len(med_spec)
    spike = np.zeros(n)
    jump = np.zeros(n)
    if wl is None or n < 5:
        return spike, jump
    refl = np.array([k != "emissive" for k in (kinds or [""] * n)]) & np.isfinite(wl)
    if refl.sum() < 5:
        return spike, jump
    if np.median(np.diff(np.sort(wl[refl]))) > rules.max_spectral_spacing_nm:
        return spike, jump
    idx = np.where(refl)[0]
    sp, jp = _spectral_core(np.asarray(med_spec, float)[idx], wl[idx], joins_nm)
    spike[idx], jump[idx] = sp, jp
    return spike, jump


def _spectral_core(med_spec, wl, joins_nm):
    n = len(med_spec)
    spike = np.zeros(n)
    jump = np.zeros(n)
    order = np.argsort(wl)
    s = np.asarray(med_spec, float)[order]
    sec = np.full(n, np.nan)
    sec[1:-1] = np.abs(s[2:] - 2 * s[1:-1] + s[:-2])
    fin = np.isfinite(sec)
    if fin.sum() >= 5:
        m = np.nanmedian(sec)
        mad = np.nanmedian(np.abs(sec - m)) * 1.4826 + 1e-12
        z = (sec - m) / mad
        spike[order] = np.nan_to_num(z)
    w_sorted = np.asarray(wl, float)[order]
    for j in joins_nm or []:
        k = int(np.searchsorted(w_sorted, j))
        if 2 <= k <= n - 2:
            left = np.median(s[max(k - 3, 0):k])
            right = np.median(s[k:k + 3])
            rel = abs(right - left) / max(abs(left) + abs(right), 1e-12) * 2
            # expected smooth change across the join: extrapolate the left slope
            jump[order[k]] = rel
    return spike, jump


def run_channel_qc(cube, channels: list[dict] | None = None, rules: ChannelRules | dict | None = None,
                   stable=None, joins_nm=None, sza=None) -> dict[str, Any]:
    """
    cube: (C, H, W) float array. channels: list of per-channel dicts with optional keys
      name, wavelength_nm, kind (reflective | emissive | polarization | other), n_detectors, saturation,
      saturation_is_signal (bool), valid_min, valid_max, required (bool).
    stable: optional (H, W) bool mask of stable surface pixels for registration (no smoke / fire / cloud / water).
    Returns {"channels": DataFrame, "scene": dict(status, reasons, drop_channels, censored_channels, ...)}.
    """
    rules = rules if isinstance(rules, ChannelRules) else ChannelRules.from_dict(rules)
    cube = np.asarray(cube, dtype=np.float64)
    if cube.ndim == 2:
        cube = cube[None]
    C, H, W = cube.shape
    channels = list(channels or [{} for _ in range(C)])
    if len(channels) != C:
        raise ValueError(f"{len(channels)} channel descriptors for {C} channels")
    names = [c.get("name", str(i)) for i, c in enumerate(channels)]
    wl = np.array([c.get("wavelength_nm", np.nan) for c in channels], float)
    have_wl = np.isfinite(wl).sum() >= 5
    rows, med_spec = [], []
    valid_masks = []
    # sensed footprint: pixels where any channel holds a finite, non-fill value. Ortho / terrain-projected
    # airborne lines (AVIRIS ort_img, AirMSPI L1B2) fill most of their north-up raster outside the swath.
    fp = np.zeros((H, W), bool)
    for i, ch in enumerate(channels):
        b = cube[i]
        g = np.isfinite(b)
        for fv in tuple(ch.get("fill_values", rules.fill_values) or ()):
            g &= ~np.isclose(b, fv)
        fp |= g
    if not rules.footprint_relative or not fp.any():
        fp = np.ones((H, W), bool)
    nfp = float(fp.sum())
    night = False
    if sza is not None:
        z = np.asarray(sza, float)
        night = bool(np.isfinite(z).any() and np.nanmedian(z) > rules.night_sza_deg)
    for i, ch in enumerate(channels):
        b = cube[i]
        vmin = ch.get("valid_min", rules.valid_min)
        vmax = ch.get("valid_max", rules.valid_max)
        fills = tuple(ch.get("fill_values", rules.fill_values) or ())
        nonfin = ~np.isfinite(b)
        isfill = np.zeros_like(nonfin)
        for fv in fills:
            isfill |= np.isclose(b, fv, equal_nan=False)
        low = (b < vmin) if vmin is not None else np.zeros_like(nonfin)
        high = (b > vmax) if vmax is not None else np.zeros_like(nonfin)
        sat_level = ch.get("saturation")
        sat = (b >= sat_level) & ~nonfin & ~isfill if sat_level is not None else np.zeros_like(nonfin)
        invalid = nonfin | isfill | low | (high & ~sat)
        ok = ~invalid & ~sat
        valid_masks.append(ok)
        n = b.size
        sigma = _noise_sigma(b, ok)
        med = float(np.median(b[ok])) if ok.any() else np.nan
        snr = med / sigma if sigma and np.isfinite(sigma) and sigma > 0 else np.nan
        stripe, det_pow, stripe_axis, stripe_std = _line_profile_stats(b, ok, ch.get("n_detectors"))
        stripe_amp = stripe_std / sigma if sigma and np.isfinite(sigma) and sigma > 0 else 0.0
        stripe_amp_d = np.nan
        if (ch.get("kind", "") in rules.destripe_kinds and stripe_axis == rules.destripe_axis
                and stripe_amp > rules.min_striping_amplitude):
            d, _ = destripe_lines(b, ok, rules.destripe_axis, rules.destripe_iters)
            okd = np.isfinite(d)
            _, _, _, std2 = _line_profile_stats(d, okd, None)
            stripe_amp_d = std2 / sigma
        med_spec.append(med)
        def fr(m):
            return float((m & fp).sum() / nfp)
        rows.append(dict(channel=i, name=names[i], wavelength_nm=wl[i], kind=ch.get("kind", ""),
                         frac_nonfinite=fr(nonfin), frac_fill=fr(isfill), frac_below_min=fr(low),
                         frac_above_max=fr(high & ~sat), frac_saturated=fr(sat),
                         frac_invalid=fr(invalid), frac_valid=fr(ok), median=med, noise_sigma=sigma,
                         snr=snr, striping_ratio=stripe, striping_axis=stripe_axis, detector_power=det_pow,
                         striping_amplitude=stripe_amp, striping_amplitude_destriped=stripe_amp_d,
                         min=float(np.nanmin(b[ok])) if ok.any() else np.nan,
                         max=float(np.nanmax(b[ok])) if ok.any() else np.nan,
                         saturation_is_signal=bool(ch.get("saturation_is_signal", False)),
                         required=bool(ch.get("required", names[i] in rules.required_channels))))
        del n
    df = pd.DataFrame(rows)
    kinds = [c.get("kind", "") for c in channels]
    spike, jump = _spectral_checks(med_spec, wl if have_wl else None, joins_nm, rules, kinds)
    df["spectral_spike_z"] = spike
    df["join_step"] = jump
    absorb = np.zeros(C, bool)
    for lo, hi in rules.absorption_windows_nm or []:
        absorb |= (wl >= lo) & (wl <= hi)
    df["in_absorption_window"] = absorb

    # interband registration on a centre crop, against the reference channel
    ref_i = rules.registration_reference
    if isinstance(ref_i, str):
        ref_i = names.index(ref_i) if ref_i in names else None
    if ref_i is None:
        cand = df[(df.frac_valid > 0.5) & ~df.in_absorption_window]
        ref_i = int(cand.snr.fillna(-1).idxmax()) if len(cand) else 0
    m = min(rules.registration_max_pixels, H, W)
    r0, c0 = (H - m) // 2, (W - m) // 2
    crop = (slice(r0, r0 + m), slice(c0, c0 + m))
    st = None if stable is None else np.asarray(stable, bool)[crop]
    # emissive bands are registered to an emissive reference: reflective vs thermal scenes differ in content
    # (smoke is bright in the visible, fire in the MWIR) and the correlation peak between them is not a shift
    grp = ["emissive" if k == "emissive" else "reflective" for k in kinds]
    refs = {grp[ref_i]: ref_i}
    for g in set(grp) - set(refs):
        cand = df[(df.frac_valid > 0.5) & ~df.in_absorption_window & (np.array(grp) == g)]
        refs[g] = int(cand.snr.fillna(-1).idxmax()) if len(cand) else None
    shifts = []
    for i in range(C):
        r_i = refs.get(grp[i])
        if i == r_i or r_i is None or m < 32:
            shifts.append((0.0, 0.0, np.inf if i == r_i else 0.0))
            continue
        a = np.where(valid_masks[r_i][crop], cube[r_i][crop], np.nan)
        b = np.where(valid_masks[i][crop], cube[i][crop], np.nan)
        shifts.append(R.phase_correlation(a, b, st, st, max_shift=max(4, int(4 * rules.max_interband_shift_px))))
    dy = np.array([s[0] for s in shifts], float)
    dx = np.array([s[1] for s in shifts], float)
    conf = np.array([s[2] for s in shifts], float) >= rules.min_registration_ratio
    for g in set(grp):
        k = conf & (np.array(grp) == g)
        if k.sum() >= 3:
            # consensus frame: a misregistered reference would otherwise make every other band look shifted
            gm = np.array(grp) == g
            dy[gm], dx[gm] = dy[gm] - np.nanmedian(dy[k]), dx[gm] - np.nanmedian(dx[k])
    df["reg_dy_px"] = dy
    df["reg_dx_px"] = dx
    df["reg_peak_ratio"] = [s[2] for s in shifts]
    df["reg_shift_px"] = np.hypot(df.reg_dy_px, df.reg_dx_px)
    df["registration_reference"] = names[ref_i]

    max_d = rules.min_striping_amplitude if rules.max_destriped_amplitude is None else rules.max_destriped_amplitude
    excluded = set(rules.exclude_channels)
    destripe_flags = []
    status, reasons = [], []
    for _, r in df.iterrows():
        why = []
        hard = False               # failures that are not explained by low signal (absorption channels stay bad)
        if str(r["name"]) in excluded:
            destripe_flags.append(False)
            status.append(BAD)
            reasons.append("excluded by configuration")
            continue
        if r.frac_invalid > rules.max_invalid_frac:
            why.append(f"invalid {r.frac_invalid:.2f}")
        if r.frac_saturated > rules.max_saturated_frac and not r.saturation_is_signal:
            why.append(f"saturated {r.frac_saturated:.3f}")
            hard = True
        if rules.min_snr is not None and np.isfinite(r.snr) and r.snr < rules.min_snr and not r.in_absorption_window:
            why.append(f"snr {r.snr:.1f}")
        # a ratio alone flags clean scenes: when the cross-direction offsets are ~0 any tiny line offset gives a
        # large ratio. Stripes must also be large against the pixel noise to matter.
        visible = r.striping_amplitude > rules.min_striping_amplitude
        striped = (r.striping_ratio > rules.max_striping_ratio or r.detector_power > rules.max_detector_power) \
            and visible
        removable = striped and np.isfinite(r.striping_amplitude_destriped) and r.striping_amplitude_destriped <= max_d
        destripe_flags.append(bool(removable))
        if removable:
            note = (f"destripe ({r.striping_axis}, amplitude {r.striping_amplitude:.2f} -> "
                    f"{r.striping_amplitude_destriped:.2f})")
        else:
            note = ""
            if r.striping_ratio > rules.max_striping_ratio and visible:
                why.append(f"striping {r.striping_ratio:.1f} ({r.striping_axis}, amplitude "
                           f"{r.striping_amplitude:.2f}" + (f", {r.striping_amplitude_destriped:.2f} after destriping"
                                                           if np.isfinite(r.striping_amplitude_destriped) else "")
                           + ")")
            if r.detector_power > rules.max_detector_power and visible:
                why.append(f"detector-period power {r.detector_power:.2f}")
        if abs(r.spectral_spike_z) > rules.max_spectral_spike and not r.in_absorption_window:
            why.append(f"spectral spike z={r.spectral_spike_z:.1f}")
        if r.join_step > rules.max_join_step:
            why.append(f"spectrometer-join step {r.join_step:.2f}")
            hard = True
        reg_conf = r.reg_peak_ratio >= rules.min_registration_ratio
        if reg_conf and r.reg_shift_px > rules.max_interband_shift_px:
            why.append(f"interband shift {r.reg_shift_px:.2f} px")
            hard = True
        if night and r.kind != "emissive":
            status.append(LOW_INFO)
            reasons.append("night (solar zenith > %g)" % rules.night_sza_deg + (": " + "; ".join(why) if why else ""))
            continue
        if why and r.in_absorption_window and not hard:
            status.append(LOW_INFO)
            why.insert(0, "absorption window")
        elif why:
            status.append(BAD)
        elif r.in_absorption_window:
            status.append(LOW_INFO)
            why.append("absorption window")
        elif r.saturation_is_signal and r.frac_saturated > 0:
            status.append(CENSORED)
            why.append(f"saturation kept as censored signal ({r.frac_saturated:.4f})")
        else:
            status.append(GOOD)
        if note:
            why.append(note)
        if not reg_conf and r.channel not in refs.values() and m >= 32:
            why.append("interband registration unconfirmed (weak peak)")
        reasons.append("; ".join(why))
    df["status"] = status
    df["reason"] = reasons
    df["destripe"] = destripe_flags
    df["excluded"] = df["name"].astype(str).isin(excluded)

    dropped = df[df.status == BAD]
    bad = dropped[~dropped.excluded]
    scene_reasons = []
    if len(bad) and bad.required.any():
        scene_status = REJECTED
        scene_reasons.append("required channel bad: " + ",".join(bad[bad.required].name))
    elif len(bad) > rules.max_bad_frac_for_restricted * C:
        scene_status = REJECTED
        scene_reasons.append(f"{len(bad)}/{C} channels bad")
    elif len(bad):
        scene_status = RESTRICTED
        scene_reasons.append(f"{len(bad)} channel(s) dropped: " + ",".join(bad.name))
    else:
        scene_status = ACCEPTED
    return {"channels": df,
            "scene": dict(status=scene_status, reasons="; ".join(scene_reasons),
                          drop_channels=[int(i) for i in dropped.channel],
                          drop_channel_names=list(dropped.name),
                          destripe_channels=list(df[df.destripe & (df.status != BAD)].name),
                          destripe_axis=rules.destripe_axis,
                          low_information_channels=list(df[df.status == LOW_INFO].name),
                          censored_channels=list(df[df.status == CENSORED].name),
                          n_channels=C, registration_reference=names[ref_i], footprint_frac=nfp / (H * W),
                          night=night)}
