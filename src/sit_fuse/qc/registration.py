"""
Sub-pixel image registration helpers shared by interband, view-to-view and image-to-reference QC.

Images are compared on gradient magnitude (after robust normalization) so registration does not depend on the
spectral contrast between bands / sensors. Smoke, fire, cloud and water can be excluded with `stable` masks:
registration must be measured on stable surface features, never on evolving plumes or fire fronts.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def _prep(a, stable=None):
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a) if stable is None else (np.isfinite(a) & np.asarray(stable, bool))
    if ok.sum() < 16:
        return None, ok
    med = np.median(a[ok])
    mad = np.median(np.abs(a[ok] - med)) * 1.4826 + 1e-12
    z = np.where(ok, (a - med) / mad, 0.0)
    z = np.clip(z, -8, 8)
    g = np.hypot(ndi.sobel(z, 0), ndi.sobel(z, 1))
    g[~ndi.binary_erosion(ok, iterations=1)] = 0.0
    return g, ok


def texture(a, stable=None) -> float:
    """Mean gradient magnitude of the normalized image over valid / stable pixels (0 = featureless)."""
    g, ok = _prep(a, stable)
    return 0.0 if g is None else float(g[ok].mean())


def phase_correlation(a, b, stable_a=None, stable_b=None, max_shift=None):
    """
    Shift (dy, dx) such that b(y, x) ~ a(y - dy, x - dx), i.e. b is a moved by (dy, dx), with sub-pixel parabolic
    peak refinement. Returns (dy, dx, peak_ratio); peak_ratio = peak / second-highest-region peak (>~ 3 is a
    confident match; near 1 means no reliable registration).
    """
    ga, _ = _prep(a, stable_a)
    gb, _ = _prep(b, stable_b)
    if ga is None or gb is None or ga.shape != gb.shape:
        return np.nan, np.nan, 0.0
    win = np.outer(np.hanning(ga.shape[0]), np.hanning(ga.shape[1]))
    Fa, Fb = np.fft.fft2(ga * win), np.fft.fft2(gb * win)
    R = Fb * np.conj(Fa)
    R /= np.abs(R) + 1e-12
    c = np.real(np.fft.ifft2(R))
    c = np.fft.fftshift(c)
    cy, cx = np.array(c.shape) // 2
    if max_shift is not None:
        m = int(max_shift)
        sub = np.full_like(c, -np.inf)
        sub[max(cy - m, 0):cy + m + 1, max(cx - m, 0):cx + m + 1] = c[max(cy - m, 0):cy + m + 1,
                                                                      max(cx - m, 0):cx + m + 1]
        c_use = sub
    else:
        c_use = c
    py, px = np.unravel_index(np.argmax(c_use), c.shape)
    peak = c[py, px]

    def _par(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0.0 if abs(d) < 1e-12 else 0.5 * (m1 - p1) / d

    dy = py - cy + (_par(c[py - 1, px], peak, c[py + 1, px]) if 0 < py < c.shape[0] - 1 else 0.0)
    dx = px - cx + (_par(c[py, px - 1], peak, c[py, px + 1]) if 0 < px < c.shape[1] - 1 else 0.0)
    c2 = c.copy()
    c2[max(py - 2, 0):py + 3, max(px - 2, 0):px + 3] = -np.inf
    second = np.max(c2[np.isfinite(c2)]) if np.isfinite(c2).any() else 0.0
    ratio = float(peak / second) if second > 0 else float("inf")
    return float(dy), float(dx), ratio


def tile_offsets(img, ref, tile=64, step=None, stable=None, min_texture=0.05, min_ratio=2.5, max_shift=None):
    """
    Block-wise registration of img against ref (same grid). Returns a list of dicts
    {row, col (tile centre, pixels), dy, dx, ratio, texture, used} where `used` marks confident tiles.
    """
    img = np.asarray(img, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    H, W = img.shape
    step = step or tile
    out = []
    for r0 in range(0, max(H - tile + 1, 1), step):
        for c0 in range(0, max(W - tile + 1, 1), step):
            a = ref[r0:r0 + tile, c0:c0 + tile]
            b = img[r0:r0 + tile, c0:c0 + tile]
            if a.shape != (tile, tile):
                continue
            st = None if stable is None else stable[r0:r0 + tile, c0:c0 + tile]
            if st is not None and st.mean() < 0.5:
                out.append(dict(row=r0 + tile / 2, col=c0 + tile / 2, dy=np.nan, dx=np.nan, ratio=0.0,
                                texture=0.0, used=False, reason="unstable_surface"))
                continue
            tex = min(texture(a, st), texture(b, st))
            if tex < min_texture:
                out.append(dict(row=r0 + tile / 2, col=c0 + tile / 2, dy=np.nan, dx=np.nan, ratio=0.0,
                                texture=tex, used=False, reason="low_texture"))
                continue
            dy, dx, ratio = phase_correlation(a, b, st, st, max_shift=max_shift)
            ok = np.isfinite(dy) and ratio >= min_ratio
            out.append(dict(row=r0 + tile / 2, col=c0 + tile / 2, dy=dy, dx=dx, ratio=ratio, texture=tex,
                            used=bool(ok), reason="" if ok else "weak_peak"))
    return out


def shift_image(a, dy, dx, order=1):
    """a moved by (dy, dx) pixels (NaN outside); used by tests and registration-perturbation experiments."""
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a)
    s = ndi.shift(np.where(ok, a, 0.0), (dy, dx), order=order, mode="constant", cval=np.nan)
    m = ndi.shift(ok.astype(float), (dy, dx), order=0, mode="constant", cval=0.0) > 0.5
    return np.where(m, s, np.nan)
