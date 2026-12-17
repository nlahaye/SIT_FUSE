"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Fine pixel -> coarse reference cell operators.

A coarse reference (ABI FDC 2 km, VIIRS 375 m, HMS polygons rasterised at 0.01 deg, ...) observes a weighted
average of the fine-scale truth inside its footprint. `footprint_matrix` returns a sparse, row-normalised operator
A (n_cells x n_fine) so the coarse fraction is f = A @ x_fine. The footprint is a box (the cell) or a Gaussian
point-spread function over the 3 x 3 neighbouring cells (psf_sigma in coarse pixels). A sub-pixel shift (geolocation
error, parallax of an elevated plume, advection between acquisition times) is applied in metres before the cell
lookup, so alignment can be marginalised over candidate shifts.
"""
from __future__ import annotations

import numpy as np


def _centers(transform, shape):
    H, W = shape
    c, r = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = transform.c + c * transform.a + r * transform.b
    y = transform.f + c * transform.d + r * transform.e
    return x, y


def _is_geographic(crs):
    try:
        from rasterio.crs import CRS
        return CRS.from_user_input(crs).is_geographic
    except Exception:  # noqa: BLE001
        return "4326" in str(crs)


def shift_to_crs_units(dx_m, dy_m, crs, lat):
    """East / north shift in metres -> coarse-CRS units (degrees for geographic grids)."""
    if _is_geographic(crs):
        return dx_m / (111320.0 * max(np.cos(np.deg2rad(lat)), 1e-3)), dy_m / 110540.0
    return dx_m, dy_m


def footprint_index(fine_transform, fine_shape, fine_crs, coarse_transform, coarse_shape=None, coarse_crs=None,
                    shift_m=(0.0, 0.0)):
    """Fractional (row, col) position of every fine-pixel centre in the coarse grid (arrays of fine_shape).

    The fine pixels are moved by -shift_m (the reference is displaced by +shift relative to the truth), so a
    reference that sees a plume displaced east by parallax is matched by shift_m = (dx_east, 0)."""
    x, y = _centers(fine_transform, fine_shape)
    coarse_crs = coarse_crs or fine_crs
    if str(coarse_crs) != str(fine_crs):
        from rasterio.warp import transform as warp
        xs, ys = warp(fine_crs, coarse_crs, x.ravel().tolist(), y.ravel().tolist())
        x, y = np.asarray(xs).reshape(fine_shape), np.asarray(ys).reshape(fine_shape)
    if shift_m is not None and (shift_m[0] or shift_m[1]):
        lat = float(np.nanmean(y)) if _is_geographic(coarse_crs) else 0.0
        dx, dy = shift_to_crs_units(float(shift_m[0]), float(shift_m[1]), coarse_crs, lat)
        x, y = x - dx, y - dy
    inv = ~coarse_transform
    col = inv.a * x + inv.b * y + inv.c
    row = inv.d * x + inv.e * y + inv.f
    return row, col


def footprint_matrix(row, col, coarse_shape, valid=None, psf_sigma=None, min_cover=0.5, fine_per_cell=None):
    """Sparse row-normalised operator A (n_cells x n_fine) and the flat coarse-cell ids of its rows.

    row, col     fractional coarse positions of each fine pixel (footprint_index)
    valid        fine pixels that carry a cluster label (others never enter a footprint)
    psf_sigma    None = box footprint (the cell); else Gaussian PSF width in coarse pixels over 3 x 3 cells
    min_cover    a cell is kept when its valid fine coverage >= min_cover of the expected fine pixels per cell
    fine_per_cell expected fine pixels per coarse cell (default: from the median of the interior cells)
    """
    from scipy import sparse
    H, W = coarse_shape
    n_fine = row.size
    r, c = np.asarray(row).ravel(), np.asarray(col).ravel()
    v = np.ones(n_fine, bool) if valid is None else np.asarray(valid, bool).ravel()
    v &= np.isfinite(r) & np.isfinite(c)
    fi = np.flatnonzero(v)
    ri, ci = np.floor(r[fi]).astype(np.int64), np.floor(c[fi]).astype(np.int64)
    if psf_sigma:
        rows_, cols_, w_ = [], [], []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = ri + dr, ci + dc
                d2 = (r[fi] - (rr + 0.5)) ** 2 + (c[fi] - (cc + 0.5)) ** 2
                rows_.append(rr)
                cols_.append(cc)
                w_.append(np.exp(-0.5 * d2 / float(psf_sigma) ** 2))
                if dr == 0 and dc == 0:
                    home = (rr, cc)
        rr, cc, ww = np.concatenate(rows_), np.concatenate(cols_), np.concatenate(w_)
        ff = np.tile(fi, 9)
    else:
        rr, cc, ww, ff = ri, ci, np.ones(len(fi)), fi
        home = (ri, ci)
    ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    cell = rr[ok] * W + cc[ok]
    # coverage is judged on the home cell of each fine pixel (box membership), independent of the PSF
    hr, hc = home
    hok = (hr >= 0) & (hr < H) & (hc >= 0) & (hc < W)
    hcell, hcnt = np.unique(hr[hok] * W + hc[hok], return_counts=True)
    if not len(hcell):
        return sparse.csr_matrix((0, n_fine)), np.zeros(0, np.int64)
    if fine_per_cell is None:
        fine_per_cell = float(np.percentile(hcnt, 90))
    keep = hcell[hcnt >= min_cover * fine_per_cell]
    m = np.isin(cell, keep)
    ids, rix = np.unique(cell[m], return_inverse=True)
    A = sparse.coo_matrix((ww[ok][m], (rix, ff[ok][m])), shape=(len(ids), n_fine)).tocsr()
    s = np.asarray(A.sum(1)).ravel()
    s[s == 0] = 1.0
    A = sparse.diags(1.0 / s) @ A
    return A.tocsr(), ids


def pixel_matrix(valid):
    """Identity operator on the valid fine pixels (a fine reference observed on the cluster grid)."""
    from scipy import sparse
    v = np.flatnonzero(np.asarray(valid, bool).ravel())
    A = sparse.coo_matrix((np.ones(len(v)), (np.arange(len(v)), v)), shape=(len(v), np.asarray(valid).size))
    return A.tocsr(), v


def fine_per_cell_from_res(fine_res, coarse_res):
    """Expected fine pixels per coarse cell from the two resolutions (same units)."""
    return (float(coarse_res) / float(fine_res)) ** 2


def cluster_operator(A, cluster_idx, n_clusters):
    """M = A @ onehot(cluster_idx): coarse-cell x cluster weights, so the cell fraction is f = M @ theta.
    cluster_idx: contiguous cluster index per fine pixel (flat), -1 = no cluster (excluded; rows renormalised)."""
    from scipy import sparse
    A = A.tocoo()
    k = np.asarray(cluster_idx).ravel()[A.col]
    m = k >= 0
    M = sparse.coo_matrix((A.data[m], (A.row[m], k[m])), shape=(A.shape[0], n_clusters)).tocsr()
    s = np.asarray(M.sum(1)).ravel()
    s[s == 0] = 1.0
    return (sparse.diags(1.0 / s) @ M).tocsr()
