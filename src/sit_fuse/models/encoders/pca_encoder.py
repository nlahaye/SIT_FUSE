
import numpy as np
import torch
import torch.nn as nn

import sklearn
from sklearn.decomposition import PCA


# LAPACK (via scipy) indexes with 32-bit ints: a full SVD of X fails once X.size exceeds this.
LAPACK_MAX_ELEMENTS = np.iinfo(np.int32).max
# covariance_eigh builds an n_features x n_features matrix; above this, use randomized SVD.
COV_EIGH_MAX_FEATURES = 30000
# n_samples / n_features ratio above which covariance_eigh replaces a full SVD (sklearn's own rule)
TALL_RATIO = 10


# Fill handling. A row (pixel / sample) is fill if any feature is non-finite, has |x| >= FILL_ABS_MAX
# (NetCDF default fill 9.96921e36 and similar sentinels survive the non-finite check) or equals one of
# FILL_VALUES. The settings are stored on the fitted sklearn PCA (sf_fill_values / sf_fill_abs_max), so
# pca.pkl carries them to finetune_dc_mlp_head, the heir stage and the head export.
FILL_VALUES = (-9999.0, -999.0)
FILL_ABS_MAX = 1e30


def fill_rows(x, fill_values=FILL_VALUES, fill_abs_max=FILL_ABS_MAX, chunk=1_000_000):
    """Boolean (n_rows,) mask of fill rows of a 2-D array; evaluated in row chunks to bound memory."""
    bad = np.zeros(x.shape[0], dtype=bool)
    for i in range(0, x.shape[0], chunk):
        b = x[i:i + chunk]
        m = ~np.isfinite(b)
        if fill_abs_max is not None:
            with np.errstate(invalid="ignore"):
                m |= np.abs(b) >= fill_abs_max
        for v in fill_values or ():
            m |= b == v
        bad[i:i + chunk] = m.any(axis=1)
    return bad


def _sklearn_has_covariance_eigh():
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    return (major, minor) >= (1, 5)


def choose_svd_solver(n_samples, n_features, requested="auto"):
    """'full' while LAPACK can index X; otherwise covariance_eigh (exact, same result,
    n_features^2 memory) or randomized SVD for very wide inputs."""
    if requested not in (None, "auto"):
        return requested
    if (n_samples >= TALL_RATIO * n_features and n_features <= COV_EIGH_MAX_FEATURES
            and _sklearn_has_covariance_eigh()):
        # tall-skinny input (e.g. 2M x 144 GOES pixels): eigendecompose the p x p covariance
        # instead of a dense LAPACK SVD of X, which can stall for hours on one core
        return "covariance_eigh"
    if n_samples * n_features < LAPACK_MAX_ELEMENTS:
        return "full"
    if n_features <= COV_EIGH_MAX_FEATURES and _sklearn_has_covariance_eigh():
        return "covariance_eigh"
    return "randomized"


def _truncate_to_variance(pca, target):
    """Keep the leading components whose cumulative explained-variance ratio reaches target
    (randomized SVD needs an integer n_components, so 0.99 is applied afterwards)."""
    k = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), target) + 1)
    k = min(k, pca.components_.shape[0])
    for attr in ("components_", "explained_variance_", "explained_variance_ratio_", "singular_values_"):
        setattr(pca, attr, getattr(pca, attr)[:k])
    pca.n_components_ = k
    pca.n_components = k
    return pca


class PCAEncoder(nn.Module):
    #I dont allow for variation of n_clusters in each prototype, as SWAV does
    def __init__(self, n_components=0.99, svd_solver='full', random_state=None, whiten=False,
                 fill_values=FILL_VALUES, fill_abs_max=FILL_ABS_MAX):
        super(PCAEncoder, self).__init__()
        self.fill_values = tuple(float(v) for v in (fill_values or ()))
        self.fill_abs_max = None if fill_abs_max is None else float(fill_abs_max)

        self.n_components = n_components
        self.random_state = random_state
        self.whiten = bool(whiten)
        self.pca = PCA(n_components=n_components, svd_solver = svd_solver, whiten=self.whiten)


    def fit(self, x, svd_solver="auto", max_components=1024):
        """Fit self.pca, picking a solver that does not overflow LAPACK on large inputs.
        The fitted object is a plain sklearn PCA, so pca.pkl loading is unchanged."""
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        x = np.asarray(x)
        x = x.reshape(x.shape[0], -1)
        n_samples, n_features = x.shape
        solver = choose_svd_solver(n_samples, n_features, svd_solver)

        n_comp = self.n_components
        frac = isinstance(n_comp, float) and 0 < n_comp < 1
        if n_comp is not None and not frac:
            n_comp = int(n_comp)
            if n_comp > min(n_samples, n_features):
                # fixed component count above the input width (e.g. 256 on a 144-feature GOES input): keep all
                print(f"PCAEncoder: n_components={n_comp} > min({n_samples}, {n_features}); "
                      f"using {min(n_samples, n_features)}", flush=True)
                n_comp = min(n_samples, n_features)
        if n_comp is None and solver == "randomized":
            n_comp = int(min(max_components, n_samples, n_features))
        if solver == "randomized" and frac:
            n_comp = int(min(max_components, n_samples, n_features))
        if solver == "full" and n_samples * n_features >= LAPACK_MAX_ELEMENTS:
            # explicit 'full' on an oversized matrix: fit on the largest row subset LAPACK can index
            rows = LAPACK_MAX_ELEMENTS // n_features - 1
            rng = np.random.default_rng(self.random_state)
            x = x[np.sort(rng.choice(n_samples, rows, replace=False))]
            print(f"PCAEncoder: svd_solver='full' on {n_samples}x{n_features} exceeds LAPACK limits; "
                  f"fitting on {rows} random rows", flush=True)

        if solver == "covariance_eigh" and x.dtype != np.float64:
            # covariance accumulates over millions of rows; float32 loses precision or overflows
            x = x.astype(np.float64, copy=False)
        bad = fill_rows(x, self.fill_values, self.fill_abs_max)
        if bad.any():
            print(f"PCAEncoder: dropping {int(bad.sum())} of {x.shape[0]} rows with fill values "
                  f"(non-finite, |x| >= {self.fill_abs_max:g} or in {list(self.fill_values)})", flush=True)
            x = x[~bad]
        del bad
        if x.shape[0] < 2:
            raise ValueError("PCAEncoder: fewer than 2 non-fill training rows; check the training files, "
                             "delete_chans and the fill settings (pca.fill_values / fill_abs_max)")
        std = x.std(axis=0)
        n_const = int((std == 0).sum())
        if n_const:
            print(f"PCAEncoder: {n_const} of {n_features} features are constant over the training rows", flush=True)
        print(f"PCAEncoder: value range [{float(x.min()):.4g}, {float(x.max()):.4g}]", flush=True)
        print(f"PCAEncoder: fitting {x.shape[0]}x{n_features} ({x.dtype}) with svd_solver='{solver}', "
              f"n_components={n_comp}, whiten={self.whiten}", flush=True)
        self.pca = PCA(n_components=n_comp, svd_solver=solver, random_state=self.random_state, whiten=self.whiten)
        self.pca.fit(x)
        if solver == "randomized" and frac:
            _truncate_to_variance(self.pca, self.n_components)
        ev = np.asarray(self.pca.explained_variance_, float)
        if not np.isfinite(ev).all() or not np.isfinite(self.pca.components_).all() or ev.sum() <= 0:
            raise ValueError(
                f"PCAEncoder: fit is degenerate (explained_variance_ finite={bool(np.isfinite(ev).all())}, "
                f"sum={float(np.nansum(ev)):.4g}; rows={x.shape[0]}, value range "
                f"[{float(x.min()):.4g}, {float(x.max()):.4g}], {n_const} constant features). "
                "Check the training data for remaining fill values.")
        pos = ev > ev.max() * 1e-12
        if self.whiten and not pos.all():
            # whitening divides by sqrt(explained_variance_): drop zero-variance components instead of
            # producing inf / NaN embeddings
            k = int(pos.sum())
            print(f"PCAEncoder: {len(ev) - k} components have ~zero variance; keeping {k} for whitening", flush=True)
            for attr in ("components_", "explained_variance_", "explained_variance_ratio_", "singular_values_"):
                setattr(self.pca, attr, getattr(self.pca, attr)[:k])
            self.pca.n_components_ = k
            self.pca.n_components = k
        self.pca.sf_fill_values = self.fill_values
        self.pca.sf_fill_abs_max = self.fill_abs_max
        print(f"PCAEncoder: kept {self.pca.n_components_} components, explained variance "
              f"{float(np.sum(self.pca.explained_variance_ratio_)):.4f}", flush=True)
        return self


    def get_output_shape(self, image_dim):
        return (image_dim[0], self.pca.components_.shape[0])



    def forward(self, x):
        """PCA transform; fill rows (see fill_rows) are replaced by the PCA mean first, so they map to the
        zero embedding instead of NaN / inf. Settings come from the fitted PCA when pca.pkl has them."""
        x = np.asarray(x)
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]) if x.ndim != 2 else x
        fv = getattr(self.pca, "sf_fill_values", self.fill_values if hasattr(self, "fill_values") else FILL_VALUES)
        fm = getattr(self.pca, "sf_fill_abs_max", self.fill_abs_max if hasattr(self, "fill_abs_max") else FILL_ABS_MAX)
        bad = fill_rows(x2, fv, fm)
        if bad.any():
            x2 = x2.copy()
            x2[bad] = self.pca.mean_.astype(x2.dtype, copy=False)
        y = self.pca.transform(x2)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        return y.reshape(*shape[:-1], y.shape[-1]) if x.ndim != 2 else y

