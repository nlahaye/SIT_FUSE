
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
    def __init__(self, n_components=0.99, svd_solver='full', random_state=None, whiten=False):
        super(PCAEncoder, self).__init__()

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
        finite = np.isfinite(x)
        if not finite.all():
            bad = int((~finite).any(axis=1).sum())
            print(f"PCAEncoder: dropping {bad} rows with non-finite values", flush=True)
            x = x[finite.all(axis=1)]
        del finite
        print(f"PCAEncoder: value range [{float(x.min()):.4g}, {float(x.max()):.4g}]", flush=True)
        print(f"PCAEncoder: fitting {x.shape[0]}x{n_features} ({x.dtype}) with svd_solver='{solver}', "
              f"n_components={n_comp}, whiten={self.whiten}", flush=True)
        self.pca = PCA(n_components=n_comp, svd_solver=solver, random_state=self.random_state, whiten=self.whiten)
        self.pca.fit(x)
        if solver == "randomized" and frac:
            _truncate_to_variance(self.pca, self.n_components)
        print(f"PCAEncoder: kept {self.pca.n_components_} components, explained variance "
              f"{float(np.sum(self.pca.explained_variance_ratio_)):.4f}", flush=True)
        return self


    def get_output_shape(self, image_dim):
        return (image_dim[0], self.pca.components_.shape[0])



    def forward(self, x):
        return self.pca.transform(x)

