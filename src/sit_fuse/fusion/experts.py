"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Instruments as experts: context-gated fusion of calibrated per-instrument probability products.

Each expert is one calibrated instrument product (e.g. ABI-G17 smoke, VIIRS fire, AirMSPI polarimetric smoke),
described by the lenses it sees the scene through:
    spectral  - band coverage (UV, VNIR, SWIR, MWIR/TIR, hyperspectral, polarimetric, multi-angle, lidar profile)
    spatial   - ground sampling distance (m)
    temporal  - revisit / cadence and the time offset of its scene from the analysis time
    view      - viewing geometry (nadir, oblique, multi-angle, limb/profile)
and a dependence_group (experts sharing data or retrieval heritage, e.g. two VIIRS units, or GOES L1b and a GOES-
derived reference). The gate sees per-pixel context (age, resolution ratio, own uncertainty, QC status,
geolocation residual / footprint, view and solar zenith, ...) and decides how much each expert is trusted *there*.

Inputs (per pixel n, expert e, context feature k)
    M  (n, E)     expert logits (NaN = expert absent at this pixel / time)
    S  (n, E)     expert logit-space standard deviation (from ensemble quantiles; 0 when unknown)
    X  (n, E, K)  context features (NaN filled with the training mean)
    y  (n,)       labels (1 / 0) on known reference pixels only
    groups (n,)   independent units (event / day / flight) for out-of-fold fitting and bootstrap

Models
    GatedLogPool      w_e = softplus(a_e + b_e . x_e) * avail_e
                      m_f = c + sum_e w_e m_e ;  s_f^2 = sum_e w_e^2 s_e^2
                      p   = sigmoid(m_f / sqrt(1 + pi s_f^2 / 8))   (probit-style uncertainty attenuation)
                      Weights are not normalised: agreeing independent experts can sharpen, a w_e -> 0 expert is
                      ignored there. Analytic gradients, L-BFGS, L2 on b (and on a toward the prior).
    GatedMixture      pi_e = softmax_e(g_e + h_e . x_e) over available experts ; p = sum_e pi_e p_e
                      (selects one expert where it is clearly better; never sharper than the best expert)
    HierarchicalPool  tier 1: one GatedLogPool per lens group (e.g. temporal = GEO, spatial = high-res LEO /
                      airborne imagers, spectral = hyperspectral / polarimetric / UV); tier 2: a GatedLogPool over
                      the lens outputs with lens-level context (availability, sd, max age).
    Baselines         mean_logit, inverse_variance, noisy_or, max, best_single (by validation log-loss)

Diagnostics
    gate_weights(...)        normalised per-expert weights per pixel ("who is the expert where")
    gate_summary(...)        mean normalised weight per expert by context stratum
    leave_group_out(...)     refit without each dependence group -> added value of each group
    oof_predict(...)         GroupKFold out-of-fold predictions for honest comparison with baselines
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 1e-6
LENSES = ("spectral", "spatial", "temporal", "view")


@dataclass
class ExpertSpec:
    name: str
    instrument: str = ""
    platform: str = ""
    target: str = ""
    lenses: dict = field(default_factory=dict)     # e.g. {"spectral": "polarimetric", "spatial": 10, ...}
    lens_group: str = ""                           # tier-1 group for HierarchicalPool
    dependence_group: str = ""
    gsd_m: float | None = None
    max_age_minutes: float = 60.0
    prior_weight: float = 1.0
    path: str = ""                                 # geo product root / glob
    product_band: str = "p_1"
    q_lo_band: str = "ensemble_p1_q05"
    q_hi_band: str = "ensemble_p1_q95"

    @classmethod
    def from_dict(cls, name, d):
        d = dict(d or {})
        d.setdefault("name", name)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * np.asarray(z, float)))


def sd_from_quantiles(q_lo, q_hi, z=1.6449):
    """Logit-space sd from the 5 / 95 % ensemble quantiles (0 where unavailable)."""
    s = (logit(q_hi) - logit(q_lo)) / (2 * z)
    return np.where(np.isfinite(s) & (s > 0), s, 0.0)


def softplus(u):
    return np.logaddexp(0, u)


def _std_fit(X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN context columns (e.g. no vza band)
        mu = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
    return mu, sd


def _std_apply(X, mu, sd):
    Z = (X - mu) / sd
    return np.where(np.isfinite(Z), Z, 0.0)


class GatedLogPool:
    def __init__(self, l2=1e-2, l2_a=1e-3, maxiter=300, use_context=True, prior_weights=None):
        self.l2, self.l2_a, self.maxiter, self.use_context = l2, l2_a, maxiter, use_context
        self.prior_weights = prior_weights

    # parameter vector: c, a (E), b (E*K)
    def _unpack(self, th, E, K):
        c = th[0]
        a = th[1:1 + E]
        b = th[1 + E:].reshape(E, K) if self.use_context else np.zeros((E, K))
        return c, a, b

    def _forward(self, th, M, S, Z, avail):
        n, E = M.shape
        K = Z.shape[2]
        c, a, b = self._unpack(th, E, K)
        u = a[None, :] + np.einsum("nek,ek->ne", Z, b)
        w = softplus(u) * avail
        m0 = np.where(avail, M, 0.0)
        s0 = np.where(avail, S, 0.0)
        mf = c + (w * m0).sum(1)
        s2 = (w ** 2 * s0 ** 2).sum(1)
        k = np.sqrt(1 + np.pi * s2 / 8)
        z = mf / k
        return dict(u=u, w=w, m0=m0, s0=s0, mf=mf, s2=s2, k=k, z=z)

    def fit(self, M, S, X, y, sample_weight=None):
        M = np.asarray(M, float)
        n, E = M.shape
        S = np.zeros_like(M) if S is None else np.asarray(S, float)
        X = np.zeros((n, E, 0)) if X is None else np.asarray(X, float)
        K = X.shape[2]
        avail = np.isfinite(M)
        self.mu_, self.sd_ = (_std_fit(X.reshape(-1, K)) if K else (np.zeros(0), np.ones(0)))
        Z = _std_apply(X, self.mu_, self.sd_) if K else X
        y = np.asarray(y, float)
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        sw = sw / sw.sum()
        pw = np.ones(E) if self.prior_weights is None else np.asarray(self.prior_weights, float)
        a0 = np.log(np.expm1(np.clip(pw / max(avail.sum(1).mean(), 1), 1e-3, None)))
        th0 = np.r_[0.0, a0, np.zeros(E * K if self.use_context else 0)]

        def f(th):
            F = self._forward(th, M, S, Z, avail)
            z = F["z"]
            ll = np.logaddexp(0, z) - y * z        # -log-likelihood of Bernoulli(sigmoid(z))
            r = (sigmoid(z) - y) * sw              # dL/dz
            dz_dmf = 1 / F["k"]
            dz_ds2 = -z * (np.pi / 8) / (2 * F["k"] ** 2)
            dL_dw = r[:, None] * (F["m0"] * dz_dmf[:, None] + dz_ds2[:, None] * 2 * F["w"] * F["s0"] ** 2)
            dL_du = dL_dw * sigmoid(F["u"]) * avail
            c, a, b = self._unpack(th, E, K)
            g_c = r.dot(dz_dmf)
            g_a = dL_du.sum(0) + self.l2_a * (a - a0)
            loss = (ll * sw).sum() + 0.5 * self.l2_a * ((a - a0) ** 2).sum()
            grads = [np.atleast_1d(g_c), g_a]
            if self.use_context:
                g_b = np.einsum("ne,nek->ek", dL_du, Z) + self.l2 * b
                loss += 0.5 * self.l2 * (b ** 2).sum()
                grads.append(g_b.ravel())
            return loss, np.concatenate(grads)

        res = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=self.maxiter))
        self.theta_, self.E_, self.K_, self.converged_ = res.x, E, K, bool(res.success)
        self.train_loss_ = float(res.fun)
        return self

    def _prep(self, M, S, X):
        M = np.asarray(M, float)
        n, E = M.shape
        S = np.zeros_like(M) if S is None else np.asarray(S, float)
        X = np.zeros((n, E, 0)) if X is None else np.asarray(X, float)
        Z = _std_apply(X, self.mu_, self.sd_) if self.K_ else X
        return M, S, Z, np.isfinite(M)

    def predict(self, M, S=None, X=None, return_all=False):
        M, S, Z, avail = self._prep(M, S, X)
        F = self._forward(self.theta_, M, S, Z, avail)
        p = sigmoid(F["z"])
        p = np.where(avail.any(1), p, np.nan)
        if not return_all:
            return p
        wn = F["w"] / np.maximum(F["w"].sum(1, keepdims=True), 1e-12)
        return dict(p=p, logit=F["mf"], sd=np.sqrt(F["s2"]), weights=F["w"], weights_norm=wn,
                    n_experts=avail.sum(1))

    def gate_weights(self, M, S=None, X=None):
        return self.predict(M, S, X, return_all=True)["weights_norm"]


class GatedMixture:
    def __init__(self, l2=1e-2, maxiter=300, use_context=True):
        self.l2, self.maxiter, self.use_context = l2, maxiter, use_context

    def fit(self, M, S, X, y, sample_weight=None):
        M = np.asarray(M, float)
        n, E = M.shape
        X = np.zeros((n, E, 0)) if X is None else np.asarray(X, float)
        K = X.shape[2]
        avail = np.isfinite(M)
        self.mu_, self.sd_ = (_std_fit(X.reshape(-1, K)) if K else (np.zeros(0), np.ones(0)))
        Z = _std_apply(X, self.mu_, self.sd_) if K else X
        P = np.where(avail, sigmoid(np.nan_to_num(M)), 0.0)
        y = np.asarray(y, float)
        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        sw = sw / sw.sum()

        def f(th):
            g = th[:E]
            h = th[E:].reshape(E, K) if self.use_context else np.zeros((E, K))
            v = g[None] + np.einsum("nek,ek->ne", Z, h)
            vmax = np.max(np.where(avail, v, -1e300), axis=1, keepdims=True)
            ex = np.exp(np.where(avail, v - vmax, -np.inf))
            pi = ex / np.maximum(ex.sum(1, keepdims=True), 1e-300)
            p = np.clip((pi * P).sum(1), EPS, 1 - EPS)
            loss = -(sw * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum()
            dp = -sw * (y / p - (1 - y) / (1 - p))
            dv = dp[:, None] * pi * (P - p[:, None])
            grads = [dv.sum(0)]
            if self.use_context:
                loss += 0.5 * self.l2 * (h ** 2).sum()
                grads.append((np.einsum("ne,nek->ek", dv, Z) + self.l2 * h).ravel())
            return loss, np.concatenate(grads)

        th0 = np.zeros(E + (E * K if self.use_context else 0))
        res = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=self.maxiter))
        self.theta_, self.E_, self.K_, self.converged_ = res.x, E, K, bool(res.success)
        return self

    def predict(self, M, S=None, X=None, return_all=False):
        M = np.asarray(M, float)
        n, E = M.shape
        X = np.zeros((n, E, 0)) if X is None else np.asarray(X, float)
        Z = _std_apply(X, self.mu_, self.sd_) if self.K_ else X
        avail = np.isfinite(M)
        g = self.theta_[:E]
        h = self.theta_[E:].reshape(E, self.K_) if self.use_context else np.zeros((E, self.K_))
        v = g[None] + np.einsum("nek,ek->ne", Z, h)
        vmax = np.max(np.where(avail, v, -1e300), axis=1, keepdims=True)
        ex = np.exp(np.where(avail, v - vmax, -np.inf))
        pi = ex / np.maximum(ex.sum(1, keepdims=True), 1e-300)
        P = np.where(avail, sigmoid(np.nan_to_num(M)), 0.0)
        p = np.where(avail.any(1), (pi * P).sum(1), np.nan)
        if not return_all:
            return p
        return dict(p=p, weights_norm=pi, n_experts=avail.sum(1))

    def gate_weights(self, M, S=None, X=None):
        return self.predict(M, S, X, return_all=True)["weights_norm"]


class HierarchicalPool:
    """Tier 1: GatedLogPool within each lens group; tier 2: GatedLogPool across lens outputs."""

    def __init__(self, groups: dict[str, list[int]], **kw):
        self.groups = {g: list(ix) for g, ix in groups.items() if len(ix)}
        self.kw = kw

    def _tier1(self, M, S, X, fit_y=None):
        Ms, Ss, Xs = [], [], []
        for g, ix in self.groups.items():
            Mi, Si = M[:, ix], (S[:, ix] if S is not None else None)
            Xi = X[:, ix] if X is not None else None
            if fit_y is not None:
                have = np.isfinite(Mi).any(1)
                self.t1_[g] = GatedLogPool(**self.kw).fit(Mi[have], None if Si is None else Si[have],
                                                          None if Xi is None else Xi[have], fit_y[have])
            out = self.t1_[g].predict(Mi, Si, Xi, return_all=True)
            Ms.append(np.where(np.isfinite(out["p"]), logit(out["p"]), np.nan))
            Ss.append(out["sd"])
            age = X[:, ix, 0] if X is not None and X.shape[2] else np.zeros_like(Mi)
            Xs.append(np.c_[out["n_experts"], out["sd"], np.nanmin(np.where(np.isfinite(Mi), age, np.nan), 1)
                            if np.isfinite(Mi).any() else np.zeros(len(Mi))])
        return np.stack(Ms, 1), np.stack(Ss, 1), np.stack(Xs, 1)

    def fit(self, M, S, X, y, sample_weight=None):
        self.t1_ = {}
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            M2, S2, X2 = self._tier1(M, S, X, fit_y=np.asarray(y, float))
        self.t2_ = GatedLogPool(**self.kw).fit(M2, S2, X2, y, sample_weight)
        return self

    def predict(self, M, S=None, X=None, return_all=False):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            M2, S2, X2 = self._tier1(M, S, X)
        out = self.t2_.predict(M2, S2, X2, return_all=True)
        if not return_all:
            return out["p"]
        out["lens_names"] = list(self.groups)
        return out

    def gate_weights(self, M, S=None, X=None):
        return self.predict(M, S, X, return_all=True)["weights_norm"]


# ------------------------------------------------------------------ baselines
def baseline_predict(kind, M, S=None, best_index=None):
    M = np.asarray(M, float)
    avail = np.isfinite(M)
    anyv = avail.any(1)
    P = sigmoid(np.nan_to_num(M))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if kind == "mean_logit":
            p = sigmoid(np.nanmean(M, 1))
        elif kind == "inverse_variance":
            s2 = np.maximum(np.zeros_like(M) if S is None else np.asarray(S, float) ** 2, 0.05)
            w = np.where(avail, 1 / s2, 0.0)
            p = sigmoid((w * np.nan_to_num(M)).sum(1) / np.maximum(w.sum(1), 1e-12))
        elif kind == "noisy_or":
            p = 1 - np.prod(np.where(avail, 1 - P, 1.0), 1)
        elif kind == "max":
            p = np.max(np.where(avail, P, -1.0), 1)
        elif kind == "best_single":
            order = list(best_index) if best_index is not None else list(range(M.shape[1]))
            p = np.full(len(M), np.nan)
            for e in order[::-1]:          # fill with the best available expert
                p = np.where(avail[:, e], P[:, e], p)
            # pixels where none of the ranked experts is present fall back to mean logit
            p = np.where(np.isnan(p) & anyv, sigmoid(np.nanmean(M, 1)), p)
        else:
            raise ValueError(kind)
    return np.where(anyv, p, np.nan)


def rank_single_experts(M, y):
    """Experts ordered by log-loss on the pixels where each is present (best first) + the table."""
    from sit_fuse.evaluation.reference_eval import logloss
    rows = []
    for e in range(M.shape[1]):
        m = np.isfinite(M[:, e])
        rows.append(dict(expert=e, n=int(m.sum()),
                         logloss=logloss(sigmoid(M[m, e]), y[m]) if m.sum() > 20 else np.inf))
    t = pd.DataFrame(rows).sort_values("logloss")
    return list(t.expert), t


MODELS = {"gated_log_pool": GatedLogPool, "gated_mixture": GatedMixture}


def make_model(kind, specs: list[ExpertSpec] | None = None, **kw):
    if kind == "hierarchical":
        groups = {}
        for i, s in enumerate(specs or []):
            groups.setdefault(s.lens_group or "all", []).append(i)
        return HierarchicalPool(groups, **kw)
    if kind == "gated_log_pool" and specs:
        kw.setdefault("prior_weights", [s.prior_weight for s in specs])
    return MODELS[kind](**kw)


def oof_predict(kind, M, S, X, y, groups, n_splits=5, specs=None, **kw):
    """Out-of-fold predictions grouped by independent unit; returns (p_oof, fold ids)."""
    from sklearn.model_selection import GroupKFold
    n = len(y)
    p = np.full(n, np.nan)
    fold = np.full(n, -1)
    ug = np.unique(groups)
    k = min(n_splits, len(ug))
    if k < 2:
        raise ValueError("need >= 2 independent groups for out-of-fold fusion")
    for f, (tr, te) in enumerate(GroupKFold(n_splits=k).split(M, y, groups)):
        mdl = make_model(kind, specs, **kw).fit(M[tr], None if S is None else S[tr], None if X is None else X[tr],
                                                y[tr])
        p[te] = mdl.predict(M[te], None if S is None else S[te], None if X is None else X[te])
        fold[te] = f
    return p, fold


def leave_group_out(kind, M, S, X, y, groups, specs: list[ExpertSpec], n_splits=5, **kw):
    """Out-of-fold log-loss / Brier with each dependence group removed vs all experts (added value per group)."""
    from sit_fuse.evaluation.reference_eval import brier, logloss
    full, _ = oof_predict(kind, M, S, X, y, groups, n_splits, specs, **kw)
    ok = np.isfinite(full)
    rows = [dict(removed="(none)", logloss=logloss(full[ok], y[ok]), brier=brier(full[ok], y[ok]),
                 n=int(ok.sum()))]
    dg = {}
    for i, s in enumerate(specs):
        dg.setdefault(s.dependence_group or s.name, []).append(i)
    for g, ix in dg.items():
        keep = [i for i in range(M.shape[1]) if i not in ix]
        if not keep:
            continue
        sub = [specs[i] for i in keep]
        Mk = M[:, keep]
        have = np.isfinite(Mk).any(1)
        pk = np.full(len(y), np.nan)
        try:
            pk[have], _ = oof_predict(kind, Mk[have], None if S is None else S[have][:, keep],
                                      None if X is None else X[have][:, keep], y[have], groups[have], n_splits,
                                      sub, **kw)
        except ValueError:
            continue
        # experts-removed pixels with no remaining expert get the base rate (the honest no-information answer)
        pk = np.where(np.isfinite(pk), pk, y[ok].mean())
        rows.append(dict(removed=g, logloss=logloss(pk[ok], y[ok]), brier=brier(pk[ok], y[ok]), n=int(ok.sum())))
    t = pd.DataFrame(rows)
    t["delta_logloss_vs_all"] = t.logloss - t.logloss.iloc[0]
    t["delta_brier_vs_all"] = t.brier - t.brier.iloc[0]
    return t


def gate_summary(weights_norm, strata: pd.DataFrame, names: list[str], by: list[str]):
    """Mean normalised weight per expert by context stratum ('who is the expert where')."""
    W = pd.DataFrame(np.asarray(weights_norm), columns=[f"w_{n}" for n in names])
    df = pd.concat([strata.reset_index(drop=True), W], axis=1)
    out = df.groupby(by, dropna=False)[list(W.columns)].mean().reset_index()
    out["n"] = df.groupby(by, dropna=False).size().values
    out["dominant_expert"] = out[list(W.columns)].idxmax(axis=1).str[2:]
    return out
