"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Reference error models: P(reference says positive | true fine-scale fraction f inside its footprint, covariates).

kind: detection    q = 1 - (1 - c) * (1 - d(f)),  d(f) = sigmoid(a + b * log10(f + eps) + X . beta)
                   a detection curve in sub-pixel fraction (active-fire products, analyst smoke polygons) combined
                   with a commission rate c (false alarms in footprints with no target). Covariates (view zenith,
                   cloud fraction, |dt|, confidence class, FRP proxy, ...) shift the detection logit.
kind: identity     q = c + (1 - c - m) * f
                   fraction-proportional reference with commission c and miss rate m; c = m = 0 at pixel footprints
                   is a perfect reference (the reduction to the current count-based assignment).

Presets are starting priors, not truths: E1 keeps them fixed, E2 fits them (Gaussian / logit-normal priors centred
on the preset, `prior_sd`), prior swaps give the label-noise part of the uncertainty. Literature anchors:
  abi_fdc   ABI FDC detects > 95 % of fires when a 2 km pixel holds > 114 Landsat-8 30 m fire pixels (f ~ 0.026) and
            misses most fires below ~34.5 MW (NOAA repository noaa/41607); FDC commission is high for the low /
            medium probability classes (noaa/53332) and overall commission / omission against FRP-PIXEL reported at
            88 % / 84 % for small fires (noaa/64501) -> c and the per-class covariate are deliberately wide.
  viirs_af  VIIRS 375 m active fire: higher sensitivity per unit area, low commission (prior only; fitted in E2).
  hms_smoke analyst polygons: thin or obscured smoke missed, generous outlines -> moderate commission.
  pixel_label fine hand / previous-model labels: near-identity with small symmetric noise.

Optional fraction channel: products that report a sub-pixel fire area (ABI FDC Area, VIIRS / MODIS FRP converted
with an assumed fire temperature) add, for positive cells, log10(v) ~ N(log10(f) + frac_bias, frac_sd). Binary
detections only bound P(fire | cluster) from below once the detection curve saturates; the fraction channel makes
the sub-pixel fraction identifiable (synthetic.recovery_test shows both cases).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-6
LN10 = np.log(10.0)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def detection_params(f50, f95):
    """(a, b) such that d(f50) = 0.5 and d(f95) = 0.95 on the log10 fraction axis."""
    l50, l95 = np.log10(f50), np.log10(f95)
    b = _logit(0.95) / (l95 - l50)
    return float(-b * l50), float(b)


PRESETS = {
    # f in [0, 1] = fraction of the reference footprint covered by the target at the fine scale
    "abi_fdc": dict(kind="detection", f50=0.004, f95=0.026, c=0.10, prior_sd=dict(a=2.0, b=1.0, c=1.0), frac_sd=0.4,
                    covariates=dict(low_confidence_class=0.0), covariate_prior_sd=1.5),
    "viirs_af": dict(kind="detection", f50=0.002, f95=0.012, c=0.02, prior_sd=dict(a=2.0, b=1.0, c=1.0)),
    "modis_af": dict(kind="detection", f50=0.004, f95=0.03, c=0.03, prior_sd=dict(a=2.0, b=1.0, c=1.0)),
    "landsat_af": dict(kind="detection", f50=0.05, f95=0.3, c=0.01, prior_sd=dict(a=2.0, b=1.0, c=1.0)),
    "hms_smoke": dict(kind="detection", f50=0.3, f95=0.75, c=0.10, prior_sd=dict(a=1.5, b=1.0, c=1.0)),
    "adp_smoke": dict(kind="detection", f50=0.35, f95=0.8, c=0.05, prior_sd=dict(a=1.5, b=1.0, c=1.0)),
    "pixel_label": dict(kind="identity", c=0.02, m=0.05, prior_sd=dict(c=1.0, m=1.0)),
    "perfect": dict(kind="identity", c=0.0, m=0.0, fit=[]),
}


@dataclass
class ErrorModel:
    name: str = "ref"
    kind: str = "detection"                  # detection | identity
    a: float = 0.0
    b: float = 1.0
    c: float = 0.0                           # commission (P(pos | f = 0))
    m: float = 0.0                           # miss rate (identity kind)
    beta: dict = field(default_factory=dict)  # covariate name -> logit coefficient
    fit: list = field(default_factory=list)  # parameters fitted in E2: subset of a, b, c, m, beta
    prior: dict = field(default_factory=dict)        # centre of the priors (defaults: initial values)
    prior_sd: dict = field(default_factory=dict)     # Gaussian sd per parameter (logit scale for c, m)
    covariate_prior_sd: float = 1.0
    frac_sd: float | None = None             # sd (log10 units) of a reported sub-pixel fraction (e.g. FDC Area /
    frac_bias: float = 0.0                   # pixel area) around the true fraction; None = binary labels only

    @classmethod
    def from_config(cls, name, d=None):
        d = dict(d or {})
        preset = d.pop("preset", None)
        base = dict(PRESETS.get(preset, {})) if preset else {}
        if preset and preset not in PRESETS:
            raise ValueError(f"{name}: unknown error-model preset {preset!r}; one of {sorted(PRESETS)}")
        base.update(d)
        if "f50" in base or "f95" in base:
            a, b = detection_params(base.pop("f50", 0.01), base.pop("f95", 0.05))
            base.setdefault("a", a)
            base.setdefault("b", b)
        cov = base.pop("covariates", None) or {}
        beta = dict(cov)
        beta.update(base.pop("beta", None) or {})
        kw = {k: v for k, v in base.items() if k in cls.__dataclass_fields__}
        em = cls(name=name, beta=beta, **{k: v for k, v in kw.items() if k not in ("name", "beta")})
        if "fit" not in base:
            em.fit = ["a", "b", "c"] + (["beta"] if beta else []) if em.kind == "detection" else ["c", "m"]
        em.prior = {**em.values(), **(em.prior or {})}
        return em

    def frac_loglik(self, f, v):
        """log N(log10 v | log10 f + bias, sd) up to a constant, and its derivative in f (positive cells with v)."""
        lf = np.log10(np.clip(f, 0, 1) + EPS)
        r = (np.log10(np.clip(v, EPS, 1.0)) - lf - self.frac_bias) / self.frac_sd
        return -0.5 * r ** 2, r / self.frac_sd / ((np.clip(f, 0, 1) + EPS) * LN10)

    def values(self):
        return dict(a=self.a, b=self.b, c=self.c, m=self.m, **{f"beta.{k}": v for k, v in self.beta.items()})

    # ------------------------------------------------------------------ probability and derivatives
    def prob(self, f, X=None):
        f = np.clip(np.asarray(f, float), 0.0, 1.0)
        if self.kind == "identity":
            return np.clip(self.c + (1.0 - self.c - self.m) * f, 1e-9, 1 - 1e-9)
        z = self.a + self.b * np.log10(f + EPS) + self._xb(X, f.shape)
        d = _sig(z)
        return np.clip(1.0 - (1.0 - self.c) * (1.0 - d), 1e-9, 1 - 1e-9)

    def _xb(self, X, shape):
        if not self.beta or X is None:
            return np.zeros(shape)
        out = np.zeros(shape)
        for k, v in self.beta.items():
            if k in X:
                out = out + v * np.asarray(X[k], float)
        return out

    def grads(self, f, X=None):
        """q and dq/df plus dq/dparam for the fitted parameters (c and m on the logit scale)."""
        f = np.clip(np.asarray(f, float), 0.0, 1.0)
        g = {}
        if self.kind == "identity":
            q = self.c + (1.0 - self.c - self.m) * f
            dqdf = np.full(f.shape, 1.0 - self.c - self.m)
            g["c"] = (1.0 - f) * self.c * (1 - self.c)
            g["m"] = -f * self.m * (1 - self.m)
        else:
            z = self.a + self.b * np.log10(f + EPS) + self._xb(X, f.shape)
            d = _sig(z)
            q = 1.0 - (1.0 - self.c) * (1.0 - d)
            dd = d * (1 - d) * (1.0 - self.c)
            dqdf = dd * self.b / ((f + EPS) * LN10)
            g["a"] = dd
            g["b"] = dd * np.log10(f + EPS)
            g["c"] = (1.0 - d) * self.c * (1 - self.c)
            for k in self.beta:
                g[f"beta.{k}"] = dd * (np.asarray(X[k], float) if X is not None and k in X else 0.0)
        return np.clip(q, 1e-9, 1 - 1e-9), dqdf, g

    # ------------------------------------------------------------------ parameter vector for the optimiser
    def free_names(self):
        out = []
        for p in self.fit:
            if p == "beta":
                out += [f"beta.{k}" for k in self.beta]
            elif p in ("a", "b") and self.kind == "detection":
                out.append(p)
            elif p in ("c", "m"):
                if p == "m" and self.kind != "identity":
                    continue
                out.append(p)
        return out

    def get_vec(self):
        v = []
        for n in self.free_names():
            if n in ("c", "m"):
                v.append(_logit(max(getattr(self, n), 1e-6)))
            elif n.startswith("beta."):
                v.append(self.beta[n[5:]])
            else:
                v.append(getattr(self, n))
        return np.array(v, float)

    def set_vec(self, v):
        for n, x in zip(self.free_names(), v):
            if n in ("c", "m"):
                setattr(self, n, float(_sig(x)))
            elif n.startswith("beta."):
                self.beta[n[5:]] = float(x)
            else:
                setattr(self, n, float(x))

    def prior_penalty(self):
        """Negative log prior (Gaussian; c, m on the logit scale) and its gradient over free parameters."""
        pen, grad = 0.0, []
        for n in self.free_names():
            sd = float(self.prior_sd.get(n, self.covariate_prior_sd if n.startswith("beta.") else 1.0))
            mu = self.prior.get(n, 0.0)
            if n in ("c", "m"):
                x, mu = _logit(max(getattr(self, n), 1e-6)), _logit(max(mu, 1e-6))
            elif n.startswith("beta."):
                x = self.beta[n[5:]]
            else:
                x = getattr(self, n)
            pen += 0.5 * ((x - mu) / sd) ** 2
            grad.append((x - mu) / sd ** 2)
        return pen, np.array(grad, float)

    def scaled(self, det_shift=0.0, commission_factor=1.0, name=None):
        """Copy with the detection curve shifted (log10 fraction units, + = less sensitive) and the commission
        scaled: prior swaps for the label-noise part of the uncertainty."""
        import copy
        e = copy.deepcopy(self)
        if e.kind == "detection":
            e.a = e.a - e.b * det_shift
        e.c = float(np.clip(e.c * commission_factor, 0.0, 0.95))
        e.prior = {**e.prior, **e.values()}
        if name:
            e.name = name
        return e

    def to_dict(self):
        return dict(name=self.name, kind=self.kind, a=self.a, b=self.b, c=self.c, m=self.m, beta=dict(self.beta),
                    fit=list(self.fit), f50=self.f_at(0.5), f95=self.f_at(0.95), frac_sd=self.frac_sd)

    def f_at(self, d):
        """Fraction at which the detection part reaches d (detection kind, no covariates)."""
        if self.kind != "detection" or not self.b:
            return None
        return float(10 ** ((_logit(d) - self.a) / self.b))


def dawid_skene(Y, n_iter=50, tol=1e-6, prior=1.0):
    """Binary Dawid-Skene consensus over references at a common footprint.

    Y (n_items, n_refs) in {0, 1, nan}. Returns (posterior P(true = 1) per item, sensitivity, specificity per ref,
    prevalence). A footprint-level diagnostic / baseline next to the fraction-aware assigner."""
    Y = np.asarray(Y, float)
    obs = np.isfinite(Y)
    y1 = np.where(obs, Y, 0.0)
    T = np.nanmean(np.where(obs, Y, np.nan), axis=1)
    T = np.where(np.isfinite(T), T, 0.5)
    sens = spec = None
    prev = 0.5
    for _ in range(n_iter):
        prev = (T.sum() + prior) / (len(T) + 2 * prior)
        w1, w0 = T[:, None] * obs, (1 - T)[:, None] * obs
        sens = ((w1 * y1).sum(0) + prior) / (w1.sum(0) + 2 * prior)
        spec = ((w0 * (1 - y1)).sum(0) + prior) / (w0.sum(0) + 2 * prior)
        l1 = np.log(prev) + (obs * (y1 * np.log(sens) + (1 - y1) * np.log(1 - sens))).sum(1)
        l0 = np.log(1 - prev) + (obs * (y1 * np.log(1 - spec) + (1 - y1) * np.log(spec))).sum(1)
        Tn = 1.0 / (1.0 + np.exp(np.clip(l0 - l1, -40, 40)))
        if np.max(np.abs(Tn - T)) < tol:
            T = Tn
            break
        T = Tn
    return T, sens, spec, prev
