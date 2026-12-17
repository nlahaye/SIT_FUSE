"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

WeakContextAssigner: P(context | cluster) from fallible references observed at their own footprints.

Model. Fine pixel i belongs to cluster k(i); theta_k = P(target | cluster k). A reference cell j with footprint
operator row A_j observes the fraction f_j = sum_i A_ji theta_k(i) = (M theta)_j with M = A onehot(k). Its label
y_j in {0, 1} follows the reference's error model q_r(f_j, X_j) (error_models.ErrorModel). With candidate
alignments s (sub-pixel shifts, parallax, advection) each observation group (one reference scene against one
cluster scene) is a mixture over s with prior pi_s:

    log L = sum_groups log sum_s pi_s prod_j q_r(f_js)^y_j (1 - q_r(f_js))^(1 - y_j)     (cell weights w_j)

theta_k = sigmoid(phi_k) with an optional Beta(alpha, beta) prior; error parameters have Gaussian priors centred on
the literature presets. Fitting is L-BFGS on (phi, free error parameters) with analytic gradients.

Experiment ladder (run_weak_assign variants):
  E0 baselines (outside this class: resampled teacher, physical thresholds, majority vote = count_assignment on the
     nearest-resampled teacher)
  E1 footprint-consistent fit, error models fixed at their presets (fit_error=False)
  E2 + error models fitted jointly over several references (Dawid-Skene-like, fraction-aware)
  E3 + alignment marginalised over candidate shifts (motion / parallax priors from sit_fuse.tracking.motion)
Reduction: pixel footprints, one shift, a perfect identity reference, flat prior -> theta_k equals the positive
fraction of cluster k's labelled pixels (count_assignment), i.e. the current reference-overlap assignment.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from sit_fuse.weak.error_models import ErrorModel, _logit, _sig


@dataclass
class Observation:
    """One reference scene against one cluster scene."""
    ref: str                                  # reference name -> error model
    M: list                                   # csr (n_cells x K) per candidate shift
    y: np.ndarray                             # 0 / 1 per cell
    w: np.ndarray | None = None               # cell weights (default 1)
    X: dict | None = None                     # covariates per cell
    shift_prior: np.ndarray | None = None     # prior over the candidate shifts (default uniform)
    shifts: list | None = None                # the candidate shifts (metres), for reporting
    group: str = "g0"                         # bootstrap / split group (scene, day or event)
    v: np.ndarray | None = None               # reported sub-pixel fraction per cell (NaN = none), fraction channel
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.M, (list, tuple)):
            self.M = [self.M]
        self.y = np.asarray(self.y, float)
        self.w = np.ones(len(self.y)) if self.w is None else np.asarray(self.w, float)
        if self.v is not None:
            self.v = np.asarray(self.v, float)
        n = len(self.M)
        sp = np.ones(n) / n if self.shift_prior is None else np.asarray(self.shift_prior, float)
        self.shift_prior = sp / sp.sum()


def count_assignment(cluster_idx, labels, n_clusters, pos=1, neg=0):
    """Current method: positive fraction of the labelled pixels of each cluster (NaN where none)."""
    k = np.asarray(cluster_idx).ravel()
    lab = np.asarray(labels).ravel()
    m = (k >= 0) & np.isin(lab, (pos, neg))
    npos = np.bincount(k[m], weights=(lab[m] == pos).astype(float), minlength=n_clusters)
    nall = np.bincount(k[m], minlength=n_clusters).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(nall > 0, npos / nall, np.nan), nall


class WeakContextAssigner:
    def __init__(self, n_clusters, error_models: dict, theta_prior=(1.0, 1.0), fit_error=True, theta_init=None,
                 max_iter=500, tol=1e-7):
        self.K = int(n_clusters)
        self.models = {k: (v if isinstance(v, ErrorModel) else ErrorModel.from_config(k, v))
                       for k, v in error_models.items()}
        a, b = theta_prior if theta_prior is not None else (1.0, 1.0)
        self.alpha = np.broadcast_to(np.asarray(a, float), (self.K,)).copy()
        self.beta = np.broadcast_to(np.asarray(b, float), (self.K,)).copy()
        self.fit_error = fit_error
        self.theta = np.full(self.K, 0.05) if theta_init is None else np.clip(np.asarray(theta_init, float),
                                                                               1e-4, 1 - 1e-4)
        self.max_iter, self.tol = int(max_iter), float(tol)
        self.n_eff = np.zeros(self.K)
        self.loglik = np.nan
        self.responsibilities = []
        self.converged = None

    # ------------------------------------------------------------------ parameter packing
    def _refs(self, obs):
        return sorted({o.ref for o in obs})

    def _pack(self, refs):
        v = [_logit(self.theta)]
        if self.fit_error:
            v += [self.models[r].get_vec() for r in refs]
        return np.concatenate(v)

    def _unpack(self, v, refs):
        self.theta = _sig(v[:self.K])
        if self.fit_error:
            i = self.K
            for r in refs:
                n = len(self.models[r].free_names())
                self.models[r].set_vec(v[i:i + n])
                i += n

    # ------------------------------------------------------------------ objective
    def _objective(self, v, obs, refs):
        self._unpack(v, refs)
        th = self.theta
        g_th = np.zeros(self.K)
        g_err = {r: np.zeros(len(self.models[r].free_names())) for r in refs} if self.fit_error else {}
        total = 0.0
        resp = []
        for o in obs:
            em = self.models[o.ref]
            names = em.free_names() if self.fit_error else []
            Ls, gth_s, gerr_s = [], [], []
            for M in o.M:
                f = M @ th
                q, dqdf, gp = em.grads(f, o.X)
                ll = o.w * (o.y * np.log(q) + (1 - o.y) * np.log1p(-q))
                dLdq = o.w * (o.y / q - (1 - o.y) / (1 - q))
                dLdf = dLdq * dqdf
                if o.v is not None and em.frac_sd:
                    k = (o.y > 0) & np.isfinite(o.v) & (o.v > 0)
                    if k.any():
                        lv, dv = em.frac_loglik(f[k], o.v[k])
                        ll = ll.copy()
                        ll[k] += o.w[k] * lv
                        dLdf[k] += o.w[k] * dv
                Ls.append(ll.sum())
                gth_s.append(M.T @ dLdf)
                gerr_s.append(np.array([np.sum(dLdq * gp[n]) for n in names]) if names else np.zeros(0))
            Ls = np.array(Ls) + np.log(o.shift_prior)
            mx = Ls.max()
            lse = mx + np.log(np.exp(Ls - mx).sum())
            r = np.exp(Ls - lse)
            resp.append(r)
            total += lse
            for s in range(len(o.M)):
                g_th += r[s] * gth_s[s]
                if names:
                    g_err[o.ref] += r[s] * gerr_s[s]
        self.responsibilities = resp
        # Beta prior on theta, chain rule through the logit
        # (alpha - 1) * log(th) is 0 * -inf = NaN once a probability saturates; clip and rewrite the gradient
        # as (alpha - 1)(1 - th) - (beta - 1) th, which stays finite at the bounds.
        thc = np.clip(th, 1e-12, 1 - 1e-12)
        lp = np.sum((self.alpha - 1) * np.log(thc) + (self.beta - 1) * np.log1p(-thc))
        g_phi = g_th * th * (1 - th) + (self.alpha - 1) * (1 - th) - (self.beta - 1) * th
        obj = -(total + lp)
        grad = [-g_phi]
        if self.fit_error:
            for r in refs:
                pen, gpen = self.models[r].prior_penalty()
                obj += pen
                grad.append(-g_err[r] + gpen)
        self.loglik = total
        return obj, np.concatenate(grad)

    def fit(self, obs: list):
        from scipy.optimize import minimize
        obs = [o for o in obs if len(o.y)]
        if not obs:
            raise ValueError("no observations with labelled cells")
        refs = self._refs(obs)
        missing = [r for r in refs if r not in self.models]
        if missing:
            raise KeyError(f"no error model for references {missing}")
        self.n_eff = np.zeros(self.K)
        for o in obs:
            self.n_eff += np.asarray(o.M[0].T @ o.w).ravel()
        res = minimize(self._objective, self._pack(refs), args=(obs, refs), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=self.max_iter, ftol=self.tol, gtol=1e-6))
        self._unpack(res.x, refs)
        self._objective(res.x, obs, refs)  # refresh responsibilities / loglik at the optimum
        self.converged = bool(res.success)
        self.message = str(res.message)
        return self

    # ------------------------------------------------------------------ uncertainty
    def bootstrap(self, obs, n_boot=20, seed=0):
        """Grouped bootstrap over observation groups (data part of the uncertainty). Returns (B, K)."""
        groups = sorted({o.group for o in obs})
        rng = np.random.default_rng(seed)
        out = []
        base = self.snapshot()
        for _ in range(int(n_boot)):
            pick = rng.choice(groups, len(groups))
            sample = [o for g in pick for o in obs if o.group == g]
            m = self.clone(base)
            try:
                m.fit(sample)
                th = m.theta.copy()
                th[m.n_eff <= 0] = np.nan
                out.append(th)
            except ValueError:
                continue
        return np.array(out) if out else np.full((0, self.K), np.nan)

    def prior_swaps(self, obs, swaps):
        """Refits with altered reference priors (label-noise part). swaps: [{ref: {det_shift, commission_factor}}]."""
        out = []
        base = self.snapshot()
        for sw in swaps or []:
            m = self.clone(base)
            for r, kw in (sw or {}).items():
                if r in m.models:
                    m.models[r] = m.models[r].scaled(float(kw.get("det_shift", 0.0)),
                                                     float(kw.get("commission_factor", 1.0)))
            m.fit(obs)
            th = m.theta.copy()
            th[m.n_eff <= 0] = np.nan
            out.append(th)
        return np.array(out) if out else np.full((0, self.K), np.nan)

    def snapshot(self):
        return dict(theta=self.theta.copy(), models=copy.deepcopy(self.models))

    def clone(self, snap=None):
        snap = snap or self.snapshot()
        m = WeakContextAssigner(self.K, copy.deepcopy(snap["models"]), (self.alpha, self.beta), self.fit_error,
                                snap["theta"], self.max_iter, self.tol)
        return m

    # ------------------------------------------------------------------ outputs
    def table(self, boot=None, swaps=None, cluster_ids=None, q=(5, 95)):
        """Per-cluster P(context | cluster) with the data (bootstrap) and label-noise (prior-swap) spreads."""
        import pandas as pd
        th = self.theta.copy()
        th[self.n_eff <= 0] = np.nan
        df = pd.DataFrame(dict(cluster=cluster_ids if cluster_ids is not None else np.arange(self.K), p=th,
                               n_eff=self.n_eff))
        samples = [x for x in (boot, swaps) if x is not None and len(x)]
        if samples:
            S = np.vstack(samples)
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    df["p_lo"] = np.nanpercentile(S, q[0], axis=0)
                    df["p_hi"] = np.nanpercentile(S, q[1], axis=0)
                    df["sd_data"] = np.nanstd(boot, axis=0) if boot is not None and len(boot) else np.nan
                    df["sd_label_noise"] = np.nanstd(swaps, axis=0) if swaps is not None and len(swaps) else np.nan
        else:
            df["p_lo"], df["p_hi"], df["sd_data"], df["sd_label_noise"] = th, th, np.nan, np.nan
        return df

    def error_table(self):
        import pandas as pd
        return pd.DataFrame([m.to_dict() for m in self.models.values()])

    def best_shifts(self, obs):
        """MAP shift per observation (alignment diagnostic)."""
        rows = []
        for o, r in zip(obs, self.responsibilities):
            s = int(np.argmax(r))
            rows.append(dict(group=o.group, ref=o.ref, shift_index=s, shift=(o.shifts or [None] * len(r))[s],
                             responsibility=float(r[s]), **o.meta))
        return rows


def hard_assignment(table, threshold=0.51, accept_uncertain=False):
    """Drop-in for class_compare: (assigned clusters, uncertain clusters) at the pixel agreement threshold."""
    t = table[np.isfinite(table.p)]
    lo = t.p_lo if "p_lo" in t else t.p
    hi = t.p_hi if "p_hi" in t else t.p
    sure = t.cluster[(lo >= threshold)].tolist()
    unc = t.cluster[(t.p >= threshold) & (lo < threshold) | (t.p < threshold) & (hi >= threshold)].tolist()
    return (sure + unc) if accept_uncertain else sure, unc
