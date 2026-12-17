"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Synthetic degradation / recovery test for weak context assignment.

A fine scene with spatially coherent clusters (Voronoi background + small fire cores, fire edges and a hot
"confuser" cluster with no fire) is given a known P(target | cluster). Its fine truth is degraded into one or more
coarse teachers with the footprint operator, a detection curve in sub-pixel fraction, a commission rate and an
unknown sub-pixel shift - the same forward model the assigner inverts. The test checks that the ladder recovers
the cluster probabilities better than the E0 majority vote on the nearest-resampled teacher.
"""
from __future__ import annotations

import numpy as np

from sit_fuse.weak.assign import Observation, WeakContextAssigner, count_assignment
from sit_fuse.weak.error_models import ErrorModel
from sit_fuse.weak.footprint_ops import cluster_operator, footprint_index, footprint_matrix, pixel_matrix


def _affine(x0, y0, res):
    from rasterio.transform import Affine
    return Affine(res, 0, x0, 0, -res, y0)


def make_scene(H=240, W=240, n_bg=8, n_fires=25, seed=0, fire_theta=(0.95, 0.35), confuser=True):
    """clusters (H, W) int, true theta per cluster, fine truth (H, W) 0/1, fine transform (30 m UTM-like)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    pts = rng.uniform(0, [H, W], (n_bg, 2))
    d = (yy[..., None] - pts[:, 0]) ** 2 + (xx[..., None] - pts[:, 1]) ** 2
    cl = d.argmin(-1)
    core, edge, conf = n_bg, n_bg + 1, n_bg + 2
    for _ in range(n_fires):
        cy, cx = rng.uniform(5, H - 5), rng.uniform(5, W - 5)
        r = rng.choice([0.8, 1.2, 2.0, 3.0, 5.0], p=[0.3, 0.25, 0.2, 0.15, 0.1])
        rr = np.hypot(yy - cy, xx - cx)
        cl[(rr <= r + 1.5) & (rr > r)] = edge
        cl[rr <= r] = core
    if confuser:
        for _ in range(n_fires // 2):
            cy, cx = rng.uniform(5, H - 5), rng.uniform(5, W - 5)
            cl[np.hypot(yy - cy, xx - cx) <= rng.uniform(1, 3)] = conf
    K = n_bg + (3 if confuser else 2)
    theta = np.full(K, 0.002)
    theta[core], theta[edge] = fire_theta
    if confuser:
        theta[conf] = 0.0
    truth = (rng.random((H, W)) < theta[cl]).astype(np.uint8)
    return dict(clusters=cl, theta=theta, truth=truth, K=K, transform=_affine(500000.0, 4200000.0, 30.0),
                crs="EPSG:32611", res=30.0)


def degrade(scene, factor=60, preset="abi_fdc", shift_px=(0.0, 0.0), seed=1, name=None, overrides=None):
    """Coarse teacher: cell size factor x fine, true error model from preset (+ overrides), shift in fine pixels.
    Returns dict(labels (h, w), transform, model, shift_m)."""
    rng = np.random.default_rng(seed)
    H, W = scene["truth"].shape
    res = scene["res"] * factor
    tr = _affine(scene["transform"].c, scene["transform"].f, res)
    shape = (int(np.ceil(H / factor)), int(np.ceil(W / factor)))
    shift_m = (shift_px[0] * scene["res"], shift_px[1] * scene["res"])
    r, c = footprint_index(scene["transform"], (H, W), scene["crs"], tr, shape, scene["crs"], shift_m)
    A, ids = footprint_matrix(r, c, shape, min_cover=0.5, fine_per_cell=factor ** 2)
    f = A @ scene["truth"].ravel().astype(float)
    em = ErrorModel.from_config(name or preset, dict(preset=preset, **(overrides or {})))
    y = (rng.random(len(f)) < em.prob(f)).astype(np.uint8)
    lab = np.full(shape[0] * shape[1], 255, np.uint8)
    lab[ids] = y
    val = np.full(shape[0] * shape[1], np.nan)
    if em.frac_sd:   # reported sub-pixel fraction for detected cells (FDC Area-like), lognormal around the truth
        v = np.where(y > 0, np.clip(f, 1e-4, 1) * 10 ** rng.normal(em.frac_bias, em.frac_sd, len(f)), np.nan)
        val[ids] = np.clip(v, 0, 1)
    return dict(labels=lab.reshape(shape), values=val.reshape(shape), transform=tr, shape=shape, model=em,
                shift_m=shift_m, res=res, f_true=f, ids=ids)


def observation(scene, teacher, ref, shifts_m=((0.0, 0.0),), shift_sd_m=None, group="g0", cluster_idx=None,
                K=None, use_values=True):
    """Observation of a coarse teacher against the scene's cluster map for each candidate shift."""
    H, W = scene["clusters"].shape
    k = scene["clusters"].ravel() if cluster_idx is None else cluster_idx
    K = K or scene["K"]
    Ms, keep = [], None
    lab = teacher["labels"].ravel()
    for s in shifts_m:
        r, c = footprint_index(scene["transform"], (H, W), scene["crs"], teacher["transform"], teacher["shape"],
                               scene["crs"], s)
        A, ids = footprint_matrix(r, c, teacher["shape"], min_cover=0.5,
                                  fine_per_cell=(teacher["res"] / scene["res"]) ** 2)
        Ms.append((A, ids))
        keep = set(ids) if keep is None else keep & set(ids)
    keep = np.array(sorted(c for c in keep if lab[c] in (0, 1)))
    M_list = []
    for A, ids in Ms:
        pos = np.searchsorted(ids, keep)
        M_list.append(cluster_operator(A[pos], k, K))
    prior = None
    if shift_sd_m:
        d2 = np.array([s[0] ** 2 + s[1] ** 2 for s in shifts_m])
        prior = np.exp(-0.5 * d2 / float(shift_sd_m) ** 2)
    vals = teacher.get("values")
    v = vals.ravel()[keep] if vals is not None and use_values else None
    return Observation(ref, M_list, lab[keep].astype(float), shift_prior=prior, shifts=list(shifts_m), group=group,
                       v=v)


def nearest_upsample(scene, teacher):
    H, W = scene["clusters"].shape
    r, c = footprint_index(scene["transform"], (H, W), scene["crs"], teacher["transform"], teacher["shape"],
                           scene["crs"])
    r, c = np.clip(np.floor(r).astype(int), 0, teacher["shape"][0] - 1), \
        np.clip(np.floor(c).astype(int), 0, teacher["shape"][1] - 1)
    return teacher["labels"][r, c]


def _score(theta_hat, scene):
    from sit_fuse.evaluation.reference_eval import auprc, brier
    th = np.where(np.isfinite(theta_hat), theta_hat, 0.0)
    p = th[scene["clusters"]].ravel()
    y = scene["truth"].ravel().astype(float)
    n = np.bincount(scene["clusters"].ravel(), minlength=scene["K"]).astype(float)
    rmse = float(np.sqrt(np.sum(n * (th - scene["theta"]) ** 2) / n.sum()))
    fire = scene["theta"] > 0.1
    rmse_fire = float(np.sqrt(np.mean((th[fire] - scene["theta"][fire]) ** 2)))
    return dict(brier=float(brier(p, y)), auprc=float(auprc(p, y)), theta_rmse=rmse, theta_rmse_fire=rmse_fire,
                p_confuser=float(th[-1]))


def recovery_test(n_scenes=6, factor=60, shift_px=(9.0, -6.0), seed=0, shifts_grid_px=(-12, -6, 0, 6, 12),
                  margin=0.0, max_fire_rmse=0.25, max_confuser=0.1, teacher_overrides=None, assumed_overrides=None,
                  use_fraction=True):
    """E0 majority vote vs E1 (fixed presets) vs E2 (fitted error models) vs E3 (+ shift marginalisation) on
    synthetic scenes. teacher_overrides set the TRUE teacher behaviour, assumed_overrides the (mis-specified)
    preset the assigner starts from. use_fraction=False drops the FDC-Area-like fraction channel (binary detections
    only bound the fire-cluster probabilities from below). Returns dict(results, best, passed)."""
    scenes = [make_scene(seed=seed + i) for i in range(n_scenes)]
    t_over = teacher_overrides or {}
    teach = [degrade(s, factor, "abi_fdc", shift_px, seed=100 + i, overrides=t_over.get("abi_fdc"))
             for i, s in enumerate(scenes)]
    teach2 = [degrade(s, factor // 6, "viirs_af", (0.0, 0.0), seed=200 + i, overrides=t_over.get("viirs_af"))
              for i, s in enumerate(scenes)]
    K = scenes[0]["K"]
    a_over = assumed_overrides or {}
    models = {"abi_fdc": dict(preset="abi_fdc", **a_over.get("abi_fdc", {})),
              "viirs_af": dict(preset="viirs_af", **a_over.get("viirs_af", {}))}
    res = {}
    # E0: majority vote = count assignment on the nearest-resampled coarse teacher
    up = np.concatenate([nearest_upsample(s, t).ravel() for s, t in zip(scenes, teach)])
    kk = np.concatenate([s["clusters"].ravel() for s in scenes])
    th0, _ = count_assignment(kk, up, K)
    res["E0_majority"] = np.mean([list(_score(th0, s).values()) for s in scenes], axis=0)
    names = list(_score(th0, scenes[0]).keys())

    def run(variant, fit_error, shifts, refs=("abi_fdc",)):
        obs = []
        for i, (s, t, t2) in enumerate(zip(scenes, teach, teach2)):
            if "abi_fdc" in refs:
                obs.append(observation(s, t, "abi_fdc", shifts, shift_sd_m=None, group=f"s{i}",
                                       use_values=use_fraction))
            if "viirs_af" in refs:
                obs.append(observation(s, t2, "viirs_af", ((0.0, 0.0),), group=f"s{i}"))
        a = WeakContextAssigner(K, {r: models[r] for r in refs}, theta_prior=(1.0, 1.0), fit_error=fit_error)
        a.fit(obs)
        res[variant] = np.mean([list(_score(a.theta, s).values()) for s in scenes], axis=0)
        return a
    run("E1_fixed", False, ((0.0, 0.0),))
    run("E2_joint", True, ((0.0, 0.0),), refs=("abi_fdc", "viirs_af"))
    grid = [(dx * 30.0, dy * 30.0) for dx in shifts_grid_px for dy in shifts_grid_px]
    run("E3_aligned", True, grid, refs=("abi_fdc", "viirs_af"))
    out = {k: dict(zip(names, map(float, v))) for k, v in res.items()}
    best = min((k for k in out if k != "E0_majority"), key=lambda k: out[k]["brier"])
    passed = bool(out[best]["brier"] < out["E0_majority"]["brier"] - margin and
                  out[best]["theta_rmse_fire"] <= max_fire_rmse and out[best]["p_confuser"] <= max_confuser)
    return dict(results=out, best=best, passed=passed, factor=factor, shift_px=list(shift_px),
                use_fraction=bool(use_fraction),
                criteria=dict(margin=margin, max_fire_rmse=max_fire_rmse, max_confuser=max_confuser))


def fine_reference_observation(scene, labels, ref="fine"):
    """Pixel-footprint observation of a fine label map (0 / 1, others ignored) on the scene's cluster grid."""
    valid = np.isin(labels, (0, 1))
    A, v = pixel_matrix(valid)
    return Observation(ref, cluster_operator(A, scene["clusters"].ravel(), scene["K"]),
                       labels.ravel()[v].astype(float))
