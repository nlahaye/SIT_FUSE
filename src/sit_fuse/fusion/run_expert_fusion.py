"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Instruments-as-experts fusion runner (any target / any set of calibrated instrument products).

Stages (each skips completed outputs; shardable stages take --shard k --nshards n)
    times     analysis (grid, event, time) list                              -> <out>/times.csv
    align     per time: expert stacks + tri-state reference labels            -> <out>/stacks/<grid>/<event>/<t>.npz
    sample    known-label pixels (negatives subsampled, by group)             -> <out>/samples/<grid>.parquet
    fit       out-of-fold fusion + baselines + single experts, final models   -> <out>/fit/<grid>/...
    apply     fused rasters: p_fused, sd_fused, n_experts, gate_w_<expert>    -> <out>/products/<grid>/<model>/*.tif
    evaluate  per reference / stratum metrics, paired differences, leave-group-out, gate summaries,
              added_value.json (input to the fusion stage gate)                -> <out>/evaluation/<grid>/...

Configuration (YAML) - see sitfuse-firesmoke configs/firex2019/fusion_smoke.yaml for a full example
    out_dir, target, grids{name: {crs, bounds, res}}, events[{name, start, end, step_minutes, grids}],
    experts{name: {path, lens_group, dependence_group, max_age_minutes, support, lenses, prior_weight}},
    references{name: {path, target, negative_rule, max_dt_minutes, time_rule, derived_from, perspective}},
    ledger (QC ledger CSV from the QC stages), fit{fit_reference, models, baselines, n_splits, neg_per_pos,
    max_samples, l2}, evaluate{strata, primary_metric, min_groups}
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import pickle

import numpy as np
import pandas as pd
import yaml

from sit_fuse.fusion import align as A
from sit_fuse.fusion.experts import (ExpertSpec, baseline_predict, gate_summary, leave_group_out, make_model,
                                     oof_predict, rank_single_experts, sigmoid)
from sit_fuse.matchups.footprint import INVALID, NEG, POS, ReferenceSpec, apply_negative_rule

LOG = logging.getLogger("run_expert_fusion")


def load_cfg(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("fit", {})
    cfg.setdefault("evaluate", {})
    return cfg


def experts_of(cfg):
    return [ExpertSpec.from_dict(k, v) for k, v in cfg["experts"].items()]


def refs_of(cfg):
    return {k: ReferenceSpec.from_dict(k, v) for k, v in (cfg.get("references") or {}).items()}


def _tkey(t):
    return pd.Timestamp(t).strftime("%Y%m%dT%H%M")


def _shard(items, k, n):
    return [x for i, x in enumerate(items) if i % n == k]


# ------------------------------------------------------------------ times
def stage_times(cfg):
    out = os.path.join(cfg["out_dir"], "times.csv")
    if os.path.exists(out):
        return pd.read_csv(out, parse_dates=["time"])
    rows = []
    for ev in cfg["events"]:
        ts = pd.date_range(pd.Timestamp(ev["start"], tz="UTC"), pd.Timestamp(ev["end"], tz="UTC"),
                           freq=f"{int(ev.get('step_minutes', 10))}min")
        for g in ev.get("grids", list(cfg["grids"])):
            rows += [dict(grid=g, event=ev["name"], time=t) for t in ts]
    df = pd.DataFrame(rows)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    df.to_csv(out, index=False)
    return df


def _stack_path(cfg, grid, event, t):
    return os.path.join(cfg["out_dir"], "stacks", grid, event, _tkey(t) + ".npz")


def _ledger(cfg):
    p = cfg.get("ledger")
    if not p or not os.path.exists(p):
        if p:
            LOG.warning("QC ledger %s missing: experts used without QC restrictions", p)
        return None
    from sit_fuse.qc.ledger import QCLedger
    return QCLedger.load_or_new(p).scenes().set_index("scene_id")


def _indexes(cfg, items: dict, kind):
    out = {}
    for name, d in items.items():
        pat = d["path"] if isinstance(d, dict) else d.path
        cache = os.path.join(cfg["out_dir"], "index", f"{kind}_{name}.csv")
        idx = A.index_rasters(pat, cache)
        if idx.empty:
            LOG.warning("%s %s: no rasters match %s (continuing without it)", kind, name, pat)
        out[name] = idx
    return out


# ------------------------------------------------------------------ align
def stage_align(cfg, shard=0, nshards=1):
    times = stage_times(cfg)
    # split first: shards that start later must see the same split, or frames are done twice and others never
    todo = [r for r in _shard(list(times.itertuples()), shard, nshards)
            if not os.path.exists(_stack_path(cfg, r.grid, r.event, r.time))]
    if not todo:
        LOG.info("align: nothing to do")
        return 0
    experts = experts_of(cfg)
    refs = refs_of(cfg)
    eidx = _indexes(cfg, cfg["experts"], "expert")
    ridx = _indexes(cfg, cfg.get("references") or {}, "reference")
    supports = {k: v.get("support", "mean") for k, v in cfg["experts"].items()}
    led = _ledger(cfg)
    grids = {k: A.Grid.from_cfg(v) for k, v in cfg["grids"].items()}
    failed = 0
    for r in todo:
        g = grids[r.grid]
        t = pd.Timestamp(r.time)
        try:
            M, S, X, meta = A.align_time(t, experts, eidx, g, led, supports)
            if not np.isfinite(M).any():
                LOG.info("align %s %s: no expert data", r.grid, t)
            labels = {}
            for name, spec in refs.items():
                idx = ridx.get(name)
                if idx is None or idx.empty:
                    continue
                dt = (idx.scene_time - t).dt.total_seconds() / 60.0
                ok = dt.abs() <= spec.max_dt_minutes
                if spec.time_rule == "ref_after":
                    ok &= dt >= 0
                elif spec.time_rule == "ref_before":
                    ok &= dt <= 0
                if not ok.any():
                    continue
                near = idx[ok].assign(a=dt[ok].abs()).sort_values("a")
                lab = A.read_reference(near.path.iloc[0], g, spec.min_pos_frac, spec.min_neg_frac)
                if (cfg["references"][name] or {}).get("merge"):     # granules of one scan: nearest valid pixel in time
                    for f in near.path.iloc[1:]:
                        if not (lab == A.INVALID).any():
                            break
                        more = A.read_reference(f, g, spec.min_pos_frac, spec.min_neg_frac)
                        lab = np.where(lab == A.INVALID, more, lab)
                labels[name] = apply_negative_rule(lab, spec)
            A.save_stack(_stack_path(cfg, r.grid, r.event, t), M, S, X, labels, meta, t, g)
        except Exception as ex:  # noqa: BLE001 - warn and continue; the stage exits non-zero at the end
            failed += 1
            LOG.warning("align failed for %s %s %s: %s", r.grid, r.event, t, ex)
    return 3 if failed else 0


# ------------------------------------------------------------------ sample
def _sample_path(cfg, grid):
    return os.path.join(cfg["out_dir"], "samples", f"{grid}.parquet")


def stage_sample(cfg):
    fcfg = cfg["fit"]
    rng = np.random.default_rng(int(fcfg.get("seed", 0)))
    names = list(cfg["experts"])
    for grid in cfg["grids"]:
        out = _sample_path(cfg, grid)
        if os.path.exists(out):
            continue
        rows = []
        files = sorted(glob.glob(os.path.join(cfg["out_dir"], "stacks", grid, "*", "*.npz")))
        if not files:
            LOG.warning("sample %s: no stacks", grid)
            continue
        for f in files:
            M, S, X, labels, meta = A.load_stack(f)
            if not labels:
                continue
            E, H, W = M.shape
            have = np.isfinite(M).any(0)
            known_any = np.zeros((H, W), bool)
            for lab in labels.values():
                known_any |= np.isin(lab, (POS, NEG))
            fr = fcfg.get("fit_reference")
            prim = labels.get(fr) if fr else None
            cand = np.flatnonzero((have & known_any).ravel())
            if cand.size == 0:
                continue
            if prim is not None:
                pos = prim.ravel()[cand] == POS
                neg_keep = rng.random(cand.size) < min(1.0, float(fcfg.get("neg_per_pos", 5)) *
                                                       max(pos.sum(), 1) / max((~pos).sum(), 1))
                cand = cand[pos | neg_keep]
            ev = os.path.basename(os.path.dirname(f))
            t = pd.Timestamp(meta["time"])
            d = dict(pix=cand, event=ev, time=t, day=t.strftime("%Y-%m-%d"))
            for e, n in enumerate(names):
                d[f"M__{n}"] = M[e].ravel()[cand]
                d[f"S__{n}"] = S[e].ravel()[cand]
                for k, c in enumerate(A.CONTEXT):
                    d[f"X__{n}__{c}"] = X[e, k].ravel()[cand]
            for name, lab in labels.items():
                d[f"label__{name}"] = lab.ravel()[cand]
            rows.append(pd.DataFrame(d))
        if not rows:
            LOG.warning("sample %s: no labelled pixels", grid)
            continue
        df = pd.concat(rows, ignore_index=True)
        mx = int(fcfg.get("max_samples", 300000))
        if len(df) > mx:
            df = df.sample(mx, random_state=0)
        for c in [c for c in df if c.startswith("label__")]:
            df[c] = df[c].fillna(INVALID).astype(np.uint8)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        df.to_parquet(out)
    return 0


def _arrays(df, names):
    M = np.stack([df[f"M__{n}"].values for n in names], 1).astype(float)
    S = np.stack([df[f"S__{n}"].values for n in names], 1).astype(float)
    X = np.stack([np.stack([df[f"X__{n}__{c}"].values for c in A.CONTEXT], 1) for n in names], 1).astype(float)
    return M, S, X


def _groups(df, how):
    return (df.event.astype(str) + "|" + df.day.astype(str)).values if how == "event_day" else df[how].astype(str).values


# ------------------------------------------------------------------ fit
def stage_fit(cfg):
    fcfg = cfg["fit"]
    names = list(cfg["experts"])
    specs = experts_of(cfg)
    fr = fcfg["fit_reference"]
    for grid in cfg["grids"]:
        sp = _sample_path(cfg, grid)
        odir = os.path.join(cfg["out_dir"], "fit", grid)
        done = os.path.join(odir, "oof.parquet")
        if os.path.exists(done) or not os.path.exists(sp):
            if not os.path.exists(sp):
                LOG.warning("fit %s: no samples", grid)
            continue
        df = pd.read_parquet(sp)
        lab = df[f"label__{fr}"].values
        k = np.isin(lab, (POS, NEG))
        d = df[k].reset_index(drop=True)
        y = (d[f"label__{fr}"].values == POS).astype(float)
        M, S, X = _arrays(d, names)
        groups = _groups(d, fcfg.get("group_by", "event_day"))
        os.makedirs(odir, exist_ok=True)
        out = d.drop(columns=[c for c in d if c.startswith(("S__", "X__"))]).copy()
        for e, n in enumerate(names):
            out[f"single__{n}"] = sigmoid(M[:, e])
            out.loc[~np.isfinite(M[:, e]), f"single__{n}"] = np.nan
        order, tab = rank_single_experts(M, y)
        tab["expert"] = [names[i] for i in tab.expert]
        tab.to_csv(os.path.join(odir, "single_expert_rank.csv"), index=False)
        for b in fcfg.get("baselines", ["mean_logit", "inverse_variance", "noisy_or", "max", "best_single"]):
            out[f"base__{b}"] = baseline_predict(b, M, S, best_index=order)
        kw = dict(l2=float(fcfg.get("l2", 1e-2)))
        weights = {}
        for kind in fcfg.get("models", ["gated_log_pool", "gated_mixture", "hierarchical"]):
            try:
                out[f"fused__{kind}"], fold = oof_predict(kind, M, S, X, y, groups, int(fcfg.get("n_splits", 5)),
                                                          specs, **kw)
                mdl = make_model(kind, specs, **kw).fit(M, S, X, y)
                with open(os.path.join(odir, f"model_{kind}.pkl"), "wb") as f:
                    pickle.dump(dict(model=mdl, experts=names, kind=kind, fit_reference=fr), f)
                weights[kind] = mdl.gate_weights(M, S, X)
            except Exception as ex:  # noqa: BLE001
                LOG.warning("fit %s %s failed: %s", grid, kind, ex)
        out["fold"] = fold if "fold" in locals() else -1
        out["group"] = groups
        for kind, w in weights.items():
            cols = names if w.shape[1] == len(names) else list(make_model(kind, specs).groups)
            for j, n in enumerate(cols):
                out[f"w__{kind}__{n}"] = w[:, j]
        out.to_parquet(done + ".tmp")
        os.replace(done + ".tmp", done)
    return 0


# ------------------------------------------------------------------ apply
def stage_apply(cfg, shard=0, nshards=1):
    import rasterio
    names = list(cfg["experts"])
    files = []
    for grid in cfg["grids"]:
        files += [(grid, f) for f in sorted(glob.glob(os.path.join(cfg["out_dir"], "stacks", grid, "*", "*.npz")))]
    failed = 0
    models = {}
    for grid, f in _shard(files, shard, nshards):
        for kind in cfg["fit"].get("models", ["gated_log_pool", "gated_mixture", "hierarchical"]):
            mp = os.path.join(cfg["out_dir"], "fit", grid, f"model_{kind}.pkl")
            if not os.path.exists(mp):
                continue
            ev = os.path.basename(os.path.dirname(f))
            out = os.path.join(cfg["out_dir"], "products", grid, kind, ev, os.path.basename(f)[:-4] + ".tif")
            if os.path.exists(out):
                continue
            try:
                if mp not in models:
                    with open(mp, "rb") as fh:
                        models[mp] = pickle.load(fh)
                mdl = models[mp]["model"]
                M, S, X, labels, meta = A.load_stack(f)
                E, H, W = M.shape
                Mf = M.reshape(E, -1).T
                Sf = S.reshape(E, -1).T
                Xf = X.reshape(E, X.shape[1], -1).transpose(2, 0, 1)
                have = np.isfinite(Mf).any(1)
                res = {"p": np.full(H * W, np.nan), "sd": np.full(H * W, np.nan), "n": np.zeros(H * W)}
                wn = None
                if have.any():
                    o = mdl.predict(Mf[have], Sf[have], Xf[have], return_all=True)
                    res["p"][have] = o["p"]
                    res["sd"][have] = o.get("sd", np.full(have.sum(), np.nan))
                    res["n"][have] = o["n_experts"]
                    wn = o["weights_norm"]
                wnames = names if wn is None or wn.shape[1] == len(names) else o.get("lens_names", [])
                bands = [res["p"], res["sd"], res["n"]]
                desc = ["p_fused", "sd_fused", "n_experts"]
                for j, n in enumerate(wnames):
                    w = np.full(H * W, np.nan)
                    if wn is not None:
                        w[have] = wn[:, j]
                    bands.append(w)
                    desc.append(f"gate_w_{n}")
                g = A.Grid(meta["crs"], meta["bounds"], meta["res"])
                os.makedirs(os.path.dirname(out), exist_ok=True)
                tmp = out + ".tmp.tif"
                with rasterio.open(tmp, "w", driver="GTiff", height=H, width=W, count=len(bands), dtype="float32",
                                   crs=g.crs, transform=g.transform, nodata=np.nan, compress="deflate") as dst:
                    for i, (b, dsc) in enumerate(zip(bands, desc), 1):
                        dst.write(b.reshape(H, W).astype(np.float32), i)
                        dst.set_band_description(i, dsc)
                    dst.update_tags(scene_time=meta["time"], fusion_model=kind, product=cfg.get("target", ""),
                                    experts_used=json.dumps(meta["meta"]),
                                    fit_reference=models[mp]["fit_reference"])
                os.replace(tmp, out)
            except Exception as ex:  # noqa: BLE001
                failed += 1
                LOG.warning("apply failed %s %s: %s", kind, f, ex)
    return 3 if failed else 0


# ------------------------------------------------------------------ evaluate
def stage_evaluate(cfg):
    from sit_fuse.evaluation.reference_eval import evaluate, paired_difference
    ecfg = cfg["evaluate"]
    names = list(cfg["experts"])
    specs = experts_of(cfg)
    refs = refs_of(cfg)
    fr = cfg["fit"]["fit_reference"]
    metric = ecfg.get("primary_metric", "logloss")
    summary = {}
    for grid in cfg["grids"]:
        oof_p = os.path.join(cfg["out_dir"], "fit", grid, "oof.parquet")
        odir = os.path.join(cfg["out_dir"], "evaluation", grid)
        if not os.path.exists(oof_p):
            LOG.warning("evaluate %s: no fit outputs", grid)
            continue
        os.makedirs(odir, exist_ok=True)
        df = pd.read_parquet(oof_p)
        cols = [c for c in df if c.startswith(("fused__", "base__", "single__"))]
        rows, paired = [], []
        gv = {}
        for rname, spec in refs.items():
            lc = f"label__{rname}"
            if lc not in df:
                continue
            ro = spec.negative_rule == "none"
            for c in cols:
                m = evaluate(df[c].values, df[lc].values, df["group"].values, recall_only=ro,
                             n_boot=int(ecfg.get("n_boot", 200)))
                kind, _, name = c.partition("__")
                dep = [n for n in names if n in (spec.derived_from or [])]
                rows.append(dict(reference=rname, method=name, family=kind, recall_only=ro,
                                 independent_of_inputs=(not dep) if kind != "single" else name not in dep,
                                 is_fit_reference=rname == fr, **m))
            if ro:
                continue
            fused = [c for c in cols if c.startswith("fused__")]
            comps = [c for c in cols if c.startswith(("base__", "single__"))]
            for fc in fused:
                for bc in comps:
                    d = paired_difference(df, fc, bc, label_col=lc, metric="brier" if metric == "brier" else
                                          "logloss", n_boot=int(ecfg.get("n_boot", 500)))
                    paired.append(dict(reference=rname, fused=fc[7:], comparator=bc, **d))
            gv[rname] = dict(independent=not set(spec.derived_from or []) & set(names), fit=rname == fr)
        ev = pd.DataFrame(rows)
        ev.to_csv(os.path.join(odir, "fusion_evaluation.csv"), index=False)
        pdf = pd.DataFrame(paired)
        pdf.to_csv(os.path.join(odir, "fusion_paired_differences.csv"), index=False)
        # added value: on each independent, non-recall-only reference, best fused model must beat the best single
        # expert AND the best baseline with the 90% interval of the paired difference below zero
        av = {}
        for rname, info in gv.items():
            sub = pdf[pdf.reference == rname]
            if sub.empty:
                continue
            e = ev[(ev.reference == rname)]
            best_single = e[e.family == "single"].sort_values(metric).method.head(1).tolist()
            best_base = e[e.family == "base"].sort_values(metric).method.head(1).tolist()
            best_fused = e[e.family == "fused"].sort_values(metric).method.head(1).tolist()
            if not best_fused:
                continue
            res = {}
            for lab, comp in (("vs_best_single", best_single), ("vs_best_baseline", best_base)):
                if comp:
                    r = sub[(sub.fused == best_fused[0]) &
                            (sub.comparator == ("single__" if lab == "vs_best_single" else "base__") + comp[0])]
                    if len(r):
                        r = r.iloc[0]
                        res[lab] = dict(comparator=comp[0], diff=r["diff"], lo=r["lo"], hi=r["hi"],
                                        n_groups=int(r["n_groups"]),
                                        passed=bool(np.isfinite(r["hi"]) and r["hi"] < 0))
            av[rname] = dict(best_fused=best_fused[0], independent=info["independent"], fit_reference=info["fit"],
                             **res)
        with open(os.path.join(odir, "added_value.json"), "w") as f:
            json.dump(av, f, indent=2, default=float)
        summary[grid] = av
        # leave-group-out and gate summaries for the primary model on the fit reference
        try:
            sp = pd.read_parquet(_sample_path(cfg, grid))
            k = np.isin(sp[f"label__{fr}"].values, (POS, NEG))
            sp = sp[k].reset_index(drop=True)
            y = (sp[f"label__{fr}"].values == POS).astype(float)
            M, S, X = _arrays(sp, names)
            g = _groups(sp, cfg["fit"].get("group_by", "event_day"))
            kind = ecfg.get("leave_group_out_model", "gated_log_pool")
            lgo_p = os.path.join(odir, "fusion_leave_group_out.csv")
            if not os.path.exists(lgo_p):
                leave_group_out(kind, M, S, X, y, g, specs, int(cfg["fit"].get("n_splits", 5))).to_csv(lgo_p,
                                                                                                       index=False)
            wcols = [c for c in df if c.startswith(f"w__{kind}__")]
            if wcols:
                strata = df[["event", "day"]].copy()
                age = np.stack([df[f"M__{n}"].notna().values for n in names], 1)
                strata["n_available"] = age.sum(1)
                strata["available_set"] = ["+".join(n for n, a in zip(names, row) if a) for row in age]
                for by in ecfg.get("gate_strata", [["event"], ["n_available"], ["available_set"]]):
                    gs = gate_summary(df[wcols].values, strata, [c.split("__")[-1] for c in wcols], list(by))
                    gs.to_csv(os.path.join(odir, f"fusion_gate_{'_'.join(by)}.csv"), index=False)
        except Exception as ex:  # noqa: BLE001
            LOG.warning("diagnostics %s failed: %s", grid, ex)
    with open(os.path.join(cfg["out_dir"], "evaluation", "added_value_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    return 0


STAGES = dict(times=lambda c, a: (stage_times(c), 0)[1], align=lambda c, a: stage_align(c, a.shard, a.nshards),
              sample=lambda c, a: stage_sample(c), fit=lambda c, a: stage_fit(c),
              apply=lambda c, a: stage_apply(c, a.shard, a.nshards), evaluate=lambda c, a: stage_evaluate(c))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--stage", choices=list(STAGES) + ["all"], default="all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_cfg(a.config)
    os.makedirs(os.path.join(cfg["out_dir"], "evaluation"), exist_ok=True)
    stages = list(STAGES) if a.stage == "all" else [a.stage]
    rc = 0
    for s in stages:
        rc = max(rc, STAGES[s](cfg, a) or 0)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
