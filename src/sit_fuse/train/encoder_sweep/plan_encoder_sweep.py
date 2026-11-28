"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Encoder sweep pilot for the TEMPO / GOES smoke and fire products: one registry YAML -> per-arm model / export / UQ
configs + one sit_fuse.local_launcher plan (training, head export, UQ via plan_uq_jobs.build_plan, geophysical
interpretation, Rep_Taxonomy paired views, FLOPs, exclusive benchmark, resource ledger summary).

    python -m sit_fuse.train.encoder_sweep.plan_encoder_sweep plan encoder_sweep/encoder_sweep.smoke_pilot.yaml [--run [-- ...]]
    python -m sit_fuse.local_launcher list|run|status <sweep_root>/plan/encoder_sweep.plan.yaml

Adding an encoder later: add a block under arms: (kind retrain + model_overrides, or kind external with a trained
model_yaml), rerun `plan`, rerun the launcher. Finished jobs of the other arms are skipped (launcher markers, existing
head outputs, UQ resume), but the cross-arm jobs (stratify, conditional, pair, rep_taxonomy, summaries) rerun because
their command lists the new arm.

Arm kinds
  production  production encoder, weights and head outputs (matchup head_outputs kept); no training / export
  retrain     base model YAML (sensor model_yaml) deep-merged with defaults.model_overrides, the arm model_overrides,
              sensors.<s>.tiled_overrides (tiled arms) and sensors.<s>.arm_overrides.<arm>; files_train /
              files_test restricted to the window (minus held-out / calibration days); weights in
              <weights_root>/<arm>/<sensor>; trained with pretrain_encoder -> finetune_dc_mlp_head ->
              train_heirarchichal_deep_cluster under the run_ledger meter
  external    an already trained SIT-FUSE model YAML (model_yaml per sensor); head export only

Every arm (production included) gets the same window matchups (same scenes, thinned to sensors.<s>.every_minutes),
the same UQ protocol (production UQ config, output_dir per arm, models from uq.models) and the same evaluation pixels.

Helper subcommands used by the plan: check (drop matchup records without head outputs, fail on an empty split),
export-shard (head export of the shard files whose outputs are missing), rt-config (Rep_Taxonomy paired-views
config from the bundles that were written).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
sys.path.insert(0, str(TRAIN))
MOD = "sit_fuse.train.encoder_sweep"
SPLITS = ("dev", "calibration", "holdout")
q = shlex.quote


# ----------------------------------------------------------------------------- small helpers
def read(p):
    with open(p) as f:
        return yaml.safe_load(f) or {}


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(yaml.safe_dump(obj, sort_keys=False, width=200))
    os.replace(tmp, p)
    return str(p)


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def set_dotted(d, key, value):
    ks = key.split(".")
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = value


_ABI = re.compile(r"_s(\d{13})")
_ISO = re.compile(r"(\d{8}T\d{6})")


def _first(e):
    return e[0] if isinstance(e, (list, tuple)) and e else e


def rec_time(rec):
    v = rec.get("sit_fuse_timestamp")
    if v:
        try:
            t = pd.Timestamp(str(v))
            return t.tz_convert(None) if t.tzinfo else t
        except ValueError:
            pass
    for k in ("scene_id", "head_outputs", "sit_fuse_input", "sit_fuse_context_free"):
        s = os.path.basename(str(_first(rec.get(k)) or ""))
        m = _ABI.search(s)
        if m:
            return pd.to_datetime(m.group(1), format="%Y%j%H%M%S")
        m = _ISO.search(s)
        if m:
            return pd.to_datetime(m.group(1), format="%Y%m%dT%H%M%S")
    return None


def rec_date(rec):
    d = rec.get("split_date")
    if d:
        return str(d)[:10]
    t = rec_time(rec)
    return t.strftime("%Y-%m-%d") if t is not None else None


def file_date(path, spec):
    m = re.search(spec["regex"], os.path.basename(str(_first(path))))
    return pd.to_datetime(m.group(1), format=spec["format"]).strftime("%Y-%m-%d") if m else None


def thin(recs, every):
    """First record per (product, event, every-minute bin), as load_matchups(every_minutes=...)."""
    if not every:
        return recs
    keyed = sorted(recs, key=lambda r: (rec_time(r) is None, rec_time(r) or pd.Timestamp(0), str(r.get("scene_id"))))
    seen, out = set(), []
    for r in keyed:
        t = rec_time(r)
        k = None if t is None else (str(r.get("product", "")), str(r.get("split_stratum", "")).split("|")[0],
                                    t.floor(f"{int(every)}min"))
        if k is None or k not in seen:
            seen.add(k)
            out.append(r)
    return out


def head_name(rec):
    e = rec.get("sit_fuse_input")
    if e:
        return f"{os.path.basename(str(_first(e)))}.head_outputs.tif"
    return os.path.basename(rec["head_outputs"])


# ----------------------------------------------------------------------------- sweep
class Sweep:
    def __init__(self, reg_path):
        self.path = Path(reg_path).resolve()
        self.reg = read(self.path)
        r = self.reg
        self.root = Path(r["sweep_root"])
        self.train_dir = Path(r.get("train_dir") or TRAIN)
        self.py = r.get("python", "python")
        self.rt = r.get("rep_taxonomy")
        self.weights_root = Path(r.get("weights_root") or self.root / "weights")
        self.dates = self._window()
        self.arms = {k: dict(v or {}) for k, v in (r.get("arms") or {}).items() if (v or {}).get("enabled", True)}
        self.sensors = {k: dict(v) for k, v in (r.get("sensors") or {}).items() if v.get("enabled", True)}
        self.baseline = r.get("baseline_arm", "dbn_prod")
        self.state = Path(r.get("launcher", {}).get("state_dir") or self.root / "launch")
        self.report = []

    def ab(self, p):
        return str(p if os.path.isabs(str(p)) else (self.train_dir / p).resolve())

    def _window(self):
        out = set()
        for name, ev in (self.reg.get("window", {}).get("events") or {}).items():
            if ev.get("enabled", True):
                out |= {d.strftime("%Y-%m-%d") for d in pd.date_range(ev["start"], ev["end"], freq="D")}
        if not out:
            raise ValueError("window.events selects no dates")
        return out

    # paths
    def adir(self, arm, s):
        return self.root / "arms" / arm / s

    def pdir(self, arm, s, p):
        return self.adir(arm, s) / p

    def heads(self, arm, s):
        return self.adir(arm, s) / "heads"

    def tok(self, kind, *k):
        return str(self.state / "tokens" / f"{kind}_{'_'.join(k)}")

    def layers_dir(self, s, p):
        return self.root / "analysis" / f"{s}_{p}" / "layers"

    def kind(self, arm):
        return self.arms[arm].get("kind", "retrain")

    def model_yaml(self, arm, s):
        k = self.kind(arm)
        if k == "production":
            return self.sensors[s]["model_yaml"]
        if k == "external":
            return (self.arms[arm].get("model_yaml") or {})[s]
        return str(self.adir(arm, s) / "model.yaml")

    # ------------------------------------------------------------------ configs
    def window_matchups(self, s, p):
        sp = self.sensors[s]["products"][p]
        uq = read(self.ab(sp["uq_config"]))
        src = self.ab(uq["data"]["matchup_file"])
        doc = read(src)
        recs = doc.get("matchups", [])
        win = [r for r in recs if rec_date(r) in self.dates]
        win = thin(win, sp.get("every_minutes", self.sensors[s].get("every_minutes")))
        counts = pd.Series([str(r.get("classifier_split", "")) for r in win]).value_counts().to_dict()
        self.report.append(f"  {s}/{p}: {len(win)} of {len(recs)} matchup records in the window {counts} ({src})")
        need = [x for x in (uq["data"].get("include_splits") or SPLITS) if x in SPLITS]
        miss = [x for x in need if not counts.get(x)]
        if miss:
            raise ValueError(f"{s}/{p}: window has no {miss} scenes; widen window.events or check the pinned splits")
        return uq, doc, win, need

    def arm_model(self, arm, s, held_dates):
        S, A = self.sensors[s], self.arms[arm]
        base = read(S["model_yaml"])
        y = merge(base, (self.reg.get("defaults") or {}).get("model_overrides"))
        y = merge(y, A.get("model_overrides"))
        tiled = bool(y.get("data", {}).get("tile"))
        if tiled:
            ch = int(y["data"].get("number_channels", 1)) - len(y["data"].get("delete_chans") or [])
            ts, st = y["data"].get("tile_size") or [16, 16, ch], y["data"].get("tile_step") or [8, 8, ch]
            y["data"]["tile_size"], y["data"]["tile_step"] = [ts[0], ts[1], ch], [st[0], st[1], ch]
            y = merge(y, S.get("tiled_overrides"))
        y = merge(y, (S.get("arm_overrides") or {}).get(arm))
        if "seed" in A:
            y["seed"] = A["seed"]
        fd = S["file_date"]
        for k in ("files_train", "files_test"):
            files = base["data"].get(k) or []
            keep = [f for f in files if file_date(f, fd) in self.dates
                    and (k == "files_test" or file_date(f, fd) not in held_dates)]
            y["data"][k] = keep
        if not y["data"]["files_train"]:
            raise ValueError(f"{arm}/{s}: no files_train in the window outside held-out days")
        wd = self.weights_root / arm / s
        y.setdefault("output", {})["out_dir"] = str(wd) + "/"
        self.report.append(f"  {arm}/{s}: {y.get('encoder_type')} tiled={tiled} files_train="
                           f"{len(y['data']['files_train'])} files_test={len(y['data']['files_test'])} -> {wd}")
        return write(self.adir(arm, s) / "model.yaml", y)

    def arm_uq(self, arm, s, p, uq, matchup):
        out = str(self.pdir(arm, s, p) / "uq")
        prod = str(uq["output_dir"]).rstrip("/")

        def fix(v):
            if isinstance(v, dict):
                return {k: fix(x) for k, x in v.items()}
            if isinstance(v, list):
                return [fix(x) for x in v]
            if isinstance(v, str) and v.rstrip("/").startswith(prod):
                return out + v.rstrip("/")[len(prod):]
            return v

        c = fix(copy.deepcopy(uq))
        c["output_dir"] = out
        c["data"]["matchup_file"] = matchup
        c["data"].pop("every_minutes", None)                   # window matchups are already thinned
        (c.get("inference") or {}).pop("every_minutes", None)
        U = self.reg.get("uq") or {}
        models = list(U.get("models") or ["hist_gradient_boosting", "hard_assignment"])
        c["models"] = models
        c.setdefault("evaluation", {})["models"] = models
        be = c.get("bootstrap_ensemble")
        if isinstance(be, dict) and be.get("models"):
            be["models"] = [m for m in be["models"] if m in models]
        if self.kind(arm) != "production" and isinstance(c.get("invalid_clusters"), dict):
            c["invalid_clusters"] = {k: ([] if isinstance(v, list) else v) for k, v in c["invalid_clusters"].items()}
        for k, v in (U.get("overrides") or {}).items():
            set_dotted(c, k, v)
        return c

    def drop_shift_tests(self, c, recs):
        vals = {col: {str(r.get(col, "")) for r in recs} for col in ("encoder_split", "classifier_split",
                                                                      "split_stratum")}
        for holder in (c, c.get("evaluation") or {}):
            if holder.get("shift_tests"):
                holder["shift_tests"] = [t for t in holder["shift_tests"]
                                         if set(t["in"]) & vals.get(t["column"], set())
                                         and set(t["out"]) & vals.get(t["column"], set())]

    def export_cfg(self, arm, s, files, out_dir, path):
        t = read(self.ab(self.sensors[s]["export_template"]))
        t.update({"sit_fuse_yaml": self.model_yaml(arm, s), "output_dir": str(out_dir) + "/", "files": files,
                  "matchup_file": None})
        g = t.get("georef") or {}
        if g.get("reference_geotiffs") or g.get("subset_inds"):
            raise ValueError(f"{s}: export_template has per-file georef lists; not supported for shards")
        return write(path, t)

    # ------------------------------------------------------------------ plan
    def build(self, resume=None):
        from plan_uq_jobs import build_plan
        R, E = self.reg, self.reg.get("export") or {}
        A = self.reg.get("analysis") or {}
        jobs = []
        uq_pipes = {}
        meter = (f"PYTHONPATH={q(self.rt)}:$PYTHONPATH {q(self.py)} -m reptaxonomy.resources.run_ledger run "
                 f"--out {q(str(self.root / 'resources' / 'ledger'))} " + " ".join(
                     f"--{k} {q(str(v))}" for k, v in ((R.get("resources") or {}).get("ledger") or {"country": "USA", "region": "california",
                                                                              "ewif": 3.14, "wue-site": 0,
                                                                              "pue": 1.0}).items()))
        cd = f"cd {q(str(self.train_dir))} && "
        win = {}
        for s, S in self.sensors.items():
            for p in S["products"]:
                win[(s, p)] = self.window_matchups(s, p)

        enc_train, enc_smoke, enc_heads, check = [], [], [], []
        chains = {}
        for s, S in self.sensors.items():
            held = {rec_date(r) for (s2, _), (_, _, recs, _) in win.items() if s2 == s for r in recs
                    if r.get("classifier_split") in ("holdout", "calibration")}
            slots = int((R.get("train") or {}).get("max_concurrent", {}).get(s, 8))
            for arm in self.arms:
                kind = self.kind(arm)
                hd = self.heads(arm, s)
                entries, seen = [], set()
                for (s2, p), (uq, doc, recs, need) in win.items():
                    if s2 != s:
                        continue
                    out = []
                    for r in recs:
                        r = dict(r)
                        if kind != "production":
                            r["head_outputs"] = str(hd / head_name(r))
                            e = r.get("sit_fuse_input")
                            if e is not None and head_name(r) not in seen:
                                seen.add(head_name(r))
                                entries.append(e)
                        out.append(r)
                    cand = write(self.pdir(arm, s, p) / "matchups.candidates.yaml", dict(doc, matchups=out))
                    final = str(self.pdir(arm, s, p) / "matchups.yaml")
                    c = self.arm_uq(arm, s, p, uq, final)
                    self.drop_shift_tests(c, out)
                    uqp = write(self.pdir(arm, s, p) / "uq_config.yaml", c)
                    pipe = f"{arm}__{s}_{p}"
                    uq_pipes[pipe] = {"uq_config": uqp, "models": c["models"],
                                      "features_shards": int((R.get("uq") or {}).get("features_shards", 4)),
                                      "inference_shards": int((R.get("uq") or {}).get("inference_shards", 4)),
                                      "_k": (arm, s, p)}
                    check.append({"arm": arm, "sensor": s, "product": p,
                                  "run": f"{q(self.py)} -m {MOD}.plan_encoder_sweep check --candidates {q(cand)} "
                                         f"--out {q(final)} --splits {' '.join(need)}",
                                  "need0": self.tok("heads", arm, s) if kind != "production" else "",
                                  "prov0": self.tok("check", arm, s, p)})
                if kind == "production":
                    continue
                if kind == "retrain":
                    my = self.arm_model(arm, s, held)
                    i = sum(1 for k in enc_train if k["sensor"] == s)
                    prev = chains.get((s, i % slots), "")
                    cpus = int((R.get("train") or {}).get("cpus", 5))
                    steps = " && ".join(f"{q(self.py)} -m sit_fuse.train.{m} -y {q(my)} -n {cpus}" for m in (
                        "pretrain_encoder", "finetune_dc_mlp_head", "train_heirarchichal_deep_cluster"))
                    enc_train.append({"arm": arm, "sensor": s,
                                      "run": f"mkdir -p {q(str(self.weights_root / arm / s))} && {cd}{meter} "
                                             f"--arm {arm}_{s} --stage train --tag {s} --gpus $LAUNCHER_GPUS -- "
                                             f"bash -c {q(cd + steps)}",
                                      "need0": prev, "prov0": self.tok("train", arm, s)})
                    chains[(s, i % slots)] = self.tok("train", arm, s)
                    after_tok = self.tok("train", arm, s)
                else:
                    after_tok = ""
                # smoke export: one scene per split of the first product, then shards of the full set
                p0 = next(iter(S["products"]))
                recs0 = win[(s, p0)][2]
                pick = []
                for sp in SPLITS:
                    r = next((r for r in recs0 if r.get("classifier_split") == sp and r.get("sit_fuse_input")), None)
                    if r is not None:
                        pick.append(r["sit_fuse_input"])
                smk = self.export_cfg(arm, s, pick, self.adir(arm, s) / "heads_smoke",
                                      self.adir(arm, s) / "export_smoke.yaml")
                enc_smoke.append({"arm": arm, "sensor": s, "run": f"{cd}{q(self.py)} -m {MOD}.plan_encoder_sweep "
                                  f"export-shard --cfg {q(smk)} --train-dir {q(str(self.train_dir))} --py {q(self.py)}",
                                  "need0": after_tok, "prov0": self.tok("smoke", arm, s)})
                n = int(E.get("files_per_shard", 24))
                for k in range(0, len(entries), n):
                    cfgp = self.export_cfg(arm, s, entries[k:k + n], hd, self.adir(arm, s) / f"export_{k // n:03d}.yaml")
                    enc_heads.append({"arm": arm, "sensor": s, "shard": k // n,
                                      "run": f"{cd}{q(self.py)} -m {MOD}.plan_encoder_sweep export-shard "
                                             f"--cfg {q(cfgp)} --train-dir {q(str(self.train_dir))} --py {q(self.py)}",
                                      "need0": self.tok("smoke", arm, s), "prov0": self.tok("heads", arm, s)})
                self.report.append(f"  {arm}/{s}: {len(entries)} head-output scenes in "
                                   f"{-(-len(entries) // n)} export shards -> {hd}")

        res = R.get("resources") or {}
        jobs += [self.job("enc_train", enc_train, cpus=int((R.get("train") or {}).get("cpus", 5)), gpu=1, priority=3),
                 self.job("enc_smoke", enc_smoke, cpus=int(E.get("cpus", 6)), gpu=1, priority=3),
                 self.job("enc_heads", enc_heads, cpus=int(E.get("cpus", 6)), gpu=1, priority=2),
                 self.job("check", check, cpus=1, gpu=0, priority=4)]

        # UQ (features -> train -> infer -> evaluate -> compare), one pipeline per arm x sensor x product
        ucfg = {"launcher": dict(R.get("launcher") or {}, state_dir=str(self.state)), "train_dir": str(self.train_dir),
                "python": self.py, "stages": ["features", "train", "infer", "evaluate"],
                "pipelines": {k: {kk: vv for kk, vv in v.items() if kk != "_k"} for k, v in uq_pipes.items()},
                "resources": (R.get("uq") or {}).get("resources") or {}, "resume": True}
        plan, rep = build_plan(ucfg, self.train_dir, resume)
        self.report += rep
        for j in plan["jobs"]:
            for c in j["cases"]:
                arm, s, p = uq_pipes[c["pipe"]]["_k"]
                c.update(arm=arm, sensor=s, product=p)
            if j["name"] == "features":
                for c in j["cases"]:
                    c["heads_tok"] = self.tok("check", *uq_pipes[c["pipe"]]["_k"])
                j["needs"] = ["{heads_tok}"]
            j["id_keys"] = list(dict.fromkeys(list(j.get("id_keys") or []) + ["pipe"]))
        jobs += plan["jobs"]
        launcher = plan["launcher"]

        # ---------------------------------------------------------------- physical interpretation
        model = A.get("model", "hist_gradient_boosting")
        an_splits = A.get("splits", ["holdout", "calibration"])
        st_splits = A.get("stratify_splits", ["holdout"])
        lay, lay_m, samp, strat, comp, cond, summ = [], [], [], [], [], [], []
        nsh = int(A.get("layer_shards", 4))
        B = A.get("bootstrap") or {}
        bopt = (f"--bootstrap {int(B.get('n', 200))} --block-hours {int(B.get('block_hours', 3))} "
                f"--tile-deg {float(B.get('tile_deg', 1.0))} --baseline {self.baseline} "
                f"--reference {A.get('reference', 'primary')}")
        strata_yaml = write(self.root / "analysis" / "strata.yaml", {"strata": A.get("strata") or {}})
        for s, S in self.sensors.items():
            for p in S["products"]:
                ld = self.layers_dir(s, p)
                spec = {"splits": an_splits, "sampling": A.get("sampling") or {},
                        "layers": (A.get("layers") or {}).get(s) or []}
                spec["layers"] = [L for L in spec["layers"] if p in (L.get("products") or [p])]
                specp = write(ld.parent / "layers_spec.yaml", spec)
                prod_uq = str(self.pdir(self.baseline, s, p) / "uq_config.yaml")
                prod_m = str(self.pdir(self.baseline, s, p) / "matchups.yaml")
                for i in range(nsh):
                    lay.append({"sensor": s, "product": p, "shard": i,
                                "run": f"{cd}{q(self.py)} -m {MOD}.geo_layers build --spec {q(specp)} --uq {q(prod_uq)} "
                                       f"--matchup {q(prod_m)} --out {q(str(ld))} --shard {i}/{nsh}",
                                "need0": self.tok("check", self.baseline, s, p)})
                lay_m.append({"sensor": s, "product": p,
                              "run": f"{cd}{q(self.py)} -m {MOD}.geo_layers merge --out {q(str(ld))}",
                              "prov0": self.tok("layers", s, p)})
                adir = self.root / "analysis" / f"{s}_{p}"
                specs = []
                for arm in self.arms:
                    sf = str(adir / "samples" / f"{arm}.{model}.parquet")
                    specs.append(f"{arm}={sf}")
                    samp.append({"arm": arm, "sensor": s, "product": p, "pipe": f"{arm}__{s}_{p}",
                                 "run": f"{cd}{q(self.py)} -m {MOD}.physical_interpret sample --uq "
                                        f"{q(str(self.pdir(arm, s, p) / 'uq_config.yaml'))} --model {model} "
                                        f"--layers {q(str(ld))} --out {q(sf)}",
                                 "need0": self.tok("layers", s, p)})
                    comp.append({"arm": arm, "sensor": s, "product": p,
                                 "run": f"{cd}{q(self.py)} -m {MOD}.physical_interpret composites --layers {q(str(ld))} "
                                        f"--sample {q(sf)} --arm {arm} --pipe {s}_{p} "
                                        f"--label {A.get('composite_label', 'parent')} --out {q(str(adir / 'composites'))}"})
                sargs = " ".join(f"--sample {q(x)}" for x in specs)
                strat.append({"sensor": s, "product": p,
                              "run": f"{cd}{q(self.py)} -m {MOD}.physical_interpret stratify --layers {q(str(ld))} {sargs} "
                                     f"{bopt} --sensor {s} --product {p} --strata {q(strata_yaml)} "
                                     f"--splits {' '.join(st_splits)} --out {q(str(adir / 'stratify'))}"})
                cond.append({"sensor": s, "product": p,
                             "run": f"{cd}{q(self.py)} -m {MOD}.physical_interpret conditional --layers {q(str(ld))} "
                                    f"{sargs} {bopt} --sensor {s} --product {p} --splits {' '.join(an_splits)} "
                                    f"--out {q(str(adir / 'conditional'))}"})
                summ.append({"sensor": s, "product": p,
                             "run": f"{cd}{q(self.py)} -m {MOD}.physical_interpret summary --dir {q(str(adir))} "
                                    f"--title {s}_{p}"})
        on_sp = {"on": ["sensor", "product"]}
        jobs += [self.job("layers", lay, cpus=int(A.get("layer_cpus", 2)), priority=1),
                 self.job("layers_merge", lay_m, cpus=1, after=[dict(on_sp, name="layers")]),
                 self.job("phys_sample", samp, cpus=2, after=[{"name": "infer_merge", "on": ["pipe"]}]),
                 self.job("phys_composites", comp, cpus=2, after=[{"name": "phys_sample", "on": ["arm", "sensor", "product"]}]),
                 self.job("phys_stratify", strat, cpus=4, after=[dict(on_sp, name="phys_sample")]),
                 self.job("phys_conditional", cond, cpus=int(A.get("conditional_cpus", 8)),
                          after=[dict(on_sp, name="phys_sample")]),
                 self.job("phys_summary", summ, cpus=1, after=[dict(on_sp, name="phys_stratify"),
                                                               dict(on_sp, name="phys_composites"),
                                                               dict(on_sp, name="phys_conditional")])]

        # ---------------------------------------------------------------- representations (Rep_Taxonomy)
        EM = A.get("embed") or {}
        emb, pair, flops, bench = [], [], [], []
        ep = EM.get("product", "smoke")
        for s, S in self.sensors.items():
            p = ep if ep in S["products"] else next(iter(S["products"]))
            ld = self.layers_dir(s, p)
            ed = self.root / "embeddings" / s
            for arm in self.arms:
                fin = str(self.pdir(arm, s, p) / "matchups.yaml")
                emb.append({"arm": arm, "sensor": s,
                            "run": f"{cd}{q(self.py)} -m {MOD}.embed_views export -y {q(self.model_yaml(arm, s))} "
                                   f"--matchup {q(fin)} --layers {q(str(ld))} --name {arm}_{s} --out {q(str(ed))} "
                                   f"--splits {' '.join(EM.get('splits', ['holdout']))} "
                                   f"--max-per-scene {int(EM.get('max_per_scene', 3000))} --every {int(EM.get('every', 1))}",
                            "need0": self.tok("layers", s, p), "need1": self.tok("check", arm, s, p)})
                flops.append({"arm": arm, "sensor": s,
                              "run": f"{cd}{q(self.py)} -m {MOD}.embed_views cost -y {q(self.model_yaml(arm, s))} "
                                     f"--matchup {q(fin)} --name {arm}_{s} --out {q(str(self.root / 'resources' / 'flops'))}",
                              "need0": self.tok("check", arm, s, p)})
                bscenes = [r["sit_fuse_input"] for r in win[(s, p)][2]
                           if r.get("classifier_split") == "holdout" and r.get("sit_fuse_input")]
                nb = int((R.get("bench") or {}).get("n_scenes", 6))
                bscenes = bscenes[::max(1, len(bscenes) // nb)][:nb] if bscenes else []
                if bscenes and (R.get("bench") or {}).get("enabled", True):
                    bc = self.export_cfg(arm, s, bscenes, self.root / "bench" / f"{arm}_{s}",
                                         self.adir(arm, s) / "export_bench.yaml")
                    bench.append({"arm": arm, "sensor": s,
                                  "run": f"{cd}{meter} --arm {arm}_{s} --stage bench --tag {s} --gpus $LAUNCHER_GPUS "
                                         f"--exclusive -- {q(self.py)} -m {MOD}.plan_encoder_sweep export-shard --force "
                                         f"--cfg {q(bc)} --train-dir {q(str(self.train_dir))} --py {q(self.py)}",
                                  "need0": self.tok("check", arm, s, p)})
            views = " ".join(f"--view {arm}_{s}={q(str(ed))}" for arm in self.arms)
            pair.append({"sensor": s, "run": f"{cd}{q(self.py)} -m {MOD}.embed_views pair {views} --layers {q(str(ld))} "
                                             f"--out {q(str(self.root / 'bundles' / f'bundle_{s}.npz'))} "
                                             f"--rep-taxonomy {q(self.rt)} --max-rows {int(EM.get('max_rows', 60000))}",
                         "prov0": self.tok("bundle", s)})
        X = EM.get("cross_sensor") or {}
        if X.get("enabled", True) and len(self.sensors) > 1:
            a_s, b_s = X.get("sensors", list(self.sensors)[:2])
            pa = ep if ep in self.sensors[a_s]["products"] else next(iter(self.sensors[a_s]["products"]))
            va = " ".join(f"--view {arm}_{a_s}={q(str(self.root / 'embeddings' / a_s))}" for arm in self.arms)
            vb = " ".join(f"--cross {arm}_{b_s}={q(str(self.root / 'embeddings' / b_s))}" for arm in self.arms)
            pair.append({"sensor": "cross", "run": f"{cd}{q(self.py)} -m {MOD}.embed_views pair {va} {vb} "
                         f"--layers {q(str(self.layers_dir(a_s, pa)))} "
                         f"--out {q(str(self.root / 'bundles' / 'bundle_cross.npz'))} --rep-taxonomy {q(self.rt)} "
                         f"--max-rows {int(EM.get('max_rows', 60000))} --max-dt-minutes {float(X.get('max_dt_minutes', 10))} "
                         f"--max-km {float(X.get('max_km', 3.0))}", "prov0": self.tok("bundle", "cross")})
        rtc = str(self.root / "rep_taxonomy" / "paired_views_smoke_encoder_sweep.yaml")
        rt = [{"study": "paired_views", "run": f"{q(self.py)} -m {MOD}.plan_encoder_sweep rt-config {q(str(self.path))} --out {q(rtc)} && "
                      f"cd {q(self.rt)} && PYTHONPATH={q(self.rt)}:$PYTHONPATH {q(self.py)} -m "
                      f"reptaxonomy.intercompare.paired_views -y {q(rtc)}"}]
        all_ = {"on": []}
        summary = []
        for s, S in self.sensors.items():
            for p in S["products"]:
                summary.append({"sensor": s, "product": p,
                                "run": f"PYTHONPATH={q(self.rt)}:$PYTHONPATH {q(self.py)} -m reptaxonomy.resources.run_ledger "
                                       f"summary --ledger {q(str(self.root / 'resources' / 'ledger'))} "
                                       f"--out {q(str(self.root / 'resources' / f'summary_{s}_{p}.csv'))} "
                                       f"--flops-dir {q(str(self.root / 'resources' / 'flops'))} --skill-csv "
                                       f"{q(str(self.root / 'analysis' / f'{s}_{p}' / 'stratify' / 'skill.csv'))} "
                                       f"--skill-arm-col arm_sensor --skill-col value --skill-filter metric=roc_auc "
                                       f"--skill-filter sensor={s} --skill-filter layer=all --skill-filter bin=all "
                                       f"--skill-filter reference=primary"})
        cpus_all = int(R.get("launcher", {}).get("cpus", 48)) if str(R.get("launcher", {}).get("cpus", 48)).isdigit() else 48
        jobs += [self.job("embed", emb, cpus=4, gpu=1, priority=1, after=[{"name": "enc_heads", "on": ["arm", "sensor"]}]),
                 self.job("pair", pair, cpus=4, after=[dict(all_, name="embed")]),
                 self.job("rep_taxonomy", rt, cpus=int(EM.get("rt_cpus", 8)), after=[dict(all_, name="pair")]),
                 self.job("flops", flops, cpus=2, gpu=1, priority=-1, after=[dict(all_, name="embed")]),
                 self.job("bench", bench, cpus=cpus_all, gpu=1, priority=-5,
                          after=[dict(all_, name=n) for n in ("phys_summary", "rep_taxonomy", "flops", "enc_heads",
                                                               "evaluate", "embed")]),
                 self.job("resources_summary", summary, cpus=1, after=[dict(all_, name="bench"),
                                                                       dict(on_sp, name="phys_stratify")])]
        jobs = [j for j in jobs if j]
        names = {j["name"] for j in jobs}
        for j in jobs:
            if j.get("after"):
                j["after"] = [a for a in j["after"] if (a if isinstance(a, str) else a["name"]) in names]
                if not j["after"]:
                    del j["after"]
        self.sample_rt_config(write_to=self.root / "rep_taxonomy" / "paired_views.expected.yaml")
        return {"launcher": launcher, "jobs": jobs}

    @staticmethod
    def job(name, cases, cpus=1, gpu=0, priority=0, after=None):
        if not cases:
            return None
        nn = max(sum(1 for k in c if k.startswith("need")) for c in cases)
        npv = max(sum(1 for k in c if k.startswith("prov")) for c in cases)
        pad = {**{f"need{i}": "" for i in range(nn)}, **{f"prov{i}": "" for i in range(npv)}}
        cases = [{**pad, **c} for c in cases]
        keys = [k for k in cases[0] if k != "run" and not k.startswith(("need", "prov"))]
        j = {"name": name, "cmd": "{run}", "cases": cases, "cpus": int(cpus), "gpu": gpu, "priority": priority}
        if keys:
            j["id_keys"] = keys
        if nn:
            j["needs"] = [f"{{need{i}}}" for i in range(nn)]
        if npv:
            j["provides"] = [f"{{prov{i}}}" for i in range(npv)]
        if after:
            j["after"] = after
        return j

    # ------------------------------------------------------------------ Rep_Taxonomy config
    def sample_rt_config(self, bundles=None, write_to=None):
        arms = list(self.arms)
        base = self.baseline
        floor = (self.reg.get("analysis") or {}).get("embed", {}).get("seed_floor", ["dbn_seed1", "dbn_win"])
        sens = list(self.sensors)
        bundles = bundles or {s: {"path": str(self.root / "bundles" / f"bundle_{s}.npz"), "targets": None}
                              for s in sens + (["cross"] if len(sens) > 1 else [])}
        pv = {"out_dir": str(self.root / "rep_taxonomy"), "inputs": {k: v["path"] for k, v in bundles.items()},
              "max_rows": 20000, "debiased_max_rows": 3000,
              "metrics": ["linear_cka", "linear_cka_debiased", "knn_jaccard", "procrustes", "ridge_r2"],
              "knn": {"k": 10, "metric": "euclidean", "standardize": True},
              "ridge": {"alphas": [0.1, 1, 10, 100, 1000], "n_folds": 5}, "bootstrap": {"n": 200, "seed": 0},
              "pairs": [], "label_pairs": [], "probes": {"views": [], "targets": []}, "contrasts": [],
              "resume": {"check_config": True}}

        def v(b, arm, s):
            return f"{b}:view__{arm}_{s}"

        for s in sens:
            if s not in bundles:
                continue
            for arm in arms:
                if arm != base:
                    pv["pairs"].append([v(s, arm, s), v(s, base, s)])
            fl = [a for a in floor if a in arms]
            if len(fl) == 2:
                pv["pairs"].append([v(s, fl[0], s), v(s, fl[1], s)])
                for arm in arms:
                    if arm in fl or arm == base:
                        continue
                    for met in ("linear_cka", "procrustes"):
                        pv["contrasts"].append({"name": f"{arm}_{s}_vs_seed_floor_{met}", "metric": met,
                                                "pair_1": [v(s, arm, s), v(s, fl[1], s)],
                                                "pair_2": [v(s, fl[0], s), v(s, fl[1], s)]})
            pv["probes"]["views"] += [v(s, arm, s) for arm in arms]
            tg = bundles[s].get("targets")
            pv["probes"]["targets"] += [f"{s}:target__{t}" for t in (tg if tg is not None else
                                                                     ["solar_zenith", "local_solar_hour", "edge_km"])
                                        if not t.startswith("maxprob_")]
        if "cross" in bundles and len(sens) > 1:
            a_s, b_s = ((self.reg.get("analysis") or {}).get("embed", {}).get("cross_sensor", {})
                        .get("sensors", sens[:2]))
            for arm in arms:
                pv["pairs"].append([v("cross", arm, a_s), v("cross", arm, b_s)])
                pv["label_pairs"].append([f"cross:labels__{arm}_{a_s}", f"cross:labels__{arm}_{b_s}"])
                if arm != base:
                    pv["contrasts"].append({"name": f"{arm}_sensor_consistency_vs_{base}", "metric": "linear_cka",
                                            "pair_1": [v("cross", arm, a_s), v("cross", arm, b_s)],
                                            "pair_2": [v("cross", base, a_s), v("cross", base, b_s)]})
        known = {b for b, d in bundles.items() if d.get("views") is not None}
        if known:                                 # drop references to arms not (yet) in the written bundles
            have = {f"{b}:{pre}{n}" for b, d in bundles.items() if b in known
                    for n in d["views"] for pre in ("view__", "labels__")}

            def ok(*refs):
                return all(r.split(":", 1)[0] not in known or r in have for r in refs)
            pv["pairs"] = [p for p in pv["pairs"] if ok(*p)]
            pv["label_pairs"] = [p for p in pv["label_pairs"] if ok(*p)]
            pv["probes"]["views"] = [r for r in pv["probes"]["views"] if ok(r)]
            pv["contrasts"] = [c for c in pv["contrasts"] if ok(*c["pair_1"], *c["pair_2"])]
        doc = {"paired_views": pv}
        if write_to:
            write(write_to, doc)
        return doc


# ----------------------------------------------------------------------------- helper subcommands
def cmd_plan(a, extra):
    sw = Sweep(a.registry)
    plan = sw.build(False if a.no_resume else None)
    out = Path(sw.reg.get("plan_file") or sw.root / "plan" / "encoder_sweep.plan.yaml")
    write(out, plan)
    print("\n".join(sw.report))
    n = sum(len(j.get("cases") or [{}]) for j in plan["jobs"])
    run = [sys.executable, "-m", "sit_fuse.local_launcher", "run", str(out)] + extra
    print(f"wrote {out}: {len(plan['jobs'])} job specs, {n} jobs\n  " + " ".join(map(q, run)))
    if a.run:
        env = dict(os.environ, PYTHONPATH=plan["launcher"]["env"]["PYTHONPATH"])
        sys.exit(subprocess.call(run, env=env))


def cmd_check(a):
    doc = read(a.candidates)
    recs = doc.get("matchups", [])
    keep = [r for r in recs if os.path.exists(r["head_outputs"])]
    cnt = pd.Series([str(r.get("classifier_split", "")) for r in keep]).value_counts().to_dict()
    miss = [s for s in a.splits if not cnt.get(s)]
    print(f"check: {len(keep)} of {len(recs)} records have head outputs; per split {cnt}")
    if miss:
        raise SystemExit(f"check: no head outputs for split(s) {miss} ({a.candidates})")
    write(a.out, dict(doc, matchups=keep))


def cmd_export_shard(a):
    cfg = read(a.cfg)
    out = Path(cfg["output_dir"])
    files = cfg.get("files") or []
    todo = files if a.force else [f for f in files if not (out / f"{os.path.basename(str(_first(f)))}.head_outputs.tif").exists()]
    print(f"export-shard {a.cfg}: {len(todo)} of {len(files)} scenes to export")
    if not todo:
        return
    tmp = Path(a.cfg).resolve().with_suffix(".todo.yaml")
    write(tmp, dict(cfg, files=todo))
    rc = subprocess.call([a.py, "export_head_outputs.py", str(tmp)], cwd=a.train_dir)
    if rc:
        raise SystemExit(rc)


def cmd_rt_config(a):
    sw = Sweep(a.registry)
    bundles = {}
    for f in sorted((sw.root / "bundles").glob("bundle_*.npz")):
        k = f.stem.replace("bundle_", "")
        meta = Path(str(f) + ".json")
        m = json.loads(meta.read_text()) if meta.exists() else {}
        bundles[k] = {"path": str(f), "targets": m.get("targets"), "views": m.get("views")}
    if not bundles:
        raise SystemExit(f"no bundles in {sw.root / 'bundles'}")
    write(a.out, sw.sample_rt_config(bundles))
    print(f"wrote {a.out}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("registry")
    pl.add_argument("--run", action="store_true")
    pl.add_argument("--no-resume", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("--candidates", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--splits", nargs="*", default=list(SPLITS))
    e = sub.add_parser("export-shard")
    e.add_argument("--cfg", required=True)
    e.add_argument("--train-dir", required=True)
    e.add_argument("--py", default="python")
    e.add_argument("--force", action="store_true")
    r = sub.add_parser("rt-config")
    r.add_argument("registry")
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "plan":
        cmd_plan(a, extra)
    else:
        {"check": cmd_check, "export-shard": cmd_export_shard, "rt-config": cmd_rt_config}[a.cmd](a)


if __name__ == "__main__":
    main()
