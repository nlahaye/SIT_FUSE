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
  production  production encoder config (sensor model_yaml). Default: weights and head outputs reused (matchup
              head_outputs kept; no training / export). With train: true (or a list of sensors) the production
              config is retrained under the sweep's splits: the sensor model_yaml + defaults.model_overrides +
              sensors.<s>.arm_overrides.<arm>, its own files_train (all dates, not only train_window) minus every
              held day (train.exclude_splits +/- train.buffer_days) and thinned to the sensor cadence, written to
              arms/<arm>/<s>/model.yaml; weights in out_dir.<s> (a path, or "config" = the model_yaml's out_dir;
              default <weights_root>/<arm>/<sensor>); then head export and UQ like a retrained arm. The weights
              directory must be new, empty or already owned by this sweep (.encoder_sweep_owner), so an existing
              encoder, train_data.npy or encoder_scaler.pkl from other splits is never reused or overwritten.
  retrain     base model YAML (sensor model_yaml) deep-merged with defaults.model_overrides, the arm model_overrides,
              sensors.<s>.tiled_overrides (tiled arms) and sensors.<s>.arm_overrides.<arm>; data.delete_chans /
              number_channels are kept from the base YAML (plan stops if an override changes them, unless the arm
              sets allow_channel_change: true); entries whose file is missing or that GDAL cannot open are left out
              of files_train / files_test / files_val_scenes (arms/<arm>/<s>/unreadable_inputs.csv); tiled arms then get number_channels = tile_size[2] (channels left
              after delete_chans; ConvDBN reads it as its input channel count); files_train = train_window days (default: window) from
              train.sources (base files_train, matchup inputs, sensors.<s>.train_glob) minus every day that holds
              a train.exclude_splits scene (default holdout + calibration) in any product matchup of the sensor
              (+/- train.buffer_days); files_test restricted to the window; weights in
              <weights_root>/<arm>/<sensor>; trained with pretrain_encoder -> finetune_dc_mlp_head ->
              train_heirarchichal_deep_cluster under the run_ledger meter
  external    an already trained SIT-FUSE model YAML (model_yaml per sensor); head export only

Per-arm sensors: arms.<arm>.skip_sensors: [goes] (or arms.<arm>.sensors: [tempo]) drops that arm x sensor from every
stage (training, heads, UQ, physical analysis, embeddings, bench); per-sensor comparisons use the remaining arms and
cross-sensor views use only arms present on both sensors. Cross-sensor views (analysis.embed.cross_sensor.sensors
[a, b]) embed sensor b at sensor a's export pixels (embed_cross: nearest b scan within max_dt_minutes, any b split,
b pixel within max_km), so bundle_cross pairs exactly co-located rows; each row's b scan and split are kept in
bundle_cross*.rows.parquet. The baseline arm cannot skip a sensor. With no restriction
the plan is unchanged, so existing done-markers stay valid.

Sequence arms (retrain with model_overrides.data.reader_type: temporal_stack, e.g. rtdbn): the input is the current
scan plus the previous scans of the same footprint (arms.<arm>.temporal, sensors.<s>.temporal_stack); the planner
wraps the base reader, moves delete_chans into the reader and sets number_channels / chan_dim / valid range and
rtdbn.n_visible / seq_len from the stacked input (see Sweep.set_temporal). Scans of held-out days are never history.

window.events.<e>.products (optional) limits an event to some products (e.g. a fire-only event).
window.events.<e>.eval_only: true marks an evaluation-only event (encoder_sweep.eval_events builds its matchups with
the production encoder): its days are pulled and evaluated, but never enter encoder configs (files_test, held days /
temporal exclude_dates), so model.yaml and training jobs stay unchanged. Their head-export entries go to their own
shards (export_eval_###.yaml) after the existing ones, so finished shards keep their file lists.
sensors.<s>.products.<p>.matchup_file (optional) replaces the UQ config's data.matchup_file (e.g. the merged
production + evaluation-event matchups of eval_events); sensors.<s>.products.<p>.uq_overrides are dotted keys
applied after uq.overrides (e.g. evaluation.references.<name>: {...} for the attached references).
evaluation_tag: <tag> (optional) writes every evaluation output (arm UQ dirs / matchups, analysis, embeddings,
bundles, rep_taxonomy, check / layers / bundle tokens) under <sweep_root>/eval_<tag>/, so a changed window or
reference set reruns the evaluation without touching training, weights or head outputs, and the untagged results
stay as they were for comparison.
analysis.embed.products lists the products with Rep_Taxonomy views (smoke keeps the old file names; other products
get a _<product> suffix on embeddings/, bundles/ and the paired-view keys).

Every arm (production included) gets the same window matchups (same scenes, thinned to sensors.<s>.every_minutes),
the same UQ protocol (production UQ config, output_dir per arm, models from uq.models) and the same evaluation pixels.

Helper subcommands used by the plan: check (drop matchup records without head outputs, fail on an empty split),
export-shard (head export of the shard files whose outputs are missing), rt-config (Rep_Taxonomy paired-views
config from the bundles that were written).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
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


def find_registry(p):
    """Registry path as given, else relative to this package, the train directory or the installed
    sitfuse_firesmoke package (split-repo layout; the old train/encoder_sweep paths are symlinks)."""
    p = Path(p)
    if p.exists():
        return p.resolve()
    tried = [p.resolve()]
    roots = [HERE, TRAIN]
    try:
        import importlib.util
        spec = importlib.util.find_spec("sitfuse_firesmoke")
        if spec and spec.origin:
            roots += [Path(spec.origin).parent / "train" / "encoder_sweep", Path(spec.origin).parent / "train"]
    except (ImportError, ValueError):
        pass
    parts = p.parts
    if "sitfuse_firesmoke" in parts:                       # .../sitfuse_firesmoke/train/encoder_sweep/x.yaml
        tail = Path(*parts[parts.index("sitfuse_firesmoke") + 1:])
        cands = [r.parent.parent / tail for r in roots[2:3]] if len(roots) > 2 else []
    else:
        cands = []
    cands += [r / p for r in roots] + [r / p.name for r in roots]
    for c in cands:
        tried.append(c)
        if c.exists():
            print(f"registry {p} not found; using {c.resolve()}")
            return c.resolve()
    raise FileNotFoundError("registry not found; tried:\n  " + "\n  ".join(map(str, tried)))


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


def _entry_files(e):
    """File paths of a files_train / sit_fuse_input entry (path, or nested lists / dicts of paths)."""
    if isinstance(e, (str, os.PathLike)):
        return [str(e)]
    if isinstance(e, dict):
        return [f for v in e.values() for f in _entry_files(v)]
    if isinstance(e, (list, tuple)):
        return [f for v in e for f in _entry_files(v)]
    return []


_READABLE = {}


def unreadable(e):
    """None if every file of the entry exists and opens, else the reason for the first bad file. GeoTIFFs are opened
    with GDAL (header only, the same call read_gtiff_generic makes), so missing, empty, truncated-header or non-TIFF
    files are caught at plan time instead of after hours of training data loading. Results are cached per path."""
    for f in _entry_files(e):
        if f not in _READABLE:
            r = None
            if not os.path.isfile(f):
                r = "missing"
            elif os.path.getsize(f) == 0:
                r = "empty"
            elif os.path.splitext(f)[1].lower() in (".tif", ".tiff"):
                try:
                    from osgeo import gdal
                    if gdal.Open(f, gdal.GA_ReadOnly) is None:
                        r = "GDAL cannot open"
                except ImportError:
                    pass
                except Exception as x:  # noqa: BLE001  (gdal.UseExceptions() set elsewhere)
                    r = f"GDAL cannot open: {x}"
            _READABLE[f] = r
        if _READABLE[f]:
            return f"{f}: {_READABLE[f]}"
    return None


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


_SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
           9: "SON", 10: "SON", 11: "SON"}


def season_group(date):
    """scene_split year+season stratum label (e.g. 2025DJF), used for data.sampling.groups of added files."""
    t = pd.Timestamp(date)
    return f"{t.year}{_SEASON[t.month]}"


def _events(spec):
    """{event: (dates, products or None)} of the enabled events of a window spec."""
    out = {}
    for name, ev in ((spec or {}).get("events") or {}).items():
        if ev.get("enabled", True):
            ds = {d.strftime("%Y-%m-%d") for d in pd.date_range(ev["start"], ev["end"], freq="D")}
            out[name] = (ds, set(ev["products"]) if ev.get("products") else None)
    return out


def _eval_only(spec):
    """Names of the enabled window events marked eval_only: true."""
    return {n for n, ev in ((spec or {}).get("events") or {}).items()
            if ev.get("enabled", True) and ev.get("eval_only", False)}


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


def files_digest(files):
    """Short digest of a head-export file list. It is part of the export-shard command, so a shard whose file list
    changed (e.g. new or different matchup scenes) gets a new launcher hash and reruns; export-shard still exports
    only the scenes whose head outputs are missing."""
    return hashlib.sha1(json.dumps([str(f) for f in files]).encode()).hexdigest()[:12]


def head_name(rec):
    e = rec.get("sit_fuse_input")
    if e:
        return f"{os.path.basename(str(_first(e)))}.head_outputs.tif"
    return os.path.basename(rec["head_outputs"])


# ----------------------------------------------------------------------------- sweep
class Sweep:
    def __init__(self, reg_path):
        self.path = find_registry(reg_path)
        self.reg = read(self.path)
        r = self.reg
        self.root = Path(r["sweep_root"])
        self.train_dir = Path(r.get("train_dir") or TRAIN)
        self.search_dirs = [Path(x) for x in (r.get("search_dirs") or [])]   # extra roots for relative names
        self.py = r.get("python", "python")
        self.rt = r.get("rep_taxonomy")
        self.weights_root = Path(r.get("weights_root") or self.root / "weights")
        self.events = _events(r.get("window"))
        if not self.events:
            raise ValueError("window.events selects no dates")
        self.dates = set().union(*(d for d, _ in self.events.values()))
        ev_only = _eval_only(r.get("window"))
        # model dates: days of the non-evaluation-only events (encoder configs see only these)
        self.model_dates = set().union(set(), *(d for k, (d, _) in self.events.items() if k not in ev_only))
        self.eval_dates = set().union(set(), *(d for k, (d, _) in self.events.items() if k in ev_only)) - self.model_dates
        self.tag = str(r.get("evaluation_tag") or "").strip()
        self.eroot = self.root / f"eval_{self.tag}" if self.tag else self.root
        tw = r.get("train_window") or r.get("window")
        self.train_events = _events(tw)
        self.train_dates = set().union(*(d for d, _ in self.train_events.values())) if self.train_events else set()
        self.arms = {k: dict(v or {}) for k, v in (r.get("arms") or {}).items() if (v or {}).get("enabled", True)}
        self.sensors = {k: dict(v) for k, v in (r.get("sensors") or {}).items() if v.get("enabled", True)}
        self.baseline = r.get("baseline_arm", "dbn_prod")
        for k, v in self.arms.items():                    # per-arm sensor restriction (arms.<arm>.skip_sensors / sensors)
            bad = set(v.get("skip_sensors") or []) | (set(self.sensors) - set(v["sensors"]) if v.get("sensors") else set())
            if k == self.baseline and bad & set(self.sensors):
                raise ValueError(f"baseline arm {k} cannot skip sensors {sorted(bad & set(self.sensors))}")
        self.state = Path(r.get("launcher", {}).get("state_dir") or self.root / "launch")
        self.report = []
        self._bad = []                                    # unreadable inputs dropped for the current arm/sensor

    def roots(self):
        """Roots for relative config / script names: train_dir, search_dirs, the registry's train folder and the
        installed sitfuse_firesmoke train folder (split-repo layout: domain configs moved out of SIT_FUSE/train)."""
        out = [self.train_dir, *self.search_dirs]
        for q_ in self.path.parents:
            if q_.name == "train":
                out.append(q_)
                break
        try:
            import importlib.util
            sp = importlib.util.find_spec("sitfuse_firesmoke")
            if sp and sp.origin:
                out.append(Path(sp.origin).parent / "train")
        except (ImportError, ValueError):
            pass
        seen, res = set(), []
        for x in out:
            if str(x) not in seen:
                seen.add(str(x))
                res.append(x)
        return res

    def ab(self, p):
        """Absolute path of p: the first root holding it, else train_dir / p (callers report the missing file)."""
        if os.path.isabs(str(p)):
            return str(p)
        for r in self.roots():
            if (r / p).exists():
                return str((r / p).resolve())
        return str((self.train_dir / p).resolve())

    def product_dates(self, p):
        return set().union(*(d for d, ps in self.events.values() if ps is None or p in ps))

    def event_of(self, date, events=None):
        return next((k for k, (d, _) in (events or self.events).items() if date in d), "")

    # paths
    def adir(self, arm, s):
        return self.root / "arms" / arm / s

    def pdir(self, arm, s, p):
        """Evaluation directory of arm x sensor x product (under eval_<tag>/ when evaluation_tag is set)."""
        return self.eroot / "arms" / arm / s / p

    def heads(self, arm, s):
        return self.adir(arm, s) / "heads"

    EVAL_TOKENS = ("check", "layers", "bundle")

    def tok(self, kind, *k):
        if self.tag and kind in self.EVAL_TOKENS:
            kind = f"{kind}.{self.tag}"
        return str(self.state / "tokens" / f"{kind}_{'_'.join(k)}")

    def layers_dir(self, s, p):
        return self.eroot / "analysis" / f"{s}_{p}" / "layers"

    def skips(self, arm, s):
        """True if arm is restricted away from sensor s (arms.<arm>.skip_sensors: [s], or arms.<arm>.sensors without s)."""
        A = self.arms[arm]
        return s in (A.get("skip_sensors") or []) or (bool(A.get("sensors")) and s not in A["sensors"])

    def arms_for(self, *ss):
        """Enabled arms that run on every sensor in ss (all arms when ss is empty)."""
        return [a for a in self.arms if not any(self.skips(a, s) for s in ss)]

    def kind(self, arm):
        return self.arms[arm].get("kind", "retrain")

    def prod_train(self, arm, s):
        """Production arm retrained in the sweep for sensor s (arms.<arm>.train: true | [sensors])."""
        if self.kind(arm) != "production":
            return False
        t = self.arms[arm].get("train", False)
        return s in t if isinstance(t, (list, tuple)) else bool(t)

    def reuses_heads(self, arm, s):
        """Production arm whose existing matchup head_outputs (and cluster ids) are kept."""
        return self.kind(arm) == "production" and not self.prod_train(arm, s)

    def weights_dir(self, arm, s):
        if self.prod_train(arm, s):
            o = (self.arms[arm].get("out_dir") or {}).get(s)
            if o == "config":
                o = (read(self.sensors[s]["model_yaml"]).get("output") or {}).get("out_dir")
            if o:
                return Path(str(o))
        return self.weights_root / arm / s

    def model_yaml(self, arm, s):
        k = self.kind(arm)
        if k == "production" and not self.prod_train(arm, s):
            return self.sensors[s]["model_yaml"]
        if k == "external":
            return (self.arms[arm].get("model_yaml") or {})[s]
        return str(self.adir(arm, s) / "model.yaml")

    # ------------------------------------------------------------------ configs
    def window_matchups(self, s, p):
        sp = self.sensors[s]["products"][p]
        uq = read(self.ab(sp["uq_config"]))
        src = self.ab(sp.get("matchup_file") or uq["data"]["matchup_file"])
        doc = read(src)
        recs = doc.get("matchups", [])
        pd_ = self.product_dates(p)
        win = [r for r in recs if rec_date(r) in pd_]
        win = thin(win, sp.get("every_minutes", self.sensors[s].get("every_minutes")))
        counts = pd.Series([str(r.get("classifier_split", "")) for r in win]).value_counts().to_dict()
        self.report.append(f"  {s}/{p}: {len(win)} of {len(recs)} matchup records in the window {counts} ({src})")
        need = [x for x in (uq["data"].get("include_splits") or SPLITS) if x in SPLITS]
        miss = [x for x in need if not counts.get(x)]
        if miss:
            raise ValueError(f"{s}/{p}: window has no {miss} scenes; widen window.events or check the pinned splits")
        return uq, doc, win, need

    def held_dates(self, s, win):
        """Days that must not be in encoder training for sensor s: every day with a train.exclude_splits scene in any
        product matchup of the sensor (all records, not only the window), widened by train.buffer_days."""
        T = self.reg.get("train") or {}
        ex = set(T.get("exclude_splits") or ["holdout", "calibration"])
        bd = int(T.get("buffer_days", 0))
        days = set()
        for (s2, _), (_, doc, _, _) in win.items():
            if s2 == s:
                days |= {rec_date(r) for r in doc.get("matchups", []) if r.get("classifier_split") in ex and rec_date(r)
                         and rec_date(r) not in self.eval_dates}     # evaluation-only days never meet training
        out = set()
        for d in days:
            out |= {x.strftime("%Y-%m-%d") for x in pd.date_range(pd.Timestamp(d) - pd.Timedelta(days=bd),
                                                                  pd.Timestamp(d) + pd.Timedelta(days=bd), freq="D")}
        return out

    def train_files(self, s, base, win, held):
        """Encoder training scenes of sensor s: train_window days, minus held days, from train.sources."""
        S, T = self.sensors[s], self.reg.get("train") or {}
        fd = S["file_date"]
        srcs = list(S.get("train_sources") or T.get("sources") or ["base", "matchups"])
        rows, seen = [], set()

        def add(f, src):
            d = file_date(f, fd)
            k = os.path.basename(str(_first(f)))
            if d is None or d not in self.train_dates or d in held or k in seen:
                return
            bad = unreadable(f)
            if bad:
                self._bad.append({"list": "files_train", "source": src, "reason": bad})
                return
            seen.add(k)
            rows.append({"file": f, "key": k, "date": d, "event": self.event_of(d, self.train_events), "source": src})

        if "base" in srcs:
            for f in base["data"].get("files_train") or []:
                add(f, "base")
        mkeys = set()                                     # matchup scenes (also when listed in base)
        if "matchups" in srcs:
            for (s2, _), (_, doc, _, _) in win.items():
                if s2 == s:
                    for r in doc.get("matchups", []):
                        e = r.get("sit_fuse_input")
                        if e is not None:
                            mkeys.add(os.path.basename(str(_first(e))))
                            add(e, "matchups")
        G = S.get("train_glob") or {}
        if "glob" in srcs and G.get("glob"):
            import glob as _glob
            rx = re.compile(G["regex"]) if G.get("regex") else None
            for f in sorted(_glob.glob(G["glob"])):
                if rx is None or rx.search(os.path.basename(f)):
                    add(f, "glob")
        rows = self.thin_train(s, rows, mkeys)
        cap = T.get("max_scenes_per_day")
        if cap:
            df = pd.DataFrame(rows)
            if len(df):
                keep = set()
                for _, g in df.groupby("date"):
                    g = g.sort_values("key")
                    keep |= set(g.key.iloc[::max(1, -(-len(g) // int(cap)))][:int(cap)])
                rows = [r for r in rows if r["key"] in keep]
        return rows

    def thin_train(self, s, rows, mkeys=()):
        """One training scene per train_every_minutes bin (default sensors.<s>.every_minutes) across all sources,
        preferring matchups, then base, then glob, then the earliest scene. Scene time from sensors.<s>.file_time
        (fallback train_glob.time); scenes without a parseable time are kept. Sensors without a cadence are
        unchanged."""
        S = self.sensors[s]
        ev = S.get("train_every_minutes", S.get("every_minutes"))
        tm = S.get("file_time") or (S.get("train_glob") or {}).get("time") or {}
        if not ev or not tm.get("regex") or not rows:
            return rows
        rank = {"matchups": 0, "base": 1, "glob": 2}
        keyed = []
        for i, r in enumerate(rows):
            m = re.search(tm["regex"], r["key"])
            t = datetime.strptime(m.group(1), tm.get("format", "%Y%j%H%M%S")) if m else None
            b = (t.date(), (t.hour * 60 + t.minute) // int(ev)) if t else ("_", i)
            keyed.append((b, 0 if r["key"] in mkeys else rank.get(r["source"], 3), t or datetime.min, i))
        best = {}
        for b, rk, t, i in keyed:
            if b not in best or (rk, t) < best[b][:2]:
                best[b] = (rk, t, i)
        keep = {v[2] for v in best.values()}
        out = [r for i, r in enumerate(rows) if i in keep]
        n0 = pd.Series([r["source"] for r in rows]).value_counts().to_dict()
        n1 = pd.Series([r["source"] for r in out]).value_counts().to_dict()
        self.report.append(f"  {s}: training scenes thinned to one per {int(ev)} min: {len(rows)} -> {len(out)} "
                           f"(before {n0}, after {n1})")
        return out

    # ------------------------------------------------------------------ data pull (before encoder training)
    def pull_spec(self, s):
        D = dict(self.sensors[s].get("data_pull") or {})
        return D if D.get("enabled") else None

    def pull_days(self, s, held):
        """Days to make sure are on disk for sensor s: data_pull.days of [train] (train_window minus held days) and /
        or [window] (evaluation window)."""
        D = self.pull_spec(s) or {}
        days = set()
        for k in D.get("days") or ["train"]:
            if k == "train":
                days |= {d for d in self.train_dates if d not in held}
            elif k == "window":
                days |= self.dates
            else:
                days.add(str(k))
        return sorted(days)

    def day_on_disk(self, s, day):
        """(n present, n needed): GeoTIFFs of sensor s already in data_pull.archive_dir for one UTC day. GOES: distinct
        cadence bins with a band-1 GeoTIFF vs complete_fraction of the bins of the day; TEMPO: base GeoTIFFs vs 1."""
        import glob as _glob
        D = self.pull_spec(s)
        t = datetime.strptime(day, "%Y-%m-%d")
        if D.get("puller", "goes") == "goes":
            b0 = int(re.split(r"[-,]", str(D.get("bands", "1-16")))[0])
            sat = "G" + re.sub(r"\D", "", str(D.get("satellite", "goes18")))[-2:]
            pat = f"{D['archive_dir']}/OR_ABI-{D.get('product', 'L1b-RadC')}-M*C{b0:02d}_{sat}_s{t:%Y%j}*.tif"
            ev = int(D.get("every_minutes", 30)) or 5
            bins = set()
            for f in _glob.glob(pat):
                m = re.search(r"_s(\d{13})", os.path.basename(f))
                if m and os.path.getsize(f) > 0:
                    u = datetime.strptime(m.group(1), "%Y%j%H%M%S")
                    bins.add((u.hour * 60 + u.minute) // ev)
            return len(bins), int(np.ceil(float(D.get("complete_fraction", 0.95)) * 1440 / ev))
        rx = re.compile(r"^TEMPO_RAD_L1_V\d+_\d{8}T\d{6}Z_S\d{3}G\d{2}\.tif$")
        n = sum(1 for f in _glob.glob(f"{D['archive_dir']}/TEMPO_RAD_L1_*_{t:%Y%m%d}T*.tif")
                if rx.match(os.path.basename(f)) and os.path.getsize(f) > 0)
        return n, int(D.get("min_files", 1))

    def pull_cmd(self, s, day):
        D = self.pull_spec(s)
        t0 = datetime.strptime(day, "%Y-%m-%d")
        t1 = (t0 + timedelta(days=1)).strftime("%Y-%m-%d")
        o = lambda k, v: f"--{k} {q(str(v))}" if v not in (None, "", False) else ""      # noqa: E731
        if D.get("puller", "goes") == "goes":
            args = [o("archive-dir", D["archive_dir"]), o("clip-dir", D["clip_dir"]), o("template", D["template"]),
                    o("satellite", D.get("satellite", "goes18")), o("product", D.get("product", "L1b-RadC")),
                    o("bands", D.get("bands", "1-16")), o("every-minutes", D.get("every_minutes", 30)),
                    o("buffer-deg", D.get("buffer_deg", 0.5)), o("method", D.get("method", "auto")),
                    o("workers", D.get("workers", 8)), "--convert", "--delete-nc" if D.get("delete_nc", True) else "",
                    "--allow-failures"]
            mod = "sit_fuse.preprocessing.data_pull.pull_goes_abi_l1b"
        else:
            args = [o("out-dir", D["archive_dir"]), "--tif-dirs", q(str(D["archive_dir"])), "--skip-days-with-tifs",
                    o("template", D.get("template")), o("threads", D.get("threads", 4)), "--convert",
                    "--delete-nc" if D.get("delete_nc", True) else ""]
            mod = "sit_fuse.preprocessing.data_pull.pull_tempo_rad_l1"
        return f"{q(self.py)} -m {mod} --start {day} --end {t1} " + " ".join(a for a in args if a)

    def readable(self, name, files):
        """files without the entries whose file is missing / unreadable (recorded for unreadable_inputs.csv)."""
        out = []
        for f in files or []:
            bad = unreadable(f)
            if bad:
                self._bad.append({"list": name, "source": "base", "reason": bad})
            else:
                out.append(f)
        return out

    def report_unreadable(self, arm, s):
        """arms/<arm>/<s>/unreadable_inputs.csv + one report line; the csv is removed when nothing was dropped."""
        f = self.adir(arm, s) / "unreadable_inputs.csv"
        if self._bad:
            pd.DataFrame(self._bad).to_csv(f, index=False)
            n = pd.Series([b["list"] for b in self._bad]).value_counts().to_dict()
            self.report.append(f"  {arm}/{s}: WARNING {len(self._bad)} missing/unreadable input(s) left out {n} "
                               f"(e.g. {self._bad[0]['reason']}); see {f}")
        elif f.exists():
            f.unlink()
        self._bad = []

    def arm_model(self, arm, s, held_dates, win=None):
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
        self.check_channels(arm, s, base, y)
        if tiled:
            self.set_tiled_channels(arm, s, y)
        if (y.get("data") or {}).get("reader_type") == "temporal_stack":
            self.set_temporal(arm, s, base, y, held_dates)
        if "seed" in A:
            y["seed"] = A["seed"]
        fd = S["file_date"]
        self._bad = []
        rows = self.train_files(s, base, win or {}, held_dates)
        y["data"]["files_train"] = [r["file"] for r in rows]
        y["data"]["files_test"] = self.readable("files_test", [f for f in (base["data"].get("files_test") or [])
                                                               if file_date(f, fd) in self.model_dates])
        if "files_holdout" in base["data"]:
            y["data"]["files_holdout"] = list(y["data"]["files_test"])
        if "files_val_scenes" in base["data"]:
            tr = {r["key"] for r in rows}
            y["data"]["files_val_scenes"] = self.readable("files_val_scenes", [
                f for f in base["data"].get("files_val_scenes") or []
                if file_date(f, fd) in self.train_dates and file_date(f, fd) not in held_dates
                and os.path.basename(str(_first(f))) not in tr])
        smp = y["data"].get("sampling")
        if isinstance(smp, dict) and isinstance(smp.get("groups"), dict):
            smp["groups"] = {r["key"]: smp["groups"].get(r["key"], season_group(r["date"])) for r in rows}
        if not y["data"]["files_train"]:
            raise ValueError(f"{arm}/{s}: no files_train in the train window outside held-out days")
        wd = self.weights_dir(arm, s)
        y.setdefault("output", {})["out_dir"] = str(wd) + "/"
        man = pd.DataFrame(rows).drop(columns=["file"])
        self.adir(arm, s).mkdir(parents=True, exist_ok=True)
        man.to_csv(self.adir(arm, s) / "train_files.csv", index=False)
        self.report_unreadable(arm, s)
        by = man.groupby(["event", "date"]).size()
        ch = (int(y["data"]["tile_size"][2]) if tiled
              else int(y["data"].get("number_channels", 0)) - len(y["data"].get("delete_chans") or []))
        self.report.append(f"  {arm}/{s}: {y.get('encoder_type')} tiled={tiled} channels={ch} "
                           f"(delete_chans={len(y['data'].get('delete_chans') or [])}) files_train="
                           f"{len(y['data']['files_train'])} files_test={len(y['data']['files_test'])} -> {wd}")
        self.report.append("      train days: " + ", ".join(f"{d}={n}" for (_, d), n in by.items())
                           + f" | sources {man.source.value_counts().to_dict()}")
        return write(self.adir(arm, s) / "model.yaml", y)

    def prod_model(self, arm, s, held_dates):
        """Production config retrained under the sweep's splits (see Arm kinds: production, train)."""
        S, A = self.sensors[s], self.arms[arm]
        base = read(S["model_yaml"])
        y = merge(base, (self.reg.get("defaults") or {}).get("model_overrides"))
        y = merge(y, (S.get("arm_overrides") or {}).get(arm))
        self.check_channels(arm, s, base, y)
        if "seed" in A:
            y["seed"] = A["seed"]
        fd = S["file_date"]
        rows, seen, dropped = [], set(), {}
        self._bad = []
        for f in base["data"].get("files_train") or []:
            d, k = file_date(f, fd), os.path.basename(str(_first(f)))
            if k in seen:
                continue
            seen.add(k)
            if d is not None and d in held_dates:
                dropped[d] = dropped.get(d, 0) + 1
                continue
            bad = unreadable(f)
            if bad:
                self._bad.append({"list": "files_train", "source": "base", "reason": bad})
                continue
            rows.append({"file": f, "key": k, "date": d, "event": self.event_of(d, self.train_events) if d else "",
                         "source": "base"})
        rows = self.thin_train(s, rows)
        y["data"]["files_train"] = [r["file"] for r in rows]
        if "files_val_scenes" in base["data"]:
            tr = {r["key"] for r in rows}
            y["data"]["files_val_scenes"] = self.readable("files_val_scenes", [
                f for f in base["data"].get("files_val_scenes") or []
                if file_date(f, fd) not in held_dates and os.path.basename(str(_first(f))) not in tr])
        smp = y["data"].get("sampling")
        if isinstance(smp, dict) and isinstance(smp.get("groups"), dict):
            smp["groups"] = {r["key"]: smp["groups"].get(r["key"], season_group(r["date"])) for r in rows if r["date"]}
        if not y["data"]["files_train"]:
            raise ValueError(f"{arm}/{s}: production files_train is empty after removing held-out days")
        wd = self.weights_dir(arm, s)
        self.claim_weights(arm, s, wd)
        y.setdefault("output", {})["out_dir"] = str(wd).rstrip("/") + "/"
        self.adir(arm, s).mkdir(parents=True, exist_ok=True)
        man = pd.DataFrame(rows).drop(columns=["file"])
        man.to_csv(self.adir(arm, s) / "train_files.csv", index=False)
        self.report_unreadable(arm, s)
        n0 = len(base["data"].get("files_train") or [])
        self.report.append(f"  {arm}/{s}: production config retrained ({y.get('encoder_type')}): files_train {n0} -> "
                           f"{len(rows)}; removed on held-out days: "
                           + (", ".join(f"{d}={n}" for d, n in sorted(dropped.items())) or "none") + f" -> {wd}")
        return write(self.adir(arm, s) / "model.yaml", y)

    def claim_weights(self, arm, s, wd):
        """The retrained production weights directory must be new / empty or already owned by this sweep."""
        own = wd / ".encoder_sweep_owner"
        tag = f"{self.root}|{arm}|{s}"
        if own.exists():
            if own.read_text().strip() != tag:
                raise ValueError(f"{arm}/{s}: {wd} is owned by another sweep/arm ({own.read_text().strip()})")
            return
        if wd.is_dir() and any(wd.iterdir()):
            have = sorted(x.name for x in wd.iterdir())[:8]
            raise ValueError(f"{arm}/{s}: {wd} already holds files ({', '.join(have)} ...); an encoder, "
                             f"train_data.npy or encoder_scaler.pkl there was built with other splits and would be "
                             f"reused. Move it aside or set arms.{arm}.out_dir.{s} to a new directory")
        wd.mkdir(parents=True, exist_ok=True)
        own.write_text(tag + "\n")

    def set_tiled_channels(self, arm, s, y):
        """Tiled arms: data.number_channels = channels after delete_chans (= tile_size[2]). ConvDBN reads its input
        channel count from data.number_channels (pretrain_encoder, finetune_dc_mlp_head,
        train_heirarchichal_deep_cluster, generate_output), while the tiles carry the post-deletion channels; the
        other tiled encoders read tile_size[2]. Run after check_channels, which compares against the raw base count."""
        d = y["data"]
        ch = int(d.get("number_channels", 1)) - len(d.get("delete_chans") or [])
        if int(d["tile_size"][2]) != ch and not self.arms[arm].get("allow_channel_change"):
            raise ValueError(f"{arm}/{s}: data.tile_size[2]={d['tile_size'][2]} but number_channels - "
                             f"len(delete_chans) = {ch}; set allow_channel_change: true to keep it")
        d["number_channels"] = int(d["tile_size"][2])

    def set_temporal(self, arm, s, base, y, held_dates):
        """Sequence arms (data.reader_type temporal_stack, e.g. rtdbn): the current scan plus the previous scans of the
        same footprint, built from the base YAML reader. arms.<arm>.temporal (steps, step_minutes, tolerance_minutes,
        min_valid_steps, require_current, add_age) + sensors.<s>.temporal_stack (time_regex with a named group
        'time' and footprint groups, time_format, neighbor_glob, neighbor_dirs; the train_glob folder is added) ->
        data.reader_kwargs. delete_chans move into the
        reader (applied per scan), number_channels = steps * (channels used + age), chan_dim 0, valid_min / valid_max
        widened to keep the age channel (the base range goes to reader_kwargs.valid_range), rtdbn.n_visible /
        seq_len from the stacked input. Scans of held-out days are never neighbours of a scene on another day."""
        S, A = self.sensors[s], self.arms[arm]
        T, ST = dict(A.get("temporal") or {}), dict(S.get("temporal_stack") or {})
        if not ST.get("time_regex") or not ST.get("time_format"):
            raise ValueError(f"{arm}/{s}: sensors.{s}.temporal_stack needs time_regex and time_format")
        bd, d = base.get("data") or {}, y["data"]
        if bd.get("transform_chans"):
            raise ValueError(f"{arm}/{s}: temporal_stack with data.transform_chans is not supported")
        L, step = int(T.get("steps", 4)), float(T.get("step_minutes", 60))
        add_age = bool(T.get("add_age", True))
        dele = list(bd.get("delete_chans") or [])
        B = int(bd.get("number_channels", 0)) - len(dele)
        C = B + (1 if add_age else 0)
        vmin, vmax = bd.get("valid_min", -30000.0), bd.get("valid_max", 64000000.0)
        rk = dict(bd.get("reader_kwargs") or {})
        rk.update({k: v for k, v in (d.get("reader_kwargs") or {}).items() if k != "base_reader"})
        rk.update({
            "base_reader": bd.get("reader_type"), "temporal_steps": L, "temporal_days": L, "step_minutes": step,
            "tolerance_minutes": float(T.get("tolerance_minutes", step / 3.0)),
            "min_valid_steps": int(T.get("min_valid_steps", 2)), "require_current": bool(T.get("require_current", True)),
            "add_age": add_age, "time_regex": ST["time_regex"], "time_format": ST["time_format"],
            "delete_chans": dele, "base_chan_dim": int(bd.get("chan_dim", 0) or 0),
            "valid_range": [vmin, vmax], "exclude_dates": sorted(held_dates)})
        if ST.get("neighbor_glob"):
            rk["neighbor_glob"] = ST["neighbor_glob"]
        nd = list(ST.get("neighbor_dirs") or [])
        if (S.get("train_glob") or {}).get("glob"):
            nd.append(os.path.dirname(S["train_glob"]["glob"]))
        if nd:
            rk["neighbor_dirs"] = list(dict.fromkeys(nd))
        if not rk["base_reader"] or rk["base_reader"] == "temporal_stack":
            raise ValueError(f"{arm}/{s}: base YAML data.reader_type must be a single-scene reader")
        d.update({"reader_type": "temporal_stack", "reader_kwargs": rk, "delete_chans": [], "chan_dim": 0,
                  "number_channels": L * C, "valid_min": min(float(vmin), 0.0), "valid_max": max(float(vmax), float(L))})
        p = d["pixel_padding"] = int(d.get("pixel_padding", 1))
        if y.get("encoder_type") == "rtdbn":
            r = y.setdefault("rtdbn", {})
            r["n_visible"], r["seq_len"] = C * (2 * p + 1) ** 2, L
        self.report.append(f"  {arm}/{s}: temporal_stack {L} x {step:g} min scans (tol "
                           f"{rk['tolerance_minutes']:g} min, min_valid {rk['min_valid_steps']}), {B} channels + "
                           f"{'age' if add_age else 'no age'} per scan, pixel_padding {p} -> {L * C} stacked channels"
                           + (f", rtdbn n_visible {y['rtdbn']['n_visible']}" if y.get("encoder_type") == "rtdbn" else "")
                           + f"; {len(held_dates)} held day(s) excluded as neighbours")

    def check_channels(self, arm, s, base, y):
        """data.delete_chans / number_channels / chan_dim must match the sensor base YAML (same input channels for
        every arm), unless the arm sets allow_channel_change: true."""
        if self.arms[arm].get("allow_channel_change"):
            return
        b, d = base.get("data") or {}, y.get("data") or {}
        for k in ("delete_chans", "number_channels", "chan_dim"):
            if (b.get(k) or None) != (d.get(k) or None):
                raise ValueError(f"{arm}/{s}: data.{k} differs from {self.sensors[s]['model_yaml']} "
                                 f"({len(b.get(k) or []) if k == 'delete_chans' else b.get(k)} vs "
                                 f"{len(d.get(k) or []) if k == 'delete_chans' else d.get(k)}); set allow_channel_change: true to keep it")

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
        if not self.reuses_heads(arm, s) and isinstance(c.get("invalid_clusters"), dict):
            c["invalid_clusters"] = {k: ([] if isinstance(v, list) else v) for k, v in c["invalid_clusters"].items()}
        for k, v in (U.get("overrides") or {}).items():
            set_dotted(c, k, v)
        for k, v in ((self.sensors[s]["products"][p] or {}).get("uq_overrides") or {}).items():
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
        pulls, refresh, ready, pcpus = [], [], {}, 1
        chains, n_bad, pend_by = {}, {}, {}
        for s, S in self.sensors.items():
            held = self.held_dates(s, win)
            pend = pend_by[s] = set()                     # days still to be pulled: their files may not exist yet
            self.report.append(f"  {s}: days kept out of encoder training ({len(held)}): {', '.join(sorted(held))}")
            D = self.pull_spec(s)
            if D:
                # existing GeoTIFFs are checked here first: complete days get no job (the pullers check again per scene)
                todo, slots_p = [], int(D.get("max_concurrent", 3))
                for day in self.pull_days(s, held):
                    have, need = self.day_on_disk(s, day)
                    if have < need:
                        todo.append((day, have, need))
                pend |= {d for d, _, _ in todo}
                self.report.append(f"  {s}: data_pull ({D.get('puller', 'goes')}): {len(self.pull_days(s, held))} day(s) "
                                   f"checked in {D['archive_dir']}, {len(todo)} to pull: "
                                   + (", ".join(f"{d} ({h}/{n})" for d, h, n in todo) or "none"))
                mine = []
                for i, (day, _, _) in enumerate(todo):     # data_pull.max_concurrent chains per sensor
                    prev = mine[i - slots_p]["prov0"] if i >= slots_p else ""
                    mine.append({"sensor": s, "day": day, "run": f"{cd}{self.pull_cmd(s, day)}", "need0": prev,
                                  "prov0": self.tok("pull", s, day), "prov1": self.tok("data", s)})
                    pcpus = max(pcpus, int(D.get("cpus", 10)))
                pulls += mine
                if todo and any(self.kind(a) == "retrain" for a in self.arms_for(s)):
                    refresh.append({"sensor": s, "run": f"{cd}{q(self.py)} -m {MOD}.plan_encoder_sweep refresh-train "
                                    f"{q(str(self.path))} --sensor {s}",
                                    "need0": self.tok("data", s), "prov0": self.tok("data_ready", s)})
                    ready[s] = self.tok("data_ready", s)
            slots = int((R.get("train") or {}).get("max_concurrent", {}).get(s, 8))
            for arm in self.arms_for(s):
                kind = self.kind(arm)
                hd = self.heads(arm, s)
                entries, entries_ev, seen = [], [], set()
                for (s2, p), (uq, doc, recs, need) in win.items():
                    if s2 != s:
                        continue
                    out = []
                    for r in recs:
                        r = dict(r)
                        if not self.reuses_heads(arm, s):
                            r["head_outputs"] = str(hd / head_name(r))
                            e = r.get("sit_fuse_input")
                            if e is not None and head_name(r) not in seen:
                                seen.add(head_name(r))
                                if unreadable(e) and rec_date(r) not in pend:   # no head output -> `check` drops it
                                    n_bad[(arm, s)] = n_bad.get((arm, s), 0) + 1
                                elif rec_date(r) in self.eval_dates:
                                    entries_ev.append(e)                   # own shards: old shard lists unchanged
                                else:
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
                                  "need0": self.tok("heads", arm, s) if not self.reuses_heads(arm, s) else "",
                                  "prov0": self.tok("check", arm, s, p)})
                if self.reuses_heads(arm, s):
                    continue
                if kind == "retrain" or self.prod_train(arm, s):
                    my = self.arm_model(arm, s, held, win) if kind == "retrain" else self.prod_model(arm, s, held)
                    i = sum(1 for k in enc_train if k["sensor"] == s)
                    prev = chains.get((s, i % slots), "")
                    cpus = int((R.get("train") or {}).get("cpus", 5))
                    steps = " && ".join(f"{q(self.py)} -m sit_fuse.train.{m} -y {q(my)} -n {cpus}" for m in (
                        "pretrain_encoder", "finetune_dc_mlp_head", "train_heirarchichal_deep_cluster"))
                    enc_train.append({"arm": arm, "sensor": s,
                                      "run": f"mkdir -p {q(str(self.weights_dir(arm, s)))} && {cd}{meter} "
                                             f"--arm {arm}_{s} --stage train --tag {s} --gpus $LAUNCHER_GPUS -- "
                                             f"bash -c {q(cd + steps)}",
                                      "need0": prev, "need1": ready.get(s, ""), "prov0": self.tok("train", arm, s)})
                    chains[(s, i % slots)] = self.tok("train", arm, s)
                    after_tok = self.tok("train", arm, s)
                else:
                    after_tok = ""
                    self.check_channels(arm, s, read(S["model_yaml"]), read(self.model_yaml(arm, s)))
                # smoke export: one scene per split of the first product, then shards of the full set
                p0 = next(iter(S["products"]))
                recs0 = win[(s, p0)][2]
                pick = []
                for sp in SPLITS:
                    r = next((r for r in recs0 if r.get("classifier_split") == sp and r.get("sit_fuse_input")
                              and (rec_date(r) in pend or not unreadable(r["sit_fuse_input"]))), None)
                    if r is not None:
                        pick.append(r["sit_fuse_input"])
                smk = self.export_cfg(arm, s, pick, self.adir(arm, s) / "heads_smoke",
                                      self.adir(arm, s) / "export_smoke.yaml")
                enc_smoke.append({"arm": arm, "sensor": s, "run": f"{cd}{q(self.py)} -m {MOD}.plan_encoder_sweep "
                                  f"export-shard --cfg {q(smk)} --train-dir {q(str(self.train_dir))} --py {q(self.py)}",
                                  "need0": after_tok, "prov0": self.tok("smoke", arm, s)})
                if n_bad.get((arm, s)):
                    self.report.append(f"  {arm}/{s}: {n_bad[(arm, s)]} matchup scene(s) with a missing/unreadable "
                                       f"sit_fuse_input left out of head export (dropped by `check`)")
                n = int(E.get("files_per_shard", 24))
                for k in range(0, len(entries), n):
                    cfgp = self.export_cfg(arm, s, entries[k:k + n], hd, self.adir(arm, s) / f"export_{k // n:03d}.yaml")
                    enc_heads.append({"arm": arm, "sensor": s, "shard": k // n,
                                      "run": f"{cd}{q(self.py)} -m {MOD}.plan_encoder_sweep export-shard "
                                             f"--cfg {q(cfgp)} --train-dir {q(str(self.train_dir))} --py {q(self.py)} "
                                             f"--files-digest {files_digest(entries[k:k + n])}",
                                      "need0": self.tok("smoke", arm, s), "prov0": self.tok("heads", arm, s)})
                n0 = -(-len(entries) // n)
                for k in range(0, len(entries_ev), n):          # evaluation-only days: export_eval_###.yaml
                    cfgp = self.export_cfg(arm, s, entries_ev[k:k + n], hd,
                                           self.adir(arm, s) / f"export_eval_{k // n:03d}.yaml")
                    enc_heads.append({"arm": arm, "sensor": s, "shard": n0 + k // n,
                                      "run": f"{cd}{q(self.py)} -m {MOD}.plan_encoder_sweep export-shard "
                                             f"--cfg {q(cfgp)} --train-dir {q(str(self.train_dir))} --py {q(self.py)} "
                                             f"--files-digest {files_digest(entries_ev[k:k + n])}",
                                      "need0": self.tok("smoke", arm, s), "prov0": self.tok("heads", arm, s)})
                self.report.append(f"  {arm}/{s}: {len(entries)} head-output scenes in {n0} export shards"
                                   + (f" + {len(entries_ev)} evaluation-only scenes in {-(-len(entries_ev) // n)} "
                                      f"export_eval shards" if entries_ev else "") + f" -> {hd}")

        res = R.get("resources") or {}
        jobs += [self.job("data_pull", pulls, cpus=pcpus, gpu=0, priority=5),
                 self.job("refresh_train", refresh, cpus=1, gpu=0, priority=5)]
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
            if j["name"] in ("infer_merge", "evaluate", "compare"):
                j["priority"] = 2        # finish a model before the next arms' inference, so its rasters can be removed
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
        strata_yaml = write(self.eroot / "analysis" / "strata.yaml", {"strata": A.get("strata") or {}})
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
                adir = self.eroot / "analysis" / f"{s}_{p}"
                specs = []
                for arm in self.arms_for(s):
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
                 self.job("phys_sample", samp, cpus=2, priority=2, after=[{"name": "infer_merge", "on": ["pipe"]}]),
                 self.job("phys_composites", comp, cpus=2, after=[{"name": "phys_sample", "on": ["arm", "sensor", "product"]}]),
                 self.job("phys_stratify", strat, cpus=4, after=[dict(on_sp, name="phys_sample")]),
                 self.job("phys_conditional", cond, cpus=int(A.get("conditional_cpus", 8)),
                          after=[dict(on_sp, name="phys_sample")]),
                 self.job("phys_summary", summ, cpus=1, after=[dict(on_sp, name="phys_stratify"),
                                                               dict(on_sp, name="phys_composites"),
                                                               dict(on_sp, name="phys_conditional")])]

        # ---------------------------------------------------------------- representations (Rep_Taxonomy)
        EM = A.get("embed") or {}
        emb, embx, pair, flops, bench = [], [], [], [], []
        eprods = self.embed_products()
        X = EM.get("cross_sensor") or {}
        for ip, ep in enumerate(eprods):
            sfx = self.bsuffix(ep)
            for s, S in self.sensors.items():
                if ep not in S["products"]:
                    continue
                p = ep
                ld = self.layers_dir(s, p)
                ed = self.eroot / "embeddings" / f"{s}{sfx}"
                for arm in self.arms_for(s):
                    fin = str(self.pdir(arm, s, p) / "matchups.yaml")
                    emb.append({"arm": arm, "sensor": s, "product": p,
                                "run": f"{cd}{q(self.py)} -m {MOD}.embed_views export -y {q(self.model_yaml(arm, s))} "
                                       f"--matchup {q(fin)} --layers {q(str(ld))} --name {arm}_{s} --out {q(str(ed))} "
                                       f"--splits {' '.join(EM.get('splits', ['holdout']))} "
                                       f"--max-per-scene {int(EM.get('max_per_scene', 3000))} --every {int(EM.get('every', 1))}",
                                "need0": self.tok("layers", s, p), "need1": self.tok("check", arm, s, p)})
                    if ip:
                        continue                  # FLOPs / timing once per arm x sensor (first embed product)
                    flops.append({"arm": arm, "sensor": s,
                                  "run": f"{cd}{q(self.py)} -m {MOD}.embed_views cost -y {q(self.model_yaml(arm, s))} "
                                         f"--matchup {q(fin)} --name {arm}_{s} --out {q(str(self.root / 'resources' / 'flops'))}",
                                  "need0": self.tok("check", arm, s, p)})
                    bscenes = [r["sit_fuse_input"] for r in win[(s, p)][2]
                               if r.get("classifier_split") == "holdout" and r.get("sit_fuse_input")
                               and (rec_date(r) in pend_by.get(s, set()) or not unreadable(r["sit_fuse_input"]))]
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
                views = " ".join(f"--view {arm}_{s}={q(str(ed))}" for arm in self.arms_for(s))
                pair.append({"sensor": s, "product": p,
                             "run": f"{cd}{q(self.py)} -m {MOD}.embed_views pair {views} --layers {q(str(ld))} "
                                    f"--out {q(str(self.eroot / 'bundles' / f'bundle_{s}{sfx}.npz'))} "
                                    f"--rep-taxonomy {q(self.rt)} --max-rows {int(EM.get('max_rows', 60000))}",
                             "prov0": self.tok("bundle", f"{s}{sfx}")})
            if X.get("enabled", True) and len(self.sensors) > 1:
                a_s, b_s = X.get("sensors", list(self.sensors)[:2])
                if ep in self.sensors[a_s]["products"] and ep in self.sensors[b_s]["products"]:
                    # b_s embedded at the a_s export pixels from its nearest scan in time (any b_s split; the split is
                    # kept per row in bundle_cross*.rows.parquet), so the cross bundle is a plain keyed pair
                    xd = self.eroot / "embeddings" / f"{b_s}_at_{a_s}{sfx}"
                    for arm in self.arms_for(a_s, b_s):
                        embx.append({"arm": arm, "sensor": b_s, "product": ep,
                                     "run": f"{cd}{q(self.py)} -m {MOD}.embed_views export-cross "
                                            f"-y {q(self.model_yaml(arm, b_s))} "
                                            f"--matchup {q(str(self.pdir(arm, b_s, ep) / 'matchups.yaml'))} "
                                            f"--layers {q(str(self.layers_dir(a_s, ep)))} --name {arm}_{b_s} --out {q(str(xd))} "
                                            f"--splits {' '.join(EM.get('splits', ['holdout']))} "
                                            f"--max-per-scene {int(EM.get('max_per_scene', 3000))} --every {int(EM.get('every', 1))} "
                                            f"--max-dt-minutes {float(X.get('max_dt_minutes', 10))} --max-km {float(X.get('max_km', 3.0))}",
                                     "need0": self.tok("layers", a_s, ep), "need1": self.tok("check", arm, b_s, ep)})
                    va = " ".join(f"--view {arm}_{a_s}={q(str(self.eroot / 'embeddings' / f'{a_s}{sfx}'))}" for arm in self.arms_for(a_s, b_s))
                    vb = " ".join(f"--view {arm}_{b_s}={q(str(xd))}" for arm in self.arms_for(a_s, b_s))
                    pair.append({"sensor": "cross", "product": ep,
                                 "run": f"{cd}{q(self.py)} -m {MOD}.embed_views pair {va} {vb} "
                                        f"--layers {q(str(self.layers_dir(a_s, ep)))} "
                                        f"--out {q(str(self.eroot / 'bundles' / f'bundle_cross{sfx}.npz'))} --rep-taxonomy {q(self.rt)} "
                                        f"--max-rows {int(EM.get('max_rows', 60000))}", "prov0": self.tok("bundle", f"cross{sfx}")})
        rtc = str(self.eroot / "rep_taxonomy" / "paired_views_smoke_encoder_sweep.yaml")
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
                                       f"--out {q(str(self.eroot / 'resources' / f'summary_{s}_{p}.csv'))} "
                                       f"--flops-dir {q(str(self.root / 'resources' / 'flops'))} --skill-csv "
                                       f"{q(str(self.eroot / 'analysis' / f'{s}_{p}' / 'stratify' / 'skill.csv'))} "
                                       f"--skill-arm-col arm_sensor --skill-col value --skill-filter metric=roc_auc "
                                       f"--skill-filter sensor={s} --skill-filter layer=all --skill-filter bin=all "
                                       f"--skill-filter reference=primary"})
        cpus_all = int(R.get("launcher", {}).get("cpus", 48)) if str(R.get("launcher", {}).get("cpus", 48)).isdigit() else 48
        jobs += [self.job("embed", emb, cpus=4, gpu=1, priority=1, after=[{"name": "enc_heads", "on": ["arm", "sensor"]}]),
                 self.job("embed_cross", embx, cpus=4, gpu=1, priority=1,
                          after=[{"name": "enc_heads", "on": ["arm", "sensor"]}]),
                 self.job("pair", pair, cpus=4, after=[dict(all_, name="embed"), dict(all_, name="embed_cross")]),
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
        self.sample_rt_config(write_to=self.eroot / "rep_taxonomy" / "paired_views.expected.yaml")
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
    def embed_products(self):
        EM = (self.reg.get("analysis") or {}).get("embed") or {}
        ps = EM.get("products") or [EM.get("product", "smoke")]
        allp = {p for S in self.sensors.values() for p in S["products"]}
        return [p for p in ps if p in allp]

    @staticmethod
    def bsuffix(p):
        return "" if p == "smoke" else f"_{p}"

    def bundle_keys(self):
        """{bundle key: (sensor or 'cross', product)}; smoke keeps the old keys (tempo, goes, cross)."""
        out = {}
        for p in self.embed_products():
            for s, S in self.sensors.items():
                if p in S["products"]:
                    out[f"{s}{self.bsuffix(p)}"] = (s, p)
            if len(self.sensors) > 1:
                out[f"cross{self.bsuffix(p)}"] = ("cross", p)
        return out

    def sample_rt_config(self, bundles=None, write_to=None):
        arms = list(self.arms)
        base = self.baseline
        floor = (self.reg.get("analysis") or {}).get("embed", {}).get("seed_floor", ["dbn_seed1", "dbn_win"])
        sens = list(self.sensors)
        keys = self.bundle_keys()
        bundles = bundles or {k: {"path": str(self.eroot / "bundles" / f"bundle_{k}.npz"), "targets": None} for k in keys}
        pv = {"out_dir": str(self.eroot / "rep_taxonomy"), "inputs": {k: v["path"] for k, v in bundles.items()},
              "max_rows": 20000, "debiased_max_rows": 3000,
              "metrics": ["linear_cka", "linear_cka_debiased", "knn_jaccard", "procrustes", "ridge_r2"],
              "knn": {"k": 10, "metric": "euclidean", "standardize": True},
              "ridge": {"alphas": [0.1, 1, 10, 100, 1000], "n_folds": 5}, "bootstrap": {"n": 200, "seed": 0},
              "pairs": [], "label_pairs": [], "probes": {"views": [], "targets": []}, "contrasts": [],
              "resume": {"check_config": True}}

        def v(b, arm, s):
            return f"{b}:view__{arm}_{s}"

        for b, (s, p) in keys.items():
            if s == "cross" or b not in bundles:
                continue
            arms = self.arms_for(s)
            for arm in arms:
                if arm != base:
                    pv["pairs"].append([v(b, arm, s), v(b, base, s)])
            fl = [a for a in floor if a in arms]
            if len(fl) == 2:
                pv["pairs"].append([v(b, fl[0], s), v(b, fl[1], s)])
                for arm in arms:
                    if arm in fl or arm == base:
                        continue
                    for met in ("linear_cka", "procrustes"):
                        pv["contrasts"].append({"name": f"{arm}_{b}_vs_seed_floor_{met}", "metric": met,
                                                "pair_1": [v(b, arm, s), v(b, fl[1], s)],
                                                "pair_2": [v(b, fl[0], s), v(b, fl[1], s)]})
            pv["probes"]["views"] += [v(b, arm, s) for arm in arms]
            tg = bundles[b].get("targets")
            pv["probes"]["targets"] += [f"{b}:target__{t}" for t in (tg if tg is not None else
                                                                     ["solar_zenith", "local_solar_hour", "edge_km"])
                                        if not t.startswith("maxprob_")]
        a_s, b_s = ((self.reg.get("analysis") or {}).get("embed", {}).get("cross_sensor", {}).get("sensors", sens[:2]))
        for b, (s, p) in keys.items():
            if s != "cross" or b not in bundles:
                continue
            for arm in self.arms_for(a_s, b_s):
                pv["pairs"].append([v(b, arm, a_s), v(b, arm, b_s)])
                pv["label_pairs"].append([f"{b}:labels__{arm}_{a_s}", f"{b}:labels__{arm}_{b_s}"])
                if arm != base:
                    pv["contrasts"].append({"name": f"{arm}_sensor_consistency{self.bsuffix(p)}_vs_{base}",
                                            "metric": "linear_cka",
                                            "pair_1": [v(b, arm, a_s), v(b, arm, b_s)],
                                            "pair_2": [v(b, base, a_s), v(b, base, b_s)]})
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
    if a.files_digest and files_digest(files) != a.files_digest:
        print(f"export-shard {a.cfg}: file list differs from the plan (digest {files_digest(files)} != "
              f"{a.files_digest}); the config was rewritten by a newer plan, exporting its current list")
    def done(f):
        b = os.path.basename(str(_first(f)))
        return (out / f"{b}.head_outputs.tif").exists() or (out / f"{b}.head_outputs.empty").exists()
    todo = files if a.force else [f for f in files if not done(f)]
    empty = sum((out / f"{os.path.basename(str(_first(f)))}.head_outputs.empty").exists() for f in files)
    print(f"export-shard {a.cfg}: {len(todo)} of {len(files)} scenes to export"
          + (f" ({empty} skipped earlier with no valid samples)" if empty and not a.force else ""))
    if not todo:
        return
    tmp = Path(a.cfg).resolve().with_suffix(".todo.yaml")
    write(tmp, dict(cfg, files=todo))
    rc = subprocess.call([a.py, "export_head_outputs.py", str(tmp)], cwd=a.train_dir)
    if rc:
        raise SystemExit(rc)


def cmd_refresh_train(a):
    """After the data_pull jobs: rewrite model.yaml / train_files.csv of the sensor's retrained arms so that
    train_glob picks up the new GeoTIFFs. Arms whose weights directory already has files (training started or done)
    are left as they are, so model.yaml always describes the trained encoder."""
    sw = Sweep(a.registry)
    win = {(s, p): sw.window_matchups(s, p) for s in [a.sensor] for p in sw.sensors[s]["products"]}
    held = sw.held_dates(a.sensor, win)
    for arm in sw.arms_for(a.sensor):
        if sw.kind(arm) != "retrain":
            continue
        wd = sw.weights_root / arm / a.sensor
        if wd.is_dir() and any(wd.iterdir()):
            sw.report.append(f"  {arm}/{a.sensor}: {wd} is not empty; model.yaml kept")
            continue
        sw.arm_model(arm, a.sensor, held, win)
    print("\n".join(sw.report))


def cmd_rt_config(a):
    sw = Sweep(a.registry)
    bundles = {}
    for f in sorted((sw.eroot / "bundles").glob("bundle_*.npz")):
        k = f.stem.replace("bundle_", "")
        meta = Path(str(f) + ".json")
        m = json.loads(meta.read_text()) if meta.exists() else {}
        bundles[k] = {"path": str(f), "targets": m.get("targets"), "views": m.get("views")}
    if not bundles:
        raise SystemExit(f"no bundles in {sw.eroot / 'bundles'}")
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
    e.add_argument("--files-digest", default=None, help="digest of the planned file list (launcher rerun key)")
    f = sub.add_parser("refresh-train")
    f.add_argument("registry")
    f.add_argument("--sensor", required=True)
    r = sub.add_parser("rt-config")
    r.add_argument("registry")
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "plan":
        cmd_plan(a, extra)
    else:
        {"check": cmd_check, "export-shard": cmd_export_shard, "rt-config": cmd_rt_config,
         "refresh-train": cmd_refresh_train}[a.cmd](a)


if __name__ == "__main__":
    main()
