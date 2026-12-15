#!/usr/bin/env python3
"""
Evaluation-only fire events for the encoder sweep: data, head outputs, matchups and the TEMPO fire references.

The events of the spec (eval_events/<name>.yaml) are evaluation-only: their scenes are exported with the production
encoders (dbn_prod) and matched to the reference products with the production matchup generators, every record is
holdout / encoder_test, and nothing is retrained. The merged files (production records first, unchanged, then the
event records) are what the sweep registry points to with sensors.<s>.products.<p>.matchup_file; the planner keeps
evaluation-only window days out of encoder training (window.events.<e>.eval_only: true).

    plan SPEC                          per-event pull configs + local-launcher plan (eval plan file)
    heads SPEC --sensor S --shard I --of N
                                       list the event scenes on disk now, export the missing head outputs (dbn_prod)
    matchups SPEC --sensor S --product P --event E
                                       production generator configs on the event head outputs, references attached,
                                       split fields set (holdout / encoder_test / observing day / event stratum)
    merge SPEC --sensor S --product P  production records + event records -> matchups/<S>_<P>.merged.yaml
    fire-ref SPEC --sensor S --product P
                                       FDC medium+high (primary) and FEDS loose references on every record's grid;
                                       the old primary moves to additional_references (run after merge)

Every stage skips completed outputs: pulls (overwrite: false; GOES / TEMPO days already on disk get no job), head
exports (existing <input>.head_outputs.tif), matchups (existing per-event file unless --force), fire references
(existing scene rasters unless --force). Missing inputs are warned about and left out.

Fire reference levels (TEMPO fire):
  fdc_medium  GOES-18 FDC Mask codes 10-14 / 30-34 (processed, saturated, cloud-contaminated, high and medium
              probability fire, plus their temporally filtered versions) = 1, 100 (clear land) = 0, all other codes
              NoData; maximum over the FDC scans within max_dt_minutes of the scene; any positive fine cell makes the
              scene pixel positive; positives dilated by dilate_pixels scene pixels.
  feds_loose  FEDS fire-line / new-pixel / perimeter rasters (front or interior) of the steps in
              [t - window_hours, t], aggregated to the scene grid, union, dilated by dilate_pixels.
fdc_medium is derived from GOES: use it for TEMPO only; GOES fire stays on FDCC / FIRMS.
"""

from __future__ import annotations

import argparse
import copy
import glob
import logging
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from sit_fuse.train.encoder_sweep.plan_encoder_sweep import Sweep, read, write, merge, set_dotted

LOG = logging.getLogger("eval-events")
MOD = "sit_fuse.train.encoder_sweep.eval_events"
q = shlex.quote
FILL = 255
INPUT_RX = {"goes": r"^OR_ABI-L1b-RadC-M\dC01_G18_s\d{14}_e\d{14}_c\d{14}\.tif$",
            "tempo": r"^TEMPO_RAD_L1_V04_\d{8}T\d{6}Z_S\d{3}G\d{2}\.tif$"}
TIME_RX = {"goes": (r"_s(\d{13})", "%Y%j%H%M%S"), "tempo": (r"(\d{8}T\d{6})Z", "%Y%m%dT%H%M%S")}


# ----------------------------------------------------------------------------- spec
class Spec:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.d = read(self.path)
        d = self.d
        self.sw = Sweep(self._ab(d["registry"]))
        if d.get("train_dir"):                            # spec override: where relative names resolve and jobs run
            self.sw.train_dir = Path(d["train_dir"])
        self.sw.search_dirs += [Path(x) for x in (d.get("search_dirs") or [])]
        self.out = Path(d["out_dir"])
        self.py = d.get("python") or self.sw.py
        self.events = {}
        for k, v in (d.get("events") or {}).items():
            v = dict(v, start=str(v["start"])[:10], end=str(v["end"])[:10])
            self.events[k] = dict(v, days=pd_days(v["start"], v["end"]))
        if not self.events:
            raise SystemExit(f"{self.path}: events is empty")
        self.extra = {k: dict(v, start=str(v["start"])[:10], end=str(v["end"])[:10], days=pd_days(v["start"], v["end"]))
                      for k, v in (d.get("extra_ranges") or {}).items()}
        self.day_hour = int(d.get("day_start_utc_hour", 6))

    def _ab(self, p):
        p = str(p)
        if os.path.isabs(p):
            return p
        for base in (Path.cwd(), self.path.parent):
            if (base / p).exists():
                return str((base / p).resolve())
        return p

    def ab(self, p):
        return self.sw.ab(p) if not os.path.isabs(str(p)) else str(p)

    def fmt(self, obj, **kw):
        """{out} {event} {start} {end} {sensor} {product} placeholders in strings of obj."""
        kw = {"out": str(self.out), **kw}
        if isinstance(obj, str):
            for k, v in kw.items():
                obj = obj.replace("{" + k + "}", str(v))
            return obj
        if isinstance(obj, list):
            return [self.fmt(x, **kw) for x in obj]
        if isinstance(obj, dict):
            return {k: self.fmt(v, **kw) for k, v in obj.items()}
        return obj

    def heads_dir(self, s):
        return self.out / "heads" / s

    def sensor(self, s):
        return (self.d.get("sensors") or {}).get(s) or {}

    def mcfg(self, s, p):
        return ((self.d.get("matchups") or {}).get(s) or {}).get(p) or {}

    def ranges(self, which):
        """Named time ranges of a reference pull: events (default) and / or extra_ranges."""
        out = {}
        for w in which or ["events"]:
            if w == "events":
                out.update(self.events)
            elif w == "extra":
                out.update(self.extra)
            elif w in self.events:
                out[w] = self.events[w]
            elif w in self.extra:
                out[w] = self.extra[w]
        return out


def pd_days(a, b):
    t0, t1 = datetime.strptime(str(a)[:10], "%Y-%m-%d"), datetime.strptime(str(b)[:10], "%Y-%m-%d")
    return [(t0 + timedelta(days=i)).strftime("%Y-%m-%d") for i in range((t1 - t0).days + 1)]


def bbox_of(ev):
    b = ev["bbox"]
    if isinstance(b, dict):
        return float(b["min_lon"]), float(b["min_lat"]), float(b["max_lon"]), float(b["max_lat"])
    return tuple(float(x) for x in b)                     # [min_lon, min_lat, max_lon, max_lat]


def scene_time(name, s):
    rx, fmt = TIME_RX[s]
    m = re.search(rx, os.path.basename(str(name)))
    return datetime.strptime(m.group(1), fmt) if m else None


def obs_day(t, hour):
    return (t - timedelta(hours=hour)).strftime("%Y-%m-%d")


# ----------------------------------------------------------------------------- plan
def ref_pull_cfg(spec, name, R, rname, rng):
    """Per-range pull config: template + time_range + bbox (event bbox unless R.bbox / R.full_bbox) + overwrite."""
    t = read(spec.ab(R["template"])) if R.get("template") else {}
    kw = dict(event=rname, start=rng["start"], end=rng["end"])
    t["time_range"] = {"start": f"{rng['start']}T00:00:00Z", "end": f"{rng['end']}T23:59:59Z"}
    if rng.get("bbox") and not R.get("keep_template_bbox"):
        x0, y0, x1, y1 = bbox_of(rng)
        t["bbox"] = {"min_lon": x0, "min_lat": y0, "max_lon": x1, "max_lat": y1}
    t["overwrite"] = False
    for k, v in (R.get("set") or {}).items():
        set_dotted(t, k, spec.fmt(copy.deepcopy(v), **kw))
    return write(spec.out / "configs" / "pull" / f"{name}_{rname}.yaml", t)


def build_plan(spec):
    sw, out = spec.sw, spec.out
    cd = f"cd {q(str(sw.train_dir))} && "
    jobs, report = [], []
    py = q(spec.py)
    tok = lambda *k: str(out / "launch" / "tokens" / "_".join(k))     # noqa: E731
    sq = q(str(spec.path))

    # 1. sensor pulls (days not on disk; the pullers check again per scene / granule)
    pulls = {s: [] for s in sw.sensors}
    for s in sw.sensors:
        S = spec.sensor(s)
        if S.get("pull", True) is False or not sw.pull_spec(s):
            report.append(f"  {s}: no sensor pull (sensors.{s}.pull false or no data_pull in the registry)")
            continue
        for e, ev in spec.events.items():
            for day in ev["days"]:
                have, need = sw.day_on_disk(s, day)
                if have >= need:
                    continue
                cmd = sw.pull_cmd(s, day)
                if sw.pull_spec(s).get("puller", "goes") != "goes" and ev.get("bbox"):
                    x0, y0, x1, y1 = bbox_of(ev)
                    cmd += f" --bbox {x0} {x1} {y0} {y1}"
                pulls[s].append({"sensor": s, "day": day, "event": e, "prov0": tok("pull", s, day), "run": cmd})
        report.append(f"  {s}: {len(pulls[s])} event day(s) to pull")
    for s, c in pulls.items():
        if c:
            D = sw.pull_spec(s)
            jobs.append(Sweep.job(f"ev_pull_{s}", c, cpus=int(D.get("cpus", 8))))

    # 2. reference pulls (one per reference x range; skip-existing is up to each puller via overwrite: false)
    refs = []
    for name, R in (spec.d.get("references") or {}).items():
        if R.get("enabled", True) is False:
            continue
        if R.get("template") and not Path(spec.ab(R["template"])).exists():
            LOG.warning("reference %s: template %s not found; its pulls are left out", name, spec.ab(R["template"]))
            report.append(f"  references.{name}: template {spec.ab(R['template'])} not found; pulls left out "
                          f"(matchups use rasters already on disk)")
            continue
        for rname, rng in spec.ranges(R.get("ranges")).items():
            cfg = ref_pull_cfg(spec, name, R, rname, rng)
            steps = [f"{py} -m {R['module']} {q(cfg)} " + " ".join(R.get("args") or [])]
            for st in R.get("then") or []:                # e.g. rasterize_fire_fronts on the same config
                steps.append(f"{py} -m {st['module']} {q(cfg)} " + " ".join(st.get("args") or []))
            refs.append({"ref": name, "range": rname, "prov0": tok("ref", name, rname),
                         "run": cd + " && ".join(steps)})
    if refs:
        jobs.append(Sweep.job("ev_ref", refs, cpus=int(spec.d.get("ref_cpus", 4))))
    report.append(f"  references: {len(refs)} pull job(s)")

    # 3. head exports (GPU), after the sensor pulls
    heads = []
    for s in sw.sensors:
        n = int(spec.sensor(s).get("head_shards", 2))
        for i in range(n):
            c = {"sensor": s, "shard": i, "prov0": tok("heads", s, str(i)),
                 "run": f"{py} -m {MOD} heads {sq} --sensor {s} --shard {i} --of {n}"}
            for k, x in enumerate(pulls[s]):
                c[f"need{k}"] = x["prov0"]
            heads.append(c)
    jobs.append(Sweep.job("ev_heads", heads, cpus=int(spec.d.get("head_cpus", 6)), gpu=1, priority=2))

    # 4. matchups per sensor x product x event, after all heads of the sensor and all reference pulls
    mts, merges, fref = [], [], []
    ref_toks = {}
    for c in refs:
        ref_toks.setdefault(c["range"], []).append(c["prov0"])
    all_refs = [c["prov0"] for c in refs]
    for s in sw.sensors:
        for p in sw.sensors[s]["products"]:
            M = spec.mcfg(s, p)
            if not M:
                report.append(f"  {s}/{p}: no matchups block in the spec; left out")
                continue
            for e in spec.events:
                c = {"sensor": s, "product": p, "event": e, "prov0": tok("match", s, p, e),
                     "run": f"{py} -m {MOD} matchups {sq} --sensor {s} --product {p} --event {e}"}
                for k, t in enumerate([tok("heads", s, str(i)) for i in range(int(spec.sensor(s).get("head_shards", 2)))]
                                      + ref_toks.get(e, [])):
                    c[f"need{k}"] = t
                mts.append(c)
            mc = {"sensor": s, "product": p, "prov0": tok("merge", s, p),
                  "run": f"{py} -m {MOD} merge {sq} --sensor {s} --product {p}"}
            for k, e in enumerate(spec.events):
                mc[f"need{k}"] = tok("match", s, p, e)
            merges.append(mc)
            if M.get("fire_reference"):
                fref.append({"sensor": s, "product": p, "need0": tok("merge", s, p),
                             **{f"need{k + 1}": t for k, t in enumerate(all_refs)},
                             "run": f"{py} -m {MOD} fire-ref {sq} --sensor {s} --product {p} "
                                    f"--workers {int(spec.d.get('fire_ref_cpus', 8))}"})
    jobs += [Sweep.job("ev_matchups", mts, cpus=int(spec.d.get("matchup_cpus", 4))),
             Sweep.job("ev_merge", merges, cpus=1),
             Sweep.job("ev_fire_ref", fref, cpus=int(spec.d.get("fire_ref_cpus", 8)))]
    L = dict(sw.reg.get("launcher") or {})
    L.update(spec.d.get("launcher") or {})
    L["state_dir"] = str(Path(L.get("state_dir") or out / "launch"))
    L.setdefault("env", {"PYTHONPATH": f"{sw.train_dir}:{os.environ.get('PYTHONPATH', '')}"})
    return {"launcher": L, "jobs": [j for j in jobs if j]}, report


def cmd_plan(a):
    spec = Spec(a.spec)
    plan, report = build_plan(spec)
    f = Path(spec.d.get("plan_file") or spec.out / "plan" / "eval_events.plan.yaml")
    write(f, plan)
    n = sum(len(j.get("cases") or [{}]) for j in plan["jobs"])
    print("\n".join(report))
    print(f"wrote {f}: {len(plan['jobs'])} job specs, {n} jobs\n  "
          f"{q(sys.executable)} -m sit_fuse.local_launcher run {q(str(f))}")


# ----------------------------------------------------------------------------- heads
def event_inputs(spec, s, warn=True):
    """Input GeoTIFFs of the event days on disk now (GOES thinned to every_minutes; TEMPO by footprint)."""
    D = spec.sw.pull_spec(s) or {}
    S = spec.sensor(s)
    arch = S.get("archive_dir") or D.get("archive_dir")
    rx = re.compile(S.get("input_regex") or INPUT_RX[s])
    every = int(S.get("every_minutes", 30 if s == "goes" else 0) or 0)
    out = []
    for e, ev in spec.events.items():
        n0 = len(out)
        for day in ev["days"]:
            t = datetime.strptime(day, "%Y-%m-%d")
            pat = (f"{arch}/OR_ABI-L1b-RadC-M*C01_G18_s{t:%Y%j}*.tif" if s == "goes"
                   else f"{arch}/TEMPO_RAD_L1_*_{t:%Y%m%d}T*.tif")
            files = sorted(f for f in glob.glob(pat) if rx.match(os.path.basename(f)) and os.path.getsize(f) > 0)
            if every:
                seen, keep = set(), []
                for f in files:
                    u = scene_time(f, s)
                    b = (u.hour * 60 + u.minute) // every
                    if b not in seen:
                        seen.add(b)
                        keep.append(f)
                files = keep
            if s == "tempo" and ev.get("bbox") and S.get("footprint_filter", True):
                files = [f for f in files if overlaps(f, bbox_of(ev))]
            out += files
        if warn and len(out) == n0:
            LOG.warning("%s/%s: no input GeoTIFFs on disk for the event days", s, e)
    return out


def overlaps(path, bbox):
    """Footprint of path (affine or GCP grid) intersects bbox; unreadable georeferencing keeps the file."""
    try:
        from sit_fuse.train.scene_grid_truth import SceneGrid
        from pyproj import Transformer
        g = SceneGrid.from_path(path)
        x, y = g.outline_xy()
        if str(g.crs).upper() not in ("EPSG:4326", "OGC:CRS84"):
            x, y = Transformer.from_crs(g.crs, "EPSG:4326", always_xy=True).transform(x, y)
        x, y = np.asarray(x, float), np.asarray(y, float)
        return not (x.max() < bbox[0] or x.min() > bbox[2] or y.max() < bbox[1] or y.min() > bbox[3])
    except Exception as exc:                              # noqa: BLE001
        LOG.warning("%s: footprint not read (%s); kept", path, exc)
        return True


def cmd_heads(a):
    spec = Spec(a.spec)
    files = event_inputs(spec, a.sensor)
    mine = files[a.shard::a.of]
    hd = spec.heads_dir(a.sensor)
    hd.mkdir(parents=True, exist_ok=True)
    cfg = spec.sw.export_cfg(spec.sw.baseline, a.sensor, mine, hd,
                             spec.out / "configs" / "heads" / f"{a.sensor}_{a.shard:03d}.yaml")
    print(f"heads {a.sensor} shard {a.shard}/{a.of}: {len(mine)} of {len(files)} event scenes")
    if not mine:
        return
    rc = subprocess.call([spec.py, "-m", "sit_fuse.train.encoder_sweep.plan_encoder_sweep", "export-shard",
                          "--cfg", cfg, "--train-dir", str(spec.sw.train_dir), "--py", spec.py],
                         cwd=str(spec.sw.train_dir))
    if rc:
        raise SystemExit(rc)


# ----------------------------------------------------------------------------- matchups
def generator_cfg(spec, s, p, e, G, role):
    """Production generator config (copy) pointed at the event head outputs of sensor s."""
    ev = spec.events[e]
    c = read(spec.ab(G["config"]))
    t1 = (datetime.strptime(ev["end"], "%Y-%m-%d") + timedelta(days=1, hours=spec.day_hour)).strftime("%Y-%m-%dT%H:%M:%SZ")
    c["time_range"] = {"start": f"{ev['start']}T{spec.day_hour:02d}:00:00Z", "end": t1}
    sf = c.setdefault("sit_fuse", {})
    sf["directory"] = str(spec.heads_dir(s))
    sf["context_free_filters"] = {"include_patterns": [r"(?i)\.head_outputs\.tif$"], "exclude_patterns": []}
    for k, v in list((sf.get("patterns") or {}).items()):
        if isinstance(v, list) and "timestamp" not in k and "date" not in k:
            sf["patterns"][k] = ["head_outputs" if "full_geo" in str(x) else x for x in v]
    base = spec.out / "matchups" / "work" / f"{s}_{p}" / e / role
    if isinstance(c.get("scene_grid"), dict):
        c["scene_grid"]["truth_dir"] = str(spec.out / "truth" / s / G["name"] / e) + "/"
        c["scene_grid"]["overwrite"] = False
    for k in ("encoder_split", "classifier_split"):
        if isinstance(c.get(k), dict):
            c[k]["enabled"] = False
    o = c.setdefault("output", {})
    o.pop("split_csv", None)
    o.update(classifier_yaml=str(base / "matchups.yaml"), audit_csv=str(base / "audit.csv"),
             matchup_key=o.get("matchup_key", "matchups"))
    for k, v in (G.get("set") or {}).items():
        set_dotted(c, k, spec.fmt(copy.deepcopy(v), event=e, start=ev["start"], end=ev["end"], sensor=s, product=p))
    return write(base / "generator.yaml", c), base / "matchups.yaml"


def run_generator(spec, G, cfg, out):
    script = spec.ab(G["script"])
    rc = subprocess.call([spec.py, script, cfg], cwd=str(spec.sw.train_dir))
    if rc or not Path(out).exists():
        LOG.warning("%s: generator %s failed (rc %s) or wrote no %s", G["name"], script, rc, out)
        return None
    return read(out)


def event_file(spec, s, p, e):
    return spec.out / "matchups" / "events" / f"{s}_{p}.{e}.yaml"


def cmd_matchups(a):
    from sit_fuse.train.attach_references import attach
    spec = Spec(a.spec)
    s, p, e = a.sensor, a.product, a.event
    f = event_file(spec, s, p, e)
    if f.exists() and not a.force:
        print(f"matchups {s}/{p}/{e}: {f} exists (use --force to rebuild)")
        return
    M = spec.mcfg(s, p)
    P = M["primary"]
    cfg, out = generator_cfg(spec, s, p, e, P, "primary")
    prim = run_generator(spec, P, cfg, out)
    key = "matchups"
    if prim is None or not prim.get(key):
        LOG.warning("%s/%s/%s: no primary (%s) matchups; event left out", s, p, e, P["name"])
        write(f, {"matchups": [], "matchup_metadata": {"event": e, "primary": P["name"], "n": 0}})
        return
    others = {}
    for G in M.get("others") or []:
        if G.get("enabled", True) is False:
            continue
        if not Path(spec.ab(G["config"])).exists():
            LOG.warning("%s/%s: reference config %s not found; %s left out", s, p, G["config"], G["name"])
            continue
        c2, o2 = generator_cfg(spec, s, p, e, G, G["name"])
        d = run_generator(spec, G, c2, o2)
        if d and d.get("matchups"):
            others[G["name"]] = d
    prim = attach(prim, others)
    recs = []
    for r in prim[key]:
        h = str(r.get("sit_fuse_context_free") or r.get("head_outputs") or "")
        if not h.endswith(".head_outputs.tif") or not os.path.exists(h):
            continue
        t = scene_time(h, s)
        day = obs_day(t, spec.day_hour) if t else str(r.get("split_date") or "")
        n = r.get("scene_positive_pixels")
        stem = Path(h).name[:-len(".head_outputs.tif")]
        r.update(product=r.get("product") or p, head_outputs=h,
                 sit_fuse_input=str(Path(spec.sensor(s).get("archive_dir") or (spec.sw.pull_spec(s) or {})
                                         .get("archive_dir") or Path(h).parent) / Path(h).name[:-len(".head_outputs.tif")]),
                 scene_id=re.sub(r"\.tiff?$", "", stem), classifier_split="holdout",
                 encoder_split="encoder_test", split_date=day, split_group=day,
                 split_stratum=e if n is None else f"{e}|pos_q{int(float(n) > 0)}", eval_event=e)
        recs.append(r)
    prim[key] = recs
    prim.setdefault("matchup_metadata", {}).update(event=e, primary=P["name"], n=len(recs), evaluation_only=True)
    write(f, prim)
    print(f"matchups {s}/{p}/{e}: {len(recs)} records ({P['name']} + {sorted(others)}) -> {f}")


def production_file(spec, s, p):
    M = spec.mcfg(s, p)
    if M.get("production"):
        return spec.ab(M["production"])
    sp = spec.sw.sensors[s]["products"][p]
    f = spec.ab(sp["uq_config"])
    if not os.path.exists(f):
        raise SystemExit(f"{s}/{p}: UQ config {sp['uq_config']} not found under {[str(r) for r in spec.sw.roots()]}; "
                         f"set train_dir / search_dirs in the spec, or matchups.{s}.{p}.production")
    m = read(f)["data"]["matchup_file"]
    g = spec.ab(m)
    if not os.path.exists(g) and not os.path.isabs(m) and (Path(f).parent / m).exists():
        g = str((Path(f).parent / m).resolve())          # relative to the UQ config's folder
    if not os.path.exists(g):
        raise SystemExit(f"{s}/{p}: production matchup file {m} (from {f}) not found under "
                         f"{[str(r) for r in spec.sw.roots()]}; set train_dir / search_dirs in the spec")
    return g


def merged_file(spec, s, p, pre=False):
    return spec.out / "matchups" / f"{s}_{p}.{'pre_fire_ref' if pre else 'merged'}.yaml"


def cmd_merge(a):
    spec = Spec(a.spec)
    s, p = a.sensor, a.product
    prod = read(production_file(spec, s, p))
    recs = list(prod.get("matchups") or [])
    seen = {os.path.basename(str(r.get("head_outputs") or "")) for r in recs}
    add = {}
    for e in spec.events:
        f = event_file(spec, s, p, e)
        if not f.exists():
            LOG.warning("%s/%s: no event matchups for %s (%s)", s, p, e, f)
            continue
        new = [r for r in read(f).get("matchups") or [] if os.path.basename(r["head_outputs"]) not in seen]
        recs += new
        add[e] = len(new)
    doc = dict(prod, matchups=recs)
    doc.setdefault("matchup_metadata", {})
    doc["matchup_metadata"] = dict(doc["matchup_metadata"], evaluation_events=add,
                                   production_file=production_file(spec, s, p))
    pre = bool(spec.mcfg(s, p).get("fire_reference"))
    out = write(merged_file(spec, s, p, pre=pre), doc)
    print(f"merge {s}/{p}: {len(prod.get('matchups') or [])} production + {sum(add.values())} event records {add} -> {out}")


# ----------------------------------------------------------------------------- fire references
def _fdc_index(F):
    rx = re.compile(F.get("time_regex", r"(\d{8}T\d{6})Z"))
    idx = []
    for d in F["dirs"]:
        for f in glob.glob(os.path.join(d, "**", F.get("glob", "fdcc_fire_mask_*.tif")), recursive=True):
            m = rx.search(os.path.basename(f))
            if m:
                idx.append((datetime.strptime(m.group(1), F.get("time_format", "%Y%m%dT%H%M%S")), f))
    idx.sort()
    return idx


def _codes(spec_list):
    return [tuple(v) if isinstance(v, (list, tuple)) else (v, v) for v in spec_list]


def _in(A, codes):
    m = np.zeros(A.shape, bool)
    for lo, hi in codes:
        m |= (A >= lo) & (A <= hi)
    return m


def _dilate(lab, n, into_nodata):
    if not n:
        return lab
    from scipy.ndimage import binary_dilation
    pos = lab == 1
    grown = binary_dilation(pos, structure=np.ones((3, 3), bool), iterations=int(n))
    tgt = grown & ((lab != FILL) | bool(into_nodata))
    out = lab.copy()
    out[tgt] = 1
    return out


def fdc_medium(grid, t, idx, F):
    """(label uint8 0/1/255, n scans) on grid from the FDC raw-mask scans within max_dt_minutes of t."""
    import rasterio
    from sit_fuse.train.scene_grid_truth import _crop_window, bucket_max
    dt = timedelta(minutes=float(F.get("max_dt_minutes", 10)))
    pos_c, neg_c = _codes(F.get("positive_codes", [[10, 14], [30, 34]])), _codes(F.get("negative_codes", [100]))
    amb_c = _codes(F.get("ambiguous_codes", [15, 35]))   # low-probability fire: a clear pixel holding one -> NoData
    lab = np.full((grid.height, grid.width), FILL, np.uint8)
    n = 0
    for ts, f in idx:
        if abs(ts - t) > dt:
            continue
        with rasterio.open(f) as src:
            win = _crop_window(src, grid)
            if win is None:
                continue
            A = src.read(1, window=win)
            tr, crs = src.window_transform(win), src.crs
        B = np.full(A.shape, FILL, np.uint8)
        B[_in(A, neg_c)] = 0
        B[_in(A, pos_c)] = 1
        L, _, _ = bucket_max(B, tr, crs, grid, nodata_values=[FILL], positive_values=[1], fill=FILL)
        L = np.where(L == FILL, FILL, (L > 0).astype(np.uint8)).astype(np.uint8)
        amb = _in(A, amb_c)
        if amb.any():
            M, _, _ = bucket_max(amb.astype(np.uint8), tr, crs, grid, nodata_values=[FILL], positive_values=[1], fill=FILL)
            L[(L == 0) & (M == 1)] = FILL
        lab = np.where(lab == FILL, L, np.where(L == FILL, lab, np.maximum(lab, L))).astype(np.uint8)
        n += 1
    return _dilate(lab, F.get("dilate_pixels", 1), F.get("dilate_into_nodata", False)), n


def feds_loose(scene_path, t, fronts, F):
    """(label uint8 0/1/255, n steps) from the FEDS rasters of the steps in [t - window_hours, t]."""
    from sit_fuse.train.firms_fire_front_matchup_generator import aggregate_to_scene
    w = timedelta(hours=float(F.get("window_hours", 12)))
    classes = F.get("classes", {"front": 1, "interior": 2, "negative": 0})
    rows = fronts[(fronts["timestamp"] >= t - w) & (fronts["timestamp"] <= t)]
    lab, n = None, 0
    for f in rows["path"]:
        if not os.path.exists(f):
            continue
        L, _, _, _ = aggregate_to_scene(f, scene_path, classes, FILL, F.get("grid") or {})
        B = np.where(L == FILL, FILL, np.isin(L, [classes["front"], classes["interior"]]).astype(np.uint8)).astype(np.uint8)
        lab = B if lab is None else np.where(lab == FILL, B, np.where(B == FILL, lab, np.maximum(lab, B))).astype(np.uint8)
        n += 1
    if lab is None:
        return None, 0
    return _dilate(lab, F.get("dilate_pixels", 1), F.get("dilate_into_nodata", False)), n


def _fire_ref_one(args):
    rec, s, cfg, out_dir, force = args
    from sit_fuse.train.scene_grid_truth import SceneGrid, write_scene_raster
    import pandas as pd
    scene = str(rec.get("head_outputs") or rec.get("sit_fuse_context_free"))
    if not os.path.exists(scene):
        scene = str(rec.get("sit_fuse_context_free") or "")
    t = scene_time(scene, s) or scene_time(rec.get("sit_fuse_input") or "", s)
    if not t or not os.path.exists(scene):
        return None, "no scene time / grid"
    name = Path(scene).name.replace(".head_outputs.tif", "").replace(".tif", "")
    res = {}
    try:
        grid = SceneGrid.from_path(scene)
        for key, F, kind in ((cfg["medium"]["name"], cfg["medium"], "fdc"), (cfg["loose"]["name"], cfg["loose"], "feds")):
            p = Path(out_dir) / key / f"{name}.{key}.tif"
            if p.exists() and not force:
                res[key] = str(p)
                continue
            if kind == "fdc":
                lab, n = fdc_medium(grid, t, cfg["_fdc_idx"], F)
            else:
                lab, n = feds_loose(scene, t, cfg["_fronts"], F)
            if not n or lab is None or not (lab != FILL).any():
                continue
            frac = np.where(lab == FILL, 255, 100 * (lab == 1)).astype(np.uint8)
            write_scene_raster(p, grid, lab.astype(np.float32), frac, fill=FILL,
                               tags={"reference": key, "scene_time": f"{t:%Y-%m-%dT%H:%M:%SZ}", "n_inputs": n},
                               band_names=(f"{key}_label", "positive_fraction_percent"))
            res[key] = str(p)
    except Exception as exc:                              # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    return res, None


def cmd_fire_ref(a):
    import pandas as pd
    spec = Spec(a.spec)
    s, p = a.sensor, a.product
    cfg = copy.deepcopy(spec.mcfg(s, p)["fire_reference"])
    cfg = spec.fmt(cfg)
    src = merged_file(spec, s, p, pre=True)
    doc = read(src)
    recs = doc.get("matchups") or []
    cfg["_fdc_idx"] = _fdc_index(cfg["medium"])
    L = cfg["loose"]
    frames = [pd.read_csv(f) for f in L["index_csvs"] if os.path.exists(f)]
    for f in L["index_csvs"]:
        if not os.path.exists(f):
            LOG.warning("feds_loose: index %s not found", f)
    fr = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["path", "timestamp", "source"])
    if len(fr):
        fr["timestamp"] = pd.to_datetime(fr["timestamp"], utc=True).dt.tz_convert(None)
        if L.get("sources"):
            fr = fr[fr["source"].isin(L["sources"])]
        if L.get("tags") and "tag" in fr:
            fr = fr[fr["tag"].isin(L["tags"])]
        fr = fr.drop_duplicates("path")
    cfg["_fronts"] = fr
    print(f"fire-ref {s}/{p}: {len(recs)} records, {len(cfg['_fdc_idx'])} FDC scans, {len(fr)} FEDS rasters")
    out_dir = spec.out / "truth" / s / "fire_ref"
    med, loose, old = cfg["medium"]["name"], L["name"], cfg.get("old_primary_name", "fdcc_fire")
    keep, dropped = [], {}
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for rec, (res, err) in zip(recs, ex.map(_fire_ref_one, [(r, s, cfg, out_dir, a.force) for r in recs],
                                                chunksize=4)):
            if err or not res or med not in res:
                why = err or f"no {med} (no FDC scan within {cfg['medium'].get('max_dt_minutes', 10)} min "\
                             f"or no valid pixel)"
                dropped[why.split(':')[0]] = dropped.get(why.split(':')[0], 0) + 1
                continue
            r = dict(rec)
            refs = dict(r.get("additional_references") or {})
            if r.get("annotation_raster") and r["annotation_raster"] != res[med]:
                refs[old] = r["annotation_raster"]
            if loose in res:
                refs[loose] = res[loose]
            r["annotation_raster"] = r[f"truth_{med}"] = res[med]
            r["additional_references"] = refs
            keep.append(r)
    for why, n in dropped.items():
        LOG.warning("fire-ref %s/%s: %d record(s) dropped: %s", s, p, n, why)
    nl = sum(loose in (r.get("additional_references") or {}) for r in keep)
    md = dict(doc.get("matchup_metadata") or {})
    md.update(primary_reference=med, previous_primary=old,
              fire_reference={"kept": len(keep), "of": len(recs), "with_" + loose: nl, "dropped": dropped})
    out = write(merged_file(spec, s, p), dict(doc, matchups=keep, matchup_metadata=md))
    print(f"fire-ref {s}/{p}: {len(keep)} of {len(recs)} records kept ({nl} with {loose}) -> {out}")
    for sp_ in ("dev", "calibration", "holdout"):
        n = sum(r.get("classifier_split") == sp_ for r in keep)
        if not n:
            LOG.warning("fire-ref %s/%s: no %s records left", s, p, sp_)


# ----------------------------------------------------------------------------- cli
def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("plan")
    x.add_argument("spec")
    x = sub.add_parser("heads")
    x.add_argument("spec")
    x.add_argument("--sensor", required=True)
    x.add_argument("--shard", type=int, default=0)
    x.add_argument("--of", type=int, default=1)
    for nm in ("matchups", "merge", "fire-ref"):
        x = sub.add_parser(nm)
        x.add_argument("spec")
        x.add_argument("--sensor", required=True)
        x.add_argument("--product", required=True)
        if nm == "matchups":
            x.add_argument("--event", required=True)
        if nm == "fire-ref":
            x.add_argument("--workers", type=int, default=8)
        x.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    {"plan": cmd_plan, "heads": cmd_heads, "matchups": cmd_matchups, "merge": cmd_merge,
     "fire-ref": cmd_fire_ref}[a.cmd](a)


if __name__ == "__main__":
    main()
