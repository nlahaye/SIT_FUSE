"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Footprint- and time-aware matchups between instrument products and references, with explicit tri-state
reference semantics and a reference dependency map.

Reference label codes (uint8 rasters / table columns)
    POS = 1        the reference asserts the target (smoke / fire) is present
    NEG = 0        the reference asserts absence AND was capable of seeing it (inside coverage, valid view)
    UNKNOWN = 2    inside the reference footprint but no assertion either way (e.g. outside a hand-labelled
                   polygon set that only marks positives, cloud-obscured, out of the detection envelope)
    INVALID = 255  outside the reference coverage / time window; never used in any denominator

Each reference declares (validated by `check_reference_semantics`, part of gate 3)
    negative_rule: explicit | inside_coverage | none
        explicit         negatives are labelled (e.g. hand annotations with a "clear" class)
        inside_coverage  everything inside the coverage that is not positive is negative (e.g. a fire mask product
                         with its own valid-pixel QA)
        none             positives only; non-positive pixels are UNKNOWN (e.g. FIRMS points, HMS polygons
                         without a clear-sky mask) -> recall-style evaluation only
    max_dt_minutes, time_rule: symmetric | ref_after | ref_before   (how far the reference may be from the scene)
    derived_from: [instrument, ...]  -> dependency map; a reference derived from instrument X is not an
                                         independent check of X (or of a fusion that includes X)

Footprint aggregation (fine reference -> coarser product cell) uses fractions of POS / NEG / UNKNOWN within each
product footprint: POS if pos_frac >= min_pos_frac, NEG if neg_frac >= min_neg_frac and no POS, else UNKNOWN.
Point references are buffered by product GSD/2 + geolocation residual (from the QC ledger) before matching.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

POS, NEG, UNKNOWN, INVALID = 1, 0, 2, 255
NEGATIVE_RULES = ("explicit", "inside_coverage", "none")
TIME_RULES = ("symmetric", "ref_after", "ref_before")
LOG = logging.getLogger(__name__)


def parse_times(v, what="time"):
    """Strings / timestamps in mixed ISO forms (with or without fractional seconds, 'T' or space, offset or 'Z')
    -> UTC timestamps. Unparseable values become NaT and are counted in a warning."""
    t = pd.to_datetime(v, utc=True, errors="coerce", format="mixed")
    bad = t.isna() & pd.Series(v, index=t.index if hasattr(t, "index") else None).astype(str).str.strip()\
        .replace({"NaT": "", "None": "", "nan": ""}).ne("").values
    if bad.any():
        LOG.warning("%d %s values could not be parsed and are skipped", int(bad.sum()), what)
    return t


@dataclass
class ReferenceSpec:
    name: str
    target: str                         # smoke | fire | aerosol_layer | ...
    kind: str = "raster"                # raster | points | polygons | profile
    negative_rule: str = "inside_coverage"
    max_dt_minutes: float = 30.0
    time_rule: str = "symmetric"
    derived_from: list = field(default_factory=list)
    perspective: str = ""               # e.g. hand_annotation, operational_product, active_fire, lidar_profile
    min_pos_frac: float = 0.5
    min_neg_frac: float = 0.9

    @classmethod
    def from_dict(cls, name, d):
        d = dict(d or {})
        d.setdefault("name", name)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def check_reference_semantics(refs: dict) -> list[str]:
    """Problems with reference declarations (empty list = semantics verified)."""
    problems = []
    for name, d in (refs or {}).items():
        r = ReferenceSpec.from_dict(name, d)
        if not r.target:
            problems.append(f"{name}: missing target")
        if r.negative_rule not in NEGATIVE_RULES:
            problems.append(f"{name}: negative_rule {r.negative_rule!r} not in {NEGATIVE_RULES}")
        if r.time_rule not in TIME_RULES:
            problems.append(f"{name}: time_rule {r.time_rule!r} not in {TIME_RULES}")
        if not (r.max_dt_minutes and r.max_dt_minutes > 0):
            problems.append(f"{name}: max_dt_minutes must be > 0")
        if "derived_from" not in (d or {}):
            problems.append(f"{name}: derived_from not declared (use [] for independent references)")
        if r.kind == "points" and r.negative_rule != "none":
            problems.append(f"{name}: point references cannot define negatives (negative_rule must be none)")
    return problems


def time_ok(scene_time, ref_time, spec: ReferenceSpec):
    dt = (pd.Timestamp(ref_time) - pd.Timestamp(scene_time)).total_seconds() / 60.0
    if spec.time_rule == "ref_after" and dt < 0:
        return False, dt
    if spec.time_rule == "ref_before" and dt > 0:
        return False, dt
    return abs(dt) <= spec.max_dt_minutes, dt


def apply_negative_rule(labels, spec: ReferenceSpec, coverage=None):
    """Raw reference raster (1 = positive, 0 = not labelled positive, 2 = explicit unknown, 255 = invalid)
    -> tri-state according to the reference's negative rule."""
    lab = np.asarray(labels).astype(np.uint8).copy()
    if coverage is not None:
        lab[~np.asarray(coverage, bool)] = INVALID
    if spec.negative_rule == "none":
        lab[lab == NEG] = UNKNOWN
    return lab


def aggregate_to_footprint(ref, factor: int | tuple, spec: ReferenceSpec | None = None,
                           min_pos_frac=None, min_neg_frac=None):
    """Tri-state fine raster -> coarse product grid (integer block factor). Returns (labels, pos_frac, valid_frac)."""
    fy, fx = (factor, factor) if np.isscalar(factor) else factor
    mp = min_pos_frac if min_pos_frac is not None else (spec.min_pos_frac if spec else 0.5)
    mn = min_neg_frac if min_neg_frac is not None else (spec.min_neg_frac if spec else 0.9)
    r = np.asarray(ref)
    H, W = (r.shape[0] // fy) * fy, (r.shape[1] // fx) * fx
    b = r[:H, :W].reshape(H // fy, fy, W // fx, fx).swapaxes(1, 2).reshape(H // fy, W // fx, -1)
    n = b.shape[-1]
    valid = (b != INVALID).sum(-1)
    pos = (b == POS).sum(-1)
    neg = (b == NEG).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pf = np.where(valid > 0, pos / valid, np.nan)
        nf = np.where(valid > 0, neg / valid, np.nan)
    out = np.full(pf.shape, UNKNOWN, np.uint8)
    out[valid < 0.5 * n] = INVALID
    okv = valid >= 0.5 * n
    out[okv & (pf >= mp)] = POS
    out[okv & (pf < mp) & (pos == 0) & (nf >= mn)] = NEG
    return out, pf, valid / n


def match_points(points: pd.DataFrame, scene_lat, scene_lon, scene_time, spec: ReferenceSpec, gsd_m: float,
                 geoloc_residual_m: float = 0.0):
    """
    points: columns lat, lon, time. Returns uint8 tri-state on the scene grid: POS within gsd/2 + residual of a
    time-valid point, UNKNOWN elsewhere inside the scene (points never imply negatives), plus a table of matched
    points with distance and dt.
    """
    from scipy.spatial import cKDTree
    from sit_fuse.qc.geolocation_qc import EARTH_R
    lat = np.asarray(scene_lat, float)
    lon = np.asarray(scene_lon, float)
    lab = np.where(np.isfinite(lat) & np.isfinite(lon), UNKNOWN, INVALID).astype(np.uint8)
    if points is None or len(points) == 0:
        return lab, pd.DataFrame()
    tok = [time_ok(scene_time, t, spec) for t in points["time"]]
    p = points.assign(time_ok=[a for a, _ in tok], dt_minutes=[b for _, b in tok])
    p = p[p.time_ok]
    if p.empty:
        return lab, p
    lat0 = np.nanmedian(lat)

    def xy(la, lo):
        return np.c_[np.radians(lo) * EARTH_R * np.cos(np.radians(lat0)), np.radians(la) * EARTH_R]
    ok = np.isfinite(lat.ravel()) & np.isfinite(lon.ravel())
    tree = cKDTree(xy(lat.ravel()[ok], lon.ravel()[ok]))
    radius = gsd_m / 2.0 + geoloc_residual_m
    hits = tree.query_ball_point(xy(p.lat.values, p.lon.values), r=radius)
    flat = lab.ravel()
    okidx = np.flatnonzero(ok)
    n_hit = []
    for h in hits:
        flat[okidx[h]] = POS
        n_hit.append(len(h))
    return flat.reshape(lab.shape), p.assign(n_pixels=n_hit, radius_m=radius)


def build_matchup_table(scenes: pd.DataFrame, references: pd.DataFrame, specs: dict, ledger=None,
                        footprint_m: float | None = None) -> pd.DataFrame:
    """
    scenes: scene_id, instrument, time, (optional) bbox columns west,south,east,north, gsd_m
    references: ref_name, ref_id, time, (optional) bbox, path
    -> one row per time- and bbox-compatible (scene, reference item) with dt, overlap fraction, QC status, and
       whether the reference is independent of the scene's instrument.
    """
    sc = scenes.copy()
    sc["time"] = parse_times(sc["time"], "scene time")
    sc = sc[sc.time.notna()].reset_index(drop=True)
    rf = references.copy()
    rf["time"] = parse_times(rf["time"], "reference time")
    rf = rf[rf.time.notna()]
    bbc = ("west", "south", "east", "north")
    has_bb = all(c in sc and c in rf for c in bbc)
    qc = ledger.scenes().set_index("scene_id") if ledger is not None and len(ledger.rows) else None
    # per-scene QC fields, computed once per scene (not once per matched reference item)
    qrow = {}
    if qc is not None:
        for sid in sc.scene_id.unique():
            if sid in qc.index:
                d = dict(qc_status=qc.loc[sid, "status"], usable_scale_m=qc.loc[sid, "usable_scale_m"])
                if footprint_m is not None:
                    d["qc_allowed"] = ledger.allowed(sid, "eval", footprint_m)
                qrow[sid] = d
    s_t = sc.time.values.astype("datetime64[ns]").astype(np.int64)
    if has_bb:
        S = sc[list(bbc)].to_numpy(float)
    parts = []
    for name, g in rf.groupby("ref_name", sort=True):
        if name not in specs:
            continue
        spec = specs[name] if isinstance(specs[name], ReferenceSpec) else ReferenceSpec.from_dict(name, specs[name])
        g = g.sort_values("time", kind="stable")
        g_t = g.time.values.astype("datetime64[ns]").astype(np.int64)
        win = int(round(float(spec.max_dt_minutes) * 60e9))
        lo_off = 0 if spec.time_rule == "ref_after" else win
        hi_off = 0 if spec.time_rule == "ref_before" else win
        i0 = np.searchsorted(g_t, s_t - lo_off, side="left")
        i1 = np.searchsorted(g_t, s_t + hi_off, side="right")
        n = np.maximum(i1 - i0, 0)
        if n.sum() == 0:
            continue
        si = np.repeat(np.arange(len(sc)), n)                       # scene index per candidate pair
        rj = np.concatenate([np.arange(a, b) for a, b in zip(i0, i1) if b > a])   # reference index (sorted g)
        dt = (g_t[rj] - s_t[si]) / 60e9
        keep = np.abs(dt) <= float(spec.max_dt_minutes)
        if spec.time_rule == "ref_after":
            keep &= dt >= 0
        elif spec.time_rule == "ref_before":
            keep &= dt <= 0
        ov = np.ones(len(si))
        if has_bb:
            R = g[list(bbc)].to_numpy(float)[rj]
            Ss = S[si]
            R = np.where(np.isnan(R), Ss, R)                       # unknown reference bbox -> scene bbox
            w, e = np.maximum(Ss[:, 0], R[:, 0]), np.minimum(Ss[:, 2], R[:, 2])
            so, no = np.maximum(Ss[:, 1], R[:, 1]), np.minimum(Ss[:, 3], R[:, 3])
            area = np.clip(e - w, 0, None) * np.clip(no - so, 0, None)
            sa = np.maximum(1e-12, (Ss[:, 2] - Ss[:, 0]) * (Ss[:, 3] - Ss[:, 1]))
            ov = area / sa
            keep &= ov > 0
        si, rj, dt, ov = si[keep], rj[keep], dt[keep], ov[keep]
        if not len(si):
            continue
        part = pd.DataFrame(dict(
            scene_id=sc.scene_id.values[si], instrument=sc.instrument.values[si], scene_time=sc.time.values[si],
            ref_name=name, ref_id=(g["ref_id"].values[rj] if "ref_id" in g else ""),
            ref_time=g.time.values[rj], dt_minutes=dt.astype(float), overlap_frac=ov.astype(float),
            negative_rule=spec.negative_rule, perspective=spec.perspective,
            independent=~pd.Series(sc.instrument.values[si]).isin(spec.derived_from or []).values,
            ref_path=(g["path"].values[rj] if "path" in g else "")))
        parts.append(part)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(out):
        out["scene_time"] = pd.to_datetime(out.scene_time, utc=True)
        out["ref_time"] = pd.to_datetime(out.ref_time, utc=True)
        if qrow:
            q = pd.DataFrame.from_dict(qrow, orient="index")
            for c in q.columns:
                out[c] = out.scene_id.map(q[c])
        # nearest reference item per (scene, reference) is the primary match; others kept for timing experiments
        out["abs_dt"] = out.dt_minutes.abs()
        out["rank_dt"] = out.groupby(["scene_id", "ref_name"]).abs_dt.rank(method="first").astype(int)
        out["primary"] = out.rank_dt == 1
    return out


def dependency_map(specs: dict, experts: list[str]) -> pd.DataFrame:
    """Expert x reference table: 'independent' or 'dependent' (reference derived from that expert's data)."""
    rows = []
    for name, d in specs.items():
        spec = d if isinstance(d, ReferenceSpec) else ReferenceSpec.from_dict(name, d)
        for e in experts:
            rows.append(dict(reference=name, expert=e, target=spec.target, perspective=spec.perspective,
                             relation="dependent" if e in (spec.derived_from or []) else "independent"))
    return pd.DataFrame(rows)


def independent_references(specs: dict, instruments: list[str]) -> list[str]:
    """References independent of ALL the given instruments (use for judging a fusion of those instruments)."""
    out = []
    for name, d in specs.items():
        spec = d if isinstance(d, ReferenceSpec) else ReferenceSpec.from_dict(name, d)
        if not set(spec.derived_from or []) & set(instruments):
            out.append(name)
    return out
