"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Tracking graph over probabilistic objects.

Link cost between a track (its last object, moved by its motion estimate) and a new object is a weighted sum of
    position   centroid distance after motion / (max_speed * dt), gated at 1 + 3 sd / (max_speed * dt)
    overlap    1 - IoU of the motion-shifted previous mask with the new mask
    concept    Jensen-Shannon distance between cluster/concept histograms (expert-agnostic via crosswalks)
    topology   1-D Wasserstein distance between the objects' peak-persistence values
    size       |log(area ratio)|
Primary links use the Hungarian algorithm. Soft links come from unbalanced Sinkhorn between p-mass vectors with a
Gibbs kernel exp(-cost / tau), and give the link probability. With these:
    split   unmatched new object that overlaps a continuing track's shifted mask by >= split_frac
    merge   unmatched track whose shifted mask overlaps a matched object by >= merge_frac
    unobserved  unmatched track whose predicted footprint has observable fraction < min_observable (night for
                reflective smoke products, degraded GEO times, scene gaps): the track coasts and does not die
    death   unmatched observed track (after max_gap of missed detections), or any track after max_gap minutes
track_prob = object existence (peak probability) x link probability.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from sit_fuse.tracking.objects import shift_mask

DEFAULT_WEIGHTS = dict(position=1.0, overlap=1.0, concept=0.5, topology=0.25, size=0.25)


def js_distance(h1, h2):
    """Jensen-Shannon distance (base 2, in [0, 1]) between two sparse histograms {key: frac}."""
    if not h1 or not h2:
        return float("nan")
    keys = sorted(set(h1) | set(h2), key=str)
    p = np.array([h1.get(k, 0.0) for k in keys], float)
    q = np.array([h2.get(k, 0.0) for k in keys], float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        s = a > 0
        return float(np.sum(a[s] * np.log2(a[s] / b[s])))
    return math.sqrt(max(0.5 * kl(p, m) + 0.5 * kl(q, m), 0.0))


def persistence_distance(a, b):
    import ot
    a = np.asarray(json.loads(a) if isinstance(a, str) else a, float)
    b = np.asarray(json.loads(b) if isinstance(b, str) else b, float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(ot.wasserstein_1d(a, b))


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def overlap_frac(a, b):
    """|a & b| / |a|."""
    n = a.sum()
    return float(np.logical_and(a, b).sum() / n) if n else 0.0


@dataclass
class Track:
    track_id: int
    obj: dict
    mask: np.ndarray
    time: pd.Timestamp
    vx: float = 0.0
    vy: float = 0.0
    vsd: float = 0.0
    hist: dict = field(default_factory=dict)
    state: str = "active"
    last_seen: pd.Timestamp = None
    missed_minutes: float = 0.0
    parent: int = 0


class Tracker:
    def __init__(self, px_m, py_m, weights=None, max_speed_mps=30.0, max_cost=3.0, max_gap_minutes=60.0,
                 min_observable=0.5, split_frac=0.3, merge_frac=0.3, tau=0.5, reg_m=1.0, min_iou_gate=None):
        self.px, self.py = float(px_m), float(py_m)
        self.w = dict(DEFAULT_WEIGHTS, **(weights or {}))
        self.vmax = float(max_speed_mps)
        self.max_cost = float(max_cost)
        self.max_gap = float(max_gap_minutes)
        self.min_obs = float(min_observable)
        self.split_frac, self.merge_frac = float(split_frac), float(merge_frac)
        self.tau, self.reg_m = float(tau), float(reg_m)
        self.min_iou_gate = min_iou_gate
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.rows, self.events, self.links = [], [], []
        self.time = None

    # ------------------------------------------------------------------ helpers
    def _predict(self, tr, dt_s):
        dx, dy = tr.vx * dt_s, tr.vy * dt_s
        m = shift_mask(tr.mask, -dy / self.py, dx / self.px)
        return tr.obj["cx_m"] + dx, tr.obj["cy_m"] + dy, m

    def _cost(self, tr, pred, o, mask_o, hist_o, dt_s, t=None):
        px, py, pm = pred
        # gate on the time since the track was last observed (coasting tracks get a wider search radius)
        dt_seen = max(dt_s, (t - tr.last_seen).total_seconds()) if t is not None and tr.last_seen is not None \
            else dt_s
        scale = max(self.vmax * dt_seen, self.px)
        d = math.hypot(o["cx_m"] - px, o["cy_m"] - py)
        gate = 1.0 + 3.0 * (tr.vsd * dt_seen if np.isfinite(tr.vsd) else 0.0) / scale
        ov = iou(pm, mask_o)
        if d / scale > gate and ov == 0:
            return np.inf, {}
        if self.min_iou_gate is not None and ov < self.min_iou_gate and d / scale > 1.0:
            return np.inf, {}
        terms = dict(position=d / scale, overlap=1.0 - ov, concept=js_distance(tr.hist, hist_o),
                     topology=persistence_distance(tr.obj.get("peaks", "[]"), o.get("peaks", "[]")),
                     size=abs(math.log(max(o["area_km2"], 1e-9) / max(tr.obj["area_km2"], 1e-9))))
        num = sum(self.w[k] * v for k, v in terms.items() if np.isfinite(v))
        den = sum(self.w[k] for k, v in terms.items() if np.isfinite(v))
        return num / max(den, 1e-12) * sum(self.w.values()) / len(self.w), terms

    def _soft_links(self, C, a, b):
        import ot
        if C.size == 0:
            return C
        # cap gated pairs at a large finite cost (stabilised log-domain Sinkhorn keeps exp(-K / tau) finite)
        K = np.where(np.isfinite(C), C, 10.0 * max(self.max_cost, 1.0))
        a = np.asarray(a, float) / max(np.sum(a), 1e-12)
        b = np.asarray(b, float) / max(np.sum(b), 1e-12)
        G = ot.unbalanced.sinkhorn_unbalanced(a, b, K, self.tau, self.reg_m, method="sinkhorn_stabilized")
        G = np.nan_to_num(G)
        r = G.sum(1, keepdims=True)
        return np.divide(G, r, out=np.zeros_like(G), where=r > 0)

    def _new(self, t, o, mask, hist, motion, parent=0, event="birth"):
        tid = self.next_id
        self.next_id += 1
        tr = Track(tid, dict(o), mask, t, hist=hist or {}, last_seen=t, parent=parent)
        self._set_motion(tr, motion)
        self.tracks[tid] = tr
        self.events.append(dict(time=t, event=event, track_id=tid, other_track_id=parent))
        return tr

    @staticmethod
    def _set_motion(tr, m):
        if not m:
            return
        dt = m.get("dt_s") or 1.0
        tr.vx, tr.vy = m["dx_m"] / dt, m["dy_m"] / dt
        tr.vsd = (m.get("sd_m") or 0.0) / dt if np.isfinite(m.get("sd_m", np.nan)) else 0.0

    def _row(self, t, tr, o, link_cost=np.nan, link_prob=1.0, state="active"):
        exist = float(o.get("p_max", np.nan)) if o is not None else np.nan
        src = o if o is not None else tr.obj
        self.rows.append(dict(time=t, track_id=tr.track_id, object_id=int(o["object_id"]) if o is not None else 0,
                              state=state, x=src["x"], y=src["y"], cx_m=src["cx_m"], cy_m=src["cy_m"],
                              area_km2=src["area_km2"], p_mass_km2=src["p_mass_km2"], p_max=src["p_max"],
                              vx_mps=tr.vx, vy_mps=tr.vy, link_cost=link_cost, link_prob=link_prob,
                              track_prob=exist * link_prob if o is not None else np.nan, parent=tr.parent))

    # ------------------------------------------------------------------ step
    def step(self, t, objects, labels, hists=None, motion=None, observable=None):
        """Advance to time t with this time's objects (one threshold), label raster, {oid: hist}, {oid: motion}
        (displacement to the next time, with dt_s) and a boolean observable raster (None = all observable)."""
        t = pd.Timestamp(t)
        hists, motion = hists or {}, motion or {}
        objs = [r for _, r in objects.iterrows()] if objects is not None and len(objects) else []
        masks = [np.asarray(labels) == int(o.object_id) for o in objs]
        live = [tr for tr in self.tracks.values() if tr.state in ("active", "unobserved")]
        dt_s = (t - self.time).total_seconds() if self.time is not None else 0.0
        preds = [self._predict(tr, dt_s) for tr in live]
        C = np.full((len(live), len(objs)), np.inf)
        terms = {}
        for i, tr in enumerate(live):
            for j, o in enumerate(objs):
                C[i, j], terms[i, j] = self._cost(tr, preds[i], o, masks[j], hists.get(int(o.object_id)), dt_s, t)
        matched_t, matched_o = {}, {}
        if C.size:
            Cb = np.where(np.isfinite(C), C, 1e6)
            r, c = linear_sum_assignment(Cb)
            for i, j in zip(r, c):
                if C[i, j] <= self.max_cost:
                    matched_t[i], matched_o[j] = j, i
        S = self._soft_links(C, [tr.obj["p_mass_km2"] for tr in live], [o.p_mass_km2 for o in objs]) \
            if C.size else C
        for i in range(len(live)):
            for j in range(len(objs)):
                if np.isfinite(C[i, j]):
                    self.links.append(dict(time=t, track_id=live[i].track_id, object_id=int(objs[j].object_id),
                                           cost=C[i, j], soft_prob=float(S[i, j]), primary=matched_t.get(i) == j,
                                           **{f"c_{k}": v for k, v in terms[i, j].items()}))
        # continuations
        for i, j in matched_t.items():
            tr, o = live[i], objs[j]
            if tr.state == "unobserved":
                self.events.append(dict(time=t, event="reappear", track_id=tr.track_id, other_track_id=0))
            tr.obj, tr.mask, tr.time, tr.last_seen, tr.state, tr.missed_minutes = dict(o), masks[j], t, t, "active", 0
            tr.hist = hists.get(int(o.object_id), tr.hist)
            self._set_motion(tr, motion.get(int(o.object_id)))
            self._row(t, tr, o, C[i, j], float(S[i, j]) if S.size else 1.0)
        # splits and births
        for j, o in enumerate(objs):
            if j in matched_o:
                continue
            parent = 0
            for i in matched_t:
                if overlap_frac(masks[j], preds[i][2]) >= self.split_frac or \
                        overlap_frac(preds[i][2], masks[j]) >= self.split_frac:
                    parent = live[i].track_id
                    break
            tr = self._new(t, o, masks[j], hists.get(int(o.object_id)), motion.get(int(o.object_id)), parent,
                           "split" if parent else "birth")
            self._row(t, tr, o, np.nan, 1.0)
        # merges, unobserved, deaths
        for i, tr in enumerate(live):
            if i in matched_t:
                continue
            pm = preds[i][2]
            into = 0
            for j in matched_o:
                if overlap_frac(pm, masks[j]) >= self.merge_frac:
                    into = live[matched_o[j]].track_id
                    break
            gap = (t - tr.last_seen).total_seconds() / 60
            obs_frac = 1.0 if observable is None or not pm.any() else float(np.asarray(observable)[pm].mean())
            if into:
                tr.state = "dead"
                self.events.append(dict(time=t, event="merge", track_id=tr.track_id, other_track_id=into))
            elif gap > self.max_gap:
                tr.state = "dead"
                self.events.append(dict(time=t, event="death", track_id=tr.track_id, other_track_id=0))
            elif obs_frac < self.min_obs:
                if tr.state != "unobserved":
                    self.events.append(dict(time=t, event="unobserved", track_id=tr.track_id, other_track_id=0))
                tr.state = "unobserved"
                tr.obj = dict(tr.obj, cx_m=preds[i][0], cy_m=preds[i][1])
                tr.mask, tr.time = pm, t
                self._row(t, tr, None, state="unobserved")
            else:
                tr.missed_minutes += dt_s / 60
                if tr.missed_minutes > self.max_gap or self.max_gap <= 0:
                    tr.state = "dead"
                    self.events.append(dict(time=t, event="death", track_id=tr.track_id, other_track_id=0))
                else:
                    tr.state = "unobserved"
                    self.events.append(dict(time=t, event="missed", track_id=tr.track_id, other_track_id=0))
                    tr.obj = dict(tr.obj, cx_m=preds[i][0], cy_m=preds[i][1])
                    tr.mask, tr.time = pm, t
                    self._row(t, tr, None, state="missed")
        self.time = t

    def tables(self):
        cols_r = ["time", "track_id", "object_id", "state", "x", "y", "cx_m", "cy_m", "area_km2", "p_mass_km2",
                  "p_max", "vx_mps", "vy_mps", "link_cost", "link_prob", "track_prob", "parent"]
        return (pd.DataFrame(self.rows, columns=cols_r),
                pd.DataFrame(self.events, columns=["time", "event", "track_id", "other_track_id"]),
                pd.DataFrame(self.links))


def attach_updates(tracks, updates, max_dt_minutes=30.0, max_dist_m=5000.0):
    """Attach LEO / airborne objects to GEO tracks.

    tracks: rows from Tracker.tables()[0] (time, track_id, cx_m, cy_m, vx_mps, vy_mps, state);
    updates: DataFrame with time, cx_m, cy_m (+ any columns, e.g. expert, object_id, area_km2).
    The nearest track row within max_dt is advanced to the update time with its velocity; the closest track
    within max_dist_m is attached. -> updates with track_id, dt_minutes, dist_m (track_id 0 if unattached).
    """
    if updates is None or len(updates) == 0:
        return pd.DataFrame(columns=list(getattr(updates, "columns", [])) + ["track_id", "dt_minutes", "dist_m"])
    tr = tracks[tracks.state == "active"].copy()
    tr["time"] = pd.to_datetime(tr.time, utc=True)
    out = []
    for _, u in updates.iterrows():
        tu = pd.Timestamp(u.time)
        tu = tu.tz_localize("UTC") if tu.tzinfo is None else tu
        dt = (tr.time - tu).dt.total_seconds()
        c = tr[np.abs(dt) <= max_dt_minutes * 60].copy()
        best = (0, np.nan, np.nan)
        if len(c):
            dts = (tu - c.time).dt.total_seconds().to_numpy()
            px = c.cx_m.to_numpy() + c.vx_mps.fillna(0).to_numpy() * dts
            py = c.cy_m.to_numpy() + c.vy_mps.fillna(0).to_numpy() * dts
            d = np.hypot(px - u.cx_m, py - u.cy_m)
            k = int(np.argmin(d))
            if d[k] <= max_dist_m:
                best = (int(c.track_id.iloc[k]), dts[k] / 60, float(d[k]))
        out.append(dict(u.to_dict(), track_id=best[0], dt_minutes=best[1], dist_m=best[2]))
    return pd.DataFrame(out)
