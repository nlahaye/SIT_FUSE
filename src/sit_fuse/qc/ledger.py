"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

QC acceptance ledger: one row per (scene, check) with status and reasons; the per-scene decision is the worst
status across checks. Saved as CSV (human review) + JSON (machine use by downstream stages).

    led = QCLedger.load_or_new(path)
    led.add(scene_id, instrument, check="channel", status=..., reasons=..., drop_channels=[...], extra={...})
    led.save(path)
    led.scenes()            -> DataFrame scene_id, instrument, status, reasons, drop_channels, usable_scale_m, ...
    led.allowed(scene_id, use="train"|"eval"|"fusion", scale_m=None) -> bool

Usage rules: accepted -> all uses; restricted -> evaluation / fusion only at scales >= usable_scale_m and with the
dropped channels removed (training only if `restricted_trainable` is set); rejected -> no use, but kept in the
ledger so the denominators stay honest.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd

from sit_fuse.qc.status import ACCEPTED, REJECTED, RESTRICTED, worst

COLS = ["scene_id", "instrument", "platform", "check", "status", "reasons", "drop_channels", "usable_scale_m",
        "metrics", "time"]


class QCLedger:
    def __init__(self, rows=None, restricted_trainable=False):
        self.rows = list(rows or [])
        self.restricted_trainable = restricted_trainable
        self._scn = None          # (rows id, n rows, per-scene frame, scene_id -> row dict): see _scene_cache

    def _scene_cache(self):
        """Per-scene summary, rebuilt only when the rows change (allowed() is called once per scene, and rebuilding
        the groupby every call was quadratic in the ledger size)."""
        key = (id(self.rows), len(self.rows))
        if self._scn is None or self._scn[:2] != key:
            df = self._build_scenes()
            self._scn = key + (df, {str(r["scene_id"]): r for r in df.to_dict("records")})
        return self._scn[2], self._scn[3]

    @classmethod
    def load_or_new(cls, path, **kw):
        if path and os.path.exists(path):
            df = pd.read_csv(path, keep_default_na=False)
            return cls(df.to_dict("records"), **kw)
        return cls(**kw)

    def add(self, scene_id, instrument, check, status, reasons="", drop_channels=None, usable_scale_m=None,
            platform="", metrics=None):
        # replace a previous row for the same (scene, check) so reruns are idempotent
        self.rows = [r for r in self.rows if not (str(r["scene_id"]) == str(scene_id) and r["check"] == check)]
        self._scn = None
        self.rows.append(dict(scene_id=str(scene_id), instrument=instrument, platform=platform, check=check,
                              status=status, reasons=reasons or "",
                              drop_channels=",".join(map(str, drop_channels or [])),
                              usable_scale_m="" if usable_scale_m is None else usable_scale_m,
                              metrics=json.dumps(metrics or {}, default=float),
                              time=datetime.now(timezone.utc).isoformat(timespec="seconds")))

    def frame(self):
        return pd.DataFrame(self.rows, columns=COLS)

    def scenes(self):
        return self._scene_cache()[0].copy()

    def _build_scenes(self):
        df = self.frame()
        if df.empty:
            return pd.DataFrame(columns=["scene_id", "instrument", "status", "reasons", "drop_channels",
                                         "usable_scale_m", "checks"])
        out = []
        for sid, g in df.groupby("scene_id", sort=True):
            drops = sorted({c for v in g.drop_channels for c in str(v).split(",") if c})
            sc = pd.to_numeric(g.usable_scale_m.replace("", None), errors="coerce").dropna()
            out.append(dict(scene_id=sid, instrument=g.instrument.iloc[0], platform=g.platform.iloc[0],
                            status=worst(*g.status), checks=",".join(g.check),
                            reasons=" | ".join(f"{c}: {r}" for c, r in zip(g.check, g.reasons) if r),
                            drop_channels=",".join(drops),
                            usable_scale_m=float(sc.max()) if len(sc) else None))
        return pd.DataFrame(out)

    def allowed(self, scene_id, use="eval", scale_m=None):
        r = self._scene_cache()[1].get(str(scene_id))
        if r is None:
            return False
        if r["status"] == REJECTED:
            return False
        if r["status"] == ACCEPTED:
            return True
        if use == "train" and not self.restricted_trainable:
            return False
        u = r.get("usable_scale_m")
        if scale_m is not None and u is not None and pd.notna(u):
            return float(scale_m) >= float(u)
        return r["status"] == RESTRICTED

    def summary(self):
        s = self.scenes()
        if s.empty:
            return {}
        return {inst: g.status.value_counts().to_dict() for inst, g in s.groupby("instrument")}

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.frame().to_csv(path, index=False)
        base = os.path.splitext(path)[0]
        self.scenes().to_csv(base + "_scenes.csv", index=False)
        with open(base + "_summary.json", "w") as f:
            json.dump(self.summary(), f, indent=2)
        return path
