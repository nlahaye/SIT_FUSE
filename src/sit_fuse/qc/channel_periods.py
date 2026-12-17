"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Known channel-degradation periods (instrument anomalies) as channel-QC rules, checked per scene time against the
bands a model actually uses.

A rule:
    {name, bands: [C08, ...] | [8, ...], start, end,                 # absolute UTC range of the anomaly season
     daily_center_utc: "12:40", daily_half_width_h: 3 | {C08: 4, C13: 1, ...},   # optional daily window (wraps 0 UTC)
     periods: [[t0, t1], ...],                                       # optional extra absolute periods
     action: block | flag, reason}
A scene is restricted by a rule when its time is in [start, end) and (no daily window, or inside the band's daily
window), or inside one of the periods, and the rule's bands intersect the model's bands. action block -> the
product is treated as unobserved (not negative) for that scene; flag -> kept, with the restriction recorded.

Example (GOES-17 ABI loop-heat-pipe anomaly 2019, bands 8-16, daily around 12:40 UTC, 2019-07-13 to 2019-11-30;
duration varies by band and date, widest for the water-vapour bands):
    {name: goes17_lhp_2019, bands: [C08, ..., C16], start: 2019-07-13T00:00Z, end: 2019-12-01T00:00Z,
     daily_center_utc: "12:40", daily_half_width_h: {default: 3, C08: 4, C10: 4, C12: 4, C16: 4, C13: 1}}
"""
from __future__ import annotations

import pandas as pd


def band_id(b) -> int:
    s = str(b).upper().lstrip("CB")
    return int(s)


def _utc(t):
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _half_width(rule, b):
    hw = rule.get("daily_half_width_h", 3)
    if isinstance(hw, dict):
        for k, v in hw.items():
            if k != "default" and band_id(k) == b:
                return float(v)
        return float(hw.get("default", 3))
    return float(hw)


def _in_daily(t, center, half_h):
    hh, mm = (int(x) for x in str(center).split(":")[:2])
    c = t.normalize() + pd.Timedelta(hours=hh, minutes=mm)
    d = min(abs(t - c), abs(t - (c - pd.Timedelta(days=1))), abs(t - (c + pd.Timedelta(days=1))))
    return d <= pd.Timedelta(hours=half_h)


def restricted_bands(t, rule) -> set[int]:
    """Bands of one rule restricted at time t."""
    t = _utc(t)
    bands = {band_id(b) for b in rule.get("bands") or []}
    for a, b in rule.get("periods") or []:
        if _utc(a) <= t < _utc(b):
            return bands
    if rule.get("start") is None and rule.get("end") is None:
        return set()
    if rule.get("start") is not None and t < _utc(rule["start"]):
        return set()
    if rule.get("end") is not None and t >= _utc(rule["end"]):
        return set()
    if not rule.get("daily_center_utc"):
        return bands
    return {b for b in bands if _in_daily(t, rule["daily_center_utc"], _half_width(rule, b))}


def scene_restriction(t, used_bands, rules) -> dict:
    """-> {blocked, flagged, bands, reasons} for a scene at time t and a model using used_bands."""
    used = {band_id(b) for b in used_bands}
    out = dict(blocked=False, flagged=False, bands=[], reasons=[])
    if t is None or (isinstance(t, float) and t != t):
        return out
    for r in rules or []:
        hit = restricted_bands(t, r) & used
        if not hit:
            continue
        out["bands"] = sorted(set(out["bands"]) | hit)
        out["reasons"].append(f"{r.get('name', 'rule')}: bands {sorted(hit)} {r.get('reason', '')}".strip())
        if r.get("action", "block") == "block":
            out["blocked"] = True
        else:
            out["flagged"] = True
    return out
