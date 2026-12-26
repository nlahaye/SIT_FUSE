"""
Copyright [2022-26], by the California Institute of Technology and Chapman University.
ALL RIGHTS RESERVED. United States Government Sponsorship acknowledged.

Stage gates: automated "gate to proceed" checks between work packages.

    python -m sit_fuse.staging.gates gates.yaml --gate wp2_airborne_qc [--var out_root=/data/firex]

Writes <report_dir>/<gate>.json (every check with pass / fail and message) and, only when all blocking checks
pass, the marker <report_dir>/<gate>.passed. In a local-launcher plan the gate job declares the marker in
`creates`, and downstream jobs list the gate in `after`, so a failed gate blocks everything that depends on it
(the launcher treats a job that exits 0 without its `creates` as failed). Exit status: 0 pass, 2 gate failed,
1 configuration error. Non-blocking checks (`blocking: false`) are reported as warnings.

Gate file
    vars: {out_root: ..., ...}                 # ${name} substitution in all strings (CLI --var overrides)
    report_dir: ${out_root}/gates
    gates:
      <gate>:
        description: ...
        requires: [<earlier gate>, ...]        # their .passed markers must exist
        checks:
          - {type: files_exist, paths: [...], min_count: 1}            # globs allowed
          - {type: csv_rows, path: ..., min_rows: 1}
          - {type: csv_columns, path: ..., columns: [...]}
          - {type: csv_no_nulls, path: ..., columns: [...]}
          - {type: csv_unique, path: ..., columns: [...]}
          - {type: csv_values_in, path: ..., column: ..., values: [...]}
          - {type: csv_frac, path: ..., query: "status != 'rejected'", min_frac: 0.5, by: instrument}
          - {type: csv_nonempty_where, path: ..., query: "status != 'accepted'", column: reasons}
          - {type: json_value, path: ..., key: a.b.c, equals: true | min: x | max: x}
          - {type: json_all, path: ..., pattern: "*.vs_best_single.passed", equals: true, min_frac: 1.0}
          - {type: python, func: "package.module:function", kwargs: {...}}  # returns (ok: bool, message: str)
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import importlib
import json
import os
import re
import sys
from datetime import datetime, timezone

import pandas as pd
import yaml

_VAR = re.compile(r"\$\{([^}]+)\}")


def _sub(obj, vars_):
    if isinstance(obj, str):
        return _VAR.sub(lambda m: str(vars_.get(m.group(1), m.group(0))), obj)
    if isinstance(obj, list):
        return [_sub(x, vars_) for x in obj]
    if isinstance(obj, dict):
        return {k: _sub(v, vars_) for k, v in obj.items()}
    return obj


def _csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path, keep_default_na=True, low_memory=False)


def _flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    else:
        out[prefix[:-1]] = d
    return out


def _cmp(v, chk):
    if "equals" in chk:
        return v == chk["equals"]
    ok = True
    if "min" in chk:
        ok &= v is not None and float(v) >= float(chk["min"])
    if "max" in chk:
        ok &= v is not None and float(v) <= float(chk["max"])
    return bool(ok)


def run_check(chk: dict) -> tuple[bool, str]:
    t = chk["type"]
    if t == "files_exist":
        found = [f for p in chk["paths"] for f in glob.glob(p, recursive=True)]
        missing = [p for p in chk["paths"] if not glob.glob(p, recursive=True)]
        n = int(chk.get("min_count", 1))
        ok = not missing and len(found) >= n
        return ok, f"{len(found)} file(s); missing patterns: {missing}" if missing else f"{len(found)} file(s)"
    if t == "csv_rows":
        df = _csv(chk["path"])
        return len(df) >= int(chk.get("min_rows", 1)), f"{len(df)} rows"
    if t == "csv_columns":
        df = _csv(chk["path"])
        miss = [c for c in chk["columns"] if c not in df]
        return not miss, f"missing columns {miss}" if miss else "all columns present"
    if t == "csv_no_nulls":
        df = _csv(chk["path"])
        bad = {c: int(df[c].isna().sum() + (df[c].astype(str).str.strip() == "").sum())
               for c in chk["columns"] if c in df}
        miss = [c for c in chk["columns"] if c not in df]
        bad = {k: v for k, v in bad.items() if v}
        return not bad and not miss, f"nulls {bad}; missing {miss}" if bad or miss else "no nulls"
    if t == "csv_unique":
        df = _csv(chk["path"])
        d = int(df.duplicated(chk["columns"]).sum())
        return d == 0, f"{d} duplicated {chk['columns']}"
    if t == "csv_values_in":
        df = _csv(chk["path"])
        bad = sorted(set(df[chk["column"]].dropna().astype(str)) - set(map(str, chk["values"])))
        return not bad, f"unexpected values {bad}" if bad else "values ok"
    if t == "csv_frac":
        df = _csv(chk["path"])
        if df.empty:
            return False, "empty table"
        mn = float(chk.get("min_frac", 1.0))
        if chk.get("by"):
            fr = df.groupby(chk["by"]).apply(lambda g: len(g.query(chk["query"])) / len(g), include_groups=False)
            low = fr[fr < mn]
            return low.empty, (f"below {mn}: " + ", ".join(f"{k}={v:.2f}" for k, v in low.items())
                               if len(low) else f"all {len(fr)} groups >= {mn}")
        f = len(df.query(chk["query"])) / len(df)
        return f >= mn, f"fraction {f:.3f} (min {mn})"
    if t == "csv_nonempty_where":
        df = _csv(chk["path"])
        sub = df.query(chk["query"])
        empty = int((sub[chk["column"]].isna() | (sub[chk["column"]].astype(str).str.strip() == "")).sum())
        return empty == 0, f"{empty} of {len(sub)} rows without {chk['column']}"
    if t == "json_value":
        with open(chk["path"]) as f:
            d = json.load(f)
        v = _flatten(d).get(chk["key"])
        return _cmp(v, chk), f"{chk['key']} = {v!r}"
    if t == "json_all":
        with open(chk["path"]) as f:
            flat = _flatten(json.load(f))
        vals = {k: v for k, v in flat.items() if fnmatch.fnmatch(k, chk["pattern"])}
        if not vals:
            return False, f"no keys match {chk['pattern']}"
        ok = [k for k, v in vals.items() if _cmp(v, chk)]
        frac = len(ok) / len(vals)
        mn = float(chk.get("min_frac", 1.0))
        bad = sorted(set(vals) - set(ok))
        return frac >= mn, f"{len(ok)}/{len(vals)} pass (min {mn}); failing: {bad[:10]}"
    if t == "python":
        mod, fn = chk["func"].split(":")
        res = getattr(importlib.import_module(mod), fn)(**(chk.get("kwargs") or {}))
        return (bool(res[0]), str(res[1])) if isinstance(res, tuple) else (bool(res), "")
    raise ValueError(f"unknown check type {t}")


def run_gate(cfg: dict, gate: str, report_dir: str | None = None) -> dict:
    g = cfg["gates"][gate]
    report_dir = report_dir or cfg.get("report_dir", "gates")
    results = []
    for req in g.get("requires", []) or []:
        ok = os.path.exists(os.path.join(report_dir, f"{req}.passed"))
        results.append(dict(check=f"requires {req}", type="requires", blocking=True, passed=ok,
                            message="" if ok else f"gate {req} has not passed"))
    for i, chk in enumerate(g.get("checks", [])):
        name = chk.get("name", f"{i}:{chk['type']}")
        try:
            ok, msg = run_check(chk)
        except Exception as ex:  # noqa: BLE001 - a crashing check is a failing check
            ok, msg = False, f"{type(ex).__name__}: {ex}"
        results.append(dict(check=name, type=chk["type"], blocking=bool(chk.get("blocking", True)), passed=ok,
                            message=msg))
    passed = all(r["passed"] for r in results if r["blocking"])
    rep = dict(gate=gate, description=g.get("description", ""), passed=passed,
               time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               n_checks=len(results), n_failed=sum(not r["passed"] for r in results if r["blocking"]),
               n_warnings=sum(not r["passed"] for r in results if not r["blocking"]), checks=results)
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, f"{gate}.json"), "w") as f:
        json.dump(rep, f, indent=2, default=str)
    marker = os.path.join(report_dir, f"{gate}.passed")
    if passed:
        with open(marker, "w") as f:
            f.write(rep["time"] + "\n")
    elif os.path.exists(marker):
        os.remove(marker)          # a gate that fails on rerun no longer lets downstream jobs proceed
    return rep


def load_gates(path, overrides=None):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    vars_ = dict(cfg.get("vars") or {})
    vars_.update(overrides or {})
    for _ in range(3):                              # allow vars referring to vars
        vars_ = {k: _sub(v, vars_) for k, v in vars_.items()}
    return _sub(cfg, vars_)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run a stage gate")
    ap.add_argument("gates_yaml")
    ap.add_argument("--gate", required=True)
    ap.add_argument("--var", action="append", default=[], help="name=value override")
    ap.add_argument("--report-dir")
    a = ap.parse_args(argv)
    try:
        cfg = load_gates(a.gates_yaml, dict(v.split("=", 1) for v in a.var))
        rep = run_gate(cfg, a.gate, a.report_dir)
    except (KeyError, ValueError, OSError, yaml.YAMLError) as ex:
        print(f"gate configuration error: {ex}", file=sys.stderr)
        return 1
    for r in rep["checks"]:
        flag = "PASS" if r["passed"] else ("FAIL" if r["blocking"] else "WARN")
        print(f"[{flag}] {r['check']}: {r['message']}")
    print(f"gate {a.gate}: {'PASSED' if rep['passed'] else 'FAILED'}")
    return 0 if rep["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
