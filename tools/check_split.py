#!/usr/bin/env python3
"""Check the multi-repo layout: sibling checkouts present, compatibility symlinks resolve, shim targets exist.

    python tools/check_split.py [--import]     # --import also imports every shim target (needs the full env)
"""
import argparse, ast, importlib, importlib.util, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIBLINGS = ["local-launcher", "sitfuse-habs", "sitfuse-firesmoke", "eo-data-pull"]
OPTIONAL = ["sitfuse-fiftyone", "sitfuse-microscopy", "naturenet-marine-studies"]


def shims():
    for p in (ROOT / "src").rglob("*.py"):
        if p.is_symlink():
            continue
        t = p.read_text(errors="ignore")
        if "sit_fuse._compat import forward" in t and "def forward" not in t:
            for n in ast.walk(ast.parse(t)):
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "forward":
                    yield p, n.args[1].value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--import", dest="do_import", action="store_true")
    a = ap.parse_args()
    bad = 0
    for s in SIBLINGS + OPTIONAL:
        if not (ROOT.parent / s).is_dir():
            print(("MISSING " if s in SIBLINGS else "optional, not checked out: ") + str(ROOT.parent / s))
            bad += s in SIBLINGS
    n = 0
    for dp, dn, fn in os.walk(ROOT / "src"):
        for x in dn + fn:
            p = Path(dp) / x
            if p.is_symlink():
                n += 1
                if not p.exists():
                    tgt = os.readlink(p)
                    opt = any(o in tgt for o in OPTIONAL)
                    print(("broken symlink " if not opt else "symlink into optional repo not present ") +
                          f"{p.relative_to(ROOT)} -> {tgt}")
                    bad += not opt
    m = 0
    for p, new in shims():
        m += 1
        top = new.split(".")[0]
        if importlib.util.find_spec(top) is None:
            print(f"shim target package not installed: {new} ({p.relative_to(ROOT)})")
            bad += 1
        elif a.do_import:
            try:
                importlib.import_module(new)
            except Exception as e:  # noqa: BLE001
                print(f"import failed: {new}: {type(e).__name__}: {e}")
                bad += 1
    print(f"{n} symlinks, {m} shims checked; {bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
