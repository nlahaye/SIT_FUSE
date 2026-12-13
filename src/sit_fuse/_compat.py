"""Forwarders for modules that moved out of SIT-FUSE core into sibling repositories.

Every moved module leaves a three-line shim at its old path:

    from sit_fuse._compat import forward
    forward(__name__, "sitfuse_habs.followon.embed_views")

* imported (``import sit_fuse.pipelines.habs.followon.embed_views``): the old name becomes an alias of the new module
  (one module object, so monkeypatching and isinstance checks behave as before);
* run (``python -m sit_fuse...`` or ``python <old file>.py``): the new module runs as ``__main__`` with the same argv,
  so launcher plans whose command strings, and therefore done-marker hashes, are unchanged keep working.

Set SITFUSE_WARN_MOVED=1 to print a notice whenever a shim is used (off by default to keep logs unchanged).
Shims are removed in SIT-FUSE 3.0; see MIGRATION.md / migration_map.csv for the new locations.
"""
import importlib
import os
import sys


def forward(old, new):
    if os.environ.get("SITFUSE_WARN_MOVED"):
        print(f"[sit_fuse] {old if old != '__main__' else sys.argv[0]} moved to {new}", file=sys.stderr)
    try:
        if old == "__main__":
            import runpy
            runpy.run_module(new, run_name="__main__", alter_sys=True)
            return
        sys.modules[old] = importlib.import_module(new)
    except ModuleNotFoundError as e:
        if e.name and new.startswith(e.name.split(".")[0]):
            repo = {"sitfuse_habs": "sitfuse-habs", "sitfuse_firesmoke": "sitfuse-firesmoke",
                    "eo_data_pull": "eo-data-pull", "sitfuse_fiftyone": "sitfuse-fiftyone",
                    "local_launcher": "local-launcher"}.get(new.split(".")[0], new.split(".")[0])
            raise ModuleNotFoundError(f"{old} moved to {new}; install the {repo} repository "
                                      f"(pixi install from SIT_FUSE, or pip install -e ../{repo})", name=e.name) from e
        raise
