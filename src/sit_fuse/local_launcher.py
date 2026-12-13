"""
Compatibility entry point: the launcher now lives in the standalone `local-launcher` package
(import name `local_launcher`). This module *is* that module once imported, so

    python -m sit_fuse.local_launcher run|status|list plan.yaml
    from sit_fuse.local_launcher import load_plan, Launcher, _expand_params, ...
    monkeypatch.setattr(sit_fuse.local_launcher, ...)

behave exactly as before. New code should use `python -m local_launcher` / `import local_launcher`.
"""
import sys

try:
    from local_launcher import launcher as _impl
except ImportError as e:  # pragma: no cover
    raise ImportError("sit_fuse.local_launcher needs the `local-launcher` package: "
                      "pip install -e <path>/local-launcher (pixi installs it with the default environment)") from e

if __name__ == "__main__":
    sys.exit(_impl.main() or 0)
else:
    sys.modules[__name__] = _impl
