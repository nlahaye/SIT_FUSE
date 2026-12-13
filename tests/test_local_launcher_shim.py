"""sit_fuse.local_launcher is a compatibility alias for the standalone local_launcher package."""
import subprocess
import sys

import yaml


def test_shim_is_the_same_module():
    import local_launcher.launcher as impl
    import local_launcher.launcher as shim
    from sit_fuse import local_launcher as shim2
    from local_launcher.launcher import _expand_params, load_plan  # private names still importable
    assert shim is impl and shim2 is impl
    assert load_plan is impl.load_plan and _expand_params is impl._expand_params


def test_shim_cli_runs_a_plan(tmp_path):
    p = tmp_path / "plan.yaml"
    p.write_text(yaml.safe_dump({"launcher": {"state_dir": str(tmp_path / "st"), "gpus": 0, "cpus": 1},
                                 "jobs": [{"name": "x", "cmd": "true"}]}))
    for action in ("run", "status"):
        r = subprocess.run([sys.executable, "-m", "sit_fuse.local_launcher", action, str(p)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    assert (tmp_path / "st" / "markers" / "x.done").exists()
