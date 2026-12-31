"""plan_uq_jobs lowers resources above the launcher pool, so a nested plan in a smaller outer job still runs."""
import importlib.util
from pathlib import Path

import yaml

P = Path(__file__).resolve().parents[1] / "src" / "sit_fuse" / "train" / "plan_uq_jobs.py"
spec = importlib.util.spec_from_file_location("plan_uq_jobs", P)
U = importlib.util.module_from_spec(spec)
spec.loader.exec_module(U)


def _cfg(tmp_path, cpus):
    uq = tmp_path / "uq.yaml"
    uq.write_text(yaml.safe_dump(dict(output_dir=str(tmp_path / "o"), evaluation=dict(models=["m"]))))
    return dict(launcher=dict(state_dir=str(tmp_path / "st"), cpus=cpus), resources=dict(train=16, features=4),
                pipelines=dict(a=dict(uq_config=str(uq))), resume=False)


def test_cap_to_pool(tmp_path):
    plan, _ = U.build_plan(_cfg(tmp_path, 8), tmp_path, False)
    tr = [j for j in plan["jobs"] if j["name"] == "train"][0]
    assert tr["cpus"] == 8 and "-n 8 --workers 8" in tr["cmd"]
    assert [j for j in plan["jobs"] if j["name"] == "features"][0]["cpus"] == 4


def test_no_cap_when_pool_larger(tmp_path):
    plan, _ = U.build_plan(_cfg(tmp_path, 32), tmp_path, False)
    assert [j for j in plan["jobs"] if j["name"] == "train"][0]["cpus"] == 16


def test_pool_cpus():
    assert U.pool_cpus(8) == 8 and U.pool_cpus("6") == 6 and U.pool_cpus(-1) >= 1 and U.pool_cpus(True) is None


def test_bare_python_not_on_path(tmp_path, monkeypatch):
    import sys
    monkeypatch.setenv("PATH", str(tmp_path))
    c = _cfg(tmp_path, 8)
    c["python"] = "python"
    plan, _ = U.build_plan(c, tmp_path, False)
    assert all(sys.executable in j["cmd"] for j in plan["jobs"])
    assert U._python("/opt/x/bin/python") == "/opt/x/bin/python"
