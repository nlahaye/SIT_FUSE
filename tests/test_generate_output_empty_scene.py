"""A scene with no valid samples is skipped with a warning; the other scenes are still predicted."""
import types

import numpy as np


def _import_go():
    import importlib
    import sys
    for _ in range(10):         # optional encoder packages missing on light test hosts: stub them
        try:
            return importlib.import_module("sit_fuse.inference.generate_output")
        except ModuleNotFoundError as e:
            if e.name in sys.modules or not e.name or e.name.startswith("sit_fuse"):
                raise
            stub = types.ModuleType(e.name)
            stub.__path__ = []
            stub.__getattr__ = lambda n: type(n, (), {})
            sys.modules[e.name] = stub
    raise RuntimeError("too many missing modules")


def test_empty_scene_skipped(monkeypatch, capsys):
    G = _import_go()
    full = types.SimpleNamespace(data_full=np.zeros((5, 3)))
    empty = types.SimpleNamespace(data_full=np.zeros((0, 3)))
    monkeypatch.setattr(G, "_iter_prediction_datasets",
                        lambda y, f, p: iter([(0, "a.tif", full), (1, "ocean.tif", empty), (2, "c.tif", full)]))
    monkeypatch.setattr(G, "resolve_use_gpu", lambda y: False)
    monkeypatch.setattr(G, "get_compute_conf", lambda y: {})
    monkeypatch.setattr(G, "geo_output_enabled", lambda y: False)
    done = []
    monkeypatch.setattr(G, "generate_output", lambda data, model, gpu, out, fle, **k: done.append(fle))
    y = {"output": {"out_dir": "/tmp", "generate_intermediate_output": False}, "data": {"tile": False}}
    G._predict_files(y, types.SimpleNamespace(clust_tree_ckpt="x"), ["a.tif", "ocean.tif", "c.tif"])
    assert done == ["a.tif.clust.data", "c.tif.clust.data"]
    assert "SKIPPING ocean.tif" in capsys.readouterr().out
