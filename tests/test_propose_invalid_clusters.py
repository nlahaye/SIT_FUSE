"""Synthetic check of propose_invalid_clusters: fill, edge, out-of-range and striping clusters are flagged,
physical clusters are kept, and an edited accepted file is never overwritten."""
import os
import sys

import numpy as np
import pytest
import yaml

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("scipy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "sit_fuse", "train"))
import propose_invalid_clusters as P  # noqa: E402


def _tif(path, arr, nodata=None):
    from rasterio.transform import from_origin
    arr = np.asarray(arr, np.float32)
    arr = arr[None] if arr.ndim == 2 else arr
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype="float32", crs="EPSG:4326", transform=from_origin(0, 10, .1, .1), nodata=nodata) as d:
        d.write(arr)


def test_propose(tmp_path):
    H = W = 60
    x = np.full((2, H, W), 290.0, np.float32)
    x[0] = 20.0
    lab = np.full((H, W), 1.001)                     # physical background
    lab[20:40, 20:40] = 2.002                        # physical (smoke-like) block
    x[:, :, :8] = -9999                              # off-disk strip
    lab[:, :8] = 3.003                               # cluster living on fill
    x[1, 45:55, 45:55] = 900.0                       # non-physical BT
    lab[45:55, 45:55] = 4.004
    lab[30, 10:58] = 5.005                           # one-row stripe
    pairs = []
    for i in range(3):
        _tif(tmp_path / f"in{i}.tif", x, nodata=-9999)
        _tif(tmp_path / f"cl{i}.tif", lab)
        pairs.append([str(tmp_path / f"cl{i}.tif"), str(tmp_path / f"in{i}.tif")])
    cfg = dict(pairs=pairs, out_dir=str(tmp_path / "out"), min_pixels=50, edge_px=1,
               band_ranges={1: [-5, 150], 2: [150, 420]})
    cy = tmp_path / "c.yaml"
    cy.write_text(yaml.safe_dump(cfg))
    assert P.main([str(cy)]) == 0
    prop = yaml.safe_load(open(tmp_path / "out/invalid_clusters.proposed.yaml"))
    acc = set(prop["accept"]["joint_labels"])
    assert {3003, 4004, 5005} <= acc and not ({1001, 2002} & acc)
    a = yaml.safe_load(open(tmp_path / "out/invalid_clusters.accepted.yaml"))["invalid_clusters"]
    assert set(a["joint_labels"]) == acc
    from sit_fuse.train.sf_uq_utils import InvalidClusters
    ic = InvalidClusters.from_config({"invalid_clusters": {"from_uq_config": str(tmp_path / "out/invalid_clusters.accepted.yaml")}})
    assert 3003 in ic.joint
    (tmp_path / "out/invalid_clusters.accepted.yaml").write_text("invalid_clusters: {joint_labels: [3003]}\n")
    assert P.main([str(cy)]) == 0                    # user edit kept
    assert "3003]" in (tmp_path / "out/invalid_clusters.accepted.yaml").read_text()


def test_no_scenes_warns(tmp_path):
    cy = tmp_path / "c.yaml"
    cy.write_text(yaml.safe_dump(dict(pairs=[["nope.tif", "nope2.tif"]], out_dir=str(tmp_path / "o"))))
    assert P.main([str(cy)]) == 0
    assert not (tmp_path / "o/invalid_clusters.accepted.yaml").exists()
