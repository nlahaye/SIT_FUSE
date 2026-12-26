"""export_point_features: same windows as prediction, features joined to the right pixels, wrong checkpoint refused."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
zarr = pytest.importorskip("zarr")
pytest.importorskip("osgeo")
joblib = pytest.importorskip("joblib")

from sit_fuse.inference import export_point_features as ef  # noqa: E402

FILL = -999999.0


class Fake(torch.nn.Module):
    """Encoder + cluster head with the two attributes of DBN_DC the export uses."""

    def __init__(self, n_in, k=7):
        super().__init__()
        torch.manual_seed(0)
        self.pretrained_model = torch.nn.Sequential(torch.nn.Linear(n_in, 20), torch.nn.Sigmoid())
        self.mlp_head = torch.nn.Sequential(torch.nn.Linear(20, k), torch.nn.Softmax(dim=1))
        self.mlp_head[0].weight.data *= 20


@pytest.fixture(scope="module", params=[{}, {"edge_fill": True}])
def setup(tmp_path_factory, request):
    from sklearn.preprocessing import StandardScaler
    tmp = tmp_path_factory.mktemp("e")
    rng = np.random.default_rng(0)
    paths = []
    for t in range(3):
        a = rng.normal(size=(4, 25, 30)).astype(np.float32) * np.array([1, 5, 300, 2])[:, None, None]
        a[:, 8:12, 5:15] = FILL
        z = zarr.open_array(str(tmp / f"s{t}.zarr"), mode="w", shape=a.shape, chunks=a.shape, dtype="f4")
        z[...] = a
        paths.append(str(tmp / f"s{t}.zarr"))
    joblib.dump(StandardScaler().fit(np.concatenate([zarr.open(p)[:].reshape(4, -1).T for p in paths])[:300]),
                tmp / "encoder_scaler.pkl")
    data = dict(tile=False, pixel_padding=1, number_channels=4, reader_type="zarr_to_numpy", reader_kwargs={"none": "none"},
                fill_value=FILL, chan_dim=0, valid_min=-8000.0, valid_max=1e8, delete_chans=[], scale_data=True,
                subset_count=1, transform_default=dict(chans=[], transform=[]), sampling=dict(request.param))
    yml = dict(data=data, output=dict(out_dir=str(tmp)), scaler=dict(name="standard"),
               encoder=dict(tune_scaler=False))
    pd.DataFrame(dict(t=range(3), path=paths)).to_csv(tmp / "idx.csv", index=False)
    return tmp, yml, paths


def test_same_windows_as_prediction(setup):
    from sit_fuse.datasets.dataset_utils import get_prediction_dataset
    tmp, yml, paths = setup
    res = get_prediction_dataset(yml, paths[1])
    ds = res[0] if isinstance(res, (tuple, list)) else res
    want, tg = np.asarray(ds.data_full), np.asarray(ds.targets_full)
    rc = tg[:, -2:].astype(int)
    from sit_fuse.utils import get_read_func
    arr = get_read_func("zarr_to_numpy")(paths[1], none="none")
    off = 1 - rc[:, 0].min()                                      # targets count either pixels or window centres
    win, ok = ef.windows_at(arr, rc[:, 0] + off, rc[:, 1] + off, yml["data"], joblib.load(tmp / "encoder_scaler.pkl"))
    assert ok.all() and np.allclose(win, want.reshape(len(want), -1), atol=1e-5)


def test_run(setup, tmp_path):
    tmp, yml, paths = setup
    m = Fake(36)
    rr, cc = np.meshgrid(np.arange(25), np.arange(30), indexing="ij")
    d = pd.concat([pd.DataFrame(dict(t=t, row=rr.ravel(), col=cc.ravel())) for t in range(4)], ignore_index=True)
    d.loc[0, ["t", "row", "col"]] = -1                            # no scene
    d["state"] = -1
    d = pd.concat([d, d.iloc[:50]]).sample(frac=1, random_state=0)
    d.to_parquet(tmp_path / "a.parquet")
    cfg = dict(scene_index_csv=str(tmp / "idx.csv"), components=dict(emb=5, raww=6, head=3), batch_size=64,
               fit=dict(table=str(tmp_path / "a.parquet"), scenes=3, max_rows=900), pca=str(tmp_path / "pca.npz"),
               outputs=[dict(table=str(tmp_path / "a.parquet"), out=str(tmp_path / "a_f.parquet")),
                        dict(table=str(tmp_path / "none.parquet"), out=str(tmp_path / "none_f.parquet"))])
    assert ef.run(yml, cfg, model=m) == [str(tmp_path / "a_f.parquet")]
    f = pd.read_parquet(tmp_path / "a_f.parquet")
    assert not f.duplicated(["t", "row", "col"]).any() and set(f["t"]) == {0, 1, 2}
    assert not ((f["row"].between(8, 11)) & (f["col"].between(5, 14))).any()
    # one pixel by hand: scaled 3 x 3 window -> encoder -> PCA
    q = f[(f["t"] == 2) & (f["row"] == 20) & (f["col"] == 7)].iloc[0]
    arr = zarr.open(paths[2])[:]
    sc = joblib.load(tmp / "encoder_scaler.pkl")
    w = sc.transform(np.moveaxis(arr[:, 19:22, 6:9], 0, -1).reshape(-1, 4)).astype(np.float32)
    z = np.load(tmp_path / "pca.npz")
    order = [w.ravel(), w.T.ravel()]                              # pixel-major or channel-major
    pc = [(o - z["raww_mean"]) @ z["raww_comp"] for o in order]
    j = int(np.argmin([np.abs(p[0] - q["raww_00"]) for p in pc]))
    assert np.allclose(pc[j], q[[f"raww_{i:02d}" for i in range(6)]].to_numpy(float), atol=1e-4)
    with torch.no_grad():
        e = m.pretrained_model(torch.from_numpy(order[j])[None])
        assert int(m.mlp_head(e).argmax()) == q["state_check"]
    assert np.allclose((e.numpy()[0] - z["emb_mean"]) @ z["emb_comp"],
                       q[[f"emb_{i:02d}" for i in range(5)]].to_numpy(float), atol=1e-4)
    assert ef.run(yml, cfg, model=m) == []                        # finished
    # the labels of this model pass, those of another one do not
    g = f[["t", "row", "col"]].assign(state=f["state_check"])
    g.to_parquet(tmp_path / "b.parquet")
    cfg["outputs"] = [dict(table=str(tmp_path / "b.parquet"), out=str(tmp_path / "b_f.parquet"))]
    assert ef.run(yml, cfg, model=m)
    g.assign(state=(g["state"] + 1) % 7).to_parquet(tmp_path / "c.parquet")
    cfg["outputs"] = [dict(table=str(tmp_path / "c.parquet"), out=str(tmp_path / "c_f.parquet"))]
    with pytest.raises(SystemExit):
        ef.run(yml, cfg, model=m)
    assert not (tmp_path / "c_f.parquet").exists()


def test_child_labels_from_trained_heads(tmp_path):
    """Real small DBN + cluster head -> train_child_heads -> export: child labels equal full-model inference."""
    pl = pytest.importorskip("pytorch_lightning")
    DBN = pytest.importorskip("learnergy.models.deep").DBN
    from sit_fuse.inference.generate_output import prep_model
    from sit_fuse.models.deep_cluster.dbn_dc import DBN_DC
    from sit_fuse.train import train_child_heads as tch
    from sklearn.preprocessing import StandardScaler
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    paths, W = [], []
    for t in range(2):
        a = np.kron(rng.normal(size=(4, 8, 8)), np.ones((1, 8, 8))).astype(np.float32)
        a += 0.2 * rng.normal(size=a.shape).astype(np.float32)
        z = zarr.open_array(str(tmp_path / f"s{t}.zarr"), mode="w", shape=a.shape, chunks=a.shape, dtype="f4")
        z[...] = a
        paths.append(str(tmp_path / f"s{t}.zarr"))
        W.append(a)
    joblib.dump(StandardScaler().fit(np.concatenate([a.reshape(4, -1).T for a in W])), tmp_path / "encoder_scaler.pkl")
    arch = dict(model_type=["gaussian_selu"], dbn_arch=[16], gibbs_steps=[1], temp=[1.0], normalize_learnergy=[False],
                batch_normalize=[False])
    yml = dict(
        data=dict(tile=False, pixel_padding=1, number_channels=4, reader_type="zarr_to_numpy", reader_kwargs={"none": "none"},
                  fill_value=FILL, chan_dim=0, valid_min=-8000.0, valid_max=1e8, delete_chans=[], scale_data=True,
                  subset_count=1, val_percent=0.1, num_loader_workers=0, transform_default=dict(chans=[], transform=[]),
                  sampling=dict(seed=0, n_jobs=1), files_train=paths, files_test=[]),
        seed=0, scaler=dict(name="standard"), logger=dict(use_wandb=True, log_model=False, log_out_dir="wandb_dbn", project="t"),
        output=dict(out_dir=str(tmp_path), heir_model_dir="full_model_heir_test", generate_intermediate_output=True),
        dbn=arch, encoder_type="dbn", compute=dict(use_gpu=False),
        encoder=dict(tiled=False, tune_scaler=False, subset_training=100000,
                     training=dict(learning_rate=[1e-4], momentum=[.9], weight_decay=[1e-4], nesterov_accel=[True],
                                   gradient_clip_val=0.1, accelerator="cpu", devices=1, use_gpu=False, batch_size=128,
                                   stratify_data=None)),
        cluster=dict(num_classes=4, gauss_noise_stdev=[.01], **{"lambda": 1.0}, training=dict(learning_rate=1e-3),
                     heir=dict(tiers=1, gauss_noise_stdev=[.01], num_classes=3, **{"lambda": 1.0},
                               training=dict(accelerator="cpu", devices=1, precision="32-true", gradient_clip_val=0.1,
                                             min_samples=100, learning_rate=1e-3, batch_size=200, epochs=2, logger="none",
                                             progress_bar=False))))
    enc = DBN(model=("gaussian_selu",), n_visible=36, n_hidden=(16,), steps=(1,), learning_rate=(1e-4,), momentum=(.9,),
              decay=(1e-4,), temperature=(1.0,), use_gpu=False)
    dc = DBN_DC(enc, 4)
    for f in ("encoder", "full_model"):
        (tmp_path / "wandb_dbn" / f).mkdir(parents=True)
    torch.save(enc.state_dict(), tmp_path / "wandb_dbn" / "encoder" / "dbn.ckpt")
    tr = pl.Trainer(max_epochs=0, logger=False, enable_checkpointing=False, accelerator="cpu", enable_progress_bar=False)
    tr.strategy.connect(dc)
    tr.save_checkpoint(tmp_path / "wandb_dbn" / "full_model" / "deep_cluster.ckpt")

    rr, cc = (v.ravel() for v in np.meshgrid(np.arange(64), np.arange(64), indexing="ij"))
    pd.concat([pd.DataFrame(dict(t=t, row=rr, col=cc)) for t in range(2)]).to_parquet(tmp_path / "p.parquet")
    pd.DataFrame(dict(t=range(2), path=paths)).to_csv(tmp_path / "idx.csv", index=False)
    cfg = dict(scene_index_csv=str(tmp_path / "idx.csv"), components={}, child_labels=True,
               outputs=[dict(table=str(tmp_path / "p.parquet"), out=str(tmp_path / "child.parquet"))])
    with pytest.raises(SystemExit, match="no trained child head"):
        ef.run(yml, cfg)
    rows = tch.run(yml)
    assert sum(r["status"] == "trained" for r in rows) >= 2
    assert (tmp_path / "wandb_dbn" / "full_model_heir_test" / "child_heads_manifest.json").exists()
    ef.run(yml, cfg)
    f = pd.read_parquet(tmp_path / "child.parquet")
    assert set(f) == {"t", "row", "col", "state_check", "state_prob", "child"}
    assert (f["child"] // 3 == f["state_check"]).all() and f["child"].nunique() > f["state_check"].nunique()
    from sit_fuse.datasets.dataset_utils import get_prediction_dataset
    ds = get_prediction_dataset(yml, paths[1])[0]
    m = prep_model(yml).eval()
    with torch.no_grad():
        y = m(torch.from_numpy(np.asarray(ds.data_full, dtype=np.float32)), train=False)[1][:, 0].numpy()
    g = f[f["t"] == 1].sort_values(["row", "col"])
    tg = np.asarray(ds.targets_full)[:, -2:]
    o = np.lexsort((tg[:, 1], tg[:, 0]))
    assert len(g) == len(y) and (g["child"].to_numpy() == y[o]).all()
