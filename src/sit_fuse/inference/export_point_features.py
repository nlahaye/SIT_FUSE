"""
Continuous features at chosen pixels: what the encoder knows before the cluster head turns it into one label.

    python -m sit_fuse.inference.export_point_features -y model.yaml -c export.yaml

For every (scene t, row, col) in the listed tables the input window is built exactly as in prediction (same scaler, fill
rules and order) and passed through the trained encoder and cluster head. Nothing is trained; only a PCA is fitted. Saved per
unique pixel (parquet, join on t, row, col):

    emb_00..   principal components of the encoder output
    raww_00..  principal components of the scaled input window (what the encoder was given)
    head_00..  principal components of the cluster-head log probabilities (the soft version of the label)
    state_check, state_prob   most probable cluster and its probability
    child     with ``child_labels: true``: label of the trained child heads (sit_fuse.train.train_child_heads), numbered
              parent * number of children + child; parents without a head keep parent * number of children

``state_check`` is compared with the ``state`` column when the table has one, read from the rasters written earlier; the job
fails below ``min_agreement`` because the features would then not belong to those clusters.

Export config::

    scene_index_csv: ...             # columns t, path
    components: {emb: 32, raww: 32, head: 16}      # {} = labels only
    child_labels: false
    fit: {table: .../cube.parquet, scenes: 40, max_rows: 200000, seed: 0}
    min_agreement: 0.99
    batch_size: 20000
    outputs:                         # finished ones are skipped unless --force
      - {table: .../cube.parquet, out: .../cube_features.parquet}
    pca: .../export_pca.npz          # fitted once and reused, so all outputs share the same components
"""
if __name__ == '__main__':
    from sit_fuse.compute_resources import limit_env_from_argv
    limit_env_from_argv()

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from sit_fuse.datasets import scene_sampling as ss

KEY = ["t", "row", "col"]


def windows_at(arr, rows, cols, data_conf, scaler):
    """(scaled windows, mask of usable points) for centre pixels (rows, cols) of one raw scene array."""
    p = int(data_conf["pixel_padding"])
    scenes, _ = ss.preprocess_read(arr, data_conf["chan_dim"], data_conf["delete_chans"], data_conf["valid_min"],
                                   data_conf["valid_max"], data_conf["fill_value"],
                                   data_conf["transform_default"]["chans"], data_conf["transform_default"]["transform"])
    sc = scenes[0]
    bad = ss.bad_pixel_mask(sc)
    edge, min_valid = ss.edge_fill_conf(ss.sampling_conf(data_conf.get("sampling")))
    edge = edge and p > 0
    valid = ss.partial_center_mask(bad, p, min_valid) if edge else ss.valid_center_mask(bad, p)
    r, c = np.asarray(rows) - p, np.asarray(cols) - p
    ok = (r >= 0) & (c >= 0) & (r < valid.shape[0]) & (c < valid.shape[1])
    ok[ok] = valid[r[ok], c[ok]]
    win = np.array(ss.extract_windows(sc, r[ok], c[ok], p), dtype=np.float32)
    good = win != ss.FILL
    if data_conf["scale_data"] and len(win):
        ss.transform_in_chunks(scaler, win, sc.shape[2], 10 ** 6)
        if not good.all():
            win[~good] = ss.FILL
    if edge:
        ss.fill_windows(win, bad, r[ok], c[ok], p, sc.shape[2])
    return win, ok


@torch.no_grad()
def child_labels(heir, win, batch_size, device):
    """Child label per window from the full hierarchical model, as in generate_output."""
    out = [heir(torch.from_numpy(win[i:i + batch_size]).to(device), train=False)[1].reshape(-1).cpu().numpy()
           for i in range(0, len(win), batch_size)]
    return np.concatenate(out).astype(np.int32)


@torch.no_grad()
def forward_blocks(model, win, batch_size, device):
    """{emb, raww, head} arrays, most probable cluster and its probability; ``model`` = the cluster model (DBN_DC)."""
    E, H = [], []
    for i in range(0, len(win), batch_size):
        x = torch.from_numpy(win[i:i + batch_size]).to(device)
        e = model.pretrained_model(x)
        y = model.mlp_head(e)
        while isinstance(y, (list, tuple)):
            y = y[0]
        E.append(e.float().cpu().numpy())
        H.append(y.float().cpu().numpy())
    E, H = np.concatenate(E), np.concatenate(H)
    return dict(emb=E, raww=win, head=np.log(np.clip(H, 1e-6, None))), H.argmax(1), H.max(1)


class PCA:
    def __init__(self, mean, comp, evr):
        self.mean, self.comp, self.evr = mean, comp, evr

    @classmethod
    def fit(cls, X, k):
        X = np.asarray(X, np.float64)
        m = X.mean(0)
        w, v = np.linalg.eigh(np.cov(X - m, rowvar=False))
        o = np.argsort(w)[::-1][:k]
        w = np.clip(w, 0, None)
        return cls(m, v[:, o], w[o] / max(w.sum(), 1e-300))

    def transform(self, X):
        return ((X - self.mean) @ self.comp).astype(np.float32)


def _points(path):
    import pyarrow.parquet as pq
    cols = [c for c in KEY + ["state"] if c in pq.read_schema(path).names]
    d = pd.read_parquet(path, columns=cols)
    return d[(d["t"] >= 0) & (d["row"] >= 0)].drop_duplicates(KEY).reset_index(drop=True)


def run(yml, cfg, force=False, model=None):
    from joblib import load
    from sit_fuse.utils import get_read_func
    todo = []
    for o in cfg["outputs"]:
        if os.path.exists(o["out"]) and not force:
            print("exists:", o["out"])
        elif not os.path.exists(o["table"]):
            print("WARNING: table not found, skipping:", o["table"])
        else:
            todo.append(o)
    if not todo:
        return []
    data_conf = yml["data"]
    scaler = load(os.path.join(yml["output"]["out_dir"], "encoder_scaler.pkl")) if data_conf["scale_data"] else None
    if model is None:
        from sit_fuse.inference.generate_output import prep_model
        model = prep_model(yml)
    model.eval()
    heir = None
    if hasattr(model, "clust_tree"):                            # Heir_DC -> cluster model
        heir, model = model, model.pretrained_model
    if cfg.get("child_labels"):
        n = 0 if heir is None else sum(h is not None for h in heir.clust_tree.get("1", {}).values())
        if n == 0:
            raise SystemExit("child_labels: no trained child head found; run sit_fuse.train.train_child_heads with this "
                             "model config first (output.heir_model_dir)")
        print(f"{n} child heads")
    else:
        heir = None
    device = next(model.parameters()).device
    read = get_read_func(data_conf["reader_type"])
    paths = pd.read_csv(cfg["scene_index_csv"]).set_index("t")["path"]
    bs = int(cfg.get("batch_size", 20000))

    def scene_blocks(t, d):
        if t not in paths.index or not os.path.exists(paths[t]):
            return None
        win, ok = windows_at(read(paths[t], **data_conf["reader_kwargs"]), d["row"].to_numpy(), d["col"].to_numpy(),
                             data_conf, scaler)
        if not ok.any():
            return None
        kid = child_labels(heir, win, bs, device) if heir is not None else None
        return (ok,) + forward_blocks(model, win, bs, device) + (kid,)

    pca = {}
    if not cfg["components"]:
        pass
    elif os.path.exists(cfg["pca"]) and not force:
        z = np.load(cfg["pca"])
        pca = {k: PCA(z[k + "_mean"], z[k + "_comp"], z[k + "_evr"]) for k in cfg["components"]}
    else:
        f = cfg["fit"]
        d = _points(f["table"])
        rng = np.random.default_rng(int(f.get("seed", 0)))
        ts = np.sort(d["t"].unique())
        ts = ts[np.unique(np.linspace(0, len(ts) - 1, int(f.get("scenes", 40))).astype(int))]
        per = int(f.get("max_rows", 200000)) // len(ts)
        acc = {k: [] for k in cfg["components"]}
        for t in ts:
            g = d[d["t"] == t]
            r = scene_blocks(t, g.iloc[np.sort(rng.permutation(len(g))[:per])])
            if r is not None:
                for k in acc:
                    acc[k].append(r[1][k])
        if not all(acc.values()):
            raise SystemExit("no usable point in the fit table")
        pca = {k: PCA.fit(np.concatenate(v), int(cfg["components"][k])) for k, v in acc.items()}
        os.makedirs(os.path.dirname(cfg["pca"]) or ".", exist_ok=True)
        np.savez(cfg["pca"], **{f"{k}_{a}": getattr(p, a) for k, p in pca.items() for a in ("mean", "comp", "evr")})
    if pca:
        print("variance kept:", {k: round(float(p.evr.sum()), 3) for k, p in pca.items()})

    pts = [_points(o["table"]) for o in todo]
    allp = pd.concat([p[KEY] for p in pts]).drop_duplicates().sort_values(KEY).reset_index(drop=True)
    parts, lost = [], 0
    n_t = allp["t"].nunique()
    for i, (t, g) in enumerate(allp.groupby("t")):          # every scene is read once for all outputs
        r = scene_blocks(t, g)
        if r is None:
            lost += 1
            continue
        ok, B, lab, prob, kid = r
        x = np.concatenate([pca[k].transform(B[k]) for k in cfg["components"]] or [np.empty((len(lab), 0))], axis=1)
        names = [f"{k}_{j:02d}" for k in cfg["components"] for j in range(pca[k].comp.shape[1])]
        parts.append(pd.concat([g[ok].reset_index(drop=True), pd.DataFrame(x, columns=names)], axis=1)
                     .assign(state_check=lab.astype(np.int32), state_prob=prob.astype(np.float32),
                             **({} if kid is None else {"child": kid})))
        if i % 25 == 0:
            print(f"scene {i + 1}/{n_t}", flush=True)
    if lost:
        print(f"WARNING: {lost}/{n_t} scenes missing or without a usable point")
    if not parts:
        raise SystemExit("no usable point in any table")
    F = pd.concat(parts, ignore_index=True)
    for o, p in zip(todo, pts):
        d = p.merge(F, on=KEY, how="inner")
        info = dict(table=o["table"], n_points=len(p), n_features=len(d),
                    variance_kept={k: float(q.evr.sum()) for k, q in pca.items()})
        if "state" in d and (d["state"] >= 0).any():
            m = d["state"] >= 0
            info["agreement_with_rasters"] = float((d.loc[m, "state"] == d.loc[m, "state_check"]).mean())
        print(json.dumps(info))
        if info.get("agreement_with_rasters", 1.0) < float(cfg.get("min_agreement", 0.99)):
            raise SystemExit(f"{o['table']}: only {info['agreement_with_rasters']:.1%} of the points get the cluster in the "
                             "rasters; the config / checkpoint is not the one that wrote them")
        os.makedirs(os.path.dirname(o["out"]) or ".", exist_ok=True)
        d.drop(columns="state", errors="ignore").to_parquet(o["out"] + ".tmp", index=False, compression="zstd")
        os.replace(o["out"] + ".tmp", o["out"])
        with open(os.path.splitext(o["out"])[0] + ".json", "w") as f:
            json.dump(info, f, indent=1)
    return [o["out"] for o in todo]


def main(argv=None):
    from sit_fuse.utils import read_yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", required=True, help="model config used for training / inference")
    ap.add_argument("-c", "--config", required=True, help="export config")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    run(read_yaml(a.yaml), read_yaml(a.config), force=a.force)


if __name__ == "__main__":
    main()
