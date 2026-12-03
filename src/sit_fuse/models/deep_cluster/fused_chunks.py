"""
Chunked tile-size FPN fusion for the transformer deep-cluster heads (MAE_DC, IJEPA_DC) and Heir_DC.

The FPN layer maps are resized to the tile size before the 1x1 fusion (fuse_features; the fusion and the bilinear
resize commute), and tiles are processed `chunk` at a time. With gradients each chunk is checkpointed (recomputed
in backward), so only the chunk inputs and the tile-size fused maps are kept; noise N(0, 0.01) is drawn on the
device and replayed exactly in the recomputation (checkpoint preserves the RNG state).

tile_probs / tile_probs_embed give the cluster-head probabilities softmax(seg_head(fused)), (B, K, H, W), i.e. what
CDBN_DC.forward returns. MAE_DC.forward and IJEPA_DC.forward return these (they used to return their input, so
parent labels taken from pretrained_model.forward were the argmax over the input bands).
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from sit_fuse.models.deep_cluster.cdbn_dc import fuse_features


def _tile_hw(x):
    return (int(x.shape[-2]), int(x.shape[-1]))


def _encode(segmentor, x):
    # the MAE / I-JEPA segment encoders squeeze their input, so a 1-tile chunk is run as two copies
    if x.shape[0] == 1:
        return [f[:1] for f in segmentor.encoder(torch.cat([x, x], dim=0))]
    return segmentor.encoder(x)


def _as_tiles(x):
    x = torch.squeeze(x)
    return x.unsqueeze(0) if x.ndim == 3 else x


def _fused_chunk(segmentor, x, perturb):
    return fuse_features(segmentor, _encode(segmentor, x), _tile_hw(x), perturb=perturb)


def _fused_pair_chunk(segmentor, x):
    feats = _encode(segmentor, x)
    hw = _tile_hw(x)
    y2 = fuse_features(segmentor, feats, hw, perturb=True)
    y = fuse_features(segmentor, feats, hw)
    return y, y2


def _use_ckpt(segmentor):
    return torch.is_grad_enabled() and any(p.requires_grad for p in segmentor.parameters())


def fused(segmentor, x, perturb=False, chunk=128):
    """Fused embedding (B, D, H, W) at the tile size, chunk tiles at a time."""
    x = _as_tiles(x)
    chunk = max(1, int(chunk))
    ck = _use_ckpt(segmentor)
    out = []
    for i in range(0, x.shape[0], chunk):
        xc = x[i:i + chunk]
        out.append(checkpoint(_fused_chunk, segmentor, xc, perturb, use_reentrant=False) if ck
                   else _fused_chunk(segmentor, xc, perturb))
    return torch.cat(out, dim=0)


def fused_pair(segmentor, x, chunk=128):
    """(clean, perturbed) fused embeddings from one encoder pass per chunk."""
    x = _as_tiles(x)
    chunk = max(1, int(chunk))
    ck = _use_ckpt(segmentor)
    ys, y2s = [], []
    for i in range(0, x.shape[0], chunk):
        xc = x[i:i + chunk]
        y, y2 = (checkpoint(_fused_pair_chunk, segmentor, xc, use_reentrant=False) if ck
                 else _fused_pair_chunk(segmentor, xc))
        ys.append(y); y2s.append(y2)
    return torch.cat(ys, dim=0), torch.cat(y2s, dim=0)


def tile_probs(segmentor, x, chunk=128):
    """Cluster-head probabilities (B, K, H, W) at the tile size."""
    return F.softmax(segmentor.seg_head(fused(segmentor, x, chunk=chunk)), dim=1)


def tile_probs_embed(segmentor, x, perturb=False, chunk=128):
    """(probabilities from the clean fused map, fused embedding (perturbed if requested)), one encoder pass."""
    if perturb:
        y, emb = fused_pair(segmentor, x, chunk=chunk)
    else:
        y = emb = fused(segmentor, x, chunk=chunk)
    return F.softmax(segmentor.seg_head(y), dim=1), emb
