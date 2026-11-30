"""GCN (pytorch-segmentation) with a corrected ResnetGCN layer4.

Upstream ResnetGCN.layer4 is BottleneckGCN(1024, 2048, ...) followed by BottleneckGCN(1024, 1024, ...) x5, so the
second block receives 2048 channels and fails ("weight of size [128, 1024, 7, 1] ... got 2048 channels"). The tail
is rebuilt as BottleneckGCN(2048, 2048, ...) x5, keeping the upstream structure (one block module repeated, as in
layer3). Drop-in replacement: `from sit_fuse.models.encoders.gcn_fixed import GCN`. Use it at every construction
site (pretraining, clustering, inference) so byol.ckpt state dicts match.
"""
import torch.nn as nn
from segmentation.models import gcn as _gcn


def _fix_layer4(backbone, kernel_size=7, out_channels_gcn=128):
    layer4 = getattr(backbone, "layer4", None)
    if layer4 is None or len(layer4) < 2 or not hasattr(layer4[0], "bn1x1"):
        return backbone
    out_ch = layer4[0].bn1x1.num_features                 # 2048 for resnet50/101
    if layer4[1].gcn.conv11.in_channels == out_ch:         # already consistent (fixed upstream)
        return backbone
    tail = _gcn.BottleneckGCN(out_ch, out_ch, kernel_size, out_channels_gcn)
    backbone.layer4 = nn.Sequential(layer4[0], *[tail] * (len(layer4) - 1))
    init = getattr(_gcn, "initialize_weights", None)
    if init is not None:
        init(tail)
    return backbone


def GCN(num_classes, in_channels=3, *args, **kwargs):
    model = _gcn.GCN(num_classes, in_channels, *args, **kwargs)
    if kwargs.get("use_resnet_gcn", False) and hasattr(model, "backbone"):
        _fix_layer4(model.backbone)
    return model


def load_gcn_state(model, ckpt_path):
    """Load byol.ckpt into a GCN. BYOL pretraining saves only model.backbone.state_dict() (BYOL_Learner wraps the
    backbone), so a backbone-only state dict goes into model.backbone; a full-model state dict goes into model.
    Both loads are strict."""
    import torch
    sd = torch.load(ckpt_path, map_location="cpu")
    if hasattr(model, "backbone") and not any(k.startswith("backbone.") for k in sd):
        return model.backbone.load_state_dict(sd)
    return model.load_state_dict(sd)
