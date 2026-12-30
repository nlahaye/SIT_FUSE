"""
Deep-cluster parent model on a Prithvi-EO-2.0 or DOFA encoder (encoder_type: eofm).

EOFM blocks -> 1x1 conv + GroupNorm + GELU per tapped block -> resize to the tile -> 1x1 fusion -> cluster head,
trained with the same label-free IID loss as the other SIT-FUSE encoders. eofm.mode frozen trains the decoder and
head only; lora also trains the low-rank attention updates.

The multi-level decoder is adapted from the SegFormer-like Prithvi decoder of Ruoyan Gong (Lehigh University),
https://github.com/ryG02/Prithvi_SIT-FUSE, reduced to the fusion order of fuse_features so that Heir_DC, the child
heads and the head export run it like the MAE and I-JEPA encoders.
"""
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from sit_fuse.losses.iid import IID_loss_chunked
from sit_fuse.models.deep_cluster.cdbn_dc import fuse_features
from sit_fuse.models.deep_cluster.fused_chunks import fused, tile_probs
from sit_fuse.models.encoders.eofm_encoder import EOFMEncoder


class EOFMFeatures(nn.Module):
    """EOFM token grids projected to decoder_dim channels, one map per tapped block."""

    def __init__(self, cfg, in_chans):
        super().__init__()
        self.vit = EOFMEncoder(cfg, in_chans)
        dim = int(cfg.get("decoder_dim") or 256)
        self.out_channels = dim
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(self.vit.dim, dim, 1, bias=False),
                                                 nn.GroupNorm(32 if dim % 32 == 0 else 1, dim), nn.GELU())
                                   for _ in self.vit.taps])

    def forward(self, x):
        return [p(f) for p, f in zip(self.proj, self.vit(x))]


class EOFMSegmentor(nn.Module):
    def __init__(self, num_classes, cfg, in_chans):
        super().__init__()
        self.encoder = EOFMFeatures(cfg, in_chans)
        n, width = len(self.encoder.proj), int(cfg.get("fusion_dim") or 256)
        self.upsamples = nn.ModuleList([nn.Identity() for _ in range(n)])      # fuse_features resizes to the tile
        self.fusion = nn.Conv2d(n * self.encoder.out_channels, width, 1)
        self.seg_head = nn.Conv2d(width, num_classes, 1)

    def forward(self, x):
        return self.seg_head(fuse_features(self, self.encoder(x), tuple(x.shape[-2:])))


class EOFM_DC(pl.LightningModule):
    """eofm: the model config's eofm section; in_chans: data channels after delete_chans. Pretrained weights are read
    by load_pretrained() before training; saved checkpoints hold the whole model and do not need the file."""

    def __init__(self, eofm, in_chans, num_classes, lr=1e-4, weight_decay=0.05):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes, self.lr, self.weight_decay = num_classes, lr, weight_decay
        self.segmentor = EOFMSegmentor(num_classes, eofm, in_chans)
        self.tile_chunk = int(eofm.get("tile_chunk") or 64)

    @property
    def pretrained_model(self):
        return self.segmentor.encoder.vit

    @property
    def mlp_head(self):
        return self.segmentor.seg_head

    def load_pretrained(self):
        cfg = self.hparams["eofm"]
        if cfg.get("pretrained", True):
            self.pretrained_model.load_pretrained(cfg["weights"])
        else:
            print("eofm: pretrained is false, random initialisation kept")
        return self

    def forward(self, x):
        """Cluster-head probabilities (B, num_classes, H, W) at the tile size."""
        return tile_probs(self.segmentor, x, chunk=self.tile_chunk)

    def fused(self, x, perturb=False):
        return fused(self.segmentor, x, perturb=perturb, chunk=self.tile_chunk)

    def _pair_probs(self, x):
        # one encoder pass for the clean and the perturbed view; its maps are small (n x n tokens), so unlike the
        # MAE FPN no recomputation in the backward pass is needed
        feats, hw = self.segmentor.encoder(x), tuple(x.shape[-2:])
        return [F.softmax(self.segmentor.seg_head(fuse_features(self.segmentor, feats, hw, perturb=p)), dim=1)
                .permute(0, 2, 3, 1).flatten(0, 2) for p in (False, True)]

    def _step(self, batch, name):
        y, y2 = self._pair_probs(batch)
        loss = IID_loss_chunked(y, y2, chunk=100, lamb=1.0)
        self.log(name, loss, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train_loss")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val_loss")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return self(batch)

    def configure_optimizers(self):
        opt = torch.optim.AdamW([p for p in self.parameters() if p.requires_grad], lr=self.lr,
                                weight_decay=self.weight_decay)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr,
                                                  total_steps=self.trainer.estimated_stepping_batches)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}
