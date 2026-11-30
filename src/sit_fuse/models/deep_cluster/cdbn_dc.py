import numpy as np
import pytorch_lightning as pl
import torch.nn as nn
import torch.nn.functional as F
import torch

import math

from sit_fuse.models.encoders.dbn_pl import DBN_PL
from sit_fuse.losses.iid import IID_loss
from sit_fuse.models.deep_cluster.multi_prototypes import MultiPrototypes, OutputProjection, JEPA_Seg
from sit_fuse.models.deep_cluster.cdbn_segmentor import CDBNSegmentor

from torchmetrics.clustering import MutualInfoScore

import sys
import numpy as np


def fuse_features(segmentor, feats, hw, perturb=False):
    """
    FPN features -> fused embedding at the tile size hw.

    Same result as fusion(cat(upsample(f))) followed by a bilinear resize to hw (the previous order): the
    fusion is a 1x1 conv and the resize a per-channel weighted average (weights sum to 1), so they commute.
    Resizing each feature first keeps the fusion_dim-channel map at the tile size instead of 4x the tile
    size (16x less memory for 16x16 tiles). perturb adds N(0, 0.01) noise on the device (was float64 on the
    host, copied to the GPU).
    """
    out = []
    for i, f in enumerate(feats):
        if perturb:
            f = f + 0.01 * torch.randn_like(f)
        f = segmentor.upsamples[i](f)
        if tuple(f.shape[-2:]) != tuple(hw):
            f = F.interpolate(f, size=tuple(hw), mode="bilinear", align_corners=False)
        out.append(f)
    return segmentor.fusion(torch.cat(out, dim=1))


class CDBN_DC(pl.LightningModule):
    #take pretrained model path, number of classes, learning rate, weight decay, and drop path as input
    def __init__(self, pretrained_model, num_classes, lr=1e-3, weight_decay=0, drop_path=0.1, number_heads=1, fusion_dim=900):

        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.number_heads = number_heads

        #set parameters
        self.lr = lr
        self.weight_decay = weight_decay
        self.drop_path = drop_path

        #define model layers
        self.pretrained_model = pretrained_model

        feature_maps = [i for i in range(len(pretrained_model.n_filters)+ 1)]
        self.segmentor = CDBNSegmentor(num_classes, feature_maps, self.pretrained_model, fusion_dim=fusion_dim)
        self.mlp_head = self.segmentor.seg_head
  
        #self.average_pool = nn.AvgPool1d((self.pretrained_model.embed_dim), stride=1)
        #mlp head
       
        #self.mlp_head =  MultiPrototypes(self.pretrained_model.num_tokens, 800, 1)
        #self.mlp_head =  MultiPrototypes(self.pretrained_model.num_tokens*self.pretrained_model.embed_dim, self.num_classes, self.number_heads)
        #self.mlp_head = OutputProjection(self.pretrained_model.img_size, self.pretrained_model.patch_size, self.pretrained_model.embed_dim, self.num_classes)
        #self.mlp_head = MultiPrototypes(3072*16, 800, 1, single=True)  
        #self.mlp_head = JEPA_Seg(num_classes)
          


        #nn.Sequential(
        #    nn.LayerNorm(self.pretrained_model.num_tokens),
        #    nn.Linear(self.pretrained_model.num_tokens, num_classes),
        #)

        #define loss
        self.criterion = IID_loss #IIDLoss(1.0, sys.float_info.epsilon)  #IID_loss
        self.rng = np.random.default_rng(None)
 
    def forward(self, x):
        hw = (x.shape[-2], x.shape[-1])
        x = fuse_features(self.segmentor, self.segmentor.encoder(x), hw)
        return F.softmax(self.segmentor.seg_head(x), dim=1)
    
    def training_step(self, batch, batch_idx):
        y = batch
        hw = (y.shape[-2], y.shape[-1])
        feats = self.segmentor.encoder(y)
        y2 = fuse_features(self.segmentor, feats, hw, perturb=True)
        y = fuse_features(self.segmentor, feats, hw)
        del feats

        y = F.softmax(self.segmentor.seg_head(y), dim=1)
        y2 = F.softmax(self.segmentor.seg_head(y2), dim=1)

        y = torch.flatten(y.permute(0,2,3,1), start_dim=0, end_dim=2)
        y2 = torch.flatten(y2.permute(0,2,3,1), start_dim=0, end_dim=2)

        loss = 0
        for i in range(0, y.shape[0], 100):
            i2 = i + 100
            if i2 > y.shape[0]:
                i2 = y.shape[0]
            loss = loss + self.criterion(y[i:i2],y2[i:i2], lamb=1.0)[0] #calculate loss
        loss = loss / int(math.ceil(y.shape[0] / 100))
        self.log('train_loss', loss, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        y = batch
        hw = (y.shape[-2], y.shape[-1])
        feats = self.segmentor.encoder(y)
        y2 = fuse_features(self.segmentor, feats, hw, perturb=True)
        y = fuse_features(self.segmentor, feats, hw)
        del feats

        y = F.softmax(self.segmentor.seg_head(y), dim=1)
        y2 = F.softmax(self.segmentor.seg_head(y2), dim=1)

        y = torch.flatten(y.permute(0,2,3,1), start_dim=0, end_dim=2)
        y2 = torch.flatten(y2.permute(0,2,3,1), start_dim=0, end_dim=2)

        loss = 0
        for i in range(0, y.shape[0], 100):
            i2 = i + 100
            if i2 > y.shape[0]:
                i2 = y.shape[0]
            loss = loss + self.criterion(y[i:i2],y2[i:i2], lamb=1.0)[0] #calculate loss
        loss = loss / int(math.ceil(y.shape[0] / 100))
        self.log('val_loss', loss, sync_dist=True)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx):
        return self(batch)
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.lr,
            total_steps=self.trainer.estimated_stepping_batches,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

