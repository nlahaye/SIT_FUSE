"""
Clay Segmentor for semantic segmentation tasks.

Attribution:
Decoder from Segformer: Simple and Efficient Design for Semantic Segmentation
with Transformers
Paper URL: https://arxiv.org/abs/2105.15203
"""

import re

import torch
from einops import rearrange, repeat
from torch import nn


class JEPASegmentEncoder(nn.Module):
    """
    Encoder class for segmentation tasks, incorporating a feature pyramid
    network (FPN).

    Attributes:
        feature_maps (list): Indices of layers to be used for generating
        feature maps.
    """

    def __init__(  # noqa: PLR0913
        self,
        vit_encoder, 
        feature_maps,
        patch_size = 3
    ):
        super().__init__()

        self.feature_maps = feature_maps
        self.vit_encoder = vit_encoder
        self.patch_size = patch_size   


        # Define Feature Pyramid Network (FPN) layers
        self.fpn1 = nn.Sequential(
            nn.ConvTranspose2d(self.vit_encoder.student_encoder.dim, self.vit_encoder.student_encoder.dim*8, kernel_size=2, stride=2),
            nn.BatchNorm2d(self.vit_encoder.student_encoder.dim*8),
            nn.GELU(),
            nn.ConvTranspose2d(self.vit_encoder.student_encoder.dim*8, self.vit_encoder.student_encoder.dim*4, kernel_size=2, stride=2),
        )

        self.fpn2 = nn.Sequential(
            nn.ConvTranspose2d(self.vit_encoder.student_encoder.dim, self.vit_encoder.student_encoder.dim*4, kernel_size=2, stride=2),
        )

        self.fpn3 = nn.Identity()

        self.fpn4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.fpn5 = nn.Identity()

        # Set device
        self.device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

    def forward(self, cube):
        """
        Forward pass of the SegmentEncoder.

        Args:
            datacube (dict): A dictionary containing the input datacube and
                meta information like time, latlon, gsd & wavelenths.

        Returns:
            list: A list of feature maps extracted from the datacube.
        """
        cube = torch.squeeze(cube)
        B, C, H, W = cube.shape

       
        # IJEPA.model.IJEPA_base (upstream I-JEPA) has no init_norm: its forward goes straight to patch_embed,
        # so use it only if the encoder defines one (forks with an input normalization)
        init_norm = getattr(self.vit_encoder, "init_norm", None)
        x = init_norm(cube) if init_norm is not None else cube
        #get the patch embeddings
        x = self.vit_encoder.patch_embed(x)
        b, n, e = x.shape
        #add the positional embeddings
        x = x + self.vit_encoder.pos_embedding
        #normalize the embeddings
        x = self.vit_encoder.post_emb_norm(x)

        features = []
        _, _cube = self.vit_encoder.student_encoder.forward(x, return_hiddens=True)
        _cube = _cube.layer_hiddens 

        for idx in range(len(_cube)):
            if idx in self.feature_maps:
                tmp_cube = rearrange(
                    _cube[idx], "B (H W) D -> B D H W", H=H // self.patch_size , W=W // self.patch_size    #division by patch size here
                )
                features.append(tmp_cube)
        # Apply FPN layers
        ops = [self.fpn1, self.fpn2, self.fpn3, self.fpn4, self.fpn5]
        for i in range(len(features)):
            features[i] = ops[i](features[i])

        return features


class JEPASegmentor(nn.Module):
    """
    Clay Segmentor class that combines the Encoder with FPN layers for semantic
    segmentation.

    Attributes:
        num_classes (int): Number of output classes for segmentation.
        feature_maps (list): Indices of layers to be used for generating feature maps.
    """

    def __init__(self, num_classes, feature_maps, vit_encoder, patch_size=3):
        super().__init__()
        self.patch_size = patch_size
        # Default values are for the clay mae base model.
        self.encoder = JEPASegmentEncoder(
            vit_encoder,
            feature_maps=feature_maps,
            patch_size = self.patch_size
        )
        self.upsamples = [nn.Upsample(scale_factor=2**i) for i in range(4)] + [
            nn.Upsample(scale_factor=4),
        ]

        # channels per FPN op: fpn1 4D, fpn2 4D, fpn3-5 D (was len(feature_maps) + 6, valid for 3 maps only)
        chan_mult = sum((4, 4, 1, 1, 1)[k] for k in range(len(feature_maps)))

        self.fusion = nn.Conv2d(self.encoder.vit_encoder.student_encoder.dim *chan_mult, self.encoder.vit_encoder.student_encoder.dim, kernel_size=1)
        self.seg_head = nn.Conv2d(self.encoder.vit_encoder.student_encoder.dim, num_classes, kernel_size=1)


    def forward(self, datacube):
        """
        Forward pass of the Segmentor.

        Args:
            datacube (dict): A dictionary containing the input datacube and
                meta information like time, latlon, gsd & wavelenths.

        Returns:
            torch.Tensor: The segmentation logits.
        """
        features = self.encoder(datacube)
        for i in range(len(features)):
            features[i] = self.upsamples[i](features[i])

        fused = torch.cat(features, dim=1)
        fused = self.fusion(fused)

        logits = self.seg_head(fused)
        return logits
