# -*- coding: utf-8 -*-
"""Mask2Former for semantic segmentation: pixel decoder + query transformer + semantic logits head.

Reference:
    Cheng B., Misra I., Schwing A. G., Kirillov A., Girdhar R., 2022.
    Masked-attention Mask Transformer for Universal Image Segmentation.

Key points of the structure (a simplified version for training with per-pixel losses):
    1. CNNBackbone: a ResNet-18-style four-stage CNN that outputs features at the four scales 1/4, 1/8, 1/16, 1/32;
    2. PixelDecoder: FPN-style top-down fusion that outputs a pixel embedding at 1/4 resolution;
    3. Mask2FormerHead: learnable queries are updated by several Transformer decoder layers (self-attention +
       cross-attention to the pixel embedding), and then produce two semantic outputs that are added:
         - convolutional segmentation head: the queries first refine the pixel features by residual cross-attention,
           then convolutions output the class logits;
         - query branch: class scores and mask scores are combined and aggregated by logsumexp over the query
           dimension, with weight 0.1.
    Differences from the original Mask2Former: the backbone and pixel decoder are a lightweight CNN/FPN
    (not Swin + MSDeformAttn), cross-attention is plain global attention (not masked attention, no multi-scale
    round-robin), and no Hungarian matching or set loss is used; instead, semantic logits are output directly and
    trained with a conventional segmentation loss.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "mask2former", T variant by default). The CS redundancy constraint version,
    forward_mask2former in cor_core/models/backbone_cor_forward.py, calls backbone.stem and layer1 ~ layer4 in turn,
    computes channel/spatial redundancy on these 5 outputs (Dropout2d is applied after layer4), and then feeds
    layer1 ~ layer4 into pixel_decoder; this file only provides the original network structure.

Input / output:
    Input  x:   [B, in_features, H, W]; H and W should preferably be divisible by 32
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class ConvBNReLU(nn.Module):
    """
    Conv2d(bias=False) + BatchNorm + ReLU.

    Args:
        in_ch / out_ch: number of input/output channels
        kernel_size:    kernel size
        stride:         stride
        padding:        padding

    Shape: [B, in_ch, H, W] -> [B, out_ch, H', W'] (size unchanged with the default 3x3, stride 1)
    """
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """See the class description."""
        return self.block(x)


class ResBlock(nn.Module):
    """
    Residual block (same as ResNet BasicBlock): two 3x3 convolutions + shortcut; when the size or number of channels
    changes, the shortcut uses a 1x1 convolution for alignment.

    Args:
        in_ch:  number of input channels
        out_ch: number of output channels
        stride: stride of the first convolution

    Shape: [B, in_ch, H, W] -> [B, out_ch, H/stride, W/stride]
    """
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.down = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, in_ch, H, W] -> [B, out_ch, H/stride, W/stride]"""
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + self.down(x)
        return self.relu(out)


class CNNBackbone(nn.Module):
    """Four-scale CNN backbone that outputs features at 1/4, 1/8, 1/16 and 1/32.

    Args:
        in_ch: number of input channels
        base:  number of channels b of the first stage (stages have b, 2b, 4b, 8b)

    stem / layer1 ~ layer4 are exposed as separate attributes so that the redundancy-constraint forward pass can call them stage by stage.
    """

    def __init__(self, in_ch: int = 3, base: int = 64):
        super().__init__()
        # stem: 7x7 stride-2 convolution + 3x3 stride-2 max pooling, 4x downsampling in total
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 7, 2, 3, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )
        self.layer1 = nn.Sequential(ResBlock(base, base), ResBlock(base, base))
        self.layer2 = nn.Sequential(ResBlock(base, base * 2, 2), ResBlock(base * 2, base * 2))
        self.layer3 = nn.Sequential(ResBlock(base * 2, base * 4, 2), ResBlock(base * 4, base * 4))
        self.layer4 = nn.Sequential(ResBlock(base * 4, base * 8, 2), ResBlock(base * 8, base * 8))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Args:
            x: [B, in_ch, H, W]
        Returns:
            [c1, c2, c3, c4], with shapes [B, b, H/4, W/4], [B, 2b, H/8, W/8],
            [B, 4b, H/16, W/16], [B, 8b, H/32, W/32] respectively
        """
        x = self.stem(x)        # -> [B, b, H/4, W/4]
        c1 = self.layer1(x)     # -> [B, b, H/4, W/4]
        c2 = self.layer2(c1)    # -> [B, 2b, H/8, W/8]
        c3 = self.layer3(c2)    # -> [B, 4b, H/16, W/16]
        c4 = self.layer4(c3)    # -> [B, 8b, H/32, W/32]
        return [c1, c2, c3, c4]


class PixelDecoder(nn.Module):
    """
    FPN-style pixel decoder: lateral 1x1 convolutions bring each scale to hidden_dim, top-down upsampling and
    addition level by level, and finally a 3x3 convolution outputs the pixel embedding at the highest resolution (1/4).

    Args:
        in_channels: (c1, c2, c3, c4) number of input channels of the four scales
        hidden_dim:  number of output channels D

    Shape: four-scale features -> [B, D, H/4, W/4] (same resolution as c1)
    """
    def __init__(self, in_channels: Tuple[int, int, int, int], hidden_dim: int = 256):
        super().__init__()
        c1, c2, c3, c4 = in_channels
        self.lateral4 = nn.Conv2d(c4, hidden_dim, 1)
        self.lateral3 = nn.Conv2d(c3, hidden_dim, 1)
        self.lateral2 = nn.Conv2d(c2, hidden_dim, 1)
        self.lateral1 = nn.Conv2d(c1, hidden_dim, 1)
        self.output_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: [c1, c2, c3, c4] (1/4 ~ 1/32 resolution)
        Returns:
            pixel embedding [B, D, H/4, W/4]
        """
        c1, c2, c3, c4 = features
        p4 = self.lateral4(c4)      # [B, D, H/32, W/32]
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)  # [B, D, H/16, W/16]
        p2 = self.lateral2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False)  # [B, D, H/8, W/8]
        p1 = self.lateral1(c1) + F.interpolate(p2, size=c1.shape[2:], mode="bilinear", align_corners=False)  # [B, D, H/4, W/4]
        return self.output_conv(p1)


class TransformerDecoderLayer(nn.Module):
    """
    Pre-LN Transformer decoder layer: query self-attention -> cross-attention to the pixel memory -> MLP,
    with a residual connection at every step.

    Args:
        hidden_dim: dimension D
        num_heads:  number of attention heads
        mlp_ratio:  MLP expansion ratio
        dropout:    dropout probability

    Shape: query [B, Q, D], memory [B, L, D] -> [B, Q, D]
    """
    def __init__(self, hidden_dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        mlp_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query:  [B, Q, D]
            memory: flattened pixel features [B, L, D], L = h*w
        Returns:
            updated query [B, Q, D]
        """
        q = self.norm1(query)
        query = query + self.self_attn(q, q, q)[0]
        q = self.norm2(query)
        query = query + self.cross_attn(q, memory, memory)[0]
        query = query + self.mlp(self.norm3(query))
        return query


class QueryFeatureRefiner(nn.Module):
    """Residual refinement of the pixel features by query cross-attention.

    1. The queries cross-attend to the pixel memory to obtain a context vector for each query;
    2. the similarity between each query and each pixel is computed and softmax-normalized over the query dimension,
       giving "the weight with which each pixel belongs to each query";
    3. the projected query contexts are distributed back to the pixels according to these weights and added as a
       residual to the (LayerNorm-ed) pixel features.

    Args:
        hidden_dim: dimension D
        num_heads:  number of attention heads

    Shape: pixel_embed [B, D, h, w], query [B, Q, D] -> [B, D, h, w]
    """

    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_p = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, pixel_embed: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """See the class description."""
        b, c, h, w = pixel_embed.shape
        memory = pixel_embed.flatten(2).transpose(1, 2)         # -> [B, L, D], L = h*w
        memory = self.norm_p(memory)
        q = self.norm_q(query)                                  # [B, Q, D]
        attn_out, _ = self.cross_attn(q, memory, memory)        # [B, Q, D]
        # Similarity [B, Q, L], normalized over the query dimension (dim=1)
        attn_map = torch.softmax(torch.einsum("bqc,blc->bql", q, memory) / (c ** 0.5), dim=1)
        delta = torch.einsum("bql,bqc->blc", attn_map, self.proj(attn_out))  # -> [B, L, D]
        refined = (memory + delta).transpose(1, 2).reshape(b, c, h, w)       # -> [B, D, h, w]
        return refined


class Mask2FormerHead(nn.Module):
    """
    Query decoding and semantic logits head.

    Args:
        hidden_dim:         dimension D
        num_classes:        number of classes K
        num_queries:        number of queries Q
        num_decoder_layers: number of Transformer decoder layers
        num_heads:          number of attention heads
        dropout:            dropout in the decoder

    Shape: pixel_embed [B, D, h, w] -> semantic logits [B, K, h, w]
    """
    def __init__(
        self,
        hidden_dim: int,
        num_classes: int,
        num_queries: int = 20,
        num_decoder_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.num_classes = num_classes
        # query_feat is the initial query content and query_embed the query positional embedding; their sum is the initial query
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.query_feat = nn.Embedding(num_queries, hidden_dim)
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(hidden_dim, num_heads, dropout=dropout)
            for _ in range(num_decoder_layers)
        ])
        # Class classifier: K classes + 1 "no object" class
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        # Mask embedding MLP: its dot product with the pixel embedding gives the mask logits of each query
        self.mask_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.refiner = QueryFeatureRefiner(hidden_dim, num_heads)
        self.seg_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, num_classes, 1),
        )
        nn.init.normal_(self.query_embed.weight, std=0.02)
        nn.init.normal_(self.query_feat.weight, std=0.02)
        nn.init.normal_(self.class_embed.weight, std=0.01)
        nn.init.constant_(self.class_embed.bias, 0.0)

    def forward(self, pixel_embed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_embed: pixel embedding [B, D, h, w]
        Returns:
            semantic logits [B, K, h, w] = convolutional segmentation head output + 0.1 * query branch output
        """
        b, c, h, w = pixel_embed.shape
        memory = pixel_embed.flatten(2).transpose(1, 2)        # -> [B, L, D]
        query = self.query_feat.weight.unsqueeze(0).expand(b, -1, -1) + self.query_embed.weight.unsqueeze(0)  # [B, Q, D]
        for layer in self.decoder_layers:
            query = layer(query, memory)                       # [B, Q, D]

        # Branch 1: the queries refine the pixel features, then convolutions produce the output
        refined = self.refiner(pixel_embed, query)             # [B, D, h, w]
        sem_logits = self.seg_head(refined)                    # -> [B, K, h, w]

        # Branch 2: class logits [B, Q, K+1] and mask logits [B, Q, h, w] are added (dropping the "no object" class),
        # and aggregated by logsumexp over the query dimension: [B, Q, K, h, w] -> [B, K, h, w]
        class_logits = self.class_embed(query)
        mask_logits = torch.einsum("bqc,bchw->bqhw", self.mask_embed(query), pixel_embed)
        query_logits = torch.logsumexp(
            mask_logits.unsqueeze(2) + class_logits[..., :-1].unsqueeze(-1).unsqueeze(-1),
            dim=1,
        )
        return sem_logits + 0.1 * query_logits


# Preset variants: T and S differ only in the number of queries and decoder layers
MASK2FORMER_VARIANTS = {
    "T": {
        "base": 64,
        "hidden_dim": 256,
        "num_queries": 20,
        "num_decoder_layers": 6,
        "num_heads": 8,
    },
    "S": {
        "base": 64,
        "hidden_dim": 256,
        "num_queries": 40,
        "num_decoder_layers": 9,
        "num_heads": 8,
    },
}


class Mask2Former(nn.Module):
    """
    Mask2Former semantic segmentation main network.

    Args:
        in_features:        number of input image channels
        out_features:       number of output classes K
        base:               number of channels of the first backbone stage
        hidden_dim:         pixel embedding and query dimension D
        num_queries:        number of queries
        num_decoder_layers: number of Transformer decoder layers
        num_heads:          number of attention heads
        dropout:            dropout in the decoder
    """
    def __init__(
        self,
        in_features: int = 3,
        out_features: int = 2,
        base: int = 64,
        hidden_dim: int = 256,
        num_queries: int = 20,
        num_decoder_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.backbone = CNNBackbone(in_features, base)
        in_channels = (base, base * 2, base * 4, base * 8)
        self.pixel_decoder = PixelDecoder(in_channels, hidden_dim)
        self.head = Mask2FormerHead(
            hidden_dim=hidden_dim,
            num_classes=out_features,
            num_queries=num_queries,
            num_decoder_layers=num_decoder_layers,
            num_heads=num_heads,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input image [B, in_features, H, W]
        Returns:
            segmentation logits [B, out_features, H, W]
        """
        input_size = x.shape[2:]
        features = self.backbone(x)                 # four-scale features, 1/4 ~ 1/32
        pixel_embed = self.pixel_decoder(features)  # -> [B, D, H/4, W/4]
        sem_logits = self.head(pixel_embed)         # -> [B, K, H/4, W/4]
        if sem_logits.shape[2:] != input_size:
            sem_logits = F.interpolate(sem_logits, size=input_size, mode="bilinear", align_corners=False)  # -> [B, K, H, W]
        return sem_logits


class Model(Mask2Former):
    """Unified entry point for the training framework; the variant is selected by variant='T'|'S'.

    Args:
        in_features:  number of input channels
        out_features: number of output classes
        variant:      variant key (case-insensitive), see MASK2FORMER_VARIANTS
        **kwargs:     keys with the same names as the variant presets (base, hidden_dim, etc.) override the presets; the rest (e.g. dropout) are passed through to Mask2Former
    """

    def __init__(self, in_features=3, out_features=2, variant="T", **kwargs):
        variant_key = str(variant).upper()
        if variant_key not in MASK2FORMER_VARIANTS:
            raise ValueError(
                f"Unsupported Mask2Former variant: {variant}, available: {', '.join(MASK2FORMER_VARIANTS.keys())}"
            )
        arch = dict(MASK2FORMER_VARIANTS[variant_key])
        for key in list(arch.keys()):
            if key in kwargs:
                arch[key] = kwargs.pop(key)
        arch.update(kwargs)
        super().__init__(in_features=in_features, out_features=out_features, **arch)
