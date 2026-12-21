"""
TransUNet: U-shaped segmentation network with a hybrid CNN + Transformer encoder (simplified implementation).

Reference:
    Chen J., Lu Y., Yu Q., Luo X., Adeli E., Wang Y., Lu L., Yuille A. L., Zhou Y., 2021.
    TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation.

Key points of the structure (unlike the R50-ViT of the original paper, this is a lightweight version):
    1. CNN encoder: 7x7 stride-2 convolution stem + 4 ResNet-style stages built from BasicBlocks
       (channels F, 2F, 4F, 8F, F = features), 16x downsampling in total;
    2. Transformer bottleneck: a 1x1 convolution projects the 1/16 feature map to transformer_dim, which is flattened
       into a token sequence, added to a learnable positional embedding, passed through transformer_layers Pre-LN
       Transformer Blocks, and restored to a feature map;
    3. Decoder: 4 transposed-convolution upsamplings, each concatenated with the corresponding CNN encoder feature
       (skip connection) and followed by convolution.
    patch_size does not correspond to an actual patch partition; it is only used to compute the positional-embedding
    length (img_size // patch_size)^2 and should match the 16x downsampling of the CNN; when the inference resolution
    differs, the positional embedding is interpolated by _resize_pos_embed.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "transunet").
    The CS redundancy constraint version, forward_transunet in cor_core/models/backbone_cor_forward.py,
    takes 5 features, the outputs of the four CNN stages layer1 ~ layer4 + the Transformer output (restored to
    [B, C, h, w]), to compute channel/spatial redundancy, and applies Dropout2d after the Transformer output;
    this file only provides the original network structure.

Input / output:
    Input  x:   [B, in_features, H, W], H and W must be divisible by 16
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Basic residual block (ResNet BasicBlock)
class BasicBlock(nn.Module):
    """
    ResNet BasicBlock: two 3x3 convolutions + residual shortcut.

    Args:
        in_planes: number of input channels
        planes:    number of output channels (expansion = 1)
        stride:    stride of the first convolution; with 2 the spatial size is halved

    Shape: [B, in_planes, H, W] -> [B, planes, H/stride, W/stride]
    """
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        # First convolution layer
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # Second convolution layer
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # Residual shortcut
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * BasicBlock.expansion:
            # When the size or number of channels does not match, a 1x1 convolution is used for alignment
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * BasicBlock.expansion)
            )

    def forward(self, x):
        """[B, in_planes, H, W] -> [B, planes, H/stride, W/stride]"""
        out = F.relu(self.bn1(self.conv1(x)))  # convolution - batch normalization - ReLU
        out = self.bn2(self.conv2(out))        # convolution - batch normalization
        out += self.shortcut(x)                # residual connection
        out = F.relu(out)                      # final ReLU
        return out

# Transformer module (compatible with the absence of batch_first)
class TransformerBlock(nn.Module):
    """
    Pre-LN Transformer encoder layer: x = x + MHSA(LN(x)); x = x + MLP(LN(x)).

    Uses nn.MultiheadAttention without batch_first (compatible with older PyTorch versions),
    so the dimensions are converted (B, N, D) <-> (N, B, D) before and after attention.

    Args:
        dim:       token dimension D
        num_heads: number of attention heads (must divide dim)
        mlp_ratio: MLP hidden dimension / D
        dropout:   dropout probability in the attention and the MLP

    Shape: [B, N, D] -> [B, N, D]
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super(TransformerBlock, self).__init__()
        # LayerNorm + multi-head self-attention
        self.norm1 = nn.LayerNorm(dim)
        # batch_first is not used; the dimensions are converted later
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout)
        # LayerNorm + MLP
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """[B, N, D] -> [B, N, D]"""
        # x: (B, N, D)
        x_norm = self.norm1(x)
        # Convert to (N, B, D)
        x_t = x_norm.transpose(0, 1)
        attn_out, _ = self.attn(x_t, x_t, x_t)
        # Restore (B, N, D)
        attn_out = attn_out.transpose(0, 1)
        x = x + attn_out  # residual connection

        # MLP part
        x_norm2 = self.norm2(x)
        mlp_out = self.mlp(x_norm2)
        x = x + mlp_out   # residual connection
        return x

# Simple convolution block used in the Decoder
class ConvBlock(nn.Module):
    """
    Decoder convolution block: two Conv3x3 + BN + ReLU, spatial size unchanged.

    Shape: [B, in_channels, H, W] -> [B, out_channels, H, W]
    """
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]"""
        return self.conv(x)

# Complete TransUNet
class TransUNet(nn.Module):
    """
    TransUNet main network.

    Args:
        img_size:           side length of the training input, used to determine the positional-embedding length
        in_features:        number of input image channels
        out_features:       number of output classes K
        features:           number of channels F of the first CNN stage (then 2F, 4F, 8F)
        patch_size:         equivalent patch size; should equal the total CNN downsampling factor 16
        transformer_dim:    token dimension D
        transformer_layers: number of Transformer Blocks
        transformer_heads:  number of attention heads
    """
    def __init__(self,
                 img_size=256,
                 in_features=3,
                 out_features=1,
                 features=64,
                 patch_size=16,
                 transformer_dim=512,
                 transformer_layers=8,
                 transformer_heads=8):
        super(TransUNet, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size

        # ----- CNN encoder (ResNet-like) -----
        # stem: 7x7 convolution with stride 2, size halved
        self.conv1 = nn.Conv2d(in_features, features, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(features)

        # Each layer contains two BasicBlocks
        self.layer1 = self._make_layer(features, features, blocks=2, stride=1)
        self.layer2 = self._make_layer(features, features*2, blocks=2, stride=2)
        self.layer3 = self._make_layer(features*2, features*4, blocks=2, stride=2)
        self.layer4 = self._make_layer(features*4, features*8, blocks=2, stride=2)

        # ----- Transformer input projection -----
        self.proj = nn.Conv2d(features*8, transformer_dim, kernel_size=1)
        
        # Positional-embedding length = number of tokens of the 1/16 feature map at the training resolution
        num_patches = (img_size // patch_size) ** 2

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, transformer_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(dim=transformer_dim, num_heads=transformer_heads)
            for _ in range(transformer_layers)
        ])

        # ----- Decoder -----
        # Each level: transposed-convolution x2 upsampling -> concatenation with the encoder feature of the same resolution -> ConvBlock
        self.up4 = nn.ConvTranspose2d(transformer_dim, features*4, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(features*8, features*4)
        self.up3 = nn.ConvTranspose2d(features*4, features*2, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(features*4, features*2)
        self.up2 = nn.ConvTranspose2d(features*2, features, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(features*2, features)
        self.up1 = nn.ConvTranspose2d(features, features, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(features*2, features)

        # Segmentation head
        self.out_layer = nn.Conv2d(features, out_features, kernel_size=1, padding=0, stride=1)

    def _make_layer(self, in_planes, planes, blocks, stride):
        """
        Stack `blocks` BasicBlocks into one stage; only the first block downsamples with the given stride.

        Returns:
            nn.Sequential, shape [B, in_planes, H, W] -> [B, planes, H/stride, W/stride]
        """
        layers = [BasicBlock(in_planes, planes, stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes))
        return nn.Sequential(*layers)

    def _resize_pos_embed(self, pos_embed, h, w):
        """
        Interpolate the positional embedding to the current token-grid size.

        Args:
            pos_embed: [1, N0, D]; N0 must be a perfect square (square grid during training)
            h, w:      height and width of the current feature map (token grid)

        Returns:
            [1, h*w, D]; returned unchanged if N0 already equals h*w
        """
        n = h * w
        if pos_embed.shape[1] == n:
            return pos_embed
        dim = pos_embed.shape[-1]
        pos = pos_embed.reshape(1, int(pos_embed.shape[1] ** 0.5), int(pos_embed.shape[1] ** 0.5), dim)  # -> [1, s, s, D]
        pos = pos.permute(0, 3, 1, 2)                                           # -> [1, D, s, s]
        pos = F.interpolate(pos, size=(h, w), mode='bilinear', align_corners=False)  # -> [1, D, h, w]
        return pos.permute(0, 2, 3, 1).reshape(1, n, dim)                       # -> [1, h*w, D]

    def forward(self, x):
        """
        Args:
            x: input image [B, in_features, H, W]
        Returns:
            segmentation logits [B, out_features, H, W]
        """
        # Let F = features, D = transformer_dim, K = out_features; the trailing #128 etc. are side lengths for a 256x256 input
        
        # --- Encoder ---
        x1 = F.relu(self.bn1(self.conv1(x)))#128     # [B, C_in, H, W] -> [B, F, H/2, W/2]
        e1 = self.layer1(x1)#128                     # -> [B, F, H/2, W/2]
        e2 = self.layer2(e1)#64                      # -> [B, 2F, H/4, W/4]
        e3 = self.layer3(e2)#32                      # -> [B, 4F, H/8, W/8]
        e4 = self.layer4(e3)#16                      # -> [B, 8F, H/16, W/16]

        # --- Transformer ---
        t = self.proj(e4)                            # -> [B, D, h, w], h = H/16, w = W/16
        b, c, h, w = t.shape
        t = t.flatten(2).transpose(1, 2)             # -> [B, h*w, D] token sequence
        pos = self._resize_pos_embed(self.pos_embed, h, w)
        t = t + pos[:, :t.size(1), :]                # add positional embedding
        for block in self.transformer_blocks:
            t = block(t)                             # [B, h*w, D] shape unchanged
        t = t.transpose(1, 2).reshape(b, c, h, w)    # -> [B, D, H/16, W/16]

        # --- Decoder ---
        d4 = self.up4(t)                             # -> [B, 4F, H/8, W/8]
        d4 = torch.cat([d4, e3], dim=1)              # -> [B, 8F, H/8, W/8]
        d4 = self.dec4(d4)                           # -> [B, 4F, H/8, W/8]

        d3 = self.up3(d4)                            # -> [B, 2F, H/4, W/4]
        d3 = torch.cat([d3, e2], dim=1)              # -> [B, 4F, H/4, W/4]
        d3 = self.dec3(d3)                           # -> [B, 2F, H/4, W/4]

        d2 = self.up2(d3)                            # -> [B, F, H/2, W/2]
        d2 = torch.cat([d2, e1], dim=1)              # -> [B, 2F, H/2, W/2]
        d2 = self.dec2(d2)                           # -> [B, F, H/2, W/2]

        d1 = self.up1(d2)                            # -> [B, F, H, W]
        # The stem feature x1 is at 1/2 resolution; it is nearest-neighbour interpolated to the original size and used as the shallowest skip
        d1 = torch.cat([d1, F.interpolate(x1, size=d1.shape[2:])], dim=1)  # -> [B, 2F, H, W]
        d1 = self.dec1(d1)                           # -> [B, F, H, W]
        
        out = self.out_layer(d1)                     # -> [B, K, H, W]

        return out


class Model(TransUNet):
    """Unified entry point for the training framework.

    Args:
        in_features:   number of input channels
        out_features:  number of output classes
        init_features: used as the channel count of the first CNN stage when features is not given explicitly
        features:      channel count of the first CNN stage; takes precedence over init_features when not None
        **kwargs:      passed through to TransUNet (img_size, patch_size, transformer_dim, etc.)
    """

    def __init__(self, in_features=3, out_features=2, init_features=64, features=None, **kwargs):
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            features=features if features is not None else init_features,
            **kwargs,
        )
