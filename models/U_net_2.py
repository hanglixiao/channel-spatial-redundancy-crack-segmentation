"""
U-Net++ (nested U-Net) segmentation network.

Reference:
    Zhou Z., Siddiquee M. M. R., Tajbakhsh N., Liang J., 2018.
    UNet++: A Nested U-Net Architecture for Medical Image Segmentation.

Key points of the structure:
    The encoder has 5 stages (channels F, 2F, 4F, 8F, 16F, F = init_features); the decoder consists of densely
    nested skip connections: node x{i}_{j} denotes level i (resolution 1/2^i), column j, and is obtained by
    concatenating all preceding nodes of the same level with the upsampled x{i+1}_{j-1} of the next level, followed by convolution.
    Characteristics of this implementation:
      - the transposed-convolution upsampling (upconv_*) of a level shares weights across columns;
      - the four output nodes of the top level x0_1 ~ x0_4 share out_layer1 to map to class scores,
        which are then concatenated and fused by the 1x1 convolution out_layer2 into the final output
        (instead of the averaging/pruning of the original paper).
    The numbers in the layer names (e.g. encode_layer_1_32, decode_layer_384_128) correspond to the
    input/output channel counts for F=32.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "unetpp").
    The CS redundancy constraint version, forward_unetpp in cor_core/models/backbone_cor_forward.py,
    takes the 5 encoder nodes x0_0 ~ x4_0 (outputs of encode_layer_1_32 ~ encode_layer_256_512)
    to compute channel/spatial redundancy, and applies Dropout2d after the deepest stage x4_0; this file only
    provides the original network structure.

Input / output:
    Input  x:   [B, in_features, H, W], H and W must be divisible by 16 (4 times 2x pooling in total)
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn

class UNetBlock(nn.Module):
    """
    Basic convolution block: two Conv3x3(padding=1) + BatchNorm + ReLU, spatial size unchanged.

    Args:
        in_channels:  number of input channels
        out_channels: number of output channels

    Shape: [B, in_channels, H, W] -> [B, out_channels, H, W]
    """
    def __init__(self, in_channels, out_channels):
        super(UNetBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
    
    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]"""
        return self.block(x)

class UNet_2(nn.Module):
    """
    U-Net++ main network.

    Args:
        in_features:   number of input image channels
        out_features:  number of output classes K
        init_features: number of encoder channels F in the first stage
    """
    def __init__(self, in_features, out_features, init_features):
        super(UNet_2, self).__init__()
        features = init_features
        
        # Encoder backbone (column 0): x0_0 ~ x4_0
        self.encode_layer_1_32 = UNetBlock(in_features, features)
        self.encode_layer_32_64= UNetBlock(features, features * 2)
        self.encode_layer_64_128 = UNetBlock(features * 2, features * 4)
        self.encode_layer_128_256 = UNetBlock(features * 4, features * 8)
        self.encode_layer_256_512 = UNetBlock(features * 8, features * 16)
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Transposed-convolution upsampling (size x2, channels halved), shared across columns of the same level
        self.upconv_512_256 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.upconv_256_128 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.upconv_128_64 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.upconv_64_32 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        
        # Nested node x3_1 of level 3 (1/8 resolution)
        self.decode_layer_512_256 = UNetBlock(features * 16, features * 8)
        
        # Nested nodes x2_1, x2_2 of level 2 (1/4 resolution); input channels grow with the number of concatenated nodes
        self.decode_layer_256_128 = UNetBlock(features * 8, features * 4)
        self.decode_layer_384_128 = UNetBlock(features * 12, features * 4)
        
        # Nested nodes x1_1 ~ x1_3 of level 1 (1/2 resolution)
        self.decode_layer_128_64 = UNetBlock(features * 4, features * 2)
        self.decode_layer_192_64 = UNetBlock(features * 6, features * 2)
        self.decode_layer_256_64 = UNetBlock(features * 8, features * 2)
        
        # Nested nodes x0_1 ~ x0_4 of level 0 (original resolution)
        self.decode_layer_64_32 = UNetBlock(features * 2, features)
        self.decode_layer_96_32 = UNetBlock(features * 3, features)
        self.decode_layer_128_32 = UNetBlock(features * 4, features)
        self.decode_layer_160_32 = UNetBlock(features * 5, features)
        
        # 1x1 classification head shared by x0_1 ~ x0_4
        self.out_layer1 = nn.Conv2d(features, out_features, kernel_size=1, padding=0, stride=1)

        # Fuses the four outputs (4K channels) into the final K-channel logits
        self.out_layer2 = nn.Conv2d(4 * out_features, out_features, kernel_size=1, padding=0, stride=1)
        
    def forward(self, x):
        """
        Args:
            x: input image [B, in_features, H, W]
        Returns:
            segmentation logits [B, out_features, H, W]
        """
        # Let F = init_features, K = out_features
        # Encoder backbone
        x0_0 = self.encode_layer_1_32(x)                     # [B, C_in, H, W] -> [B, F, H, W]
        x1_0 = self.encode_layer_32_64(self.pool(x0_0))      # -> [B, 2F, H/2, W/2]
        x2_0 = self.encode_layer_64_128(self.pool(x1_0))     # -> [B, 4F, H/4, W/4]
        x3_0 = self.encode_layer_128_256(self.pool(x2_0))    # -> [B, 8F, H/8, W/8]
        x4_0 = self.encode_layer_256_512(self.pool(x3_0))    # -> [B, 16F, H/16, W/16]
        
        # Level 3: x3_1 = conv([x3_0, up(x4_0)])
        x3_1 = self.upconv_512_256(x4_0)                     # -> [B, 8F, H/8, W/8]
        x3_1 = torch.cat((x3_0, x3_1), dim=1)                # -> [B, 16F, H/8, W/8]
        x3_1 = self.decode_layer_512_256(x3_1)               # -> [B, 8F, H/8, W/8]
        
        # Level 2: x2_1, x2_2
        x2_1 = self.upconv_256_128(x3_0)                     # -> [B, 4F, H/4, W/4]
        x2_1 = torch.cat((x2_0, x2_1), dim=1)                # -> [B, 8F, H/4, W/4]
        x2_1 = self.decode_layer_256_128(x2_1)               # -> [B, 4F, H/4, W/4]
        
        x2_2 = self.upconv_256_128(x3_1)                     # -> [B, 4F, H/4, W/4]
        x2_2 = torch.cat((x2_0, x2_1, x2_2), dim=1)          # -> [B, 12F, H/4, W/4]
        x2_2 = self.decode_layer_384_128(x2_2)               # -> [B, 4F, H/4, W/4]
        
        # Level 1: x1_1 ~ x1_3
        x1_1 = self.upconv_128_64(x2_0)                      # -> [B, 2F, H/2, W/2]
        x1_1 = torch.cat((x1_0, x1_1), dim=1)                # -> [B, 4F, H/2, W/2]
        x1_1 = self.decode_layer_128_64(x1_1)                # -> [B, 2F, H/2, W/2]
        
        x1_2 = self.upconv_128_64(x2_1)
        x1_2 = torch.cat((x1_0, x1_1, x1_2), dim=1)          # -> [B, 6F, H/2, W/2]
        x1_2 = self.decode_layer_192_64(x1_2)                # -> [B, 2F, H/2, W/2]
        
        x1_3 = self.upconv_128_64(x2_2)
        x1_3 = torch.cat((x1_0, x1_1, x1_2, x1_3), dim=1)    # -> [B, 8F, H/2, W/2]
        x1_3 = self.decode_layer_256_64(x1_3)                # -> [B, 2F, H/2, W/2]
        
        # Level 0: x0_1 ~ x0_4 (original resolution)
        x0_1 = self.upconv_64_32 (x1_0)                      # -> [B, F, H, W]
        x0_1 = torch.cat((x0_0, x0_1), dim=1)                # -> [B, 2F, H, W]
        x0_1 = self.decode_layer_64_32(x0_1)                 # -> [B, F, H, W]
        
        x0_2 = self.upconv_64_32(x1_1)
        x0_2 = torch.cat((x0_0, x0_1, x0_2), dim=1)          # -> [B, 3F, H, W]
        x0_2 = self.decode_layer_96_32(x0_2)                 # -> [B, F, H, W]
        
        x0_3 = self.upconv_64_32(x1_2)
        x0_3 = torch.cat((x0_0, x0_1, x0_2, x0_3), dim=1)    # -> [B, 4F, H, W]
        x0_3 = self.decode_layer_128_32(x0_3)                # -> [B, F, H, W]
        
        x0_4 = self.upconv_64_32(x1_3)
        x0_4 = torch.cat((x0_0, x0_1, x0_2, x0_3, x0_4), dim=1)  # -> [B, 5F, H, W]
        x0_4 = self.decode_layer_160_32(x0_4)                # -> [B, F, H, W]
        
        # Each of the four deep-supervision nodes is mapped to class scores: [B, F, H, W] -> [B, K, H, W]
        x0_1 = self.out_layer1(x0_1)
        x0_2 = self.out_layer1(x0_2)
        x0_3 = self.out_layer1(x0_3)
        x0_4 = self.out_layer1(x0_4)
        
        out = torch.cat((x0_1, x0_2, x0_3, x0_4), dim=1)     # -> [B, 4K, H, W]
        out = self.out_layer2(out)                           # -> [B, K, H, W]


        return out


class Model(nn.Module):
    """Unified entry point for the training framework; keeps U-Net++ and the auxiliary supervision branch, and only returns the segmentation logits.

    Args:
        in_features:   number of input channels, default 3
        out_features:  number of output classes, default 2
        init_features: number of encoder channels in the first stage, default 32
        **kwargs:      other configuration items (ignored), so that a unified configuration dict can be passed directly

    Notes: the inner network is stored in self.net; the redundancy-constraint forward pass (forward_unetpp) accesses
    its encoder layers through net.net. If the inner network returns a tuple, only the first element is taken as the
    segmentation logits.
    """

    def __init__(self, in_features=3, out_features=2, init_features=32, **kwargs):
        super().__init__()
        self.net = UNet_2(in_features, out_features, init_features)

    def forward(self, x):
        """[B, in_features, H, W] -> [B, out_features, H, W] logits"""
        out = self.net(x)
        if isinstance(out, tuple):
            return out[0]
        return out
