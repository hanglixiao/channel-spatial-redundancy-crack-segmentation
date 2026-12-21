"""
FCN-8s fully convolutional segmentation network (simplified implementation).

Reference:
    Long J., Shelhamer E., Darrell T., 2015.
    Fully Convolutional Networks for Semantic Segmentation.

Differences from the original paper: the encoder is not VGG16 but a stack of 5 "Conv3x3-BN-ReLU x2"
FCNBlocks (channels F, 2F, 4F, 8F, 16F, F = init_features); the decoder keeps the core idea of
FCN-8s: the class score maps at the three scales 1/8, 1/16 and 1/32 are upsampled and added pixel-wise,
then bilinearly upsampled by 8x back to the original resolution.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "fcn8s").
    The CS redundancy constraint version does not modify this file; instead, forward_fcn8s in
    cor_core/models/backbone_cor_forward.py calls encode_layer1 ~ encode_layer5 in turn and computes
    channel redundancy and spatial redundancy on the outputs of these five encoder stages
    (followed by Dropout2d after enc5).

Input / output:
    Input  x:   [B, in_features, H, W], H and W must be divisible by 32 (5 times 2x pooling in total)
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn

class FCNBlock(nn.Module):
    """
    Basic encoder block: two Conv3x3(padding=1) + BatchNorm + ReLU, spatial size unchanged.

    Args:
        in_channels:  number of input channels
        out_channels: number of output channels

    Shape: [B, in_channels, H, W] -> [B, out_channels, H, W]
    """
    def __init__(self, in_channels, out_channels):
        super(FCNBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
    
    def forward(self, x):
        """[B, C_in, H, W] -> [B, C_out, H, W]"""
        return self.block(x)

class FCN8s(nn.Module):
    """
    FCN-8s main network.

    Args:
        in_features:   number of input image channels (3 for RGB)
        out_features:  number of output classes (number of logit channels)
        init_features: number of encoder channels F in the first stage; subsequent stages use 2F, 4F, 8F, 16F
    """
    def __init__(self, in_features, out_features, init_features):
        super(FCN8s, self).__init__()
        
        features = init_features
        
        # Encoder: 5 stages, channels doubled stage by stage (F -> 16F)
        self.encode_layer1 = FCNBlock(in_features, features)
        self.encode_layer2 = FCNBlock(features, features * 2)
        self.encode_layer3 = FCNBlock(features * 2, features * 4)
        self.encode_layer4 = FCNBlock(features * 4, features * 8)
        self.encode_layer5 = FCNBlock(features * 8, features * 16) 
        
        # Max pooling: halves the spatial size each time
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Channel reduction: 1x1 convolutions map the pool3/pool4/pool5 features to class score maps
        self.score_pool3 = nn.Conv2d(features * 4, out_features, kernel_size=1)
        self.score_pool4 = nn.Conv2d(features * 8, out_features, kernel_size=1)
        self.score_pool5 = nn.Conv2d(features * 16, out_features, kernel_size=1)
        
        # Decoder: bilinear upsampling with fixed factors (no learnable parameters)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.upsample4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.upsample8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)

    def forward(self, x):
        """
        Args:
            x: input image [B, in_features, H, W]
        Returns:
            segmentation logits [B, out_features, H, W]
        """
        
        # Let F = init_features, K = out_features
        enc1 = self.encode_layer1(x)            # [B, C_in, H, W] -> [B, F, H, W]
        enc1_pool = self.pool(enc1)             # -> [B, F, H/2, W/2]
        
        enc2 = self.encode_layer2(enc1_pool)    # -> [B, 2F, H/2, W/2]
        enc2_pool = self.pool(enc2)             # -> [B, 2F, H/4, W/4]
        
        enc3 = self.encode_layer3(enc2_pool)    # -> [B, 4F, H/4, W/4]
        enc3_pool = self.pool(enc3)             # -> [B, 4F, H/8, W/8]
        
        enc4 = self.encode_layer4(enc3_pool)    # -> [B, 8F, H/8, W/8]
        enc4_pool = self.pool(enc4)             # -> [B, 8F, H/16, W/16]
        
        enc5 = self.encode_layer5(enc4_pool)    # -> [B, 16F, H/16, W/16]
        enc5_pool = self.pool(enc5)             # -> [B, 16F, H/32, W/32]
        
        score3 = self.score_pool3(enc3_pool)    # [B, K, H/8, W/8]
        score4 = self.score_pool4(enc4_pool)    # [B, K, H/16, W/16]
        score5 = self.score_pool5(enc5_pool)    # [B, K, H/32, W/32]

        # Score maps of the three scales are brought to 1/8 resolution and added (skip fusion of FCN-8s)
        out = score3 + self.upsample2(score4) + self.upsample4(score5)  # [B, K, H/8, W/8]
        out = self.upsample8(out)               # [B, K, H/8, W/8] -> [B, K, H, W]

        return out


class Model(FCN8s):
    """Unified entry point for the training framework; keeps the FCN-8s structure unchanged.

    Constructor arguments are the same as FCN8s: Model(in_features, out_features, init_features);
    the forward pass outputs [B, out_features, H, W] logits.
    """
    pass
