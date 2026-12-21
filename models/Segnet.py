"""
SegNet encoder-decoder segmentation network.

Reference:
    Badrinarayanan V., Kendall A., Cipolla R., 2017.
    SegNet: A Deep Convolutional Encoder-Decoder Architecture for Image Segmentation.

Key points of the structure:
    The encoder has 5 stages (two Conv3x3-BN-ReLU per stage, channels F, 2F, 4F, 8F, 16F,
    F = init_features); each stage is followed by MaxPool2d, which records the positions of the maxima (pooling indices).
    The decoder uses MaxUnpool2d to "put back" the features at their original positions according to the indices
    for upsampling, instead of transposed convolutions or skip-connection concatenation; this is the core
    characteristic of SegNet.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "segnet").
    The CS redundancy constraint version, forward_segnet in cor_core/models/backbone_cor_forward.py,
    takes the outputs of encode_layer1 ~ encode_layer5 (before pooling) to compute channel/spatial redundancy,
    and applies Dropout2d after enc5; this file only provides the original network structure.

Input / output:
    Input  x:   [B, in_features, H, W], H and W must be divisible by 32 (5 times 2x pooling in total)
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class SegnetBlock(nn.Module):
    """
    Basic convolution block: two Conv3x3(stride=1, padding=1) + BatchNorm + ReLU, spatial size unchanged.

    Args:
        in_channels:  number of input channels
        out_channels: number of output channels

    Shape: [B, in_channels, H, W] -> [B, out_channels, H, W]
    """
    def __init__(self, in_channels, out_channels):
        super(SegnetBlock, self).__init__()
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

class Segnet(nn.Module):
    """
    SegNet main network.

    Args:
        in_features:   number of input image channels
        out_features:  number of output classes
        init_features: number of encoder channels F in the first stage
    """
    def __init__(self, in_features, out_features, init_features):
        super(Segnet, self).__init__()
        
        features = init_features
        
        # Encoder: 5 stages, channels F -> 16F
        self.encode_layer1 = SegnetBlock(in_features, features)
        self.encode_layer2 = SegnetBlock(features, features * 2)
        self.encode_layer3 = SegnetBlock(features * 2, features * 4)
        self.encode_layer4 = SegnetBlock(features * 4, features * 8)
        self.encode_layer5 = SegnetBlock(features * 8, features * 16)
        
        # return_indices=True: also returns the positions of the maxima, used by MaxUnpool2d in the decoder
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
        
        # Unpooling according to the pooling indices: spatial size x2, non-maximum positions are filled with 0
        self.Unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)
        
        # Decoder: one convolution block per stage, channels halved stage by stage 16F -> F
        self.decode_layer4 = SegnetBlock(features * 16, features * 8)
        self.decode_layer3 = SegnetBlock(features * 8, features * 4)
        self.decode_layer2 = SegnetBlock(features * 4, features * 2)
        self.decode_layer1 = SegnetBlock(features * 2, features)
        
        # 1x1 convolution outputs the class logits
        self.out_layer = nn.Conv2d(features, out_features, kernel_size=1, padding=0, stride=1)
        
    def forward(self, x):
        """
        Args:
            x: input image [B, in_features, H, W]
        Returns:
            segmentation logits [B, out_features, H, W]
        """
        # The trailing numbers #128/#64/... are the side lengths after pooling for a 256x256 input; let F = init_features, K = out_features
        
        enc1 = self.encode_layer1(x)                 # [B, C_in, H, W] -> [B, F, H, W]
        output1, indices1 = self.pool(enc1)#128      # -> [B, F, H/2, W/2]

        enc2 = self.encode_layer2(output1)           # -> [B, 2F, H/2, W/2]
        output2, indices2 = self.pool(enc2)#64       # -> [B, 2F, H/4, W/4]

        enc3 = self.encode_layer3(output2)           # -> [B, 4F, H/4, W/4]
        output3, indices3 = self.pool(enc3)#32       # -> [B, 4F, H/8, W/8]

        enc4 = self.encode_layer4(output3)           # -> [B, 8F, H/8, W/8]
        output4, indices4 = self.pool(enc4)#16       # -> [B, 8F, H/16, W/16]
        
        enc5 = self.encode_layer5(output4)           # -> [B, 16F, H/16, W/16]
        output5, indices5 = self.pool(enc5)#8        # -> [B, 16F, H/32, W/32]
        
        # Decoding: first unpool with the indices of the corresponding encoder stage (size x2), then halve the channels with a convolution block
        dec5 = self.decode_layer4(self.Unpool(output5, indices5))  # pass indices5; [B, 16F, H/32] -> [B, 8F, H/16, W/16]
        dec4 = self.decode_layer3(self.Unpool(dec5, indices4))  # pass indices4; -> [B, 4F, H/8, W/8]
        dec3 = self.decode_layer2(self.Unpool(dec4, indices3))  # pass indices3; -> [B, 2F, H/4, W/4]
        dec2 = self.decode_layer1(self.Unpool(dec3, indices2))  # pass indices2; -> [B, F, H/2, W/2]
        out = self.out_layer(self.Unpool(dec2, indices1))  # pass indices1; -> [B, F, H, W] -> [B, K, H, W]


        return out


class Model(nn.Module):
    """Unified entry point for the training framework; keeps SegNet and the auxiliary supervision branch, and only returns the segmentation logits.

    Args:
        in_features:   number of input channels, default 3
        out_features:  number of output classes, default 2
        init_features: number of encoder channels in the first stage, default 32
        **kwargs:      other configuration items (ignored), so that a unified configuration dict can be passed directly

    Notes: the inner network is stored in self.net; the redundancy-constraint forward pass (forward_segnet) accesses
    its encoder layers through net.net. If the inner network returns a tuple (e.g. with auxiliary outputs), only the
    first element is taken here as the segmentation logits.
    """

    def __init__(self, in_features=3, out_features=2, init_features=32, **kwargs):
        super().__init__()
        self.net = Segnet(in_features, out_features, init_features)

    def forward(self, x):
        """[B, in_features, H, W] -> [B, out_features, H, W] logits"""
        out = self.net(x)
        if isinstance(out, tuple):
            return out[0]
        return out
