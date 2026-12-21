"""
Attention U-Net segmentation network.

Reference:
    Oktay O., Schlemper J., Le Folgoc L., et al., 2018.
    Attention U-Net: Learning Where to Look for the Pancreas.

Key points of the structure:
    A standard U-Net encoder-decoder (4 downsamplings + bottleneck + 4 transposed-convolution upsamplings),
    with an additive attention gate (Attention Gate) on every skip connection: the gating signal g from the
    decoder generates spatial attention coefficients in [0, 1] for the encoder feature x, suppressing
    irrelevant background before concatenation.

Role in this project:
    One of the Baseline networks used in Section 4.3.2 of the paper, "Applicability to different
    network architectures" (registry key "attention_unet").
    The CS redundancy constraint version, forward_att_unet in cor_core/models/backbone_cor_forward.py,
    takes the 5 outputs of encode_layer1 ~ encode_layer4 and the bottleneck encode_decode_layer to compute
    channel/spatial redundancy, and applies Dropout2d after the bottleneck; this file only provides the
    original network structure.

Input / output:
    Input  x:   [B, in_features, H, W], H and W must be divisible by 16 (4 times 2x pooling in total)
    Output out: [B, out_features, H, W], un-activated logits
"""
import torch
import torch.nn as nn

class UNetBlock(nn.Module):
    """
    Basic U-Net block: two Conv3x3(padding=1) + BatchNorm + ReLU, spatial size unchanged.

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
    
class Attention_block(nn.Module):
    """
    Additive attention gate (Attention Gate).

    Computes psi = Sigmoid(BN(Conv1x1(ReLU(W_g(g) + W_x(x))))) and outputs x * psi,
    i.e. re-weights the skip feature x per spatial position (all channels share the same attention map).

    Args:
        F_g:   number of channels of the gating signal g (from the upsampled decoder output)
        F_l:   number of channels of the skip feature x (from the encoder)
        F_int: number of intermediate channels

    g and x must have the same spatial size.
    """
    def __init__(self,F_g,F_l,F_int):
        super(Attention_block,self).__init__()
        # 1x1 convolution maps the gating signal to the intermediate dimension
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(F_int)
            )
        
        # 1x1 convolution maps the skip feature to the intermediate dimension
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(F_int)
        )

        # Compress to a single channel and apply Sigmoid to obtain the spatial attention coefficients
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self,g,x):
        """
        Args:
            g: gating signal [B, F_g, H, W]
            x: skip feature [B, F_l, H, W]
        Returns:
            weighted skip feature [B, F_l, H, W]
        """
        g1 = self.W_g(g)            # [B, F_g, H, W] -> [B, F_int, H, W]
        x1 = self.W_x(x)            # [B, F_l, H, W] -> [B, F_int, H, W]
        psi = self.relu(g1+x1)      # additive fusion
        psi = self.psi(psi)         # -> [B, 1, H, W], values in (0, 1)

        return x*psi                # broadcast to all channels: [B, F_l, H, W]



class UNetModel(nn.Module):
    """
    U-Net main network with attention gates.

    Args:
        in_features:   number of input image channels
        out_features:  number of output classes
        init_features: number of encoder channels F in the first stage; encoder channels are F, 2F, 4F, 8F, bottleneck 16F
    """
    def __init__(self, in_features, out_features, init_features):
        super(UNetModel, self).__init__()
        features = init_features
        
        # 4 encoder stages + bottleneck
        self.encode_layer1 = UNetBlock(in_features, features)
        self.encode_layer2 = UNetBlock(features, features * 2)
        self.encode_layer3 = UNetBlock(features * 2, features * 4)
        self.encode_layer4 = UNetBlock(features * 4, features * 8)
        self.encode_decode_layer = UNetBlock(features * 8, features * 16)
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Decoder transposed convolutions: spatial size x2, channels halved
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        
        # One attention gate per skip connection; the intermediate channels are half of the skip channels
        self.Att4 = Attention_block(features * 8, features * 8, features * 4)
        self.Att3 = Attention_block(features * 4, features * 4, features * 2)
        self.Att2 = Attention_block(features * 2, features * 2, features)
        self.Att1 = Attention_block(features , features, features//2)
        
        
        # Decoder convolution blocks: the input is the concatenation [upsampled feature, weighted skip feature], with twice the output channels
        self.decode_layer4 = UNetBlock(features * 16, features * 8)
        self.decode_layer3 = UNetBlock(features * 8, features * 4)
        self.decode_layer2 = UNetBlock(features * 4, features * 2)
        self.decode_layer1 = UNetBlock(features * 2, features)
        
        self.out_layer = nn.Conv2d(features, out_features, kernel_size=1, padding=0, stride=1)
    
    def forward(self, x):
        """
        Args:
            x: input image [B, in_features, H, W]
        Returns:
            segmentation logits [B, out_features, H, W]
        """
        # Let F = init_features, K = out_features
        
        enc1 = self.encode_layer1(x)                 # [B, C_in, H, W] -> [B, F, H, W]
        enc2 = self.encode_layer2(self.pool(enc1))   # -> [B, 2F, H/2, W/2]
        enc3 = self.encode_layer3(self.pool(enc2))   # -> [B, 4F, H/4, W/4]
        enc4 = self.encode_layer4(self.pool(enc3))   # -> [B, 8F, H/8, W/8]

        bottleneck = self.encode_decode_layer(self.pool(enc4))  # -> [B, 16F, H/16, W/16]
        
        dec4 = self.upconv4(bottleneck)              # -> [B, 8F, H/8, W/8]
        enc4 = self.Att4(dec4, enc4)                 # attention-weighted skip feature, shape unchanged
        dec4 = torch.cat((dec4, enc4), dim=1)        # -> [B, 16F, H/8, W/8]
        dec4 = self.decode_layer4(dec4)              # -> [B, 8F, H/8, W/8]

        dec3 = self.upconv3(dec4)                    # -> [B, 4F, H/4, W/4]
        enc3 = self.Att3(dec3, enc3)
        dec3 = torch.cat((dec3, enc3), dim=1)        # -> [B, 8F, H/4, W/4]
        dec3 = self.decode_layer3(dec3)              # -> [B, 4F, H/4, W/4]

        dec2 = self.upconv2(dec3)                    # -> [B, 2F, H/2, W/2]
        enc2 = self.Att2(dec2, enc2)
        dec2 = torch.cat((dec2, enc2), dim=1)        # -> [B, 4F, H/2, W/2]
        dec2 = self.decode_layer2(dec2)              # -> [B, 2F, H/2, W/2]

        dec1 = self.upconv1(dec2)                    # -> [B, F, H, W]
        enc1 = self.Att1(dec1, enc1)
        dec1 = torch.cat((dec1, enc1), dim=1)        # -> [B, 2F, H, W]
        dec1 = self.decode_layer1(dec1)              # -> [B, F, H, W]

        out = self.out_layer(dec1)                   # -> [B, K, H, W]
        
        return out


class Model(UNetModel):
    """Unified entry point for the training framework.

    Constructor arguments are the same as UNetModel: Model(in_features, out_features, init_features);
    the forward pass outputs [B, out_features, H, W] logits.
    """
    pass
