# -*- coding: utf-8 -*-
"""
Training forward passes of the ten segmentation architectures: (c, s) is computed at the five encoder levels, with Dropout2d after the deepest one.

All forward_* functions share the signature::

    forward_*(net, hooks, x, inference, use_cor, fuse_fn, out_features)

Arguments:
    net:          original segmentation architecture (Model instance under models/)
    hooks:        EncoderCORHooks, five FRM stages + Dropout2d at the deepest stage
    x:            input image [B, in_features, H, W]
    inference:    True = return the segmentation probabilities only; False = return the training tuple including c/s
    use_cor:      True = cs model, the return value includes scores; False = base model
    fuse_fn:      CS fusion function _fuse_cs_scores; None for base
    out_features: number of output channels, used for Sigmoid/Softmax

The five supervision points of each architecture (token features of Transformer / state-space models are first rearranged to B×C×H×W):
    fcn8s         enc1 → enc5 (5 FCNBlocks), Dropout at enc5
    deeplabv3plus layer0 → layer4 (ResNet50 stages), Dropout after layer4, before ASPP
    pspnet        layer0 → layer4, Dropout after layer4, before PPM
    unetpp        encode_layer_1_32 → encode_layer_256_512, Dropout at the deepest stage
    att_unet      encode_layer1 → encode_decode_layer (bottleneck), Dropout at the bottleneck
    transunet     layer1 → layer4 + Transformer output, Dropout after the Transformer output
    swinunet      after patch_embed + 4 BasicLayer outputs (BHWC→BCHW), Dropout at the deepest stage
    vmunet        after patch_embed + 4 VSSLayer outputs (same interface as Swin-UNet), Dropout at the deepest stage
    mask2former   stem → layer1..layer4 (CNNBackbone), Dropout after layer4
    segnet        encode_layer1 → encode_layer5, Dropout at enc5

Implementation: the original networks under models/ are not modified; instead their submodules are called here one by one
in the order of the original forward, and hooks.apply is inserted at the encoder stage outputs. The features returned by
hooks.apply (with Dropout2d already applied at the deepest stage) continue into the subsequent decoding, so FRM only reads
the features and does not change their values; the only structural difference is one extra Dropout2d at the deepest stage,
consistent with the U-Net models.
At inference (inference=True) FRM is not computed, and Dropout2d is the identity mapping in eval mode.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F

from .backbone_cor import apply_output_activation, pack_cor_output


def _bhwc_to_bchw(x: torch.Tensor) -> torch.Tensor:
    """[B, H, W, C] → [B, C, H, W] (Swin-UNet / VM-UNet internally use a channels-last layout)."""
    return x.permute(0, 3, 1, 2).contiguous()


def _bchw_to_bhwc(x: torch.Tensor) -> torch.Tensor:
    """[B, C, H, W] → [B, H, W, C]."""
    return x.permute(0, 2, 3, 1).contiguous()


def forward_fcn8s(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    FCN-8s: 5 convolutional blocks with 2× pooling between them; the supervision points are enc1..enc5.
    Decoding: the three score maps from pool3 / pool4 / pool5 are summed and then upsampled 8× (the skip fusion of FCN-8s).
    """
    pool = net.pool
    calc = not inference

    # Encoder: (c_k, s_k) is computed at the output of each block
    enc1, c1, s1 = hooks.apply(net.encode_layer1(x), 0, calc)
    enc2, c2, s2 = hooks.apply(net.encode_layer2(pool(enc1)), 1, calc)
    enc3, c3, s3 = hooks.apply(net.encode_layer3(pool(enc2)), 2, calc)
    enc4, c4, s4 = hooks.apply(net.encode_layer4(pool(enc3)), 3, calc)
    enc5, c5, s5 = hooks.apply(net.encode_layer5(pool(enc4)), 4, calc, is_last=True)

    # Score maps at three scales: resolutions 1/8, 1/16 and 1/32, all upsampled to 1/8 and then summed
    enc3_pool = pool(enc3)
    enc4_pool = pool(enc4)
    enc5_pool = pool(enc5)

    score3 = net.score_pool3(enc3_pool)
    score4 = net.score_pool4(enc4_pool)
    score5 = net.score_pool5(enc5_pool)
    out = score3 + net.upsample2(score4) + net.upsample4(score5)
    out = net.upsample8(out)
    out = apply_output_activation(out, out_features)

    if inference:
        return out
    return pack_cor_output(out, [(c1, s1), (c2, s2), (c3, s3), (c4, s4), (c5, s5)], use_cor, fuse_fn)


def forward_deeplabv3(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    DeepLabV3+ (ResNet50 encoder): the supervision points are layer0 (stem) and layer1..layer4.
    Decoding: ASPP(layer4) is upsampled to the layer1 scale, concatenated with the layer1 low-level features and decoded, then interpolated back to the input size.
    """
    m = net.net
    calc = not inference
    size = x.shape[2:]

    x0, c1, s1 = hooks.apply(m.layer0(x), 0, calc)
    x1, c2, s2 = hooks.apply(m.layer1(x0), 1, calc)
    x2, c3, s3 = hooks.apply(m.layer2(x1), 2, calc)
    x3, c4, s4 = hooks.apply(m.layer3(x2), 3, calc)
    x4, c5, s5 = hooks.apply(m.layer4(x3), 4, calc, is_last=True)

    # High-level semantics (ASPP multi-scale atrous convolution) + low-level details (layer1)
    x_aspp = m.aspp(x4)
    x_aspp = F.interpolate(x_aspp, size=x1.shape[2:], mode="bilinear", align_corners=True)
    x_low = m.low_level_conv(x1)
    x_cat = torch.cat([x_aspp, x_low], dim=1)
    x_dec = m.decoder(x_cat)
    x_dec = F.interpolate(x_dec, size=size, mode="bilinear", align_corners=True)
    out = apply_output_activation(m.final(x_dec), out_features)

    if inference:
        return out
    return pack_cor_output(out, [(c1, s1), (c2, s2), (c3, s3), (c4, s4), (c5, s5)], use_cor, fuse_fn)


def forward_pspnet(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    PSPNet (ResNet50, output_stride=8): the supervision points are layer0 and layer1..layer4.
    Decoding: pyramid pooling module PPM → bottleneck convolution → classifier → bilinear interpolation back to the input size.
    """
    m = net.net
    calc = not inference
    input_size = x.shape[2:]

    x0, c1, s1 = hooks.apply(m.layer0(x), 0, calc)
    x1, c2, s2 = hooks.apply(m.layer1(x0), 1, calc)
    x2, c3, s3 = hooks.apply(m.layer2(x1), 2, calc)
    x3, c4, s4 = hooks.apply(m.layer3(x2), 3, calc)
    x4, c5, s5 = hooks.apply(m.layer4(x3), 4, calc, is_last=True)

    # Multi-scale pooled context aggregation
    x = m.ppm(x4)
    x = m.bottleneck(x)
    x = m.classifier(x)
    x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
    out = apply_output_activation(x, out_features)

    if inference:
        return out
    return pack_cor_output(out, [(c1, s1), (c2, s2), (c3, s3), (c4, s4), (c5, s5)], use_cor, fuse_fn)


def forward_unetpp(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    UNet++: the supervision points are the encoder column X^{0,0} .. X^{4,0} (x0_0 .. x4_0).
    The decoder consists of nested dense skip connections; x{i}_{j} denotes the node at level i (depth) and column j,
    whose input is the concatenation of all preceding nodes on the same level and the upsampled result of the next level;
    the four shallowest output nodes x0_1..x0_4 each pass through out_layer1, and after concatenation out_layer2 fuses them into the final output.
    The call order below is kept identical to the original forward in models/U_net_2.py.
    """
    m = net.net
    calc = not inference

    # Encoder column (the numbers in the variable names are the channel counts of the stage, taking init_features=32 as an example)
    x0_0, c1, s1 = hooks.apply(m.encode_layer_1_32(x), 0, calc)
    x1_0, c2, s2 = hooks.apply(m.encode_layer_32_64(m.pool(x0_0)), 1, calc)
    x2_0, c3, s3 = hooks.apply(m.encode_layer_64_128(m.pool(x1_0)), 2, calc)
    x3_0, c4, s4 = hooks.apply(m.encode_layer_128_256(m.pool(x2_0)), 3, calc)
    x4_0, c5, s5 = hooks.apply(m.encode_layer_256_512(m.pool(x3_0)), 4, calc, is_last=True)

    # Nested decoding
    x3_1 = m.upconv_512_256(x4_0)
    x3_1 = torch.cat((x3_0, x3_1), dim=1)
    x3_1 = m.decode_layer_512_256(x3_1)

    x2_1 = m.upconv_256_128(x3_0)
    x2_1 = torch.cat((x2_0, x2_1), dim=1)
    x2_1 = m.decode_layer_256_128(x2_1)

    x2_2 = m.upconv_256_128(x3_1)
    x2_2 = torch.cat((x2_0, x2_1, x2_2), dim=1)
    x2_2 = m.decode_layer_384_128(x2_2)

    x1_1 = m.upconv_128_64(x2_0)
    x1_1 = torch.cat((x1_0, x1_1), dim=1)
    x1_1 = m.decode_layer_128_64(x1_1)

    x1_2 = m.upconv_128_64(x2_1)
    x1_2 = torch.cat((x1_0, x1_1, x1_2), dim=1)
    x1_2 = m.decode_layer_192_64(x1_2)

    x1_3 = m.upconv_128_64(x2_2)
    x1_3 = torch.cat((x1_0, x1_1, x1_2, x1_3), dim=1)
    x1_3 = m.decode_layer_256_64(x1_3)

    x0_1 = m.upconv_64_32(x1_0)
    x0_1 = torch.cat((x0_0, x0_1), dim=1)
    x0_1 = m.decode_layer_64_32(x0_1)

    x0_2 = m.upconv_64_32(x1_1)
    x0_2 = torch.cat((x0_0, x0_1, x0_2), dim=1)
    x0_2 = m.decode_layer_96_32(x0_2)

    x0_3 = m.upconv_64_32(x1_2)
    x0_3 = torch.cat((x0_0, x0_1, x0_2, x0_3), dim=1)
    x0_3 = m.decode_layer_128_32(x0_3)

    x0_4 = m.upconv_64_32(x1_3)
    x0_4 = torch.cat((x0_0, x0_1, x0_2, x0_3, x0_4), dim=1)
    x0_4 = m.decode_layer_160_32(x0_4)

    # The four output nodes share out_layer1; after concatenation out_layer2 gives the final scores
    x0_1o = m.out_layer1(x0_1)
    x0_2o = m.out_layer1(x0_2)
    x0_3o = m.out_layer1(x0_3)
    x0_4o = m.out_layer1(x0_4)
    out = torch.cat((x0_1o, x0_2o, x0_3o, x0_4o), dim=1)
    out = apply_output_activation(m.out_layer2(out), out_features)

    if inference:
        return out
    return pack_cor_output(out, [(c1, s1), (c2, s2), (c3, s3), (c4, s4), (c5, s5)], use_cor, fuse_fn)


def forward_att_unet(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    Attention U-Net: the supervision points are the 4 encoder stages + the bottleneck, corresponding exactly to the U-Net models.
    During decoding the skip features are first weighted by the attention gate Att_k(gating signal = upsampled features, input = encoder features) and then concatenated.
    """
    m = net
    calc = not inference

    enc1, c1, s1 = hooks.apply(m.encode_layer1(x), 0, calc)
    enc2, c2, s2 = hooks.apply(m.encode_layer2(m.pool(enc1)), 1, calc)
    enc3, c3, s3 = hooks.apply(m.encode_layer3(m.pool(enc2)), 2, calc)
    enc4, c4, s4 = hooks.apply(m.encode_layer4(m.pool(enc3)), 3, calc)
    bottleneck, c5, s5 = hooks.apply(
        m.encode_decode_layer(m.pool(enc4)), 4, calc, is_last=True
    )

    dec4 = m.upconv4(bottleneck)
    enc4_a = m.Att4(dec4, enc4)
    dec4 = m.decode_layer4(torch.cat((dec4, enc4_a), dim=1))

    dec3 = m.upconv3(dec4)
    enc3_a = m.Att3(dec3, enc3)
    dec3 = m.decode_layer3(torch.cat((dec3, enc3_a), dim=1))

    dec2 = m.upconv2(dec3)
    enc2_a = m.Att2(dec2, enc2)
    dec2 = m.decode_layer2(torch.cat((dec2, enc2_a), dim=1))

    dec1 = m.upconv1(dec2)
    enc1_a = m.Att1(dec1, enc1)
    dec1 = m.decode_layer1(torch.cat((dec1, enc1_a), dim=1))

    out = apply_output_activation(m.out_layer(dec1), out_features)

    if inference:
        return out
    return pack_cor_output(out, [(c1, s1), (c2, s2), (c3, s3), (c4, s4), (c5, s5)], use_cor, fuse_fn)


def forward_transunet(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    TransUNet: the CNN encoder layer1..layer4 provide the first 4 supervision points,
    the 5th supervision point is the Transformer encoder output (measured after the tokens are restored to BCHW).
    Decoding upsamples stage by stage and concatenates the CNN encoder features; the shallowest level concatenates the stem output x1.
    """
    m = net
    calc = not inference

    # CNN encoder part
    x1 = F.relu(m.bn1(m.conv1(x)))
    e1, c1, s1 = hooks.apply(m.layer1(x1), 0, calc)
    e2, c2, s2 = hooks.apply(m.layer2(e1), 1, calc)
    e3, c3, s3 = hooks.apply(m.layer3(e2), 2, calc)
    e4, c4, s4 = hooks.apply(m.layer4(e3), 3, calc)

    # Transformer encoder: [B, C, h, w] → tokens [B, h*w, C], positional embedding added, then L blocks
    t = m.proj(e4)
    b, c, h, w = t.shape
    t = t.flatten(2).transpose(1, 2)
    pos = m._resize_pos_embed(m.pos_embed, h, w)
    t = t + pos[:, : t.size(1), :]
    for block in m.transformer_blocks:
        t = block(t)
    # tokens → [B, C, h, w]; the 5th-stage redundancy is measured here and Dropout2d is applied
    t = t.transpose(1, 2).reshape(b, c, h, w)
    t, c5, s5 = hooks.apply(t, 4, calc, is_last=True)

    # Decoding
    d4 = m.up4(t)
    d4 = m.dec4(torch.cat([d4, e3], dim=1))
    d3 = m.up3(d4)
    d3 = m.dec3(torch.cat([d3, e2], dim=1))
    d2 = m.up2(d3)
    d2 = m.dec2(torch.cat([d2, e1], dim=1))
    d1 = m.up1(d2)
    d1 = m.dec1(torch.cat([d1, F.interpolate(x1, size=d1.shape[2:])], dim=1))
    out = apply_output_activation(m.out_layer(d1), out_features)

    if inference:
        return out
    return pack_cor_output(out, [(c1, s1), (c2, s2), (c3, s3), (c4, s4), (c5, s5)], use_cor, fuse_fn)


def forward_swinunet(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    Shared by Swin-UNet and VM-UNet (both implement the same attribute interface in models/:
    patch_embed / layers / layers_up / concat_back_dim / norm_up / up / refine_head / output).

    Supervision points: the patch_embed output + the outputs of the 4 encoder stages, 5 in total. Internal features are [B, H, W, C];
    they are converted to [B, C, H, W] before the measure and back afterwards, and Dropout2d is applied after the last stage.
    """
    m = net
    calc = not inference
    input_size = x.shape[2:]

    # Patch embedding: [B, C_in, H, W] → [B, H/p, W/p, embed_dim]
    x = m.patch_embed(x)
    x = m.pos_drop(x)
    feat, c1, s1 = hooks.apply(_bhwc_to_bchw(x), 0, calc)
    x = _bchw_to_bhwc(feat)

    cs_pairs: List[Tuple] = [(c1, s1)]
    # Save the input of each stage as the skip features for decoding
    x_downsample = []
    for i, layer in enumerate(m.layers):
        x_downsample.append(x)
        x = layer(x)
        stage = i + 1
        is_last = i == len(m.layers) - 1
        feat, ci, si = hooks.apply(_bhwc_to_bchw(x), stage, calc, is_last=is_last)
        x = _bchw_to_bhwc(feat)
        cs_pairs.append((ci, si))

    # Symmetric decoding: the first upsampling layer does not concatenate; afterwards each level is concatenated along the channel dimension with the skip features of the corresponding stage
    x = m.norm(x)
    for inx, layer_up in enumerate(m.layers_up):
        if inx == 0:
            x = layer_up(x)
        else:
            skip = x_downsample[m.num_layers - 1 - inx]
            x = m.concat_back_dim[inx - 1](x, skip)
            x = layer_up(x)

    # Final patch expansion back to the original resolution, [B, H, W, C] → [B, C, H, W], then the refinement head and output layer
    x = m.norm_up(x)
    x = m.up(x)
    x = x.permute(0, 3, 1, 2).contiguous()
    x = m.refine_head(x)
    x = m.output(x)
    if x.shape[2:] != input_size:
        x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
    out = apply_output_activation(x, out_features)

    if inference:
        return out
    return pack_cor_output(out, cs_pairs, use_cor, fuse_fn)


def forward_mask2former(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    Mask2Former (simplified version, CNN backbone): the supervision points are backbone.stem and layer1..layer4.
    The multi-scale features of layer1..layer4 are fed into the pixel decoder, then the segmentation head produces the semantic score map, which is interpolated back to the input size.
    """
    m = net
    bb = m.backbone
    calc = not inference
    input_size = x.shape[2:]

    x0, c1, s1 = hooks.apply(bb.stem(x), 0, calc)
    x1 = bb.layer1(x0)
    x1, c2, s2 = hooks.apply(x1, 1, calc)
    x2 = bb.layer2(x1)
    x2, c3, s3 = hooks.apply(x2, 2, calc)
    x3 = bb.layer3(x2)
    x3, c4, s4 = hooks.apply(x3, 3, calc)
    x4 = bb.layer4(x3)
    x4, c5, s5 = hooks.apply(x4, 4, calc, is_last=True)

    pixel_embed = m.pixel_decoder([x1, x2, x3, x4])
    sem_logits = m.head(pixel_embed)
    if sem_logits.shape[2:] != input_size:
        sem_logits = F.interpolate(
            sem_logits, size=input_size, mode="bilinear", align_corners=False
        )
    out = apply_output_activation(sem_logits, out_features)

    if inference:
        return out
    return pack_cor_output(
        out, [(c1, s1), (c2, s2), (c3, s3), (c4, s4), (c5, s5)], use_cor, fuse_fn
    )


def forward_segnet(net, hooks, x, inference, use_cor, fuse_fn, out_features):
    """
    SegNet: the supervision points are encode_layer1..encode_layer5 (features before pooling).
    Max pooling records the indices during encoding, and decoding uses the corresponding indices for MaxUnpool to restore positions; no skip concatenation is used.
    """
    m = net.net
    calc = not inference

    enc1, c1, s1 = hooks.apply(m.encode_layer1(x), 0, calc)
    output1, indices1 = m.pool(enc1)
    enc2, c2, s2 = hooks.apply(m.encode_layer2(output1), 1, calc)
    output2, indices2 = m.pool(enc2)
    enc3, c3, s3 = hooks.apply(m.encode_layer3(output2), 2, calc)
    output3, indices3 = m.pool(enc3)
    enc4, c4, s4 = hooks.apply(m.encode_layer4(output3), 3, calc)
    output4, indices4 = m.pool(enc4)
    enc5, c5, s5 = hooks.apply(m.encode_layer5(output4), 4, calc, is_last=True)
    output5, indices5 = m.pool(enc5)

    dec5 = m.decode_layer4(m.Unpool(output5, indices5))
    dec4 = m.decode_layer3(m.Unpool(dec5, indices4))
    dec3 = m.decode_layer2(m.Unpool(dec4, indices3))
    dec2 = m.decode_layer1(m.Unpool(dec3, indices2))
    out = apply_output_activation(m.out_layer(m.Unpool(dec2, indices1)), out_features)

    if inference:
        return out
    return pack_cor_output(out, [(c1, s1), (c2, s2), (c3, s3), (c4, s4), (c5, s5)], use_cor, fuse_fn)


# models/registry.py key → training forward function; vmunet and swinunet have the same interface and share one function
FORWARD_REGISTRY = {
    "fcn8s": forward_fcn8s,
    "deeplabv3plus": forward_deeplabv3,
    "pspnet": forward_pspnet,
    "unetpp": forward_unetpp,
    "attention_unet": forward_att_unet,
    "transunet": forward_transunet,
    "swinunet": forward_swinunet,
    "vmunet": forward_swinunet,
    "mask2former": forward_mask2former,
    "segnet": forward_segnet,
}
