# BCDF-SegFormer

BCDF-SegFormer is a boundary-guided dual-branch segmentation architecture. It
combines a pretrained MiT-B0 semantic encoder with a lightweight CNN detail
encoder, gated bidirectional feature interaction, bidirectional cross-scale
decoding, adaptive cross-scale fusion (ACSF), and boundary-guided refinement.

## Architecture

![BCDF-SegFormer architecture](architecture.png)

The editable vector source is [architecture.svg](architecture.svg). It shows
the modules and default dimensions from the proposal:

1. **Parallel encoders:** MiT semantic features `F1-F4` and CNN detail features
   `D1-D4` at strides 4, 8, 16, and 32. The detail stem operates at stride 2
   with 32 channels; detail stage channels are 64, 128, 256, and 256.
2. **Cross-branch interaction:** each scale is projected to `d=64`. Separate
   gated updates use `D' = D * (1 + Gs->d)` and
   `F' = F + Gd->s * D`, followed by 1x1 Conv-BN-ReLU integration.
3. **Bidirectional decoder and ACSF:** a top-down pass propagates semantics,
   a bottom-up pass propagates fine spatial information, then per-pixel
   softmax weights fuse the four aligned decoder scales.
4. **Boundary-guided refinement:** the boundary head receives the fused feature
   and projected `D1`. Its predicted probability is stop-gradient gated before
   modulating the semantic feature.

By default, 3x3 convolutions in the interaction, decoder, and boundary pathway
are depthwise-separable. The initial shared width is `d=64`; `d=128` and
standard 3x3 convolutions are ablation options.

## Model use

```python
import segmentation_models_pytorch as smp

model = smp.BCDFSegformer(
    encoder_name="mit_b0",
    encoder_weights="imagenet",
    detail_encoder_name="bcdf_detail_b0",
    classes=19,
)

segmentation = model(image)  # N x 19 x H x W
```

BCDF-SegFormer requires all four hierarchical semantic stages
(`encoder_depth=5`). Use `encoder_weights=None` for random initialization.
For inference-time boundary probabilities:

```python
model = smp.BCDFSegformer(
    encoder_name="mit_b0",
    encoder_weights=None,
    classes=19,
    return_boundary=True,
)
segmentation, boundary_probability = model(image)
```

For training, request low-resolution boundary logits (before sigmoid):

```python
model = smp.BCDFSegformer(
    encoder_name="mit_b0",
    encoder_weights=None,
    classes=19,
    return_boundary_logits=True,
)
segmentation_logits, boundary_logits = model(image)
```

## Boundary targets and loss

Boundary edges are constructed from valid neighboring semantic labels at full
resolution, then downsampled using max-pooling to retain thin edges. Fully
ignored H/4 cells are excluded from boundary loss.

```python
criterion = smp.BCDFSegformerLoss(
    lovasz_weight=0.5,
    boundary_weight=0.2,
    boundary_dice_weight=1.0,
    boundary_positive_weight=2.0,  # tune on validation data
    ignore_index=255,
)

loss = criterion(
    segmentation_logits,
    boundary_logits,
    semantic_mask,
)
loss.backward()
```

The default objective follows the proposal:

```text
L_total = CE + 0.5 * Lovasz
          + 0.2 * (weighted boundary BCE + boundary Dice)
```

`BCDFSegformerLoss` can also accept a precomputed `boundary_target`,
`auxiliary_logits`, and `auxiliary_target`. Auxiliary supervision is optional
and disabled by default.

The target helper supports 4- or 8-connected neighborhoods:

```python
from segmentation_models_pytorch.decoders import make_boundary_target

boundary_target = make_boundary_target(
    semantic_mask,
    ignore_index=255,
    connectivity="eight",
    target_size=(H // 4, W // 4),
)
```

The proposal is in [BCDF-Segformer.tex](BCDF-Segformer.tex).
