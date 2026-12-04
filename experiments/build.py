import torch
import torch.nn as nn
import torch.nn.functional as F

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import LovaszLoss


class SegformerExtraCapacity(smp.Segformer):
    """Capacity control (E1*): SegFormer-B0 with extra residual 3x3 Conv-BN-ReLU blocks on the
    decoder output (stride 4, 256 channels). No detail branch, no interaction, no boundary.
    `extra_blocks` is chosen so the parameter count is close to the full BCDF model."""

    def __init__(self, extra_blocks: int = 4, **kwargs):
        super().__init__(**kwargs)
        ch = self.decoder.segmentation_channels if hasattr(self.decoder, "segmentation_channels") else 256
        self.extra = nn.ModuleList(
            nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
            for _ in range(extra_blocks)
        )

    def forward(self, x):
        features = self.encoder(x)
        y = self.decoder(features)
        for block in self.extra:
            y = y + block(y)
        return self.segmentation_head(y)


def build_model(cfg: dict, num_classes: int, pretrained: bool = True) -> nn.Module:
    """cfg['model']: {kind: segformer|segformer_wide|unet|bcdf, <BCDFSegformer switches...>}.

    `segformer` is the unmodified smp SegFormer (baseline E0, MiT-B0).
    `bcdf` is BCDFSegformer; any extra keys (interaction_mode, decoder_mode, scale_fusion,
    boundary_mode, boundary_detach) are passed through.
    """
    m = dict(cfg["model"])
    kind = m.pop("kind")
    weights = "imagenet" if pretrained else None
    if kind == "segformer":
        return smp.Segformer(encoder_name="mit_b0", encoder_weights=weights, classes=num_classes)
    if kind == "segformer_wide":
        return SegformerExtraCapacity(
            extra_blocks=m.get("extra_blocks", 4), encoder_name="mit_b0", encoder_weights=weights, classes=num_classes
        )
    if kind == "unet":  # credible existing baseline: U-Net with an ImageNet ResNet-34 encoder
        return smp.Unet(encoder_name=m.get("encoder", "resnet34"), encoder_weights=weights, classes=num_classes)
    if kind == "bcdf":
        m.setdefault("return_boundary_logits", m.get("boundary_mode", "full") != "none")
        return smp.BCDFSegformer(encoder_name="mit_b0", encoder_weights=weights, classes=num_classes, **m)
    raise ValueError(f"unknown model kind {kind!r}")


class Criterion(nn.Module):
    """CE + lovasz_weight * Lovasz for every model (identical semantic loss for fair comparison).
    Models with a boundary head additionally get the boundary loss from BCDFSegformerLoss."""

    def __init__(self, loss_cfg: dict, ignore_index: int, has_boundary: bool):
        super().__init__()
        self.ignore = ignore_index
        self.lovasz_w = loss_cfg.get("lovasz_weight", 0.5)
        self.has_boundary = has_boundary
        if has_boundary:
            self.bcdf = smp.BCDFSegformerLoss(
                lovasz_weight=self.lovasz_w,
                boundary_weight=loss_cfg.get("boundary_weight", 0.2),
                boundary_dice_weight=loss_cfg.get("boundary_dice_weight", 1.0),
                boundary_positive_weight=loss_cfg.get("boundary_positive_weight"),
                ignore_index=ignore_index,
            )
        else:
            self.lovasz = LovaszLoss(mode="multiclass", ignore_index=ignore_index, per_image=False)

    def forward(self, out, target):
        if self.has_boundary:
            seg, boundary = out
            return self.bcdf(seg, boundary, target)
        seg = out[0] if isinstance(out, tuple) else out
        ce = F.cross_entropy(seg, target, ignore_index=self.ignore)
        return ce + self.lovasz_w * self.lovasz(seg, target)


def seg_logits(out):
    return out[0] if isinstance(out, tuple) else out
