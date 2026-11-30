import torch
import torch.nn as nn
import torch.nn.functional as F

import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import LovaszLoss


def build_model(cfg: dict, num_classes: int, pretrained: bool = True) -> nn.Module:
    """cfg['model']: {kind: segformer|bcdf, <BCDFSegformer switches...>}.

    `segformer` is the unmodified smp SegFormer (baseline E0, MiT-B0).
    `bcdf` is BCDFSegformer; any extra keys (interaction_mode, decoder_mode, scale_fusion,
    boundary_mode, boundary_detach) are passed through.
    """
    m = dict(cfg["model"])
    kind = m.pop("kind")
    weights = "imagenet" if pretrained else None
    if kind == "segformer":
        return smp.Segformer(encoder_name="mit_b0", encoder_weights=weights, classes=num_classes)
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
