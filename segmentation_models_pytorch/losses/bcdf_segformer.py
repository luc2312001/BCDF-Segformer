from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lovasz import LovaszLoss
from .constants import MULTICLASS_MODE


def _max_pool_to_size(
    tensor: torch.Tensor,
    size: tuple[int, int],
) -> torch.Tensor:
    if tensor.shape[-2:] == size:
        return tensor
    return F.adaptive_max_pool2d(tensor, output_size=size)


class BCDFSegformerLoss(nn.Module):
    """Proposal loss:
    CE + Lovasz weight + boundary weight * (weighted BCE + Dice)
    plus optional auxiliary CE.
    """

    def __init__(
        self,
        lovasz_weight: float = 0.5,
        boundary_weight: float = 0.2,
        boundary_dice_weight: float = 1.0,
        auxiliary_weight: float = 0.0,
        boundary_positive_weight: Optional[float] = None,
        ignore_index: int = 255,
        class_weights: Optional[torch.Tensor] = None,
        aux_class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.lovasz_weight = lovasz_weight
        self.boundary_weight = boundary_weight
        self.boundary_dice_weight = boundary_dice_weight
        self.auxiliary_weight = auxiliary_weight
        self.ignore_index = ignore_index

        pos_weight = (
            torch.tensor([boundary_positive_weight], dtype=torch.float32)
            if boundary_positive_weight is not None
            else None
        )
        self.register_buffer("boundary_positive_weight", pos_weight)
        self.register_buffer("class_weights", class_weights)
        self.register_buffer("aux_class_weights", aux_class_weights)

        self.lovasz = LovaszLoss(
            mode=MULTICLASS_MODE,
            ignore_index=ignore_index,
            per_image=False,
        )

    def forward(
        self,
        segmentation_logits: torch.Tensor,
        boundary_logits: torch.Tensor,
        semantic_target: torch.Tensor,
        boundary_target: Optional[torch.Tensor] = None,
        auxiliary_logits: Optional[torch.Tensor] = None,
        auxiliary_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if semantic_target.dim() == 4:
            semantic_target = semantic_target.argmax(dim=1)

        semantic_ce = F.cross_entropy(
            segmentation_logits,
            semantic_target,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )
        lovasz = self.lovasz(segmentation_logits, semantic_target)
        semantic_loss = semantic_ce + self.lovasz_weight * lovasz

        if boundary_target is None:
            from segmentation_models_pytorch.decoders.bcdf_segformer.model import (
                make_boundary_target,
            )

            boundary_target = make_boundary_target(
                semantic_target,
                ignore_index=self.ignore_index,
                connectivity="eight",
            )
        else:
            if boundary_target.dim() == 3:
                boundary_target = boundary_target.unsqueeze(1)
            boundary_target = boundary_target.to(
                device=boundary_logits.device,
                dtype=boundary_logits.dtype,
            )

        if boundary_target.shape[1] != 1:
            raise ValueError("boundary_target must contain exactly one channel.")

        target_size = tuple(boundary_logits.shape[-2:])
        if boundary_target.shape[-2:] != target_size:
            target_is_valid = boundary_target != self.ignore_index
            boundary_target = _max_pool_to_size(
                ((boundary_target > 0) & target_is_valid).to(boundary_logits.dtype),
                target_size,
            )
            boundary_target_valid = _max_pool_to_size(
                target_is_valid.to(boundary_logits.dtype),
                target_size,
            ) > 0
        else:
            boundary_target_valid = boundary_target != self.ignore_index

        semantic_valid = (semantic_target != self.ignore_index).unsqueeze(1)
        semantic_valid = _max_pool_to_size(
            semantic_valid.to(boundary_logits.dtype),
            target_size,
        ) > 0
        valid_boundary = boundary_target_valid & semantic_valid
        boundary_target_float = (boundary_target > 0).to(boundary_logits.dtype)
        boundary_bce_map = F.binary_cross_entropy_with_logits(
            boundary_logits,
            boundary_target_float,
            pos_weight=self.boundary_positive_weight,
            reduction="none",
        )
        valid_float = valid_boundary.to(boundary_logits.dtype)
        valid_count = valid_float.sum()
        boundary_bce = (boundary_bce_map * valid_float).sum() / valid_count.clamp_min(1)

        probabilities = torch.sigmoid(boundary_logits) * valid_float
        valid_target = boundary_target_float * valid_float
        boundary_dice = 1.0 - (
            2.0 * (probabilities * valid_target).sum() + 1e-7
        ) / (probabilities.sum() + valid_target.sum() + 1e-7)
        boundary_dice = torch.where(
            valid_count > 0,
            boundary_dice,
            boundary_logits.sum() * 0.0,
        )
        boundary_loss = boundary_bce + self.boundary_dice_weight * boundary_dice

        total = semantic_loss + self.boundary_weight * boundary_loss

        if auxiliary_logits is not None:
            if auxiliary_target is None:
                auxiliary_target = semantic_target
            if auxiliary_target.dim() == 4:
                auxiliary_target = auxiliary_target.argmax(dim=1)
            if auxiliary_target.shape[-2:] != auxiliary_logits.shape[-2:]:
                auxiliary_target = F.interpolate(
                    auxiliary_target.unsqueeze(1).float(),
                    size=auxiliary_logits.shape[-2:],
                    mode="nearest",
                ).squeeze(1).to(torch.long)
            auxiliary_ce = F.cross_entropy(
                auxiliary_logits,
                auxiliary_target,
                weight=self.aux_class_weights,
                ignore_index=self.ignore_index,
            )
            total = total + self.auxiliary_weight * auxiliary_ce

        return total
