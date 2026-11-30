from typing import Any, Callable, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from segmentation_models_pytorch.base import (
    ClassificationHead,
    SegmentationHead,
    SegmentationModel,
)
from segmentation_models_pytorch.base.hub_mixin import supports_config_loading
from segmentation_models_pytorch.base.initialization import (
    initialize_decoder,
    initialize_head,
)
from segmentation_models_pytorch.base.utils import is_torch_compiling
from segmentation_models_pytorch.encoders import get_encoder

from .decoder import BCDFSegformerDecoder


def make_boundary_target(
    mask: torch.Tensor,
    ignore_index: int = 255,
    connectivity: str = "eight",
    target_size: Optional[tuple[int, int]] = None,
) -> torch.Tensor:
    """Create a binary boundary target from a semantic mask."""
    if connectivity not in ("four", "eight"):
        raise ValueError(
            "Boundary connectivity must be 'four' or 'eight', "
            f"got {connectivity!r}."
        )
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        mask = mask.unsqueeze(1)
    boundary = torch.zeros_like(mask, dtype=torch.float32)
    valid = mask != ignore_index

    offsets = (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    )
    if connectivity == "eight":
        offsets += (
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        )

    for dy, dx in offsets:
        shifted = F.pad(mask, (1, 1, 1, 1), mode="replicate")
        shifted_valid = F.pad(
            valid.to(torch.float32),
            (1, 1, 1, 1),
            mode="replicate",
        ).bool()
        neighbor = shifted[
            :,
            :,
            1 + dy : 1 + dy + mask.shape[-2],
            1 + dx : 1 + dx + mask.shape[-1],
        ]
        neighbor_valid = shifted_valid[
            :,
            :,
            1 + dy : 1 + dy + mask.shape[-2],
            1 + dx : 1 + dx + mask.shape[-1],
        ]
        edge = ((mask != neighbor) & valid & neighbor_valid).to(torch.float32)
        boundary = torch.maximum(boundary, edge)

    if target_size is not None:
        if (
            target_size[0] <= boundary.shape[-2]
            and target_size[1] <= boundary.shape[-1]
        ):
            boundary = F.adaptive_max_pool2d(boundary, output_size=target_size)
        else:
            boundary = F.interpolate(boundary, size=target_size, mode="nearest")

    return boundary


class BCDFSegformer(SegmentationModel):
    """Bidirectional Cross-scale and Cross-Branch Detail Segformer."""
    _is_torch_scriptable = False

    @supports_config_loading
    def __init__(
        self,
        encoder_name: str = "mit_b0",
        encoder_depth: int = 5,
        encoder_weights: Optional[str] = "imagenet",
        shared_channels: int = 64,
        detail_channels: tuple[int, int, int, int] = (64, 128, 256, 256),
        detail_encoder_name: str = "bcdf_detail_b0",
        in_channels: int = 3,
        classes: int = 1,
        activation: Optional[Union[str, Callable]] = None,
        upsampling: int = 4,
        return_boundary: bool = False,
        return_boundary_logits: bool = False,
        aux_params: Optional[dict] = None,
        interaction_mode: str = "gated",
        decoder_mode: str = "bidirectional",
        scale_fusion: str = "acsf",
        boundary_mode: str = "full",
        boundary_detach: bool = True,
        **kwargs: dict[str, Any],
    ):
        super().__init__()
        if encoder_depth != 5:
            raise ValueError(
                "BCDF-Segformer requires encoder_depth=5 to provide all four "
                "hierarchical semantic stages."
            )
        if return_boundary and return_boundary_logits:
            raise ValueError(
                "Set only one of return_boundary and return_boundary_logits."
            )
        if boundary_mode == "none" and (return_boundary or return_boundary_logits):
            raise ValueError(
                "boundary_mode='none' has no boundary head; disable return_boundary*."
            )
        self.return_boundary = return_boundary
        self.return_boundary_logits = return_boundary_logits

        self.encoder = get_encoder(
            encoder_name,
            in_channels=in_channels,
            depth=encoder_depth,
            weights=encoder_weights,
            **kwargs,
        )
        self.detail_branch = get_encoder(
            detail_encoder_name,
            in_channels=in_channels,
            depth=5,
            weights=None,
            detail_channels=detail_channels,
        )
        self.decoder = BCDFSegformerDecoder(
            encoder_channels=self.encoder.out_channels,
            encoder_depth=encoder_depth,
            shared_channels=shared_channels,
            detail_channels=detail_channels,
            interaction_mode=interaction_mode,
            decoder_mode=decoder_mode,
            scale_fusion=scale_fusion,
            boundary_mode=boundary_mode,
            boundary_detach=boundary_detach,
        )
        self.segmentation_head = SegmentationHead(
            in_channels=shared_channels,
            out_channels=classes,
            activation=activation,
            kernel_size=1,
            upsampling=upsampling,
        )
        if aux_params is not None:
            self.classification_head = ClassificationHead(
                in_channels=self.encoder.out_channels[-1], **aux_params
            )
        else:
            self.classification_head = None

        self.name = f"bcdf-segformer-{encoder_name}"
        initialize_decoder(self.detail_branch)
        initialize_decoder(self.decoder)
        initialize_decoder(self.segmentation_head)
        if self.classification_head is not None:
            initialize_head(self.classification_head)

    def forward(self, x: torch.Tensor):
        if not (
            torch.jit.is_scripting()
            or torch.jit.is_tracing()
            or is_torch_compiling()
        ):
            self.check_input_shape(x)

        semantic_features = self.encoder(x)
        detail_encoder_features = self.detail_branch(x)
        detail_features = detail_encoder_features[2:]
        refined, boundary_logits = self.decoder(
            semantic_features, detail_features
        )
        masks = self.segmentation_head(refined)
        if masks.shape[-2:] != x.shape[-2:]:
            masks = F.interpolate(
                masks,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        boundary = None
        if boundary_logits is not None:
            boundary_logits_full = F.interpolate(
                boundary_logits,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            boundary = torch.sigmoid(boundary_logits_full)

        if self.classification_head is not None:
            labels = self.classification_head(semantic_features[-1])
            if self.return_boundary_logits:
                return masks, boundary_logits, labels
            if self.return_boundary:
                return masks, boundary, labels
            return masks, labels
        if self.return_boundary_logits:
            return masks, boundary_logits
        if self.return_boundary:
            return masks, boundary
        return masks
