from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv2d(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        bias: bool = False,
    ):
        if padding is None:
            padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=in_channels,
                bias=False,
            ),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias),
        )


class ConvBnAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
    ):
        padding = kernel_size // 2
        super().__init__(
            DepthwiseSeparableConv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


INTERACTION_MODES = ("gated", "concat")
DECODER_MODES = ("bidirectional", "topdown")
SCALE_FUSION_MODES = ("acsf", "concat", "mean")
BOUNDARY_MODES = ("full", "aux", "none")


class CrossBranchInteraction(nn.Module):
    """mode="gated": proposed gated bidirectional interaction.
    mode="concat": plain concatenation followed by the same 1x1 Conv-BN-ReLU (ablation)."""

    def __init__(self, channels: int, mode: str = "gated"):
        super().__init__()
        self.mode = mode
        if mode == "gated":
            self.semantic_to_detail = nn.Sequential(
                ConvBnAct(channels * 2, channels),
                nn.Conv2d(channels, channels, kernel_size=1),
                nn.Sigmoid(),
            )
            self.detail_to_semantic = nn.Sequential(
                ConvBnAct(channels * 2, channels),
                nn.Conv2d(channels, channels, kernel_size=1),
                nn.Sigmoid(),
            )
        self.integration = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, semantic: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        if self.mode == "concat":
            return self.integration(torch.cat((semantic, detail), dim=1))
        combined = torch.cat((semantic, detail), dim=1)
        detail_enhanced = detail * (1.0 + self.semantic_to_detail(combined))
        semantic_enhanced = semantic + self.detail_to_semantic(combined) * detail
        return self.integration(torch.cat((semantic_enhanced, detail_enhanced), dim=1))


class TopDownFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = ConvBnAct(channels * 2, channels, kernel_size=3)

    def forward(self, local: torch.Tensor, deeper: torch.Tensor) -> torch.Tensor:
        deeper = F.interpolate(
            deeper, size=local.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.block(torch.cat((local, deeper), dim=1))


class BottomUpFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.down = ConvBnAct(channels, channels, kernel_size=3, stride=2)
        self.fuse = ConvBnAct(channels * 2, channels, kernel_size=3)

    def forward(self, local: torch.Tensor, finer: torch.Tensor) -> torch.Tensor:
        down = self.down(finer)
        if down.shape[-2:] != local.shape[-2:]:
            down = F.interpolate(
                down, size=local.shape[-2:], mode="bilinear", align_corners=False
            )
        return self.fuse(torch.cat((local, down), dim=1))


class BCDFSegformerDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels: List[int],
        encoder_depth: int = 5,
        shared_channels: int = 64,
        detail_channels: Sequence[int] = (64, 128, 256, 256),
        interaction_mode: str = "gated",
        decoder_mode: str = "bidirectional",
        scale_fusion: str = "acsf",
        boundary_mode: str = "full",
        boundary_detach: bool = True,
    ):
        super().__init__()
        if encoder_depth < 3:
            raise ValueError("BCDF-Segformer decoder requires encoder depth >= 3.")
        for name, value, allowed in (
            ("interaction_mode", interaction_mode, INTERACTION_MODES),
            ("decoder_mode", decoder_mode, DECODER_MODES),
            ("scale_fusion", scale_fusion, SCALE_FUSION_MODES),
            ("boundary_mode", boundary_mode, BOUNDARY_MODES),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}.")
        self.interaction_mode = interaction_mode
        self.decoder_mode = decoder_mode
        self.scale_fusion = scale_fusion
        self.boundary_mode = boundary_mode
        self.boundary_detach = boundary_detach

        channel_list = [
            channel for channel in encoder_channels[1:] if channel > 0
        ]
        if len(channel_list) < 3:
            raise ValueError(
                "BCDF-Segformer requires an encoder with four hierarchical stages."
            )
        semantic_channels = channel_list[-4:]
        while len(semantic_channels) < 4:
            semantic_channels = semantic_channels + [semantic_channels[-1]]
        self.semantic_channels = semantic_channels
        self.detail_channels = tuple(detail_channels)
        self.shared_channels = shared_channels

        self.semantic_projection = nn.ModuleList(
            nn.Conv2d(channels, shared_channels, kernel_size=1)
            for channels in self.semantic_channels
        )
        self.detail_projection = nn.ModuleList(
            nn.Conv2d(channels, shared_channels, kernel_size=1)
            for channels in self.detail_channels
        )
        self.interaction = nn.ModuleList(
            CrossBranchInteraction(shared_channels, mode=interaction_mode)
            for _ in range(4)
        )
        self.top_down = nn.ModuleList(
            TopDownFusion(shared_channels) for _ in range(3)
        )
        if decoder_mode == "bidirectional":
            self.bottom_up = nn.ModuleList(
                BottomUpFusion(shared_channels) for _ in range(3)
            )

        if scale_fusion == "acsf":
            self.scale_head = nn.Conv2d(shared_channels * 4, 4, kernel_size=1)
        elif scale_fusion == "concat":
            self.scale_concat = nn.Sequential(
                nn.Conv2d(shared_channels * 4, shared_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(shared_channels),
                nn.ReLU(inplace=True),
            )
        if boundary_mode != "none":
            self.boundary_detail_projection = nn.Conv2d(
                detail_channels[0], shared_channels, kernel_size=1
            )
            self.boundary_block = nn.Sequential(
                ConvBnAct(shared_channels * 2, shared_channels, kernel_size=3),
                nn.Conv2d(shared_channels, 1, kernel_size=1),
            )
        if boundary_mode == "full":
            self.boundary_guidance = nn.Sequential(
                DepthwiseSeparableConv2d(1, 1, kernel_size=3, bias=True),
                nn.Sigmoid(),
            )
            self.boundary_refinement = DepthwiseSeparableConv2d(
                shared_channels, shared_channels, kernel_size=3
            )
        self.segmentation_channels = shared_channels

    def forward(
        self, semantic_features: List[torch.Tensor], detail_features: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        semantic_features = list(semantic_features)
        if len(semantic_features) > 1:
            semantic_features = semantic_features[1:]

        filtered_semantic_features = []
        for feature in semantic_features:
            if feature.shape[1] > 0:
                filtered_semantic_features.append(feature)
        semantic_features = filtered_semantic_features
        if len(semantic_features) > 4:
            semantic_features = semantic_features[-4:]
        if len(semantic_features) == 0:
            raise RuntimeError("BCDF-Segformer decoder received no semantic features.")
        while len(semantic_features) < 4:
            semantic_features.append(semantic_features[-1])
        if len(semantic_features) != 4:
            raise RuntimeError(
                "BCDF-Segformer decoder could not find four semantic feature stages."
            )
        if len(detail_features) != 4:
            raise RuntimeError("BCDF-Segformer detail branch must produce four stages.")

        projected_semantic = [
            self.semantic_projection[0](semantic_features[0]),
            self.semantic_projection[1](semantic_features[1]),
            self.semantic_projection[2](semantic_features[2]),
            self.semantic_projection[3](semantic_features[3]),
        ]
        projected_detail = [
            self.detail_projection[0](detail_features[0]),
            self.detail_projection[1](detail_features[1]),
            self.detail_projection[2](detail_features[2]),
            self.detail_projection[3](detail_features[3]),
        ]

        # Align the two branches before bidirectional interaction.
        aligned_detail = [
            F.interpolate(projected_detail[0], size=projected_semantic[0].shape[-2:], mode="bilinear", align_corners=False),
            F.interpolate(projected_detail[1], size=projected_semantic[1].shape[-2:], mode="bilinear", align_corners=False),
            F.interpolate(projected_detail[2], size=projected_semantic[2].shape[-2:], mode="bilinear", align_corners=False),
            F.interpolate(projected_detail[3], size=projected_semantic[3].shape[-2:], mode="bilinear", align_corners=False),
        ]

        z_features = [
            self.interaction[0](projected_semantic[0], aligned_detail[0]),
            self.interaction[1](projected_semantic[1], aligned_detail[1]),
            self.interaction[2](projected_semantic[2], aligned_detail[2]),
            self.interaction[3](projected_semantic[3], aligned_detail[3]),
        ]

        top_down = [
            z_features[0],
            z_features[1],
            z_features[2],
            z_features[3],
        ]
        top_down[2] = self.top_down[0](z_features[2], top_down[3])
        top_down[1] = self.top_down[1](z_features[1], top_down[2])
        top_down[0] = self.top_down[2](z_features[0], top_down[1])

        if self.decoder_mode == "bidirectional":
            u0 = top_down[0]
            u1 = self.bottom_up[0](top_down[1], u0)
            u2 = self.bottom_up[1](top_down[2], u1)
            u3 = self.bottom_up[2](top_down[3], u2)
            u_features = [u0, u1, u2, u3]
        else:
            u_features = top_down

        target_size = u_features[0].shape[-2:]
        aligned = [
            F.interpolate(
                feature,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            for feature in u_features
        ]
        if self.scale_fusion == "acsf":
            concatenated = torch.cat(aligned, dim=1)
            scale_logits = self.scale_head(concatenated)
            scale_weights = torch.softmax(scale_logits, dim=1)
            fused = torch.zeros_like(aligned[0])
            for i, feature in enumerate(aligned):
                fused = fused + scale_weights[:, i : i + 1] * feature
        elif self.scale_fusion == "concat":
            fused = self.scale_concat(torch.cat(aligned, dim=1))
        else:
            fused = sum(aligned) / len(aligned)

        if self.boundary_mode == "none":
            return fused, None

        boundary_detail = F.interpolate(
            detail_features[0],
            size=fused.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        boundary_detail = self.boundary_detail_projection(boundary_detail)
        boundary_features = torch.cat((fused, boundary_detail), dim=1)
        boundary_logits = self.boundary_block(boundary_features)
        if self.boundary_mode == "aux":
            # boundary head is supervised by its own loss but does not modulate features
            return fused, boundary_logits
        boundary_probability = torch.sigmoid(boundary_logits)
        if self.boundary_detach:
            boundary_probability = boundary_probability.detach()
        guidance = self.boundary_guidance(boundary_probability)
        refined = fused + self.boundary_refinement(fused * (1.0 + guidance))

        return refined, boundary_logits
