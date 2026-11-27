from typing import Dict, List, Sequence

import torch
import torch.nn as nn

from ._base import EncoderMixin


class ConvBnAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 3,
    ):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.first = ConvBnAct(channels, channels)
        self.second = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.second(self.first(x)))


class BCDFDetailEncoder(nn.Module, EncoderMixin):
    """Lightweight hierarchical convolutional detail encoder for BCDF-Segformer."""

    def __init__(
        self,
        out_channels: List[int],
        depth: int = 5,
        output_stride: int = 32,
        in_channels: int = 3,
        detail_channels: Sequence[int] = (64, 128, 256, 256),
        **kwargs,
    ):
        super().__init__()
        if depth < 1 or depth > 5:
            raise ValueError(
                f"BCDFDetailEncoder depth should be in range [1, 5], got {depth}"
            )
        if len(detail_channels) != 4:
            raise ValueError("BCDF detail encoder requires exactly four stages.")

        self._depth = depth
        self._in_channels = in_channels
        self._output_stride = output_stride
        self._out_channels = [
            in_channels,
            32,
            int(detail_channels[0]),
            int(detail_channels[1]),
            int(detail_channels[2]),
            int(detail_channels[3]),
        ]

        channels = tuple(detail_channels)
        stem_channels = 32
        self.stem = ConvBnAct(in_channels, stem_channels, stride=2)
        self.stages = nn.ModuleList()
        previous = stem_channels
        for out_channels in channels:
            stage = nn.Sequential(
                ConvBnAct(previous, out_channels, stride=2),
                ResidualBlock(out_channels),
            )
            self.stages.append(stage)
            previous = out_channels

    def get_stages(self) -> Dict[int, Sequence[nn.Module]]:
        return {
            2: [self.stem],
            4: [self.stages[0]],
            8: [self.stages[1]],
            16: [self.stages[2]],
            32: [self.stages[3]],
        }

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = [x]
        feature = self.stem(x)
        features.append(feature)
        for index, stage in enumerate(self.stages):
            if self._depth >= index + 2:
                feature = stage(feature)
                features.append(feature)
        return features


bcdf_detail_encoders = {
    "bcdf_detail_b0": {
        "encoder": BCDFDetailEncoder,
        "pretrained_settings": {},
        "params": {
            "out_channels": [3, 32, 64, 128, 256, 256],
            "depth": 5,
            "detail_channels": (64, 128, 256, 256),
        },
    },
}
