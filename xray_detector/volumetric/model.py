"""The 3-D multi-view detector.

1. **View encoders** (2-D, group norm): one for transmission views (3 channels: dual-energy attenuation and
   material proxy) and one for backscatter views (1 channel), each shared by the views of its
   modality and told which view it sees by a learned per-view bias. A residual encoder to 1/16 resolution with a
   top-down path returns features at about 2 cm per pixel along the vehicle.
2. **Lifting**: every voxel samples each view's features where it projects (bilinear), plus a flag for whether
   the view covers it.
3. **Fusion** (3-D U-Net, 5 / 10 / 20 cm): intersects the evidence of the views and adds context.
4. **Heads** per voxel: a centre heat map per class, the offset of the centre within the voxel and the box size
   (CenterNet in 3-D).

Group norm keeps training independent of the batch size. The default width gives about 2.9 M parameters:
large enough to combine five views, small enough to generalize from thousands of passages.
"""

from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from torch import nn

from xray_detector.detection.encoding import BACKSCATTER_CHANNELS, TRANSMISSION_CHANNELS
from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.volumetric.dataset import CLASSES, VIEWS

INITIAL_CENTRE_PROBABILITY: Final = 0.01
"""Centre probability the heat map starts from (focal-loss initialisation of its bias)."""
OFFSET_CHANNELS = SIZE_CHANNELS = 3


@dataclass(frozen=True)
class VolumeModelConfig:
    width: int = 32
    """Base channels of the view encoders (stages: 1, 2, 3, 4 x width)."""
    view_features: int = 16
    """Channels each view contributes to every voxel."""
    volume_width: int = 32
    """Base channels of the 3-D network: half of it at the voxel size, 1.5x and 2x at 2x and 4x the voxel size."""
    groups: int = 8
    num_classes: int = len(CLASSES)


def _norm(channels: int, groups: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(groups, channels), channels)


class _Residual2d(nn.Module):
    def __init__(self, channels: int, groups: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            _norm(channels, groups),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            _norm(channels, groups),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.body(x))


def _down2d(cin: int, cout: int, groups: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), _norm(cout, groups), nn.ReLU(True))


class ViewEncoder(nn.Module):
    """2-D residual encoder with a top-down path; output at stride `output_stride` (2 or 4)."""

    def __init__(self, in_channels: int, width: int, out_channels: int, output_stride: int, groups: int) -> None:
        super().__init__()
        widths = [width, 2 * width, 3 * width, 4 * width]
        self.output_stride = output_stride
        self.stages = nn.ModuleList(
            [
                _down2d(in_channels, cout=widths[0], groups=groups),  # Half resolution: a plain stem.
                nn.Sequential(_down2d(widths[0], cout=widths[1], groups=groups), _Residual2d(widths[1], groups)),
                nn.Sequential(_down2d(widths[1], cout=widths[2], groups=groups), _Residual2d(widths[2], groups)),
                nn.Sequential(
                    _down2d(widths[2], cout=widths[3], groups=groups),
                    _Residual2d(widths[3], groups),
                    _Residual2d(widths[3], groups),
                ),
            ]
        )
        self.lateral = nn.ModuleList([nn.Conv2d(w, out_channels, 1) for w in widths])
        self.smooth = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), _norm(out_channels, groups), nn.ReLU(True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []

        for stage in self.stages:
            x = stage(x)
            features.append(x)

        last = 0 if self.output_stride == 2 else 1
        out = self.lateral[-1](features[-1])

        for level in range(len(features) - 2, last - 1, -1):
            skip = self.lateral[level](features[level])
            out = skip + F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)

        return self.smooth(out)


class _Residual3d(nn.Module):
    def __init__(self, channels: int, groups: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            _norm(channels, groups),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            _norm(channels, groups),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.body(x))


def _conv3d(cin: int, cout: int, groups: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False), _norm(cout, groups), nn.ReLU(True)
    )


class FusionUNet(nn.Module):
    """3-D U-Net over the lifted views: 1x, 2x and 4x the voxel size. Residual blocks work at 2x and 4x; the full
    resolution keeps only the stem and the merge (it holds most of the memory and time)."""

    def __init__(self, in_channels: int, width: int, groups: int) -> None:
        super().__init__()
        w0, w1, w2 = width // 2, int(1.5 * width), 2 * width
        self.stem = nn.Sequential(nn.Conv3d(in_channels, w0, 1, bias=False), _norm(w0, groups), nn.ReLU(True))
        self.level1 = nn.Sequential(_conv3d(w0, cout=w1, groups=groups, stride=2), _Residual3d(w1, groups))
        self.level2 = nn.Sequential(
            _conv3d(w1, cout=w2, groups=groups, stride=2), _Residual3d(w2, groups), _Residual3d(w2, groups)
        )
        self.up1 = _conv3d(w2 + w1, cout=w1, groups=groups)
        self.up0 = _conv3d(w1 + w0, cout=w0, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)
        x1 = self.level1(x0)
        x2 = self.level2(x1)
        y1 = self.up1(torch.cat([x1, F.interpolate(x2, size=x1.shape[-3:], mode="trilinear")], dim=1))
        return self.up0(torch.cat([x0, F.interpolate(y1, size=x0.shape[-3:], mode="trilinear")], dim=1))


class DetectionHead(nn.Module):
    """One shared 3x3x3 layer, then per-voxel class logits, centre offsets and log sizes (shared to save memory:
    the full-resolution volume dominates it)."""

    def __init__(self, width: int, classes: int) -> None:
        super().__init__()
        self.classes = classes
        self.shared = nn.Sequential(nn.Conv3d(width, width, 3, padding=1), nn.ReLU(True))
        self.out = nn.Conv3d(width, classes + OFFSET_CHANNELS + SIZE_CHANNELS, 1)

        with torch.no_grad():
            self.out.bias.zero_()
            self.out.bias[:classes] = float(torch.logit(torch.tensor(INITIAL_CENTRE_PROBABILITY)))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.out(self.shared(x))
        k = self.classes
        return {"heatmap": out[:, :k], "offset": out[:, k : k + OFFSET_CHANNELS], "size": out[:, k + OFFSET_CHANNELS :]}


class VolumeDetector(nn.Module):
    def __init__(self, config: VolumeModelConfig = VolumeModelConfig()) -> None:
        super().__init__()
        self.config = config
        c, g = config.view_features, config.groups
        self.encoders = nn.ModuleDict(
            {
                Modality.TRANSMISSION.value: ViewEncoder(
                    TRANSMISSION_CHANNELS, config.width, c, output_stride=4, groups=g
                ),
                Modality.BACKSCATTER.value: ViewEncoder(
                    BACKSCATTER_CHANNELS, config.width, c, output_stride=2, groups=g
                ),
            }
        )
        self.view_bias = nn.Parameter(torch.zeros(len(VIEWS), c))
        self.fusion = FusionUNet(len(VIEWS) * (c + 1), config.volume_width, g)
        self.head = DetectionHead(config.volume_width // 2, classes=config.num_classes)
        self.encoders.to(memory_format=torch.channels_last)
        self.fusion.to(memory_format=torch.channels_last_3d)
        self.head.to(memory_format=torch.channels_last_3d)

    def forward(self, images: dict[ScanView, torch.Tensor], grids: torch.Tensor) -> dict[str, torch.Tensor]:
        """`images`: view -> (B, C, H, W); `grids`: (B, views, nx, ny, nz, 2). Returns per-voxel heat-map logits
        (B, classes, nx, ny, nz), centre offsets (B, 3, ...) in voxels and log sizes (B, 3, ...) in metres."""
        lifted = [self._lift(images[view], grids[:, v], index=v, view=view) for v, view in enumerate(VIEWS)]
        fused = self.fusion(torch.cat(lifted, dim=1).contiguous(memory_format=torch.channels_last_3d))
        return self.head(fused)

    def _lift(self, image: torch.Tensor, grid: torch.Tensor, index: int, view: ScanView) -> torch.Tensor:
        encoder = self.encoders[view.modality.value]
        features = (
            encoder(image.contiguous(memory_format=torch.channels_last)) + self.view_bias[index][None, :, None, None]
        )
        return lift(features, grid=grid)


def lift(features: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Every voxel samples a view's (B, C, H, W) features where it projects (bilinear, zero outside the view), plus
    a flag for whether the view covers it: (B, C + 1, nx, ny, nz), the flag last. `grid`: (B, nx, ny, nz, 2)
    `grid_sample` coordinates of every voxel in the view."""
    batch, nx, ny, nz, _ = grid.shape
    flat = grid.reshape(batch, nx, ny * nz, 2).to(features.dtype)
    sampled = F.grid_sample(features, flat, mode="bilinear", padding_mode="zeros", align_corners=False)
    covered = (flat.abs() <= 1.0).all(dim=-1, keepdim=True).permute(0, 3, 1, 2).to(features.dtype)
    return torch.cat([sampled, covered], dim=1).reshape(batch, -1, nx, ny, nz)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
