"""Training targets, loss and decoding of the 3-D detector (CenterNet in a voxel grid).

Every labelled object is a Gaussian bump on its class's heat map at its centre voxel, with a spread of a sixth
of its size per axis (at least SIGMA_MIN_VOXELS), so a person and a pistol both get a peak of their own
scale. The centre voxel also carries the regression targets: the centre's offset within the voxel and the
logarithm of the box size.

Labels are `DetectionClass` values everywhere, in the targets and in the decoded detections; only this module
maps them to heat-map channels (channel k is `CLASSES[k]`).
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
import torch.nn.functional as F

from xray_detector.scene.labels import DetectionClass
from xray_detector.volumetric.dataset import CLASSES

SIGMA_MIN_VOXELS: Final = 0.8
SIGMA_PER_SIZE: Final = 1.0 / 6.0
GAUSSIAN_EXTENT: Final = 3.0
"""Bumps are written out to this many sigmas."""
FOCAL_ALPHA, FOCAL_BETA = 2.0, 4.0
PROBABILITY_EPSILON: Final = 1e-4
OFFSET_WEIGHT, SIZE_WEIGHT = 1.0, 0.2
PEAK_KERNEL: Final = 3
MAX_DETECTIONS: Final = 60
MIN_SCORE: Final = 0.02
CHANNEL_OF: Final = {int(c): k for k, c in enumerate(CLASSES)}
"""Heat-map channel of each class value."""


def heatmap_targets(
    centers: list[torch.Tensor],
    sizes: list[torch.Tensor],
    labels: list[torch.Tensor],
    shape: tuple,
    voxel_m: float,
    classes: int,
) -> torch.Tensor:
    """(B, classes, nx, ny, nz) Gaussian centre maps."""
    device = centers[0].device
    target = torch.zeros((len(centers), classes, *shape), device=device)

    for b, (c, s, k) in enumerate(zip(centers, sizes, labels)):
        for center, size, label in zip(c, s, k):
            sigma = torch.clamp(size / voxel_m * SIGMA_PER_SIZE, min=SIGMA_MIN_VOXELS)
            low = torch.clamp(torch.floor(center - GAUSSIAN_EXTENT * sigma), min=0).long()
            high = torch.minimum(
                torch.ceil(center + GAUSSIAN_EXTENT * sigma).long() + 1, torch.tensor(shape, device=device)
            )
            axes = [torch.arange(low[i], high[i], device=device) + 0.5 for i in range(3)]
            weights = [torch.exp(-0.5 * ((axes[i] - center[i]) / sigma[i]) ** 2) for i in range(3)]
            bump = weights[0][:, None, None] * weights[1][None, :, None] * weights[2][None, None, :]
            index = center.long().clamp(min=torch.zeros_like(low), max=torch.tensor(shape, device=device) - 1)
            bump = bump / bump[tuple(index - low)].clamp(min=PROBABILITY_EPSILON)
            channel = CHANNEL_OF[int(label)]
            region = target[b, channel, low[0] : high[0], low[1] : high[1], low[2] : high[2]]
            region.copy_(torch.maximum(region, bump.clamp(max=1.0)))

    return target


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CenterNet focal loss on centre maps, normalised by the number of objects."""
    p = torch.sigmoid(logits.float()).clamp(PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON)
    positive = target >= 1.0 - 1e-6
    positive_loss = torch.log(p) * (1 - p) ** FOCAL_ALPHA * positive
    negative_loss = torch.log(1 - p) * p**FOCAL_ALPHA * (1 - target) ** FOCAL_BETA * ~positive
    return -(positive_loss.sum() + negative_loss.sum()) / positive.sum().clamp(min=1)


def regression_loss(
    offset: torch.Tensor, log_size: torch.Tensor, centers: list[torch.Tensor], sizes: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """L1 losses of centre offset (voxels) and log size at each object's centre voxel."""
    offset_terms, size_terms = [], []

    for b, (c, s) in enumerate(zip(centers, sizes)):
        if len(c) == 0:
            continue

        index = c.long()
        i, j, k = index[:, 0], index[:, 1], index[:, 2]
        offset_terms.append(F.l1_loss(offset[b, :, i, j, k].T.float(), c - index - 0.5, reduction="sum"))
        size_terms.append(F.l1_loss(log_size[b, :, i, j, k].T.float(), torch.log(s), reduction="sum"))

    count = max(sum(len(c) for c in centers), 1)
    zero = offset.sum() * 0.0
    return sum(offset_terms, zero) / count, sum(size_terms, zero) / count


@dataclass(frozen=True)
class Losses:
    heatmap: torch.Tensor
    offset: torch.Tensor
    size: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.heatmap + OFFSET_WEIGHT * self.offset + SIZE_WEIGHT * self.size


def detection_losses(outputs: dict[str, torch.Tensor], batch, voxel_m: float) -> Losses:
    heatmap = outputs["heatmap"]
    target = heatmap_targets(
        batch.centers,
        sizes=batch.sizes,
        labels=batch.labels,
        shape=heatmap.shape[-3:],
        voxel_m=voxel_m,
        classes=heatmap.shape[1],
    )
    offset, size = regression_loss(
        outputs["offset"], log_size=outputs["size"], centers=batch.centers, sizes=batch.sizes
    )
    return Losses(heatmap=focal_loss(heatmap, target), offset=offset, size=size)


@dataclass(frozen=True)
class Detections:
    """Boxes of one passage in the vehicle frame."""

    centers_m: np.ndarray
    sizes_m: np.ndarray
    labels: np.ndarray
    """`DetectionClass` value of every detection."""
    scores: np.ndarray
    class_scores: dict[DetectionClass, float]
    """Passage-level score per class: the highest centre probability anywhere."""


@torch.no_grad()
def decode(
    outputs: dict[str, torch.Tensor], minimum_m: tuple, voxel_m: float, max_detections: int = MAX_DETECTIONS
) -> list[Detections]:
    probability = torch.sigmoid(outputs["heatmap"].float())
    peaks = probability * (probability == F.max_pool3d(probability, PEAK_KERNEL, stride=1, padding=PEAK_KERNEL // 2))
    batch, classes = probability.shape[:2]
    shape = probability.shape[-3:]
    scores, flat = peaks.reshape(batch, -1).topk(min(max_detections, peaks[0].numel()), dim=1)
    results = []

    for b in range(batch):
        keep = scores[b] >= MIN_SCORE
        index = flat[b][keep]
        channel = index // (shape[0] * shape[1] * shape[2])
        voxel = index % (shape[0] * shape[1] * shape[2])
        i, j, k = voxel // (shape[1] * shape[2]), (voxel // shape[2]) % shape[1], voxel % shape[2]
        grid = torch.stack([i, j, k], dim=1).float() + 0.5
        centers = grid + outputs["offset"][b, :, i, j, k].T.float()
        sizes = torch.exp(outputs["size"][b, :, i, j, k].T.float())
        results.append(
            Detections(
                centers_m=(centers * voxel_m).cpu().numpy() + np.asarray(minimum_m),
                sizes_m=sizes.cpu().numpy(),
                labels=np.array([int(c) for c in CLASSES], dtype=np.int64)[channel.cpu().numpy()],
                scores=scores[b][keep].cpu().numpy(),
                class_scores=dict(zip(CLASSES, probability[b].reshape(classes, -1).amax(dim=1).tolist(), strict=True)),
            )
        )

    return results
