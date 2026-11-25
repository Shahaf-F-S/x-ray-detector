"""Network input encoding and physics-consistent augmentation of view images.

Every view is encoded as a 3-channel float tensor in [0, 1] (compatible with ImageNet backbones):
  transmission: [A_high / A_max, A_low / A_max, Z-proxy], Z-proxy = (A_low / A_high - R_lo) / (R_hi - R_lo)
                (0 where the object is too thin for a meaningful ratio);
  backscatter:  normalised intensity replicated three times.
With the model prior (`EncodingSpec.model_prior`) two channels follow: the high-energy residual against the
registered empty-vehicle reference of the identified model (0.5 = no difference), and the projection of the
model's normally empty volumes. Without a prior (vehicle not identified, backscatter views) they read "no
difference, no cavity"; training withholds the prior at random so the network also works then.
Augmentations only model effects the real scanner produces (spec 5.4.2): gain drift, extra noise,
speed-measurement stretch, dead detector rows and, for top views, a left-right mirror. Geometric augmentations
apply to the prior as well (registration compensates speed errors); gain and noise only to the scan.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.ndimage import zoom

from xray_detector.data.sample import HIGH_ENERGY, LOW_ENERGY, ModelPrior, ViewImage
from xray_detector.scanner.geometry import Modality, ScanView

ENCODED_CHANNELS = 3
PRIOR_CHANNELS = 2
NO_DIFFERENCE = 0.5
"""Residual channel value of a pixel that matches the reference."""


@dataclass(frozen=True, slots=True)
class EncodingSpec:
    attenuation_max: float = 8.0
    """Attenuation mapped to 1.0 (denser material saturates)."""
    ratio_low: float = 1.0
    ratio_high: float = 1.6
    """Dual-energy ratio range mapped to the Z-proxy channel (organic ~1.09, steel 1.15-1.8)."""
    min_attenuation_for_ratio: float = 0.05
    backscatter_max: float = 1.5
    model_prior: bool = False
    """Add the model-prior channels (residual against the reference, cavity mask)."""
    residual_range: float = 4.0
    """High-energy residual mapped from [-range, +range] to [0, 1]."""

    @property
    def channels(self) -> int:
        return ENCODED_CHANNELS + (PRIOR_CHANNELS if self.model_prior else 0)


def encode_view(
    data: NDArray[np.float32], view: ScanView, spec: EncodingSpec = EncodingSpec(), prior: ModelPrior | None = None
) -> torch.Tensor:
    """(C, H, W) raw view data -> (spec.channels, H, W) float tensor in [0, 1]."""
    channels = _scan_channels(data, view=view, spec=spec)

    if spec.model_prior:
        channels = np.concatenate([channels, _prior_channels(data, prior=prior, spec=spec)])

    return torch.from_numpy(np.clip(channels, 0.0, 1.0).astype(np.float32))


def _scan_channels(data: NDArray[np.float32], view: ScanView, spec: EncodingSpec) -> NDArray:
    if view.modality != Modality.TRANSMISSION:
        return np.repeat(data[:1] / spec.backscatter_max, ENCODED_CHANNELS, axis=0)

    a_low, a_high = data[LOW_ENERGY], data[HIGH_ENERGY]
    ratio = a_low / np.maximum(a_high, spec.min_attenuation_for_ratio)
    z_proxy = np.where(
        a_high > spec.min_attenuation_for_ratio, (ratio - spec.ratio_low) / (spec.ratio_high - spec.ratio_low), 0.0
    )
    return np.stack([a_high / spec.attenuation_max, a_low / spec.attenuation_max, z_proxy])


def _prior_channels(data: NDArray[np.float32], prior: ModelPrior | None, spec: EncodingSpec) -> NDArray:
    if prior is None:
        return np.stack([np.full(data.shape[1:], NO_DIFFERENCE), np.zeros(data.shape[1:])])

    residual = data[HIGH_ENERGY] - prior.reference[HIGH_ENERGY]
    return np.stack([NO_DIFFERENCE + residual / (2.0 * spec.residual_range), prior.cavities.astype(np.float32)])


@dataclass(frozen=True, slots=True)
class AugmentationSpec:
    gain_sigma: float = 0.02
    """Relative 1-sigma gain drift applied to attenuation (transmission) or intensity (backscatter)."""
    noise_sigma_max: float = 0.03
    """Extra Gaussian noise, sigma drawn uniformly in [0, max] (raw-data units)."""
    stretch_range: tuple[float, float] = (0.96, 1.04)
    """Horizontal scale factor (speed-measurement error)."""
    dead_rows_max: int = 3
    lateral_flip_probability: float = 0.5
    """Top views only: mirror left/right (left- and right-hand-drive vehicles both exist)."""
    prior_dropout: float = 0.1
    """Probability of withholding the model prior (vehicles that could not be identified at the lane)."""


def augment(
    image: ViewImage,
    boxes: NDArray[np.float32],
    rng: np.random.Generator,
    spec: AugmentationSpec = AugmentationSpec(),
    prior: ModelPrior | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32], ModelPrior | None]:
    """Physically plausible augmentation of raw view data, its boxes and its model prior."""
    data, boxes = image.data * (1.0 + rng.normal(0.0, spec.gain_sigma)), boxes.copy()
    data = data + rng.normal(0.0, rng.uniform(0.0, spec.noise_sigma_max), data.shape).astype(np.float32)
    stretch = rng.uniform(*spec.stretch_range)
    data = zoom(data, (1.0, 1.0, stretch), order=1)
    boxes[:, [0, 2]] *= data.shape[2] / image.data.shape[2]
    prior = _stretched(prior, stretch) if prior is not None else None

    for row in rng.integers(0, data.shape[1], rng.integers(0, spec.dead_rows_max + 1)):
        data[:, row, :] = data.max() if image.view.modality == Modality.TRANSMISSION else 0.0

    if image.view.is_top and rng.random() < spec.lateral_flip_probability:
        data, prior = data[:, ::-1, :], _flipped(prior) if prior is not None else None
        boxes[:, [1, 3]] = data.shape[1] - boxes[:, [3, 1]]

    prior = None if rng.random() < spec.prior_dropout else prior
    return np.ascontiguousarray(data, dtype=np.float32), boxes, prior


def _stretched(prior: ModelPrior, stretch: float) -> ModelPrior:
    return replace(
        prior,
        reference=zoom(prior.reference, (1.0, 1.0, stretch), order=1),
        cavities=zoom(prior.cavities, (1.0, stretch), order=0),
    )


def _flipped(prior: ModelPrior) -> ModelPrior:
    return replace(
        prior,
        reference=np.ascontiguousarray(prior.reference[:, ::-1, :]),
        cavities=np.ascontiguousarray(prior.cavities[::-1, :]),
    )
