"""How the detector sees a view: the image as network input channels.

  transmission: [A_high / A_max, A_low / A_max, Z-proxy], Z-proxy = (A_low / A_high - R_lo) / (R_hi - R_lo)
                (0 where the object is too thin for a meaningful ratio);
  backscatter:  normalised intensity (the 3-D detector takes one channel of it).
With the model prior (`EncodingSpec.model_prior`) two channels follow: the high-energy residual against the
registered empty-vehicle reference of the identified model (0.5 = no difference), and the projection of the
model's normally empty volumes. Without a prior (vehicle not identified) they read "no difference, no cavity";
training withholds the prior at random so the network also works then. Augmentation is applied by the 3-D
dataset (`volumetric.dataset`), consistently in every view.
"""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from xray_detector.data.sample import HIGH_ENERGY, LOW_ENERGY, ModelPrior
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
