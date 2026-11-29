"""How the detector sees a view: the image as network input channels.

  transmission: [A_high / A_max, A_low / A_max, Z-proxy], Z-proxy = (A_low / A_high - R_lo) / (R_hi - R_lo)
                (0 where the object is too thin for a meaningful ratio);
  backscatter:  normalised intensity.

The detector sees the scan alone: nothing about the vehicle's make or model. Augmentation is applied by the 3-D
dataset (`volumetric.dataset`), consistently in every view.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

from xray_detector.data.sample import HIGH_ENERGY, LOW_ENERGY
from xray_detector.scanner.geometry import Modality, ScanView

TRANSMISSION_CHANNELS: Final = 3
"""High and low energy, and the material proxy."""
BACKSCATTER_CHANNELS: Final = 1
"""Normalised intensity."""
ENCODED_HIGH_ENERGY: Final = 0
"""Channel of an encoded transmission view that holds the high-energy attenuation."""
ENCODED_MATERIAL: Final = 2
"""Channel of an encoded transmission view that holds the material proxy."""
ENCODED_BACKSCATTER: Final = 0
"""Channel of an encoded backscatter view that holds the intensity."""


@dataclass(frozen=True, slots=True)
class EncodingSpec:
    attenuation_max: float = 8.0
    """Attenuation mapped to 1.0 (denser material saturates)."""
    ratio_low: float = 1.0
    ratio_high: float = 1.6
    """Dual-energy ratio range mapped to the Z-proxy channel (organic ~1.09, steel 1.15-1.8)."""
    min_attenuation_for_ratio: float = 0.05
    backscatter_max: float = 1.5
    """Normalised backscatter intensity mapped to 1.0."""


def encode_view(
    data: NDArray[np.float32], view: ScanView, spec: EncodingSpec = EncodingSpec()
) -> torch.Tensor:
    """(C, H, W) raw view data -> (TRANSMISSION_CHANNELS or BACKSCATTER_CHANNELS, H, W) float tensor in [0, 1]."""

    if view.modality != Modality.TRANSMISSION:
        channels = data[:BACKSCATTER_CHANNELS] / spec.backscatter_max

    else:
        a_low, a_high = data[LOW_ENERGY], data[HIGH_ENERGY]
        ratio = a_low / np.maximum(a_high, spec.min_attenuation_for_ratio)
        z_proxy = np.where(
            a_high > spec.min_attenuation_for_ratio,
            (ratio - spec.ratio_low) / (spec.ratio_high - spec.ratio_low), 0.0
        )
        channels = np.stack(
            [a_high / spec.attenuation_max, a_low / spec.attenuation_max, z_proxy]
        )

    return torch.from_numpy(np.clip(channels, 0.0, 1.0).astype(np.float32))
