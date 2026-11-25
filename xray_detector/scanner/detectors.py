"""Detector response and system effects (spec section 4.6).

Transmission uses energy-integrating dual-energy sandwich arrays: a thin front scintillator (low
energy channel), a copper interlayer filter, and a thick back scintillator (high energy channel).
Backscatter uses large photon-counting plastic-scintillator panels next to the source.
"""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from xray_detector.physics.attenuation import linear_attenuation, linear_energy_absorption
from xray_detector.physics.materials import MATERIAL_SPECS, Material, MaterialSpec

CESIUM_IODIDE = MaterialSpec((("Cesium Iodide", 1.0),), 4.51)
"""CsI(Tl) scintillator."""
VINYLTOLUENE_SCINTILLATOR = MaterialSpec((("Plastic Scintillator (Vinyltoluene based)", 1.0),), 1.032)


def _absorbed_energy(layer: MaterialSpec, thickness_m: float, energies: tuple[float, ...]) -> NDArray:
    """Mean energy deposited per photon entering a layer [keV] (local-deposition approximation)."""
    mu = linear_attenuation(layer, energies)
    mu_en = linear_energy_absorption(layer, energies)
    return np.asarray(energies) * (mu_en / mu) * -np.expm1(-mu * thickness_m)


@dataclass(frozen=True, slots=True)
class DualEnergyDetectorSpec:
    scintillator: MaterialSpec = CESIUM_IODIDE
    front_thickness_m: float = 0.0005
    interlayer: MaterialSpec = MATERIAL_SPECS[Material.COPPER]
    interlayer_thickness_m: float = 0.0005
    back_thickness_m: float = 0.004

    def responses(self, energies: tuple[float, ...]) -> tuple[NDArray, NDArray]:
        """Absorbed energy per incident photon [keV] in the (low, high) energy layers."""
        front = _absorbed_energy(self.scintillator, thickness_m=self.front_thickness_m, energies=energies)
        through_front = np.exp(-linear_attenuation(self.scintillator, energies) * self.front_thickness_m)
        through_filter = np.exp(-linear_attenuation(self.interlayer, energies) * self.interlayer_thickness_m)
        back = (
            through_front
            * through_filter
            * _absorbed_energy(self.scintillator, thickness_m=self.back_thickness_m, energies=energies)
        )
        return front, back


@dataclass(frozen=True, slots=True)
class CountingDetectorSpec:
    """Large-area backscatter panels (sum of all panels of one view)."""

    scintillator: MaterialSpec = VINYLTOLUENE_SCINTILLATOR
    thickness_m: float = 0.025
    area_m2: float = 1.2

    def efficiency(self, energies: tuple[float, ...]) -> NDArray:
        """Probability that a photon reaching the panel interacts (and is counted)."""
        return -np.expm1(-linear_attenuation(self.scintillator, energies) * self.thickness_m)


@dataclass(frozen=True, slots=True)
class DetectorEffects:
    """System effects applied after the ideal signal is formed. Values are those of a typical,
    healthy line-scan system; replace them with the measured MTF, NPS and calibration data."""

    blur_rows_px: float = 0.6
    """Gaussian line-spread sigma along the detector line (crosstalk, focal-spot penumbra) [pixels]."""
    blur_columns_px: float = 0.45
    """Sigma along travel: beam slice width and motion during one integration period [pixels]."""
    afterglow: float = 0.005
    """Fraction of a line's signal that persists into the next line (CsI(Tl) afterglow at ~2 ms)."""
    gain_sigma: float = 0.003
    """Residual detector-element gain non-uniformity after flat-field correction (relative 1 sigma)."""
    dead_fraction_max: float = 0.001
    """Dead detector elements per scan drawn uniformly in [0, this]."""
    electronic_noise: float = 2e-5
    """Electronic noise 1-sigma relative to the unattenuated (flat-field) signal."""
    adc_bits: int = 16
    flat_field_fraction: float = 0.8
    """Unattenuated signal as a fraction of ADC full scale (head-room for gain drift)."""
    scatter_to_primary: float = 0.005
    """Scatter reaching a collimated line detector, as a fraction of the locally averaged primary signal
    (calibrate with Geant4 / measurement: it sets the usable penetration and dual-energy range)."""
    scatter_kernel_m: float = 0.15
    """Gaussian sigma of the scatter kernel along the detector line, at the detector."""


GAUSSIAN_KERNEL_RADIUS_SIGMAS = 4.0
AFTERGLOW_TAPS = 4
"""Afterglow IIR truncated to this many taps (fraction^4 is negligible for realistic fractions)."""


def _gaussian_kernel(sigma: float, device: torch.device) -> Tensor:
    radius = max(1, int(np.ceil(GAUSSIAN_KERNEL_RADIUS_SIGMAS * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def _filter_last_axis(signal: Tensor, kernel: Tensor, left: int, right: int) -> Tensor:
    """1-D correlation along the last axis with edge replication."""
    shape = signal.shape
    flat = signal.reshape(-1, 1, shape[-1])
    padded = torch.nn.functional.pad(flat, (left, right), mode="replicate")
    return torch.nn.functional.conv1d(padded, kernel.view(1, 1, -1)).reshape(shape)


def blur(signal: Tensor, sigma_rows: float, sigma_columns: float) -> Tensor:
    """Separable Gaussian point-spread function over (..., rows, columns)."""
    out = signal

    if sigma_columns > 0:
        kernel = _gaussian_kernel(sigma_columns, signal.device)
        out = _filter_last_axis(out, kernel=kernel, left=len(kernel) // 2, right=len(kernel) // 2)

    if sigma_rows > 0:
        kernel = _gaussian_kernel(sigma_rows, signal.device)
        out = _filter_last_axis(
            out.transpose(-1, -2).contiguous(), kernel=kernel, left=len(kernel) // 2, right=len(kernel) // 2
        ).transpose(-1, -2)

    return out


def afterglow(signal: Tensor, fraction: float) -> Tensor:
    """First-order lag along acquisition time (columns, acquisition order), unit DC gain:
    y[j] = (1 - f) x[j] + f y[j-1], realised as a truncated causal FIR."""

    if fraction <= 0:
        return signal

    taps = (1.0 - fraction) * fraction ** torch.arange(AFTERGLOW_TAPS, device=signal.device, dtype=torch.float32)
    taps = taps / taps.sum()
    return _filter_last_axis(signal, kernel=taps.flip(0), left=AFTERGLOW_TAPS - 1, right=0)


def detector_element_gains(
    shape: tuple[int, ...], gain_sigma: float, dead_fraction: float, generator: torch.Generator, device: torch.device
) -> Tensor:
    """Per-element relative gains (residual non-uniformity) with a fraction of dead elements (gain 0)."""
    gains = 1.0 + gain_sigma * torch.randn(shape, generator=generator, device=device)
    dead = torch.rand(shape, generator=generator, device=device) < dead_fraction
    return torch.where(dead, torch.zeros_like(gains), gains)


def quantize_and_log(signal: Tensor, flat: Tensor, effects: DetectorEffects) -> Tensor:
    """ADC digitisation followed by the flat-field normalisation and log transform: A = -ln(I / I0)."""
    full_scale = 2**effects.adc_bits - 1
    counts_per_flat = effects.flat_field_fraction * full_scale
    adc = torch.clamp(torch.round(signal / flat * counts_per_flat), 1.0, full_scale)
    return -torch.log(adc / counts_per_flat)


def device_generator(rng: np.random.Generator, device: torch.device) -> torch.Generator:
    """A torch generator on `device`, seeded from the sample's numpy generator (reproducible per sample)."""
    generator = torch.Generator(device=device)
    generator.manual_seed(int(rng.integers(0, 2**62)))
    return generator
