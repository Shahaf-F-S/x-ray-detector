"""Drive-through motion: line acquisition positions, speed measurement error and resampling.

The vehicle passes the fixed scan plane while the detectors read out at a constant line rate.
True column positions follow the (fluctuating) speed; the system reconstructs them from a radar
speed measurement with a small bias and resamples onto a uniform output grid. The residual
stretch is therefore physically consistent between images and labels.
"""

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from xray_detector.scanner.geometry import ColumnGrid
from xray_detector.units import MPS_PER_KMH


@dataclass(frozen=True, slots=True)
class MotionSpec:
    """Lane operating envelope and sensor accuracy."""

    nominal_speed_kmh: float = 8.0
    speed_range_kmh: tuple[float, float] = (5.0, 12.0)
    """Admissible scan speeds; the beam interlock switches off outside this range."""
    speed_fluctuation: float = 0.08
    """Relative amplitude of speed variation during a scan (driver throttle modulation)."""
    fluctuation_period_s: tuple[float, float] = (1.0, 4.0)
    speed_measurement_sigma: float = 0.005
    """Relative 1-sigma bias of the Doppler radar speed measurement."""
    lateral_offset_sigma_m: float = 0.08
    lateral_offset_limit_m: float = 0.20
    """Guide curbs keep the vehicle within this distance of the lane centre line."""
    front_margin_m: float = 0.25
    """Output window extends this far in front of the front bumper."""
    window_length_m: float = 6.40
    """Fixed output window length (fits the longest supported vehicle with margins)."""


@dataclass(frozen=True, slots=True)
class VehicleMotion:
    """Motion of one vehicle through the portal (sampled per scan)."""

    mean_speed_mps: float
    fluctuation: float
    period_s: float
    phase_rad: float
    lateral_offset_m: float
    speed_bias: float
    """Relative error of the measured speed (measured = true x (1 + bias))."""

    @classmethod
    def sample(cls, spec: MotionSpec, rng: np.random.Generator) -> VehicleMotion:
        low, high = spec.speed_range_kmh
        speed = np.clip(rng.normal(spec.nominal_speed_kmh, 0.15 * spec.nominal_speed_kmh), low, high)
        offset = np.clip(
            rng.normal(0.0, spec.lateral_offset_sigma_m), -spec.lateral_offset_limit_m, spec.lateral_offset_limit_m
        )
        return cls(
            mean_speed_mps=float(speed * MPS_PER_KMH),
            fluctuation=float(rng.uniform(0.0, spec.speed_fluctuation)),
            period_s=float(rng.uniform(*spec.fluctuation_period_s)),
            phase_rad=float(rng.uniform(0.0, 2 * np.pi)),
            lateral_offset_m=float(offset),
            speed_bias=float(rng.normal(0.0, spec.speed_measurement_sigma)),
        )

    @classmethod
    def steady(cls, speed_kmh: float = 8.0, lateral_offset_m: float = 0.0) -> VehicleMotion:
        """Constant speed, perfectly measured (for tests and calibration objects)."""
        return cls(
            mean_speed_mps=speed_kmh * MPS_PER_KMH,
            fluctuation=0.0,
            period_s=1.0,
            phase_rad=0.0,
            lateral_offset_m=lateral_offset_m,
            speed_bias=0.0,
        )

    def distance_travelled(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Integral of v(t) = v_mean (1 + a sin(2 pi t / T + phase))."""
        w = 2 * np.pi / self.period_s
        return self.mean_speed_mps * (
            t - self.fluctuation / w * (np.cos(w * t + self.phase_rad) - np.cos(self.phase_rad))
        )


@dataclass(frozen=True)
class Acquisition:
    """Per-line vehicle-frame position of the scan plane: true and as measured by the system."""

    true_x: NDArray[np.float64]
    measured_x: NDArray[np.float64]


def acquire(motion: VehicleMotion, line_rate_hz: float, grid: ColumnGrid) -> Acquisition:
    """Line positions covering `grid` (front first) plus one pitch of margin on each side."""
    x_start = grid.centers[-1] + grid.pitch_m
    x_stop = grid.centers[0] - grid.pitch_m
    duration = 1.3 * (x_start - x_stop) / (motion.mean_speed_mps * (1 - motion.fluctuation))
    t = np.arange(0.0, duration, 1.0 / line_rate_hz)
    travelled = motion.distance_travelled(t)
    true_x = x_start - travelled
    keep = true_x >= x_stop
    return Acquisition(true_x[keep], (x_start - (1 + motion.speed_bias) * travelled)[keep])


@dataclass(frozen=True)
class ColumnResampler:
    """Linear resampling of acquired lines (last axis, front first) onto the uniform output grid.

    Uses the *measured* line positions, as the real system does; works on numpy arrays and torch tensors.
    """

    index: NDArray[np.int64]
    weight: NDArray[np.float32]

    @classmethod
    def create(cls, acquisition: Acquisition, grid: ColumnGrid) -> ColumnResampler:
        x = acquisition.measured_x[::-1]
        index = np.clip(np.searchsorted(x, grid.centers) - 1, 0, len(x) - 2)
        weight = np.clip((grid.centers - x[index]) / (x[index + 1] - x[index]), 0.0, 1.0)
        n = len(x)
        # Indices refer to the original (front-first) line order.
        return cls((n - 1 - index).astype(np.int64), weight.astype(np.float32))

    def __call__(self, data):
        if isinstance(data, torch.Tensor):
            index = torch.as_tensor(self.index, device=data.device)
            weight = torch.as_tensor(self.weight, device=data.device)
            return data[..., index] * (1.0 - weight) + data[..., index - 1] * weight

        return data[..., self.index] * (1.0 - self.weight) + data[..., self.index - 1] * self.weight
