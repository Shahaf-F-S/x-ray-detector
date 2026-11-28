"""Dual-energy fan-beam transmission view.

Physics chain per detector element and scan line (spec 2.2, 4.6):
  1. exact per-material path lengths L_m along the source-to-element ray (analytic ray tracing);
  2. polychromatic Beer-Lambert: N(E) = N0(E) exp(-sum_m mu_m(E) L_m), N0 from the SpekPy spectrum,
     tube current, line period, element area and inverse-square distance;
  3. energy-integrating sandwich detector: S_k = sum_E N(E) D_k(E), variance sum_E N(E) D_k(E)^2
     (compound Poisson), for the low (front) and high (back) layers;
  4. scatter (kernel model), geometric blur, quantum + electronic noise, detector crosstalk,
     gain non-uniformity / dead elements, afterglow, ADC, flat-field + log;
  5. speed-corrected resampling to a uniform column pitch.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from xray_detector.physics.attenuation import material_attenuation_table
from xray_detector.physics.materials import Material
from xray_detector.physics.spectrum import EnergyGrid, Spectrum, TubeSpec, tube_spectrum
from xray_detector.scanner.detectors import (
    DetectorEffects,
    DualEnergyDetectorSpec,
    afterglow,
    blur,
    detector_element_gains,
    device_generator,
    quantize_and_log,
)
from xray_detector.scanner.geometry import ColumnGrid, FanGeometry, ScanView, scan_rays
from xray_detector.scanner.motion import ColumnResampler, VehicleMotion, acquire
from xray_detector.scanner.tracing import PathLengthReducer, trace
from xray_detector.scanner.views import MIN_FOOTPRINT_CHORD_M, DeviceScene, ViewScan, extract_footprints

LOW_ENERGY_CHANNEL, HIGH_ENERGY_CHANNEL = 0, 1
MIN_ENERGY_KEV = 10.0
"""Photons below this energy never reach the detector through the tube filtration."""
KV_HEADROOM = 1.03
"""Energy grid extends 3 % above the nominal kVp to accommodate high-voltage drift."""


@dataclass(frozen=True)
class TransmissionViewSpec:
    view: ScanView
    tube: TubeSpec
    fan: FanGeometry
    """Source position and the detector array (one element per image row)."""
    slice_width_m: float
    """Detector element aperture along the direction of travel (collimated fan thickness at the detector)."""
    line_rate_hz: float
    output_pitch_m: float
    detector: DualEnergyDetectorSpec = DualEnergyDetectorSpec()
    effects: DetectorEffects = DetectorEffects()
    energy_bin_kev: float = 4.0

    @cached_property
    def energy_grid(self) -> EnergyGrid:
        return EnergyGrid(min_kev=MIN_ENERGY_KEV, max_kev=self.tube.peak_kv * KV_HEADROOM, bin_kev=self.energy_bin_kev)

    @property
    def element_area_m2(self) -> float:
        return self.fan.sample_pitch_m * self.slice_width_m

    @property
    def line_charge_mas(self) -> float:
        """Tube charge delivered during one detector integration period."""
        return self.tube.current_ma / self.line_rate_hz

    def spectrum(self, kv_offset: float = 0.0) -> Spectrum:
        return tube_spectrum(self.tube.with_kv_offset(kv_offset), self.energy_grid)


@dataclass(frozen=True, slots=True)
class TubeState:
    """Per-scan deviation of the X-ray tube from its calibrated operating point."""

    kv_offset: float = 0.0
    """Relative high-voltage error (kVp drift)."""
    output_drift: float = 0.0
    """Relative tube output change since the last flat-field calibration."""


def lines_to_image(per_ray: Tensor, n_lines: int, n_rows: int) -> Tensor:
    """(R, K) per-ray values in column-major ray order -> (K, rows, lines)."""
    return per_ray.T.reshape(-1, n_lines, n_rows).transpose(1, 2)


class TransmissionSimulator:
    """Simulates one dual-energy transmission view of a scene."""

    def __init__(self, spec: TransmissionViewSpec, device: torch.device) -> None:
        self.spec, self.device = spec, device
        energies = spec.energy_grid.key
        as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        self.mu = as_tensor(material_attenuation_table(energies))
        self.response = np.stack(spec.detector.responses(energies))
        self.inverse_square = as_tensor(1.0 / spec.fan.distances_m**2)[None, :, None]
        nominal = spec.spectrum()
        self.reference_bin = int(np.argmin(np.abs(spec.energy_grid.centers - nominal.mean_energy_kev)))
        self.flat = as_tensor(self.response @ self._photons(nominal, 1.0))[:, None, None] * self.inverse_square

    def _photons(self, spectrum: Spectrum, output_factor: float) -> NDArray:
        """Photons per energy bin reaching one detector element at 1 m in one line period."""
        return spectrum.fluence_per_mas_m2 * self.spec.line_charge_mas * self.spec.element_area_m2 * output_factor

    def simulate(
        self,
        scene: DeviceScene,
        motion: VehicleMotion,
        grid: ColumnGrid,
        tube_state: TubeState,
        rng: np.random.Generator,
    ) -> ViewScan:
        spec = self.spec
        acquisition = acquire(motion, line_rate_hz=spec.line_rate_hz, grid=grid)
        resample = ColumnResampler.create(acquisition, grid)
        n_lines, n_rows = len(acquisition.true_x), spec.fan.n_samples
        rays = scan_rays(
            spec.fan, column_x=acquisition.true_x, lateral_offset_m=motion.lateral_offset_m, device=self.device
        )
        solids = scene.solids
        reference_mu = solids.composition @ self.mu[:, self.reference_bin]
        weights = torch.cat(
            [scene.material_weights(), scene.object_weights(), scene.object_weights(reference_mu)], dim=1
        )
        reducer = PathLengthReducer(len(rays), weights)
        trace(rays, solids, reducers=[reducer])
        n_materials = len(Material)
        # A ray's net path in a material is never negative (nested parts that disagree by a hair would otherwise
        # give a gain).
        attenuation = reducer.result[:, :n_materials].clamp_min(0.0) @ self.mu
        photons = self._photons(spec.spectrum(tube_state.kv_offset), 1.0 + tube_state.output_drift)
        moments = torch.as_tensor(
            np.stack([self.response * photons, self.response**2 * photons]), dtype=torch.float32, device=self.device
        )
        transmitted = torch.exp(-attenuation)
        mean = lines_to_image(transmitted @ moments[0].T, n_lines=n_lines, n_rows=n_rows) * self.inverse_square
        variance = lines_to_image(transmitted @ moments[1].T, n_lines=n_lines, n_rows=n_rows) * self.inverse_square
        image = resample(
            self._detect(
                mean,
                variance=variance,
                generator=device_generator(rng, self.device),
                dead_fraction=float(rng.uniform(0.0, spec.effects.dead_fraction_max)),
            )
        )
        reference = attenuation[:, self.reference_bin : self.reference_bin + 1]
        footprints = self._footprints(
            scene,
            object_maps=lines_to_image(reducer.result[:, n_materials:], n_lines=n_lines, n_rows=n_rows),
            reference_attenuation=lines_to_image(reference, n_lines=n_lines, n_rows=n_rows)[0],
            resample=resample,
        )
        return ViewScan(view=spec.view, image=image.cpu().numpy().astype(np.float32), grid=grid, footprints=footprints)

    def _detect(self, mean: Tensor, variance: Tensor, generator: torch.Generator, dead_fraction: float) -> Tensor:
        """Detector and electronics chain on (2, rows, lines) mean / variance of deposited energy."""
        fx = self.spec.effects
        signal = blur(mean, sigma_rows=0.0, sigma_columns=fx.blur_columns_px)
        scatter = fx.scatter_to_primary * blur(
            signal, sigma_rows=fx.scatter_kernel_m / self.spec.fan.sample_pitch_m, sigma_columns=0.0
        )
        energy_per_quantum = variance.sum(dim=(1, 2), keepdim=True) / mean.sum(dim=(1, 2), keepdim=True)
        noise_variance = variance + scatter * energy_per_quantum + (fx.electronic_noise * self.flat) ** 2
        noise = torch.randn(signal.shape, generator=generator, device=self.device)
        noisy = blur(signal + scatter + noise_variance.sqrt() * noise, sigma_rows=fx.blur_rows_px, sigma_columns=0.0)
        gains = detector_element_gains(
            (mean.shape[0], mean.shape[1], 1),
            gain_sigma=fx.gain_sigma,
            dead_fraction=dead_fraction,
            generator=generator,
            device=self.device,
        )
        return quantize_and_log(afterglow(noisy * gains, fx.afterglow), flat=self.flat, effects=fx)

    @staticmethod
    def _footprints(
        scene: DeviceScene, object_maps: Tensor, reference_attenuation: Tensor, resample: ColumnResampler
    ) -> dict:
        """Boxes from exact object chords; visibility = the object's share of attenuation in its footprint."""
        n_obj = len(scene.labeled_objects)

        if n_obj == 0:
            return {}

        masks = resample(object_maps[:n_obj]) > MIN_FOOTPRINT_CHORD_M
        object_attenuation = (resample(object_maps[n_obj:]) * masks).sum(dim=(1, 2))
        total = (resample(reference_attenuation)[None] * masks).sum(dim=(1, 2)).clamp_min(1e-9)
        visibility = (object_attenuation / total).clamp(0.0, 1.0)
        return extract_footprints(scene.labeled_objects, masks=masks.cpu().numpy(), visibility=visibility.cpu().numpy())
