"""Dual-energy material analysis of a transmission view against the empty-vehicle reference.

Shared by the heavy-metal and the empty-space checks. Per pixel:
1. dead detector rows are repaired and the portal's calibrated scatter is subtracted (scatter pushes the
   dual-energy ratio of dense regions towards 1, i.e. towards lead);
2. the residual (scan - reference) is the cargo's own attenuation, since log attenuation is additive;
3. the residual ratio R = A_low / A_high is compared with step-wedge curves of lead, organic material
   (water) and steel measured behind the pixel's steel-equivalent vehicle background.

Lead's K-edge (88 keV) lies inside the detector band: in the open beam lead has the lowest ratio of all
materials (1.02-1.09 against organics 1.08-1.10, steel >= 1.11). Behind about 5-6 mm of steel the lead and
organic curves cross (the hardened spectrum reverses the K-edge contrast); those pixels are not classified.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from xray_detector.data.sample import HIGH_ENERGY, LOW_ENERGY
from xray_detector.detection.registration import Registration, RegistrationSettings
from xray_detector.physics.attenuation import material_attenuation_table
from xray_detector.physics.materials import Material
from xray_detector.scanner.transmission import TransmissionViewSpec

DEAD_ROW_FRACTION: Final = 0.9
"""A detector row (element) is dead when this fraction of its pixels is near saturation, vehicle or not."""
THICKNESS_GRIDS_M: Final = {
    Material.LEAD: np.geomspace(5e-5, 8e-3, 60),
    Material.WATER: np.geomspace(5e-3, 0.8, 60),
    Material.STEEL: np.geomspace(2e-4, 0.06, 60),
}
"""Material thicknesses of the calibration step wedges."""
BACKGROUND_STEEL_M: Final = np.linspace(0.0, 0.02, 11)
"""Steel-equivalent vehicle backgrounds at which the residual curves are tabulated (0 to 20 mm)."""


@dataclass(frozen=True, slots=True)
class AnalysisSettings:
    smoothing_sigma_px: float = 2.0
    """Gaussian smoothing before taking ratios (the ratio of two noisy attenuations is noisy)."""
    min_residual_attenuation: float = 2.5
    """Residual high-energy attenuation below which the ratio cannot separate lead (about 0.7 mm) from organics."""
    boundary_position: float = 0.5
    """Decision boundary between the lead curve (0) and the organic curve (1). The curves swap order behind
    thick steel, so the decision is made along the lead -> organic axis, not by 'lower ratio'."""
    min_curve_separation: float = 0.02
    """Pixels where the lead and organic curves are closer than this carry no usable material information."""
    max_scatter_fraction: float = 0.15
    """Material classification only where scatter is below this fraction of the measured signal."""
    opaque_scatter_fraction: float = 0.5
    """Pixels where scatter exceeds this fraction of the measured signal (or the detector saturates) are opaque."""
    opaque_margin: float = 0.4
    """Pixels within this attenuation of detector saturation are opaque."""
    reference_dense_attenuation: float = 6.0
    """Reference pixels denser than this are regular dense vehicle parts (excluded, then dilated)."""
    reference_margin_px: int = 3
    """Dilation of the dense reference mask: tolerance for residual registration error (lateral position)."""
    registration: RegistrationSettings = field(default_factory=RegistrationSettings)


class DualEnergyCalibration:
    """Residual dual-energy curves of reference materials seen through a vehicle background.

    The equivalent of overlapping step wedges: for a steel background b and a material thickness t the
    residual attenuation is A(b + t) - A(b) in each channel.
    """

    def __init__(self, spec: TransmissionViewSpec) -> None:
        energies = spec.energy_grid.key
        self.mu = material_attenuation_table(energies)
        low, high = spec.detector.responses(energies)
        photons = spec.spectrum().fluence_per_mas_m2
        self.weights = np.stack([photons * low, photons * high])
        backgrounds = np.outer(BACKGROUND_STEEL_M, self.mu[Material.STEEL])
        self.background_a_high = self._attenuation(backgrounds)[HIGH_ENERGY]
        self.curves: dict[Material, tuple[NDArray, NDArray, NDArray]] = {}

        for material, thicknesses in THICKNESS_GRIDS_M.items():
            paths = backgrounds[:, None, :] + np.outer(thicknesses, self.mu[material])[None]
            residual = self._attenuation(paths) - self._attenuation(backgrounds)[:, :, None]
            self.curves[material] = (residual[HIGH_ENERGY], residual[LOW_ENERGY] / residual[HIGH_ENERGY], thicknesses)

        effects = spec.effects
        self.saturation = float(np.log(effects.flat_field_fraction * (2**effects.adc_bits - 1)))

    def _attenuation(self, mu_paths: NDArray) -> NDArray:
        """(2, ...) channel attenuations for optical depths mu*t of shape (..., n_energies)."""
        transmitted = np.exp(-mu_paths)
        return np.stack([-np.log(transmitted @ w / w.sum()) for w in self.weights])

    def background_index(self, reference_a_high: NDArray) -> NDArray:
        """Fractional index into BACKGROUND_STEEL_M of the steel-equivalent background of each pixel."""
        return np.interp(reference_a_high, self.background_a_high, np.arange(len(BACKGROUND_STEEL_M)))

    def residual_ratio(self, material: Material, residual_a_high: NDArray, background_index: NDArray) -> NDArray:
        curve_a_high, curve_ratio, _ = self.curves[material]
        return self._per_pixel(curve_a_high, curve_y=curve_ratio, x=residual_a_high, background_index=background_index)

    def lead_equivalent_m(self, residual_a_high: NDArray, background_index: NDArray) -> NDArray:
        curve_a_high, _, thicknesses = self.curves[Material.LEAD]
        thickness_table = np.broadcast_to(thicknesses, curve_a_high.shape)
        return self._per_pixel(
            curve_a_high, curve_y=thickness_table, x=residual_a_high, background_index=background_index
        )

    @staticmethod
    def _per_pixel(curve_x: NDArray, curve_y: NDArray, x: NDArray, background_index: NDArray) -> NDArray:
        """Interpolate y(x) on the curves of the two nearest backgrounds, then between them."""
        lower = np.floor(background_index).astype(int)
        upper = np.minimum(lower + 1, len(curve_x) - 1)
        weight = background_index - lower
        values = np.stack([np.interp(x, curve_x[k], curve_y[k]) for k in range(len(curve_x))]).astype(np.float32)
        pick = lambda index: np.take_along_axis(values, index[None], axis=0)[0]  # noqa: E731
        return pick(lower) * (1.0 - weight) + pick(upper) * weight


@dataclass
class ViewAnalysis:
    """Per-pixel result of comparing one view with its reference."""

    residual: NDArray
    """(2, rows, columns) scatter-corrected scan minus reference attenuation."""
    background: NDArray
    """Fractional steel-equivalent background index of each pixel (from the reference)."""
    dense_reference: NDArray[np.bool_]
    """Regular dense vehicle parts (dilated): nothing can be inspected there."""
    opaque: NDArray[np.bool_]
    """No usable primary signal where the vehicle is not dense."""
    high_z: NDArray[np.bool_]
    """Lead-like dual-energy signature."""
    lead_equivalent_m: NDArray
    registration_error: NDArray
    """High-energy residual that the remaining misregistration can produce: strong edges along the vehicle,
    and structure that changes under a small lateral error (sheets seen edge-on)."""

    def ratio(self) -> NDArray:
        return self.residual[LOW_ENERGY] / np.maximum(self.residual[HIGH_ENERGY], 1e-6)


class DualEnergyAnalyzer:
    """Pixel-level material analysis of one transmission view."""

    def __init__(self, spec: TransmissionViewSpec, settings: AnalysisSettings = AnalysisSettings()) -> None:
        self.spec, self.settings = spec, settings
        self.calibration = DualEnergyCalibration(spec)
        self.registration = Registration(settings.registration)

    def scatter_corrected(self, image: NDArray) -> tuple[NDArray, NDArray]:
        """Subtract the portal's calibrated scatter estimate (kernel model) in the intensity domain.

        Returns the corrected attenuation and the scatter fraction of the measured signal (max over channels).
        """
        effects = self.spec.effects
        intensity = np.exp(-image.astype(np.float64))
        sigma_rows = effects.scatter_kernel_m / self.spec.fan.sample_pitch_m
        scatter = effects.scatter_to_primary * ndimage.gaussian_filter1d(intensity, sigma_rows, axis=1, mode="nearest")
        floor = np.exp(-self.calibration.saturation)
        corrected = -np.log(np.maximum(intensity - scatter, floor))
        return corrected.astype(np.float32), (scatter / intensity).max(axis=0)

    def repaired(self, image: NDArray) -> NDArray:
        """Replace dead detector rows (near saturation across the whole image) by interpolating neighbour rows."""
        dead = (image >= self.calibration.saturation - self.settings.opaque_margin).mean(axis=2) >= DEAD_ROW_FRACTION
        repaired = image.copy()

        for channel in range(image.shape[0]):
            dead_rows, good_rows = np.flatnonzero(dead[channel]), np.flatnonzero(~dead[channel])

            if len(dead_rows) == 0 or len(good_rows) == 0:
                continue

            upper = np.clip(np.searchsorted(good_rows, dead_rows), 0, len(good_rows) - 1)
            below, above = good_rows[np.clip(upper - 1, 0, None)], good_rows[upper]
            weight = ((dead_rows - below) / np.maximum(above - below, 1))[:, None]
            repaired[channel, dead_rows] = image[channel, below] * (1.0 - weight) + image[channel, above] * weight

        return repaired

    def analyze(self, scan: NDArray, reference: NDArray, lateral_neighbours: Sequence[NDArray] = ()) -> ViewAnalysis:
        """Compare a scan with its reference. `lateral_neighbours`: references at the lateral offset +- the
        remaining lateral error, which tell where the reference is unstable under that error."""
        s = self.settings
        sigma = (0, s.smoothing_sigma_px, s.smoothing_sigma_px)
        reference = self.registration.registered(reference, scan)
        smooth_scan = ndimage.gaussian_filter(self.repaired(scan), sigma)
        corrected_scan, scatter_fraction = self.scatter_corrected(smooth_scan)
        smooth_reference, _ = self.scatter_corrected(ndimage.gaussian_filter(self.repaired(reference), sigma))
        residual = corrected_scan - smooth_reference
        a_low, a_high = residual[LOW_ENERGY], residual[HIGH_ENERGY]
        dense_reference = ndimage.binary_dilation(
            smooth_reference[HIGH_ENERGY] >= s.reference_dense_attenuation, iterations=s.reference_margin_px
        )
        saturated = smooth_scan[HIGH_ENERGY] >= self.calibration.saturation - s.opaque_margin
        opaque_scan = saturated | (scatter_fraction >= s.opaque_scatter_fraction)
        background = self.calibration.background_index(np.clip(smooth_reference[HIGH_ENERGY], 0.0, None))
        lead_ratio = self.calibration.residual_ratio(Material.LEAD, residual_a_high=a_high, background_index=background)
        gap = (
            self.calibration.residual_ratio(Material.WATER, residual_a_high=a_high, background_index=background)
            - lead_ratio
        )
        separated = np.abs(gap) >= s.min_curve_separation
        measurable = (
            ~dense_reference
            & ~opaque_scan
            & separated
            & (scatter_fraction <= s.max_scatter_fraction)
            & (a_high >= s.min_residual_attenuation)
        )
        position = (a_low / np.maximum(a_high, 1e-6) - lead_ratio) / np.where(separated, gap, 1.0)
        return ViewAnalysis(
            residual=residual,
            background=background,
            dense_reference=dense_reference,
            opaque=opaque_scan & ~dense_reference,
            high_z=measurable & (position <= s.boundary_position),
            lead_equivalent_m=self.calibration.lead_equivalent_m(np.clip(a_high, 0.0, None), background),
            registration_error=self.registration_error(
                smooth_reference[HIGH_ENERGY], scan=scan, lateral_neighbours=lateral_neighbours
            ),
        )

    def registration_error(
        self, reference_high: NDArray, scan: NDArray, lateral_neighbours: Sequence[NDArray]
    ) -> NDArray:
        """Residual the remaining misregistration can produce: first order along the vehicle, and the largest
        change of the (registered, smoothed) reference under the remaining lateral error."""
        sigma = self.settings.smoothing_sigma_px
        along = self.settings.registration.tolerance_px * np.abs(np.gradient(reference_high, axis=1))
        lateral = np.zeros_like(reference_high)

        for neighbour in lateral_neighbours:
            smooth = ndimage.gaussian_filter(self.registration.registered(neighbour, scan)[HIGH_ENERGY], sigma)
            lateral = np.maximum(lateral, np.abs(smooth - reference_high))

        return along + lateral

    def is_metal(self, analysis: ViewAnalysis, mask: NDArray[np.bool_]) -> bool:
        """Whether the residual inside `mask` is closer to the steel curve than to the organic one."""
        a_high = analysis.residual[HIGH_ENERGY][mask]
        background = analysis.background[mask]
        ratio = np.median(analysis.ratio()[mask])
        steel = np.median(
            self.calibration.residual_ratio(Material.STEEL, residual_a_high=a_high, background_index=background)
        )
        organic = np.median(
            self.calibration.residual_ratio(Material.WATER, residual_a_high=a_high, background_index=background)
        )
        return bool(abs(ratio - steel) < abs(ratio - organic))
