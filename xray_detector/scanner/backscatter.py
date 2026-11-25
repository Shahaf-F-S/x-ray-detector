"""Compton backscatter view with a rotating-collimator (chopper-wheel) pencil beam.

Model (single-scatter approximation, co-located detectors): along each pencil beam the detected
counts are
    C = sum_E N0(E) integral_0^inf  n_dcs(s, E, theta) eta(E') A / s^2  exp(-tau(s, E)) ds
where n_dcs is the differential incoherent scattering coefficient at the mean backscatter angle
theta (xraylib, Klein-Nishina with binding), E' the Compton-scattered energy, eta the panel
efficiency at E', and tau the attenuation on the way in (at E) and out (at E', approximated by the
same path). Multiple scattering and fluorescence are neglected; their contribution should be
calibrated against Geant4 / GATE (spec 4.5) and folded into the gain.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch

from xray_detector.physics.attenuation import (
    compton_scattered_energy,
    linear_attenuation,
    linear_compton_differential,
    material_compton_table,
)
from xray_detector.physics.materials import MATERIAL_SPECS, Material
from xray_detector.physics.spectrum import EnergyGrid, Spectrum, TubeSpec, tube_spectrum
from xray_detector.scanner.detectors import CountingDetectorSpec, DetectorEffects, blur, device_generator
from xray_detector.scanner.geometry import ColumnGrid, FanGeometry, ScanView, scan_rays
from xray_detector.scanner.motion import ColumnResampler, VehicleMotion, acquire
from xray_detector.scanner.tracing import BackscatterReducer, PathLengthReducer, trace
from xray_detector.scanner.transmission import KV_HEADROOM, MIN_ENERGY_KEV, TubeState, lines_to_image
from xray_detector.scanner.views import MIN_FOOTPRINT_CHORD_M, DeviceScene, ViewScan, extract_footprints

VISIBLE_OPTICAL_DEPTH = 3.0
"""Round-trip optical depth beyond which an object no longer contributes visible backscatter (e^-3 = 5 %)."""
_MAX_PAIRS = 1_000_000
"""Smaller batches than transmission: the event sweep holds (events x energy bins) tensors."""


@dataclass(frozen=True)
class BackscatterViewSpec:
    view: ScanView
    tube: TubeSpec
    fan: FanGeometry
    """Source (chopper wheel) position and the reference line on which beam spots are equally spaced."""
    beam_aperture_rad: float
    """Full angular width of the pencil beam (square aperture); sets spot size and photons per spot."""
    line_rate_hz: float
    output_pitch_m: float
    duty_cycle: float = 0.9
    """Fraction of each sweep during which the beam crosses the imaged range."""
    scatter_angle_deg: float = 160.0
    """Mean scattering angle into the panels surrounding the source aperture."""
    detector: CountingDetectorSpec = CountingDetectorSpec()
    effects: DetectorEffects = DetectorEffects(
        blur_rows_px=0.5,
        blur_columns_px=0.5,
        afterglow=0.0,
        gain_sigma=0.0,
        dead_fraction_max=0.0,
        electronic_noise=0.0,
    )
    energy_bin_kev: float = 10.0

    @cached_property
    def energy_grid(self) -> EnergyGrid:
        return EnergyGrid(
            min_kev=MIN_ENERGY_KEV + 10.0, max_kev=self.tube.peak_kv * KV_HEADROOM, bin_kev=self.energy_bin_kev
        )

    @property
    def dwell_s(self) -> float:
        """Beam time per image pixel."""
        return self.duty_cycle / (self.line_rate_hz * self.fan.n_samples)

    @property
    def beam_solid_angle_sr(self) -> float:
        return self.beam_aperture_rad**2

    def spectrum(self, kv_offset: float = 0.0) -> Spectrum:
        return tube_spectrum(self.tube.with_kv_offset(kv_offset), self.energy_grid)

    def photons_per_spot(self, kv_offset: float = 0.0) -> np.ndarray:
        """Incident photons per energy bin in one beam spot (fluence at 1 m times the spot area at 1 m)."""
        return (
            self.spectrum(kv_offset).fluence_per_mas_m2 * self.tube.current_ma * self.dwell_s * self.beam_solid_angle_sr
        )


class BackscatterSimulator:
    def __init__(self, spec: BackscatterViewSpec, device: torch.device) -> None:
        self.spec, self.device = spec, device
        energies = spec.energy_grid.key
        angle = float(np.deg2rad(spec.scatter_angle_deg))
        scattered = tuple(float(e) for e in compton_scattered_energy(np.asarray(energies), angle))
        mu_in = np.stack([linear_attenuation(MATERIAL_SPECS[m], energies) for m in Material])
        mu_out = np.stack([linear_attenuation(MATERIAL_SPECS[m], scattered) for m in Material])
        efficiency = spec.detector.efficiency(scattered)
        as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        self.alpha = as_tensor(mu_in + mu_out)
        self.kappa = as_tensor(material_compton_table(energies, angle) * efficiency[None, :])
        nominal = spec.spectrum()
        self.reference_bin = int(np.argmin(np.abs(spec.energy_grid.centers - nominal.mean_energy_kev)))
        water = MATERIAL_SPECS[Material.WATER]
        water_alpha = linear_attenuation(water, energies) + linear_attenuation(water, scattered)
        water_kappa = linear_compton_differential(water, energies_kev=energies, angle_rad=angle) * efficiency
        reference_distance = float(np.median(spec.fan.distances_m))
        # Counts from a thick water slab at the reference line: the image normalisation (intensity 1).
        self.reference_counts = float(
            (spec.photons_per_spot() * water_kappa / water_alpha).sum() * spec.detector.area_m2 / reference_distance**2
        )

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
        delta_alpha = self.alpha[solids.material] - self.alpha[solids.displaced]
        delta_kappa = self.kappa[solids.material] - self.kappa[solids.displaced]
        photons = torch.as_tensor(
            spec.photons_per_spot(tube_state.kv_offset) * (1.0 + tube_state.output_drift),
            dtype=torch.float32,
            device=self.device,
        )
        backscatter = BackscatterReducer(
            len(rays),
            delta_alpha=delta_alpha,
            delta_kappa=delta_kappa,
            photons=photons,
            detector_area_m2=spec.detector.area_m2,
            delta_alpha_reference=delta_alpha[:, self.reference_bin],
            object_ids=scene.labeled_objects,
            owner=solids.owner,
        )
        chords = PathLengthReducer(len(rays), scene.object_weights())
        trace(rays, solids, reducers=[backscatter, chords], max_pairs=_MAX_PAIRS)
        expected = lines_to_image(backscatter.signal[:, None], n_lines=n_lines, n_rows=n_rows)
        fx = spec.effects
        rate = blur(expected, sigma_rows=fx.blur_rows_px, sigma_columns=fx.blur_columns_px).clamp_min(0.0)
        counts = torch.poisson(rate, generator=device_generator(rng, self.device))
        image = resample(counts / self.reference_counts)
        footprints = self._footprints(
            scene,
            chords=lines_to_image(chords.result, n_lines=n_lines, n_rows=n_rows),
            entry_depth=lines_to_image(backscatter.entry_depth, n_lines=n_lines, n_rows=n_rows),
            resample=resample,
        )
        return ViewScan(view=spec.view, image=image.cpu().numpy().astype(np.float32), grid=grid, footprints=footprints)

    @staticmethod
    def _footprints(
        scene: DeviceScene, chords: torch.Tensor, entry_depth: torch.Tensor, resample: ColumnResampler
    ) -> dict:
        """Boxes from the part of each object the beam reaches (round-trip optical depth below the limit)."""

        if not scene.labeled_objects:
            return {}

        geometric = resample(chords) > MIN_FOOTPRINT_CHORD_M
        reachable = resample((entry_depth < VISIBLE_OPTICAL_DEPTH).float()) > 0.5
        visible = geometric & reachable
        fraction = visible.sum(dim=(1, 2)) / geometric.sum(dim=(1, 2)).clamp_min(1)
        return extract_footprints(scene.labeled_objects, masks=visible.cpu().numpy(), visibility=fraction.cpu().numpy())
