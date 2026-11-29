"""The drive-through portal: reference physical setup, per-scan state, simulation and dose budget.

Reference layout (lane frame, metres; see "Physical setup" in docs/reference.md):

    x_lane:  0.0            1.5             3.0             4.0             5.0
             TRANSMISSION   TRANSMISSION    BACKSCATTER     BACKSCATTER     BACKSCATTER
             TOP            SIDE            LEFT            RIGHT           TOP

Every view has its own beam plane (x_lane = const) so beams and detectors of different views do
not interfere; a vehicle crosses the planes one after the other.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np
import torch

from xray_detector.physics.dosimetry import ANSI_N43_17_GENERAL_USE_LIMIT_USV, effective_dose_usv
from xray_detector.physics.spectrum import Filter, TubeSpec
from xray_detector.scanner.backscatter import BackscatterSimulator, BackscatterViewSpec
from xray_detector.scanner.detectors import CountingDetectorSpec
from xray_detector.scanner.geometry import ColumnGrid, FanGeometry, Modality, ScanView
from xray_detector.scanner.motion import MotionSpec, VehicleMotion
from xray_detector.scanner.tracing import default_device
from xray_detector.scanner.transmission import TransmissionSimulator, TransmissionViewSpec, TubeState
from xray_detector.scanner.views import DeviceScene, ViewScan
from xray_detector.scene.objects import Scene
from xray_detector.units import MPS_PER_KMH

ViewSpec = TransmissionViewSpec | BackscatterViewSpec

KV_DRIFT_LEVELS: Final = (-0.01, -0.005, 0.0, 0.005, 0.01)
"""Discrete kVp drift states (relative); discrete so each tube spectrum is computed once (SpekPy)."""
KV_DRIFT_PROBABILITIES: Final = (0.1, 0.2, 0.4, 0.2, 0.1)
OUTPUT_DRIFT_SIGMA: Final = 0.005
"""Relative 1-sigma tube output change since the last flat-field calibration."""
MAX_VEHICLE_HALF_WIDTH_M: Final = 1.0
MAX_VEHICLE_HEIGHT_M: Final = 2.1


# --------------------------------------------------------------------------- reference setup

TRANSMISSION_TUBE: Final = TubeSpec(
    peak_kv=160.0, current_ma=1.0, filters=(Filter("Al", 2.0), Filter("Cu", 1.0)), focal_spot_mm=0.8
)
BACKSCATTER_TUBE: Final = TubeSpec(
    peak_kv=225.0, current_ma=6.0, filters=(Filter("Al", 2.0), Filter("Cu", 0.5)), focal_spot_mm=1.0
)


def reference_views() -> dict[ScanView, ViewSpec]:
    """The reference portal: two dual-energy transmission views and three backscatter views."""
    # Side view: source low on the left, L-shaped array (overhead arm, then vertical arm on the right).
    side = TransmissionViewSpec(
        view=ScanView.TRANSMISSION_SIDE,
        tube=TRANSMISSION_TUBE,
        fan=FanGeometry(source_yz=(2.50, 0.35), path_yz=((0.85, 2.60), (-2.00, 2.60), (-2.00, 0.04)), pitch_m=0.008),
        slice_width_m=0.008,
        line_rate_hz=450.0,
        output_pitch_m=0.005,
    )
    # Top view: source on the overhead gantry, linear array in a road trench under a cover plate.
    top = TransmissionViewSpec(
        view=ScanView.TRANSMISSION_TOP,
        tube=replace(TRANSMISSION_TUBE, current_ma=2.0),
        fan=FanGeometry(source_yz=(0.0, 5.00), path_yz=((2.00, -0.10), (-2.00, -0.10)), pitch_m=0.008),
        slice_width_m=0.008,
        line_rate_hz=450.0,
        output_pitch_m=0.005,
    )
    left = BackscatterViewSpec(
        view=ScanView.BACKSCATTER_LEFT,
        tube=BACKSCATTER_TUBE,
        fan=FanGeometry(source_yz=(2.30, 1.20), path_yz=((1.00, 2.40), (1.00, 0.10)), pitch_m=0.010),
        beam_aperture_rad=0.010 / 1.30,
        line_rate_hz=220.0,
        output_pitch_m=0.010,
    )
    right = replace(
        left,
        view=ScanView.BACKSCATTER_RIGHT,
        fan=FanGeometry(source_yz=(-2.30, 1.20), path_yz=((-1.00, 2.40), (-1.00, 0.10)), pitch_m=0.010),
    )
    # Top backscatter: the overhead gantry leaves room for larger panels; the larger stand-off allows more current.
    top_bs = replace(
        left,
        view=ScanView.BACKSCATTER_TOP,
        tube=replace(BACKSCATTER_TUBE, current_ma=10.0),
        fan=FanGeometry(source_yz=(0.0, 4.20), path_yz=((1.20, 1.50), (-1.20, 1.50)), pitch_m=0.010),
        beam_aperture_rad=0.010 / 2.70,
        detector=CountingDetectorSpec(area_m2=2.4),
    )
    return {v.view: v for v in (side, top, left, right, top_bs)}


REFERENCE_LANE_POSITIONS: Final = dict(
    {
        ScanView.TRANSMISSION_TOP: 0.0,
        ScanView.TRANSMISSION_SIDE: 1.5,
        ScanView.BACKSCATTER_LEFT: 3.0,
        ScanView.BACKSCATTER_RIGHT: 4.0,
        ScanView.BACKSCATTER_TOP: 5.0,
    }
)


@dataclass(frozen=True)
class PortalSpec:
    views: Mapping[ScanView, ViewSpec] = field(default_factory=lambda: reference_views())
    lane_positions: Mapping[ScanView, float] = field(default_factory=lambda: dict(REFERENCE_LANE_POSITIONS))
    motion: MotionSpec = MotionSpec()
    dose_limit_usv: float = ANSI_N43_17_GENERAL_USE_LIMIT_USV

    def with_views(self, *views: ScanView) -> PortalSpec:
        """A portal with only the given views installed."""
        return replace(self, views={v: self.views[v] for v in views})

    def scaled(self, factor: float) -> PortalSpec:
        """Coarser detector sampling by `factor` (fast previews and tests); physics per area is unchanged."""
        return replace(self, views={k: _scaled_view(v, factor) for k, v in self.views.items()})


def _scaled_view(spec: ViewSpec, factor: float) -> ViewSpec:
    fan = replace(spec.fan, pitch_m=spec.fan.pitch_m * factor)
    common = dict(fan=fan, line_rate_hz=spec.line_rate_hz / factor, output_pitch_m=spec.output_pitch_m * factor)

    if isinstance(spec, TransmissionViewSpec):
        return replace(spec, slice_width_m=spec.slice_width_m * factor, **common)

    return replace(spec, beam_aperture_rad=spec.beam_aperture_rad * factor, **common)


# --------------------------------------------------------------------------- per-scan state


@dataclass(frozen=True)
class ScannerState:
    motion: VehicleMotion
    tubes: Mapping[ScanView, TubeState]

    @classmethod
    def sample(cls, spec: PortalSpec, rng: np.random.Generator) -> ScannerState:
        tubes = {
            view: TubeState(
                float(rng.choice(KV_DRIFT_LEVELS, p=KV_DRIFT_PROBABILITIES)), float(rng.normal(0.0, OUTPUT_DRIFT_SIGMA))
            )
            for view in spec.views
        }
        return cls(VehicleMotion.sample(spec.motion, rng), tubes)

    @classmethod
    def nominal(cls, spec: PortalSpec) -> ScannerState:
        return cls(
            VehicleMotion.steady(spec.motion.nominal_speed_kmh), dict({view: TubeState() for view in spec.views})
        )


@dataclass
class PortalScan:
    state: ScannerState
    views: dict[ScanView, ViewScan]


class Portal:
    """Simulates every installed view of the portal for a scene."""

    def __init__(self, spec: PortalSpec | None = None, device: torch.device | None = None) -> None:
        self.spec = spec or PortalSpec()
        self.device = device or default_device()
        self.simulators = {
            view: (
                TransmissionSimulator(s, self.device)
                if view.modality == Modality.TRANSMISSION
                else BackscatterSimulator(s, self.device)
            )
            for view, s in self.spec.views.items()
        }

        for view_spec in self.spec.views.values():  # Warm the SpekPy cache for every drift state.
            for kv_offset in KV_DRIFT_LEVELS:
                view_spec.spectrum(kv_offset)

    def output_grid(self, view: ScanView, vehicle_length_m: float) -> ColumnGrid:
        return output_grid(self.spec, view=view, vehicle_length_m=vehicle_length_m)

    def scan(self, scene: Scene, rng: np.random.Generator, state: ScannerState | None = None) -> PortalScan:
        state = state or ScannerState.sample(self.spec, rng)
        device_scene = DeviceScene.from_scene(scene, self.device)
        views = {}

        for view, simulator in self.simulators.items():
            motion = _motion_at(state.motion, self.spec.lane_positions.get(view, 0.0))
            grid = self.output_grid(view, device_scene.vehicle_length_m)
            views[view] = simulator.simulate(device_scene, motion, grid, state.tubes[view], rng)

        return PortalScan(state, views)


def output_grid(spec: PortalSpec, view: ScanView, vehicle_length_m: float) -> ColumnGrid:
    """Columns of a view's image: a fixed-length window along the vehicle frame (x = 0 at the rear bumper) that ends
    `front_margin` in front of the front bumper. Simulated and live scans are resampled onto it."""
    motion = spec.motion
    pitch = spec.views[view].output_pitch_m
    n_columns = int(round(motion.window_length_m / pitch))
    x_end = vehicle_length_m + motion.front_margin_m
    return ColumnGrid(x_origin_m=x_end - n_columns * pitch + 0.5 * pitch, pitch_m=pitch, n_columns=n_columns)


def _motion_at(motion: VehicleMotion, lane_position_m: float) -> VehicleMotion:
    """Same drive, observed at a beam plane further down the lane (speed fluctuation phase advances)."""
    delay = lane_position_m / motion.mean_speed_mps
    return replace(motion, phase_rad=motion.phase_rad + 2 * np.pi * delay / motion.period_s)


# --------------------------------------------------------------------------- dose budget


@dataclass(frozen=True, slots=True)
class ViewDose:
    view: ScanView
    closest_distance_m: float
    exposure_time_s: float
    effective_dose_usv: float


def _closest_distance(spec: ViewSpec, lateral_limit: float) -> float:
    """Distance from the focal spot to the nearest point of the largest admissible vehicle."""
    sy, sz = spec.fan.source_yz

    if spec.view.is_top:
        return sz - MAX_VEHICLE_HEIGHT_M

    return abs(sy) - (MAX_VEHICLE_HALF_WIDTH_M + lateral_limit)


def view_dose(spec: ViewSpec, motion: MotionSpec) -> ViewDose:
    """Worst-case effective dose of one view: nearest vehicle surface, slowest admissible speed."""
    distance = _closest_distance(spec, motion.lateral_offset_limit_m)
    slowest = motion.speed_range_kmh[0] * MPS_PER_KMH

    if isinstance(spec, TransmissionViewSpec):
        sdd = float(np.median(spec.fan.distances_m))
        beam_width = spec.slice_width_m * distance / sdd
        exposure = beam_width / slowest
        dose = effective_dose_usv(spec.spectrum(), charge_mas=spec.tube.current_ma * exposure, distance_m=distance)

    else:
        spot = spec.beam_aperture_rad * distance
        column_pitch = slowest / spec.line_rate_hz
        lines_covering_point = max(1.0, spot / column_pitch)
        exposure = spec.dwell_s * lines_covering_point
        dose = effective_dose_usv(spec.spectrum(), charge_mas=spec.tube.current_ma * exposure, distance_m=distance)

    return ViewDose(view=spec.view, closest_distance_m=distance, exposure_time_s=exposure, effective_dose_usv=dose)


def dose_budget(spec: PortalSpec) -> tuple[list[ViewDose], float]:
    """Per-view worst-case doses and their sum [uSv] (a person is exposed once by every view)."""
    doses = [view_dose(v, spec.motion) for v in spec.views.values()]
    return doses, float(sum(d.effective_dose_usv for d in doses))
