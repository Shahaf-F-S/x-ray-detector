"""Empty-vehicle reference scans and scan-based verification of the identified vehicle model.

Make / model recognition (camera) proposes candidate models; the scan itself is the stronger fingerprint:
the candidate whose empty-vehicle reference best matches the scan is selected, and if none matches well
the template-based checks are skipped and the vehicle is referred for manual review (a wrong reference
would fill the residual with false 'unexplained material').
"""

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

from xray_detector.data.sample import HIGH_ENERGY, ScanSample
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.motion import VehicleMotion
from xray_detector.scanner.portal import Portal, PortalSpec, ScannerState
from xray_detector.scanner.transmission import TubeState
from xray_detector.scene.assets.fleet import build_vehicle, model_from_id
from xray_detector.scene.assets.vehicles import VehicleOptions
from xray_detector.scene.objects import Scene

MAX_CACHED_REFERENCES: Final = 128
"""Reference images kept in memory (a full-size view is about 5 MB)."""
LATERAL_DECIMALS: Final = 3
"""Reference images are simulated (or stored) per millimetre of lateral offset."""
REFERENCE_OPTIONS: Final = VehicleOptions(fuel_level=1.0, spare_wheel=True, false_floor=False)
"""Reference vehicles are scanned in their densest regular configuration (full tank, spare wheel), so parts
with variable contents are treated as regular dense parts. Consequence: a modified fuel tank is a blind spot."""


class ReferenceScans:
    """Empty-vehicle reference scans per vehicle model (simulated here, stored per model in a deployment)."""

    def __init__(
        self, portal_spec: PortalSpec, device: torch.device | None = None, max_cached: int = MAX_CACHED_REFERENCES
    ) -> None:
        self.portal_spec, self.device, self.max_cached = portal_spec, device, max_cached
        self._portals: dict[ScanView, Portal] = {}
        self._cache: OrderedDict[tuple[str, ScanView, float], NDArray] = OrderedDict()

    def image(self, model_id: str, view: ScanView, lateral_offset_m: float) -> NDArray[np.float32]:
        """Reference image of `view` at a lateral position (cached per millimetre, least recently used first out)."""
        key = (model_id, view, round(lateral_offset_m, LATERAL_DECIMALS))

        if key in self._cache:
            self._cache.move_to_end(key)

        else:
            self._cache[key] = self._simulate(model_id, view=view, lateral_offset_m=key[2])

            if len(self._cache) > self.max_cached:
                self._cache.popitem(last=False)

        return self._cache[key]

    def _simulate(self, model_id: str, view: ScanView, lateral_offset_m: float) -> NDArray[np.float32]:
        if view not in self._portals:
            self._portals[view] = Portal(_defect_free(self.portal_spec, view=view), self.device)

        portal = self._portals[view]
        state = ScannerState(
            VehicleMotion.steady(self.portal_spec.motion.nominal_speed_kmh, lateral_offset_m), {view: TubeState()}
        )
        scene = Scene(build_vehicle(model_from_id(model_id), REFERENCE_OPTIONS))
        return portal.scan(scene, rng=np.random.default_rng(0), state=state).views[view].image


def _defect_free(spec: PortalSpec, view: ScanView) -> PortalSpec:
    """`view` alone, without dead detector elements: a reference library is built from defect-corrected scans, so a
    dead element must not draw the same line through the reference of every model."""
    view_spec = spec.views[view]
    clean = replace(view_spec, effects=replace(view_spec.effects, dead_fraction_max=0.0))
    return replace(spec, views={view: clean})


@dataclass(frozen=True, slots=True)
class VerificationSettings:
    max_mismatch: float = 0.18
    """Largest median |A_high| difference (over the vehicle's silhouette, after registration) accepted as the same
    model: the 98th percentile of the true model's mismatch on 120 validation passages (`evaluate-checks`, seed 2001;
    2 % referral target). Other models of the same family: 5th percentile 0.25. The verifier picks the best
    candidate, so the limit only matters when make / model recognition missed the true model. The value holds for
    the reference portal's resolution; recalibrate for any other (`PortalSpec.scaled` previews differ)."""
    vehicle_attenuation: float = 0.3
    """Pixels where scan or reference exceed this high-energy attenuation belong to the vehicle."""
    stride_px: int = 4
    """Subsampling for the comparison (structure differences are large; full resolution is not needed)."""


@dataclass(frozen=True)
class VehicleVerification:
    model_id: str | None
    """The candidate whose reference best matches the scan (None without candidates)."""
    verified: bool
    """The best match is close enough for template-based checks."""
    mismatch: dict[str, float]


Registration = Callable[[NDArray, NDArray], NDArray]
"""(reference, scan) -> reference resampled to match the scan (speed and position errors)."""


class VehicleVerifier:
    def __init__(
        self,
        references: ReferenceScans,
        settings: VerificationSettings = VerificationSettings(),
        view: ScanView = ScanView.TRANSMISSION_TOP,
        registration: Registration | None = None,
    ) -> None:
        self.references, self.settings, self.view, self.registration = references, settings, view, registration

    def registered_reference(self, sample: ScanSample, model_id: str) -> NDArray[np.float32]:
        """The model's empty-vehicle reference of the verification view, at the passage's measured lateral offset
        and registered to its scan: what the scan is compared with."""
        reference = self.references.image(
            model_id, view=self.view, lateral_offset_m=sample.metadata.measured_lateral_offset_m
        )
        return self.registration(reference, sample.views[self.view].data) if self.registration else reference

    def mismatch(self, sample: ScanSample, model_id: str) -> float:
        """Robust structural difference between the scan and a model's reference (cargo affects few pixels)."""
        s = self.settings
        scan = sample.views[self.view].data
        reference = self.registered_reference(sample, model_id=model_id)
        scan = scan[HIGH_ENERGY, :: s.stride_px, :: s.stride_px]
        reference = reference[HIGH_ENERGY, :: s.stride_px, :: s.stride_px]
        vehicle = (scan > s.vehicle_attenuation) | (reference > s.vehicle_attenuation)
        return float(np.median(np.abs(scan - reference)[vehicle])) if vehicle.any() else float("inf")

    def verify(self, sample: ScanSample, candidates: Sequence[str]) -> VehicleVerification:
        if self.view not in sample.views or not candidates:
            return VehicleVerification(model_id=None, verified=False, mismatch={})

        mismatch = {model: self.mismatch(sample, model) for model in dict.fromkeys(candidates)}
        best = min(mismatch, key=mismatch.get)
        return VehicleVerification(
            model_id=best, verified=mismatch[best] <= self.settings.max_mismatch, mismatch=mismatch
        )
