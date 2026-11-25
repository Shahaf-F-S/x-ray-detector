"""Detection of unexplained heavy metal (possible X-ray shielding) in transmission views.

Pixel analysis (scatter correction, reference subtraction, dual-energy curves) is done by
`material.DualEnergyAnalyzer`; this module turns it into findings:
  HIGH_Z  - regions with a lead dual-energy signature (thin to medium lead, with a thickness estimate);
  OPAQUE  - regions without usable primary signal where the empty vehicle transmits (thick lead, or an
            unexplained dense object). Opaque regions covered by detected persons are explained.

Limitations: lead in the same ray as thick organics reads as organic; behind 5-6 mm of steel the lead and
organic curves cross; tungsten looks like steel until opaque; thick organic cargo seen lengthwise is opaque
too; nothing behind regular dense vehicle parts (engine block) can be inspected.
"""

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage

from xray_detector.data.sample import ScanSample, ViewImage
from xray_detector.detection.material import AnalysisSettings, DualEnergyAnalyzer, ViewAnalysis
from xray_detector.detection.reference import ReferenceScans
from xray_detector.scanner.geometry import ScanView, row_to_lane_position
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scanner.transmission import TransmissionViewSpec
from xray_detector.units import MM_PER_M

REFERENCE_HEIGHT_M: Final = 0.9
"""Top views: height of the plane on which positions and areas are measured (seat level)."""
REFERENCE_LATERAL_M: Final = 0.0
"""Side views: lateral plane on which positions and areas are measured (vehicle centre line)."""


class FindingKind(Enum):
    HIGH_Z = "high_z"
    """Lead-like dual-energy signature."""
    OPAQUE = "opaque"
    """No usable primary signal where the empty vehicle transmits: thick shielding (or an unexplained dense
    object) whose contents cannot be inspected."""


@dataclass(frozen=True, slots=True)
class OffsetSearch:
    """Search of the vehicle's lateral offset around the sensor reading, by matching references to the top view.

    A lateral error shifts structures at different heights by different amounts in the diverging top-view fan,
    which no image shift can undo: the reference must be taken at the right offset.
    """

    max_error_m: float = 0.03
    """Three standard deviations of the lateral-position sensor."""
    steps_m: tuple[float, ...] = (0.01, 0.002)
    """Coarse-to-fine search steps: sheets seen edge-on change visibly with 2 mm of lateral displacement."""
    tolerance_m: float = 0.002
    """Remaining lateral error after the search; pixels whose reference changes within it are less certain."""

    def candidates(self, center_m: float, stage: int) -> NDArray[np.float64]:
        """Offsets of a search stage around the previous stage's best (the sensor reading for stage 0)."""
        span = self.max_error_m if stage == 0 else self.steps_m[stage - 1] / 2
        steps = int(np.ceil(span / self.steps_m[stage] - 1e-9))
        return center_m + self.steps_m[stage] * np.arange(-steps, steps + 1)


@dataclass(frozen=True)
class ScanAnalysis:
    """Pixel analyses of the transmission views of one scan against the vehicle model's references."""

    lateral_offset_m: float
    """Lateral offset of the vehicle estimated from the scan (refines the position sensor)."""
    views: dict[ScanView, ViewAnalysis]


@dataclass(frozen=True, slots=True)
class HeavyMetalSettings:
    analysis: AnalysisSettings = field(default_factory=AnalysisSettings)
    min_region_area_m2: float = 0.01
    """Smallest reported high-Z region (10 cm x 10 cm); smaller lead (wheel weights, bullets) cannot shield a threat."""
    min_opaque_area_m2: float = 0.02
    """Smallest reported opaque region (14 cm x 14 cm): edge-on walls of dense cargo are thin."""


@dataclass(frozen=True, slots=True)
class HeavyMetalFinding:
    view: ScanView
    kind: FindingKind
    box: tuple[float, float, float, float]
    """(x_min, y_min, x_max, y_max) in pixel-edge coordinates of the view."""
    area_m2: float
    lead_equivalent_mm: float
    """Mean lead thickness explaining the residual attenuation (NaN for opaque regions)."""
    x_m: float
    """Vehicle-frame position along the vehicle (region centre)."""
    across_m: float
    """Vehicle-frame y (top view) or height z (side view) of the region centre."""


def without_boxes(mask: NDArray[np.bool_], boxes: NDArray | None) -> NDArray[np.bool_]:
    """Copy of `mask` with the pixels inside `boxes` (N, 4) cleared."""
    cleared = mask.copy()

    for x0, y0, x1, y1 in boxes if boxes is not None else []:
        cleared[int(y0) : int(np.ceil(y1)), int(x0) : int(np.ceil(x1))] = False

    return cleared


@dataclass
class HeavyMetalAnalyzer:
    """Finds unexplained heavy metal in one transmission view."""

    spec: TransmissionViewSpec
    settings: HeavyMetalSettings = field(default_factory=HeavyMetalSettings)

    def __post_init__(self) -> None:
        self.pixels = DualEnergyAnalyzer(self.spec, self.settings.analysis)
        self.calibration = self.pixels.calibration
        fan = self.spec.fan
        reference_point = (0.0, REFERENCE_HEIGHT_M) if self.spec.view.is_top else (REFERENCE_LATERAL_M, 1.0)
        self.row_pitch_m = fan.sample_pitch_m / fan.magnification_at(reference_point)

    def analyze(
        self,
        image: ViewImage,
        reference: NDArray | None,
        lateral_offset_m: float = 0.0,
        explained_boxes: NDArray | None = None,
        analysis: ViewAnalysis | None = None,
    ) -> list[HeavyMetalFinding]:
        """Findings of one view. `explained_boxes` (N, 4): detected persons, whose bodies may be opaque."""
        analysis = analysis or self.pixels.analyze(image.data, reference)
        analysis = replace(analysis, opaque=without_boxes(analysis.opaque, explained_boxes))
        return self.findings(image, analysis=analysis, lateral_offset_m=lateral_offset_m)

    def findings(self, image: ViewImage, analysis: ViewAnalysis, lateral_offset_m: float) -> list[HeavyMetalFinding]:
        """Connected regions of the masks that are large enough to shield a threat."""
        pixel_area = image.column_pitch_m * self.row_pitch_m
        s = self.settings
        findings = []

        for kind, mask in ((FindingKind.HIGH_Z, analysis.high_z), (FindingKind.OPAQUE, analysis.opaque)):
            regions, _ = ndimage.label(mask)
            minimum = s.min_region_area_m2 if kind == FindingKind.HIGH_Z else s.min_opaque_area_m2

            for index, region in enumerate(ndimage.find_objects(regions), start=1):
                pixels = regions[region] == index
                area = float(pixels.sum()) * pixel_area

                if area < minimum:
                    continue

                thickness = (
                    float(analysis.lead_equivalent_m[region][pixels].mean()) if kind == FindingKind.HIGH_Z else np.nan
                )
                findings.append(
                    self._finding(
                        kind,
                        region=region,
                        area=area,
                        thickness_m=thickness,
                        image=image,
                        lateral_offset_m=lateral_offset_m,
                    )
                )

        return findings

    def _finding(
        self,
        kind: FindingKind,
        region: tuple[slice, slice],
        area: float,
        thickness_m: float,
        image: ViewImage,
        lateral_offset_m: float,
    ) -> HeavyMetalFinding:
        rows, columns = region
        box = (float(columns.start), float(rows.start), float(columns.stop), float(rows.stop))
        column = 0.5 * (columns.start + columns.stop) - 0.5
        row = 0.5 * (rows.start + rows.stop)
        top = self.spec.view.is_top
        across = float(
            row_to_lane_position(
                self.spec.fan, row=row, reference=REFERENCE_HEIGHT_M if top else REFERENCE_LATERAL_M, top_view=top
            )
        )
        return HeavyMetalFinding(
            view=self.spec.view,
            kind=kind,
            box=box,
            area_m2=area,
            lead_equivalent_mm=thickness_m * MM_PER_M,
            x_m=image.column_origin_m + column * image.column_pitch_m,
            across_m=across - lateral_offset_m if top else across,
        )


class HeavyMetalInspector:
    """Runs the analyzer on every transmission view of a sample against the vehicle model's reference."""

    def __init__(
        self,
        portal_spec: PortalSpec,
        device: torch.device | None = None,
        settings: HeavyMetalSettings = HeavyMetalSettings(),
        references: ReferenceScans | None = None,
        offset_search: OffsetSearch = OffsetSearch(),
    ) -> None:
        self.references = references or ReferenceScans(portal_spec, device)
        self.analyzers = {
            view: HeavyMetalAnalyzer(spec, settings)
            for view, spec in portal_spec.views.items()
            if isinstance(spec, TransmissionViewSpec)
        }
        self.offset_search = offset_search

    def lateral_offset(self, sample: ScanSample, model_id: str) -> float:
        """Lateral offset whose reference best matches the top view's row profile (sensor reading without one)."""
        measured = sample.metadata.measured_lateral_offset_m
        view = next((v for v in self.analyzers if v.is_top and v in sample.views), None)

        if view is None:
            return measured

        pixels, scan = self.analyzers[view].pixels, sample.views[view].data
        registration = pixels.registration.column_registration(
            self.references.image(model_id, view=view, lateral_offset_m=measured), scan
        )
        best = measured

        for stage in range(len(self.offset_search.steps_m)):
            candidates = self.offset_search.candidates(best, stage)
            errors = [
                pixels.registration.row_profile_error(
                    pixels.registration.apply_column_registration(
                        self.references.image(model_id, view=view, lateral_offset_m=c), registration
                    ),
                    scan,
                )
                for c in candidates
            ]
            best = float(candidates[int(np.argmin(errors))])

        return best

    def analyses(self, sample: ScanSample, model_id: str) -> ScanAnalysis:
        """Pixel analyses of every transmission view against the reference of `model_id`."""
        offset = self.lateral_offset(sample, model_id)
        return ScanAnalysis(
            offset,
            {
                view: self._view_analysis(sample, view=view, model_id=model_id, offset=offset)
                for view in self.analyzers
                if view in sample.views
            },
        )

    def _view_analysis(self, sample: ScanSample, view: ScanView, model_id: str, offset: float) -> ViewAnalysis:
        tolerance = self.offset_search.tolerance_m
        neighbours = [
            self.references.image(model_id, view=view, lateral_offset_m=offset + d) for d in (-tolerance, tolerance)
        ]
        reference = self.references.image(model_id, view=view, lateral_offset_m=offset)
        return self.analyzers[view].pixels.analyze(sample.views[view].data, reference, neighbours)

    def inspect(
        self,
        sample: ScanSample,
        model_id: str | None = None,
        person_boxes: dict[ScanView, NDArray] | None = None,
        analyses: ScanAnalysis | None = None,
    ) -> list[HeavyMetalFinding]:
        """Findings of every transmission view.

        `model_id` is the identified vehicle model (defaults to the simulation ground truth); `person_boxes`
        per view come from the scan detector; `analyses` may be passed to reuse a previous pixel analysis.
        """
        model_id = model_id or sample.metadata.vehicle_model_id
        analyses = analyses or self.analyses(sample, model_id)
        findings = []

        for view, analysis in analyses.views.items():
            explained = (person_boxes or {}).get(view)
            findings += self.analyzers[view].analyze(
                sample.views[view], None, analyses.lateral_offset_m, explained, analysis
            )

        return findings
