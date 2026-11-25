"""End-to-end inspection of one vehicle passage, and its record in the inspection database.

    plate camera      -> ALPR                          -> registration number
    front camera      -> make / model recognition      -> candidate vehicle models
    scan              -> scan verification (references) -> verified model (or referral)
    scan              -> DNN detector                  -> threats and persons (boxes per view)
    scan + model      -> heavy-metal check             -> lead-like / opaque regions not explained by persons
    scan + model      -> empty-space check             -> filled cavities, possible lead covers, blind spots
    cameras + scan    -> occupancy reconciliation      -> persons in the scan that no camera sees
    all of the above  -> alarm reasons, and the whole input recorded (compressed) with the result

The model-based checks need the exact vehicle model: if no candidate's reference matches the scan they are
skipped and the vehicle is referred (UNVERIFIED_MODEL); the detector still runs.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from xray_detector import __version__
from xray_detector.cameras.camera import CameraRig
from xray_detector.cameras.occupancy import (
    CameraOccupantLocator,
    OccupancyReconciler,
    OccupancyReport,
    ScanPersonLocator,
)
from xray_detector.cameras.person_detection import PersonDetector, SimulatedPersonDetector
from xray_detector.cameras.plate_reading import PlateReader, PlateReading, SimulatedPlateReader
from xray_detector.cameras.vehicle_identification import (
    SimulatedVehicleIdentifier,
    VehicleIdentification,
    VehicleIdentifier,
)
from xray_detector.data.sample import ModelPrior, ScanSample
from xray_detector.data.storage import to_jsonable
from xray_detector.detection.empty_space import EmptySpaceFinding, EmptySpaceInspector
from xray_detector.detection.heavy_metal import FindingKind, HeavyMetalFinding, HeavyMetalInspector, ScanAnalysis
from xray_detector.detection.model import Prediction
from xray_detector.detection.model_prior import ModelPriorProvider
from xray_detector.detection.reference import VehicleVerification, VehicleVerifier, VerificationSettings
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.vehicles import build_vehicle, model_from_id
from xray_detector.scene.labels import PERSON_CLASSES, DetectionClass
from xray_detector.system.alarms import REFERRALS, SECURITY_ALARMS, AlarmReason, Evidence
from xray_detector.system.database import InspectionDatabase, PassageRecord

DETECTION_ALARMS = {
    DetectionClass.WEAPON: AlarmReason.THREAT,
    DetectionClass.EXPLOSIVE: AlarmReason.THREAT,
    DetectionClass.HIDDEN_PERSON: AlarmReason.HIDDEN_PERSON,
    DetectionClass.HEAVY_METAL: AlarmReason.HEAVY_METAL,
}
"""Alarm raised by a scan detection of each class (occupants raise none by themselves)."""


class ScanDetector(Protocol):
    def predict(
        self, sample: ScanSample, priors: dict[ScanView, ModelPrior] | None = None
    ) -> dict[ScanView, Prediction]: ...


@dataclass(frozen=True, slots=True)
class PipelineSettings:
    lane: str = "lane-1"
    min_detection_score: float = 0.5
    """Detections below this score are ignored (operating point of the detector, see evaluation)."""
    min_cavity_coverage: float = 0.5
    """Cavities whose inspectable share is lower are reported as blind spots."""
    top_view: ScanView = ScanView.TRANSMISSION_TOP
    """Top transmission view: verifies the vehicle model, and its person detections are located in the vehicle
    (rows map to the lateral position) and compared with the cameras."""


@dataclass(frozen=True)
class Detection:
    view: ScanView
    label: DetectionClass
    score: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class InspectionResult:
    recorded_at: datetime
    plate: PlateReading
    identification: VehicleIdentification
    verification: VehicleVerification
    lateral_offset_m: float | None
    """Lateral offset estimated from the scan (None when the model-based checks were skipped)."""
    detections: list[Detection]
    heavy_metal: list[HeavyMetalFinding]
    filled_cavities: list[EmptySpaceFinding]
    blind_cavities: dict[str, float]
    """Cavities that could not be inspected (coverage below the setting), with their coverage."""
    occupancy: OccupancyReport | None
    alarm: AlarmReason
    evidence: Evidence = Evidence.NONE
    """Physics-based observations shown with the detections (no alarm by themselves)."""
    timings_s: dict[str, float] = field(default_factory=dict)
    passage_id: int | None = None

    @property
    def model_id(self) -> str | None:
        return self.verification.model_id if self.verification.verified else self.identification.model_id

    @property
    def secondary_inspection(self) -> bool:
        return bool(self.alarm & SECURITY_ALARMS)

    @property
    def referred(self) -> bool:
        return bool(self.alarm & REFERRALS)

    def predictions(self) -> dict[ScanView, Prediction]:
        """Detections as per-view (boxes, labels, scores) arrays, for plotting."""
        views = {d.view for d in self.detections}
        return {
            view: (
                np.array([d.box for d in self.detections if d.view == view]),
                np.array([int(d.label) for d in self.detections if d.view == view]),
                np.array([d.score for d in self.detections if d.view == view]),
            )
            for view in views
        }

    def overlay(self) -> dict[ScanView, list[tuple[tuple[float, float, float, float], str]]]:
        """Per view, the physics-based findings as (pixel box, text), for plotting."""
        overlay: dict[ScanView, list[tuple[tuple[float, float, float, float], str]]] = {}

        for finding in self.heavy_metal:
            text = (
                f"lead-like {finding.lead_equivalent_mm:.1f} mm Pb" if finding.kind == FindingKind.HIGH_Z else "opaque"
            )
            overlay.setdefault(finding.view, []).append((finding.box, text))

        for cavity in self.filled_cavities:
            for view, box in cavity.boxes.items():
                overlay.setdefault(view, []).append((box, f"filled {cavity.zone} ({cavity.material.value})"))

        return overlay

    def summary(self) -> dict[str, Any]:
        """JSON-able result, as recorded with the passage."""
        return to_jsonable(
            {
                "software_version": __version__,
                "alarm": [reason.name for reason in self.alarm],
                "evidence": [flag.name for flag in self.evidence],
                "plate": asdict(self.plate),
                "identification": asdict(self.identification),
                "verification": asdict(self.verification),
                "lateral_offset_m": self.lateral_offset_m,
                "detections": [asdict(d) for d in self.detections],
                "heavy_metal": [asdict(f) for f in self.heavy_metal],
                "filled_cavities": [
                    dict(asdict(f), possible_lead_cover=f.possible_lead_cover) for f in self.filled_cavities
                ],
                "blind_cavities": self.blind_cavities,
                "occupancy": _occupancy_summary(self.occupancy),
                "timings_s": self.timings_s,
            }
        )


def _occupancy_summary(report: OccupancyReport | None) -> dict[str, Any] | None:
    if report is None:
        return None

    return {
        "visible": report.visible_count,
        "in_scan": report.scan_person_count,
        "alarm": report.alarm,
        "unexplained_in_scan": [asdict(p) for p in report.unexplained_in_scan],
        "unexplained_camera_detections": report.unexplained_camera_detections,
    }


class Stopwatch:
    """Durations of named stages."""

    def __init__(self) -> None:
        self.durations: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = perf_counter()

        try:
            yield

        finally:
            self.durations[name] = perf_counter() - start


class OccupancyCheck:
    """Visible occupants (camera person detector, triangulated to seats) vs persons in the scan."""

    def __init__(
        self,
        person_detector: PersonDetector,
        rig: CameraRig,
        scan_locator: ScanPersonLocator,
        reconciler: OccupancyReconciler = OccupancyReconciler(),
    ) -> None:
        self.person_detector, self.scan_locator, self.reconciler = person_detector, scan_locator, reconciler
        self.camera_locator = CameraOccupantLocator(rig)

    def check(
        self, sample: ScanSample, model_id: str, view: ScanView, prediction: Prediction, lateral_offset_m: float
    ) -> OccupancyReport:
        cameras = sample.cameras
        detections = [d for frame in cameras.frames.values() for d in self.person_detector.detect(frame)]
        seats = build_vehicle(model_from_id(model_id)).seats
        visible, unexplained = self.camera_locator.locate(
            detections, seats, cameras.measured_pose, cameras.vehicle_length_m
        )
        scanned = self.scan_locator.locate(*prediction, sample.views[view], lateral_offset_m)
        return self.reconciler.reconcile(visible, scanned=scanned, unexplained_camera_detections=unexplained)


class InspectionPipeline:
    def __init__(
        self,
        plate_reader: PlateReader,
        identifier: VehicleIdentifier,
        verifier: VehicleVerifier,
        heavy_metal: HeavyMetalInspector,
        empty_space: EmptySpaceInspector,
        detector: ScanDetector | None = None,
        occupancy: OccupancyCheck | None = None,
        database: InspectionDatabase | None = None,
        settings: PipelineSettings = PipelineSettings(),
    ) -> None:
        self.plate_reader, self.identifier, self.verifier = plate_reader, identifier, verifier
        self.heavy_metal, self.empty_space, self.detector = heavy_metal, empty_space, detector
        self.occupancy, self.database, self.settings = occupancy, database, settings
        self.priors = ModelPriorProvider(heavy_metal.references)

    @classmethod
    def simulated(
        cls,
        portal_spec: PortalSpec,
        rig: CameraRig,
        rng: np.random.Generator,
        detector: ScanDetector | None = None,
        database: InspectionDatabase | None = None,
        device: torch.device | None = None,
        settings: PipelineSettings = PipelineSettings(),
        heavy_metal: HeavyMetalInspector | None = None,
        verification: VerificationSettings = VerificationSettings(),
    ) -> InspectionPipeline:
        """Pipeline with the sensor models of the camera networks (ALPR, MMR, person detector)."""
        heavy_metal = heavy_metal or HeavyMetalInspector(portal_spec, device)
        occupancy = None

        if settings.top_view in portal_spec.views:
            locator = ScanPersonLocator(portal_spec.views[settings.top_view].fan)
            occupancy = OccupancyCheck(SimulatedPersonDetector(rng), rig=rig, scan_locator=locator)

        verifier = VehicleVerifier(
            heavy_metal.references,
            settings=verification,
            view=settings.top_view,
            registration=heavy_metal.analyzers[settings.top_view].pixels.registration.registered,
        )
        return cls(
            SimulatedPlateReader(rng),
            identifier=SimulatedVehicleIdentifier(rng),
            verifier=verifier,
            heavy_metal=heavy_metal,
            empty_space=EmptySpaceInspector(heavy_metal),
            detector=detector,
            occupancy=occupancy,
            database=database,
            settings=settings,
        )

    def inspect(self, sample: ScanSample, recorded_at: datetime | None = None, record: bool = True) -> InspectionResult:
        """Inspect one passage; with a database and `record`, store its inputs and result."""
        clock = Stopwatch()

        with clock.stage("identification"):
            plate, identification = self._identify(sample)

        with clock.stage("verification"):
            verification = self.verifier.verify(sample, [model for model, _ in identification.candidates])

        with clock.stage("detection"):
            predictions = self._predictions(sample, model_id=verification.model_id if verification.verified else None)

        with clock.stage("model_checks"):
            analysis, metal, cavities, blind = self._model_checks(
                sample, verification=verification, predictions=predictions
            )

        with clock.stage("occupancy"):
            occupancy = self._occupancy(
                sample,
                verification=verification,
                identification=identification,
                predictions=predictions,
                analysis=analysis,
            )

        result = InspectionResult(
            recorded_at=recorded_at or datetime.now(UTC),
            plate=plate,
            identification=identification,
            verification=verification,
            lateral_offset_m=analysis.lateral_offset_m if analysis else None,
            detections=_detections(predictions),
            heavy_metal=metal,
            filled_cavities=cavities,
            blind_cavities=blind,
            occupancy=occupancy,
            alarm=AlarmReason.NONE,
        )
        result = replace(result, alarm=self._alarm(result), evidence=_evidence(result))

        if not record:
            return replace(result, timings_s=clock.durations)

        return self._recorded(sample, result=result, clock=clock)

    def _identify(self, sample: ScanSample) -> tuple[PlateReading, VehicleIdentification]:
        if sample.cameras is None:
            unread = PlateReading(text=None, confidence=0.0, box=None, camera=self.plate_reader.camera)
            return unread, VehicleIdentification(model_id=None, confidence=0.0, candidates=())

        return self.plate_reader.read(sample.cameras), self.identifier.identify(sample.cameras)

    def _predictions(self, sample: ScanSample, model_id: str | None) -> dict[ScanView, Prediction]:
        """Detections above the operating score; prior-aware detectors get the verified model's priors."""

        if self.detector is None:
            return {}

        prior_aware = getattr(self.detector, "uses_model_prior", False)
        priors = self.priors.priors(sample, model_id=model_id) if prior_aware and model_id else None
        minimum = self.settings.min_detection_score
        return {
            view: (boxes[scores >= minimum], labels[scores >= minimum], scores[scores >= minimum])
            for view, (boxes, labels, scores) in self.detector.predict(sample, priors=priors).items()
        }

    def _model_checks(
        self, sample: ScanSample, verification: VehicleVerification, predictions: dict[ScanView, Prediction]
    ) -> tuple[ScanAnalysis | None, list[HeavyMetalFinding], list[EmptySpaceFinding], dict[str, float]]:
        if not verification.verified:
            return None, [], [], {}

        model, persons = verification.model_id, _person_boxes(predictions)
        analysis = self.heavy_metal.analyses(sample, model)
        metal = self.heavy_metal.inspect(sample, model, persons, analysis)
        cavities = self.empty_space.inspect(sample, model, persons, analysis)
        coverage = self.empty_space.coverage(sample, model_id=model, analyses=analysis, person_boxes=persons)
        blind = {name: share for name, share in coverage.items() if share < self.settings.min_cavity_coverage}
        return analysis, metal, cavities, blind

    def _occupancy(
        self,
        sample: ScanSample,
        verification: VehicleVerification,
        identification: VehicleIdentification,
        predictions: dict[ScanView, Prediction],
        analysis: ScanAnalysis | None,
    ) -> OccupancyReport | None:
        view = self.settings.top_view
        model = verification.model_id if verification.verified else identification.model_id

        if self.occupancy is None or sample.cameras is None or model is None or view not in predictions:
            return None

        offset = analysis.lateral_offset_m if analysis else sample.metadata.measured_lateral_offset_m
        return self.occupancy.check(
            sample, model_id=model, view=view, prediction=predictions[view], lateral_offset_m=offset
        )

    def _alarm(self, result: InspectionResult) -> AlarmReason:
        alarm = AlarmReason.NONE

        for detection in result.detections:
            alarm |= DETECTION_ALARMS.get(detection.label, AlarmReason.NONE)

        conditions = {
            AlarmReason.OCCUPANCY: bool(result.occupancy and result.occupancy.alarm),
            AlarmReason.NOT_INSPECTABLE: any(f.kind == FindingKind.OPAQUE for f in result.heavy_metal),
            AlarmReason.UNVERIFIED_MODEL: not result.verification.verified,
            AlarmReason.UNREAD_PLATE: result.plate.text is None,
        }

        for reason, condition in conditions.items():
            alarm |= reason if condition else AlarmReason.NONE

        return alarm

    def _recorded(self, sample: ScanSample, result: InspectionResult, clock: Stopwatch) -> InspectionResult:
        if self.database is None:
            return replace(result, timings_s=clock.durations)

        with clock.stage("record"):
            record = PassageRecord(
                sample=sample,
                recorded_at=result.recorded_at,
                lane=self.settings.lane,
                plate=result.plate.text,
                plate_confidence=result.plate.confidence,
                model_id=result.model_id,
                model_confidence=result.identification.confidence,
                model_verified=result.verification.verified,
                alarm=result.alarm,
                evidence=result.evidence,
                summary=replace(result, timings_s=dict(clock.durations)).summary(),
            )
            passage_id = self.database.store(record)

        return replace(result, timings_s=clock.durations, passage_id=passage_id)


def _evidence(result: InspectionResult) -> Evidence:
    conditions = {
        Evidence.FILLED_CAVITY: bool(result.filled_cavities),
        Evidence.LEAD_COVER: any(f.possible_lead_cover for f in result.filled_cavities),
        Evidence.LEAD_LIKE: any(f.kind == FindingKind.HIGH_Z for f in result.heavy_metal),
    }
    evidence = Evidence.NONE

    for flag, condition in conditions.items():
        evidence |= flag if condition else Evidence.NONE

    return evidence


def _detections(predictions: dict[ScanView, Prediction]) -> list[Detection]:
    return [
        Detection(view=view, label=DetectionClass(int(label)), score=float(score), box=tuple(float(v) for v in box))
        for view, (boxes, labels, scores) in predictions.items()
        for box, label, score in zip(boxes, labels, scores)
    ]


def _person_boxes(predictions: dict[ScanView, Prediction]) -> dict[ScanView, NDArray]:
    """Per view, the boxes of detected persons (their bodies explain dense and opaque regions)."""
    person_labels = [int(c) for c in PERSON_CLASSES]
    return {view: boxes[np.isin(labels, person_labels)] for view, (boxes, labels, _) in predictions.items()}
