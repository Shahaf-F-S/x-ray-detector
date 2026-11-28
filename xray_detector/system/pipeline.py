"""End-to-end inspection of one vehicle passage, and its record in the inspection database.

    scan              -> 3-D detector                     -> persons and threats in the vehicle frame
    cameras + 3-D     -> occupancy fusion (add-on)        -> persons in the cabin the stop cameras should see but
                                                             do not
    plate camera      -> plate reader (add-on, ALPR)      -> registration number, for the record
    front camera      -> zero-shot identifier (add-on)    -> make and model, for the record
    all of the above  -> alarm reasons, and the whole input recorded (compressed) with the result

The scan analysis needs nothing about the vehicle's make or model: the detector reads the scan alone, and the
occupancy fusion takes the window line from the scan. The plate reader and the vehicle identifier are optional
add-ons whose results are recorded with the passage, to search by plate and to check the vehicle against the
plate's registration.

    pipeline = InspectionPipeline(
        VolumeScanDetector.from_weights("runs/volume/best.pt", report="runs/volume/test_report.json"),
        plate_reader=FastAlprPlateReader(),                    # add-ons: any of them, or none
        identifier=ZeroShotVehicleIdentifier.from_vocabulary(),
        person_detector=KeypointPersonDetector(),
        rig=CameraRig(),
        database=InspectionDatabase("records/inspections.sqlite"),
    )
    result = pipeline.inspect(sample)
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from xray_detector import __version__
from xray_detector.cameras.camera import OCCUPANT_CAMERAS, CameraRig
from xray_detector.cameras.person_detection import PersonDetector
from xray_detector.cameras.plate_reading import PlateReader, PlateReading
from xray_detector.cameras.vehicle_identification import (
    NOT_IDENTIFIED,
    VehicleIdentification,
    ZeroShotVehicleIdentifier,
)
from xray_detector.data.sample import ScanSample, ViewBoxes
from xray_detector.data.storage import to_jsonable
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.labels import DetectionClass
from xray_detector.system.alarms import REFERRALS, SECURITY_ALARMS, AlarmReason
from xray_detector.system.database import InspectionDatabase, PassageRecord
from xray_detector.volumetric.inference import PassageDetections, PassageDetector, project_detections
from xray_detector.volumetric.occupancy import FusionSettings, OccupancyFusion, OccupancyFusionReport, roof_height_m

DETECTION_ALARMS = {
    DetectionClass.WEAPON: AlarmReason.THREAT,
    DetectionClass.EXPLOSIVE: AlarmReason.THREAT,
    DetectionClass.HIDDEN_PERSON: AlarmReason.HIDDEN_PERSON,
    DetectionClass.HEAVY_METAL: AlarmReason.HEAVY_METAL,
}
"""Alarm raised by each flagged class (occupants raise none by themselves)."""


def detection_alarm(detections: PassageDetections | None) -> AlarmReason:
    """The security alarms of the classes the detector flagged in a passage."""
    alarm = AlarmReason.NONE

    for cls in detections.flagged if detections is not None else []:
        alarm |= DETECTION_ALARMS.get(cls, AlarmReason.NONE)

    return alarm


@dataclass(frozen=True, slots=True)
class PipelineSettings:
    lane: str = "lane-1"
    fusion: FusionSettings = FusionSettings()
    """How persons in the scan are matched with the heads the stop cameras see."""


@dataclass(frozen=True)
class InspectionResult:
    recorded_at: datetime
    detections: PassageDetections
    """What the 3-D detector found."""
    view_boxes: dict[ScanView, ViewBoxes]
    """The detections drawn into every view (for plotting)."""
    roof_height_m: float | None
    """The vehicle's roof height read from the side view (the occupancy fusion's window line comes from it)."""
    occupancy: OccupancyFusionReport | None
    """Persons in the scan against the heads the stop cameras see (None without the fusion add-on or cameras)."""
    plate: PlateReading | None
    """The plate reader's reading (None without the plate reader add-on)."""
    identification: VehicleIdentification | None
    """The vehicle identifier's result (None without the identifier add-on)."""
    alarm: AlarmReason
    timings_s: dict[str, float] = field(default_factory=dict)
    passage_id: int | None = None

    @property
    def vehicle(self) -> str | None:
        """The recognised make and model (None without the identifier, or when nothing was recognised)."""
        return self.identification.label or None if self.identification is not None else None

    @property
    def secondary_inspection(self) -> bool:
        return bool(self.alarm & SECURITY_ALARMS)

    @property
    def referred(self) -> bool:
        return bool(self.alarm & REFERRALS)

    def summary(self) -> dict[str, Any]:
        """JSON-able result, as recorded with the passage."""
        return to_jsonable(
            {
                "software_version": __version__,
                "alarm": [reason.name for reason in self.alarm],
                "detections": _detections_summary(self.detections),
                "roof_height_m": self.roof_height_m,
                "occupancy": _occupancy_summary(self.occupancy),
                "plate": asdict(self.plate) if self.plate is not None else None,
                "identification": asdict(self.identification) if self.identification is not None else None,
                "timings_s": self.timings_s,
            }
        )


def _detections_summary(detections: PassageDetections) -> dict[str, Any]:
    return {
        "flagged": [c.name for c in detections.flagged],
        "class_scores": {c.name: s for c, s in detections.class_scores.items()},
        "thresholds": {c.name: t for c, t in detections.thresholds.items()},
        "objects": [dict(asdict(d), label=d.label.name) for d in detections.detections],
    }


def _occupancy_summary(report: OccupancyFusionReport | None) -> dict[str, Any] | None:
    if report is None:
        return None

    return {
        "persons_in_scan": len(report.persons),
        "heads_seen": len(report.heads),
        "unseen": sum(p.unseen for p in report.persons),
        "hidden": report.hidden_persons,
        "unexplained_heads": report.unexplained_heads,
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


class InspectionPipeline:
    """The 3-D detector on every passage, with optional add-ons around it."""

    def __init__(
        self,
        detector: PassageDetector,
        plate_reader: PlateReader | None = None,
        identifier: ZeroShotVehicleIdentifier | None = None,
        person_detector: PersonDetector | None = None,
        rig: CameraRig | None = None,
        portal: PortalSpec | None = None,
        database: InspectionDatabase | None = None,
        settings: PipelineSettings = PipelineSettings(),
    ) -> None:
        """Add-ons: `plate_reader` (ALPR), `identifier` (make and model, recorded with the passage), and
        `person_detector` with the camera `rig` (the occupancy fusion); `database` records every passage. `portal` is the scanner the passages come
        from (default: the reference portal)."""
        self.detector, self.plate_reader, self.identifier = detector, plate_reader, identifier
        self.person_detector, self.database, self.settings = person_detector, database, settings
        self.portal = portal or PortalSpec()
        self.fusion = OccupancyFusion(rig, settings=settings.fusion) if person_detector and rig else None

    def inspect(self, sample: ScanSample, recorded_at: datetime | None = None, record: bool = True) -> InspectionResult:
        """Inspect one passage; with a database and `record`, store its inputs and result."""
        clock = Stopwatch()

        with clock.stage("detection"):
            detections = self.detector.detect(sample)
            boxes = project_detections(sample, result=detections, portal=self.portal)

        with clock.stage("occupancy"):
            roof = roof_height_m(sample, portal=self.portal)
            occupancy = self._occupancy(sample, detections=detections, roof=roof)

        with clock.stage("plate"):
            plate = self._plate(sample)

        with clock.stage("identification"):
            identification = self._identification(sample)

        result = InspectionResult(
            recorded_at=recorded_at or datetime.now(UTC),
            detections=detections,
            view_boxes=boxes,
            roof_height_m=roof,
            occupancy=occupancy,
            plate=plate,
            identification=identification,
            alarm=AlarmReason.NONE,
        )
        result = replace(result, alarm=_alarm(result))

        if not record:
            return replace(result, timings_s=clock.durations)

        return self._recorded(sample, result=result, clock=clock)

    def _plate(self, sample: ScanSample) -> PlateReading | None:
        if self.plate_reader is None:
            return None

        if sample.cameras is None:
            return PlateReading(text=None, confidence=0.0, box=None, camera=self.plate_reader.camera)

        return self.plate_reader.read(sample.cameras)

    def _identification(self, sample: ScanSample) -> VehicleIdentification | None:
        if self.identifier is None:
            return None

        return self.identifier.identify(sample.cameras) if sample.cameras is not None else NOT_IDENTIFIED

    def _occupancy(
        self, sample: ScanSample, detections: PassageDetections, roof: float | None
    ) -> OccupancyFusionReport | None:
        """The camera fusion, when the add-on is installed and the stop cameras delivered frames."""

        if self.fusion is None or sample.cameras is None or detections.decoded is None:
            return None

        frames = sample.cameras.frames
        persons = [d for p, f in frames.items() if p in OCCUPANT_CAMERAS for d in self.person_detector.detect(f)]
        return self.fusion.fuse(detections.decoded, persons, capture=sample.cameras, roof_height_m=roof)

    def _recorded(self, sample: ScanSample, result: InspectionResult, clock: Stopwatch) -> InspectionResult:
        if self.database is None:
            return replace(result, timings_s=clock.durations)

        with clock.stage("record"):
            record = PassageRecord(
                sample=sample,
                recorded_at=result.recorded_at,
                lane=self.settings.lane,
                plate=result.plate.text if result.plate is not None else None,
                plate_confidence=result.plate.confidence if result.plate is not None else 0.0,
                vehicle=result.vehicle,
                vehicle_confidence=result.identification.confidence if result.identification is not None else 0.0,
                alarm=result.alarm,
                summary=replace(result, timings_s=dict(clock.durations)).summary(),
            )
            passage_id = self.database.store(record)

        return replace(result, timings_s=clock.durations, passage_id=passage_id)


def _alarm(result: InspectionResult) -> AlarmReason:
    alarm = detection_alarm(result.detections)
    conditions = {
        AlarmReason.OCCUPANCY: bool(result.occupancy and any(p.unseen for p in result.occupancy.persons)),
        AlarmReason.UNREAD_PLATE: result.plate is not None and result.plate.text is None,
    }

    for reason, condition in conditions.items():
        alarm |= reason if condition else AlarmReason.NONE

    return alarm
