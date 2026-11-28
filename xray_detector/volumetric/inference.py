"""The trained 3-D detector on single passages: the entry point for lanes, live capture and scripts.

    detector = VolumeScanDetector.from_weights("runs/volume/best.pt", report="runs/volume/test_report.json")
    result = detector.detect(sample)          # 3-D detections and the classes flagged in one passage
    print(result.summary())

Each class is flagged when its passage score is above the threshold that the evaluation report gives for the
chosen false-alarm rate (5 % by default), so the lane runs at the operating point the report measured.
`project_detections` draws the 3-D boxes into every view, for plotting. The lane pipeline
(`system.pipeline.InspectionPipeline`) is built around this detector.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Final, Protocol

import numpy as np
import torch

from xray_detector.data.sample import ScanSample, ViewBoxes
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.labels import THREAT_CLASSES, DetectionClass
from xray_detector.volumetric.dataset import CLASSES, VIEWS, VolumeDataset, volume_collate
from xray_detector.volumetric.evaluation import OPERATING_FALSE_ALARM_RATES
from xray_detector.volumetric.geometry import ViewProjection, VolumeSpec
from xray_detector.volumetric.model import VolumeDetector, VolumeModelConfig
from xray_detector.volumetric.objective import Detections, decode
from xray_detector.volumetric.occupancy import FusionSettings
from xray_detector.volumetric.training import load_volume_detector

DEFAULT_FALSE_ALARM_RATE: Final = 0.05
DEFAULT_THRESHOLD: Final = 0.5
"""Score threshold of a class that no report gives a threshold for."""
CORNERS: Final = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
"""Unit-cube corners about the box centre, in units of the box size."""


@dataclass(frozen=True)
class Detection3D:
    """One object found in the vehicle: its class, score and box in the vehicle frame (x from the rear bumper)."""

    label: DetectionClass
    score: float
    center_m: tuple[float, float, float]
    size_m: tuple[float, float, float]


@dataclass(frozen=True)
class PassageDetections:
    """What the 3-D detector found in one passage."""

    detections: list[Detection3D]
    """Detections whose score is above their class's threshold, best first."""
    class_scores: dict[DetectionClass, float]
    """Passage score per class: the highest centre probability anywhere in the vehicle."""
    thresholds: dict[DetectionClass, float]
    seconds: float = 0.0
    """Time of the network (encoding, forward pass and decoding)."""
    decoded: Detections | None = None
    """Every decoded detection, whatever its score (for the camera fusion, which applies its own person score)."""

    @property
    def flagged(self) -> list[DetectionClass]:
        """Threat classes whose passage score is above their threshold: the classes the vehicle is stopped for
        (the rule the evaluation's operating points are measured with)."""
        return [c for c in sorted(THREAT_CLASSES) if self.class_scores[c] > self.thresholds[c]]

    def summary(self) -> str:
        flagged = ", ".join(c.name.lower() for c in self.flagged) or "nothing"
        lines = [f"flagged: {flagged} ({self.seconds * 1000:.0f} ms)"]
        lines += [
            f"  {d.label.name.lower():<14} score {d.score:.2f}  at x {d.center_m[0]:.2f} y {d.center_m[1]:+.2f} "
            f"z {d.center_m[2]:.2f} m  size {' x '.join(f'{s:.2f}' for s in d.size_m)} m"
            for d in self.detections
        ]
        return "\n".join(lines)


def thresholds_from_report(
    report: str | Path | Mapping | None, false_alarm_rate: float = DEFAULT_FALSE_ALARM_RATE
) -> dict[DetectionClass, float]:
    """Per-class score thresholds at a false-alarm rate, from an `evaluate-volume` report (a path or its JSON).

    Threat classes take the report's passage-level thresholds; occupants take the person score of its camera
    fusion. Without a report every class uses DEFAULT_THRESHOLD."""

    if false_alarm_rate not in OPERATING_FALSE_ALARM_RATES:
        raise ValueError(f"false_alarm_rate must be one of {OPERATING_FALSE_ALARM_RATES} (those the report holds)")

    thresholds = dict.fromkeys(CLASSES, DEFAULT_THRESHOLD)

    if report is None:
        return thresholds

    data = report if isinstance(report, Mapping) else json.loads(Path(report).read_text(encoding="utf-8"))
    passage = data["detection"]["passage"]
    key = f"threshold@pfa={false_alarm_rate:g}"

    for c in CLASSES:
        if c.name.lower() in passage:
            thresholds[c] = float(passage[c.name.lower()][key])

    occupancy = data.get("occupancy") or {}
    thresholds[DetectionClass.OCCUPANT] = float(occupancy.get("person_score", FusionSettings().person_score))
    return thresholds


class PassageDetector(Protocol):
    """What the lane needs of a detector: one passage in, its detections out (`VolumeScanDetector`, or the
    `GroundTruthDetector` oracle on simulated passages)."""

    def detect(self, sample: ScanSample) -> PassageDetections: ...


@dataclass
class VolumeScanDetector:
    """A trained 3-D detector for one passage at a time (thread-compatible: use it from one thread)."""

    model: VolumeDetector
    thresholds: dict[DetectionClass, float] = field(default_factory=lambda: thresholds_from_report(None))
    portal: PortalSpec = field(default_factory=PortalSpec)
    volume: VolumeSpec = field(default_factory=VolumeSpec)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    latest: PassageDetections | None = None
    """Detections of the latest passage (what `predict` found, for the 3-D view of the same passage)."""

    @classmethod
    def from_weights(
        cls,
        weights: str | Path,
        report: str | Path | Mapping | None = None,
        false_alarm_rate: float = DEFAULT_FALSE_ALARM_RATE,
        device: torch.device | str | None = None,
        config: VolumeModelConfig = VolumeModelConfig(),
        portal: PortalSpec | None = None,
    ) -> VolumeScanDetector:
        """Trained weights (`best.pt`), operated at the thresholds of their evaluation `report` (recommended)."""
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return cls(
            load_volume_detector(weights, config=config, device=device),
            thresholds=thresholds_from_report(report, false_alarm_rate=false_alarm_rate),
            portal=portal or PortalSpec(),
            device=device,
        )

    def detect(self, sample: ScanSample) -> PassageDetections:
        """Detections in one passage (all five views needed)."""
        missing = [v.value for v in VIEWS if v not in sample.views]

        if missing:
            raise ValueError(
                f"the 3-D detector needs all five views; passage {sample.metadata.sample_id} lacks {missing}"
            )

        start = perf_counter()
        batch = volume_collate([VolumeDataset([sample], portal=self.portal, volume=self.volume)[0]]).to(self.device)

        with (
            torch.no_grad(),
            torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"),
        ):
            outputs = self.model(batch.images, batch.grids)

        found = decode(outputs, minimum_m=self.volume.minimum_m, voxel_m=self.volume.voxel_m)[0]
        detections = []

        for label, score, center, size in zip(found.labels, found.scores, found.centers_m, found.sizes_m, strict=True):
            cls = DetectionClass(int(label))

            if score > self.thresholds[cls]:
                detections.append(
                    Detection3D(
                        label=cls,
                        score=float(score),
                        center_m=tuple(float(v) for v in center),
                        size_m=tuple(float(v) for v in size),
                    )
                )

        self.latest = PassageDetections(
            detections=sorted(detections, key=lambda d: -d.score),
            class_scores=dict(found.class_scores),
            thresholds=dict(self.thresholds),
            seconds=perf_counter() - start,
            decoded=found,
        )
        return self.latest

    def view_boxes(self, sample: ScanSample, result: PassageDetections) -> dict[ScanView, ViewBoxes]:
        """A passage's detections as boxes in each of its views (for plotting)."""
        return project_detections(sample, result=result, portal=self.portal)


class GroundTruthDetector:
    """Oracle for simulated passages: the labelled objects as detections of score 1. It isolates the rest of the
    lane (projection, occupancy, alarms, the record) in demos and tests."""

    def __init__(self) -> None:
        self.latest: PassageDetections | None = None

    def detect(self, sample: ScanSample) -> PassageDetections:
        objects = sample.objects
        centers = np.asarray([o.center_m for o in objects], dtype=np.float64).reshape(-1, 3)
        sizes = np.asarray([o.size_m for o in objects], dtype=np.float64).reshape(-1, 3)
        class_scores = {c: float(any(o.label == c for o in objects)) for c in CLASSES}
        decoded = Detections(
            centers_m=centers,
            sizes_m=sizes,
            labels=np.asarray([int(o.label) for o in objects], dtype=np.int64),
            scores=np.ones(len(objects)),
            class_scores=class_scores,
        )
        self.latest = PassageDetections(
            detections=[
                Detection3D(label=o.label, score=1.0, center_m=tuple(o.center_m), size_m=tuple(o.size_m))
                for o in objects
            ],
            class_scores=class_scores,
            thresholds=dict.fromkeys(CLASSES, DEFAULT_THRESHOLD),
            decoded=decoded,
        )
        return self.latest


def project_detections(sample: ScanSample, result: PassageDetections, portal: PortalSpec) -> dict[ScanView, ViewBoxes]:
    """3-D detections as boxes in every view of the passage: each box's eight corners projected with the view's
    geometry (column grid along the vehicle, fan across it, the measured lateral offset)."""
    return {view: _view_boxes(sample, view=view, result=result, portal=portal) for view in sample.views}


def _view_boxes(sample: ScanSample, view: ScanView, result: PassageDetections, portal: PortalSpec) -> ViewBoxes:
    image = sample.views[view]
    projection = ViewProjection(
        fan=portal.views[view].fan,
        column_origin_m=image.column_origin_m,
        column_pitch_m=image.column_pitch_m,
        shape=image.data.shape[1:],
        lateral_offset_m=sample.metadata.measured_lateral_offset_m,
    )
    boxes, labels, scores = [], [], []

    for d in result.detections:
        box = projection.pixel_box(np.asarray(d.center_m) + CORNERS * np.asarray(d.size_m))

        if box is not None:
            boxes.append(box)
            labels.append(int(d.label))
            scores.append(d.score)

    return (
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        np.asarray(labels, dtype=np.int64),
        np.asarray(scores, dtype=np.float32),
    )
