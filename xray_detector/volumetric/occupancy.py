"""Camera evidence against the X-ray's 3-D persons.

The 3-D detector places every person in the vehicle frame (occupants and concealed persons alike). The occupant
cameras see heads through the windows: each detection is a line of sight from its camera through the head, and
lines from two cameras that nearly meet give a 3-D head (`CameraHeads`). A person counts as seen when a 3-D head
lies in the upper part of their box, or a single line of sight passes through it, so one camera's near-or-far
ambiguity is settled by the X-ray. A person the cameras could see (head above the window line) but nobody sees
is reported as unseen; together with persons the X-ray classes as concealed, these are the hidden persons.
"""

from dataclasses import dataclass, field
from functools import cache
from typing import Final

import numpy as np
from scipy.optimize import linear_sum_assignment

from xray_detector.cameras.camera import OCCUPANT_CAMERAS, CameraCapture, CameraRig
from xray_detector.cameras.occupancy import HeadRays, closest_point
from xray_detector.cameras.person_detection import PersonDetection, SimulatedPersonDetector
from xray_detector.data.storage import SampleStore
from xray_detector.scene.assets.fleet import build_vehicle, model_from_id
from xray_detector.scene.labels import PERSON_CLASSES, DetectionClass
from xray_detector.volumetric.evaluation import PassageResult
from xray_detector.volumetric.objective import Detections

UNMATCHED_GAP: Final = 1e6
TRIANGULATED: Final = "3-D head"
"""Credit of a head that two cameras' lines of sight place in 3-D."""


@dataclass(frozen=True)
class FusionSettings:
    person_score: float = 0.3
    """X-ray person detections at or above this score take part."""
    head_share: float = 0.45
    """Upper share of a person's box that holds the head."""
    head_margin_m: float = 0.12
    """Tolerance around the head region (posture change between scan and stop, camera error)."""
    max_triangulation_gap_m: float = 0.20
    window_margin_m: float = 0.05
    """A head counts as visible to the cameras when its top is this far above the window (belt) line."""


@dataclass(frozen=True)
class SightLine:
    camera: str
    origin: np.ndarray
    direction: np.ndarray


@dataclass
class FusedPerson:
    center_m: np.ndarray
    size_m: np.ndarray
    label: DetectionClass
    score: float
    expected_visible: bool
    seen_by: list[str] = field(default_factory=list)
    """What saw the person: camera names, and TRIANGULATED for a 3-D head (each listed once)."""

    @property
    def unseen(self) -> bool:
        return self.expected_visible and not self.seen_by

    @property
    def hidden(self) -> bool:
        return self.label == DetectionClass.HIDDEN_PERSON or self.unseen


@dataclass
class OccupancyFusionReport:
    persons: list[FusedPerson]
    heads: list[np.ndarray]
    unexplained_heads: int

    @property
    def hidden_persons(self) -> int:
        return sum(p.hidden for p in self.persons)

    @property
    def alarm(self) -> bool:
        return self.hidden_persons > 0


@cache
def _cabin(model_id: str) -> tuple[float, float, float]:
    """(belt height, first and last seat x) of a model: where the cameras can see heads."""
    vehicle = build_vehicle(model_from_id(model_id))
    xs = [s.h_point[0] for s in vehicle.seats]
    return vehicle.model.belt_height, min(xs), max(xs)


class CameraHeads:
    """Lines of sight of camera detections and the 3-D heads where lines of two cameras meet."""

    def __init__(self, rig: CameraRig, max_gap_m: float) -> None:
        self.rays, self.max_gap_m = HeadRays(rig), max_gap_m

    def sight_lines(self, detections: list[PersonDetection], capture: CameraCapture) -> list[SightLine]:
        lines = []

        for detection in detections:
            origin, direction = self.rays.ray(
                detection, pose=capture.measured_pose, vehicle_length_m=capture.vehicle_length_m
            )
            lines.append(SightLine(camera=detection.camera.value, origin=origin, direction=direction))

        return lines

    def triangulate(self, lines: list[SightLine]) -> list[np.ndarray]:
        """Heads from pairs of lines of different cameras, matched one-to-one per camera pair (no ghost points
        from the lines of two different people)."""
        cameras = sorted({line.camera for line in lines})
        heads = []

        for a_index, a in enumerate(cameras):
            for b in cameras[a_index + 1 :]:
                first = [line for line in lines if line.camera == a]
                second = [line for line in lines if line.camera == b]
                solutions = [
                    [closest_point(p.origin, d1=p.direction, o2=q.origin, d2=q.direction) for q in second]
                    for p in first
                ]
                gaps = np.array([[gap for _, gap in row] for row in solutions]).reshape(len(first), len(second))

                if gaps.size == 0:
                    continue

                rows, cols = linear_sum_assignment(np.where(np.isfinite(gaps), gaps, UNMATCHED_GAP))
                heads += [solutions[r][c][0] for r, c in zip(rows, cols) if gaps[r, c] <= self.max_gap_m]

        return heads


class OccupancyFusion:
    def __init__(self, rig: CameraRig, settings: FusionSettings = FusionSettings()) -> None:
        self.settings = settings
        self.heads = CameraHeads(rig, max_gap_m=settings.max_triangulation_gap_m)

    def fuse(
        self, xray: Detections, camera_detections: list[PersonDetection], capture: CameraCapture, model_id: str
    ) -> OccupancyFusionReport:
        s = self.settings
        lines = self.heads.sight_lines(camera_detections, capture=capture)
        heads = self.heads.triangulate(lines)
        belt, first_seat, last_seat = _cabin(model_id)
        persons, regions = [], []

        for center, size, label, score in zip(xray.centers_m, xray.sizes_m, xray.labels, xray.scores):
            if DetectionClass(int(label)) not in PERSON_CLASSES or score < s.person_score:
                continue

            top = center[2] + 0.5 * size[2]
            in_cabin = first_seat - 1.0 <= center[0] <= last_seat + 1.0
            persons.append(
                FusedPerson(
                    center_m=center,
                    size_m=size,
                    label=DetectionClass(int(label)),
                    score=float(score),
                    expected_visible=bool(in_cabin and top >= belt + s.window_margin_m),
                )
            )
            regions.append(self._head_region(center, size))

        explained = _credit_heads(heads, persons=persons, regions=regions)
        _credit_sight_lines(lines, persons=persons, regions=regions)
        return OccupancyFusionReport(persons=persons, heads=heads, unexplained_heads=len(heads) - explained)

    def _head_region(self, center: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = self.settings
        low, high = center - 0.5 * size, center + 0.5 * size
        low = np.array([low[0], low[1], high[2] - s.head_share * size[2]])
        return low - s.head_margin_m, high + s.head_margin_m


def _credit(person: FusedPerson, source: str) -> None:
    if source not in person.seen_by:
        person.seen_by.append(source)


def _credit_heads(heads: list[np.ndarray], persons: list[FusedPerson], regions: list[tuple]) -> int:
    """Credit each 3-D head to the person whose head region holds it (the nearest region centre); return how
    many heads were explained."""
    explained = 0

    for head in heads:
        holders = [n for n, (low, high) in enumerate(regions) if np.all(head >= low) and np.all(head <= high)]

        if holders:
            nearest = min(holders, key=lambda n: np.linalg.norm(head - 0.5 * (regions[n][0] + regions[n][1])))
            _credit(persons[nearest], source=TRIANGULATED)
            explained += 1

    return explained


def _credit_sight_lines(lines: list[SightLine], persons: list[FusedPerson], regions: list[tuple]) -> None:
    """Credit each line of sight to the first person it enters: a camera does not see a person hidden behind
    the one it sees."""

    for line in lines:
        entries = [
            (d, n)
            for n, (low, high) in enumerate(regions)
            if (d := entry_distance(line, low=low, high=high)) is not None
        ]

        if entries:
            _credit(persons[min(entries)[1]], source=line.camera)


def entry_distance(line: SightLine, low: np.ndarray, high: np.ndarray) -> float | None:
    """Distance along the line of sight to where it enters the box (slab test), None if it misses."""

    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = (low - line.origin) / line.direction
        t1 = (high - line.origin) / line.direction

    near = max(float(np.nanmax(np.minimum(t0, t1))), 0.0)
    far = float(np.nanmin(np.maximum(t0, t1)))
    return near if far >= near else None


RULES: Final = ("xray_class", "cameras", "combined")
"""Hidden-person alarm rules: the X-ray classes a person as concealed; the cameras do not see a person they
should; either."""


def evaluate_occupancy(
    results: list[PassageResult], store: SampleStore, settings: FusionSettings = FusionSettings(), seed: int = 0
) -> dict:
    """Passage-level hidden-person alarms on stored passages with camera frames.

    Camera detections come from the simulated person detector (the pretrained detector is for real frames).
    """
    fusion = OccupancyFusion(CameraRig(), settings=settings)
    flags: dict[str, list[bool]] = {rule: [] for rule in RULES}
    truth, unexplained = [], 0

    for result in results:
        sample = store.read(result.sample_id)
        detector = SimulatedPersonDetector(np.random.default_rng([seed, result.sample_id]))
        detections = [
            d
            for position, frame in sample.cameras.frames.items()
            if position in OCCUPANT_CAMERAS
            for d in detector.detect(frame)
        ]
        report = fusion.fuse(
            result.detections, detections, capture=sample.cameras, model_id=sample.metadata.vehicle_model_id
        )
        truth.append(any(o.label == DetectionClass.HIDDEN_PERSON for o in sample.objects))
        flags["xray_class"].append(any(p.label == DetectionClass.HIDDEN_PERSON for p in report.persons))
        flags["cameras"].append(any(p.unseen for p in report.persons))
        flags["combined"].append(report.alarm)
        unexplained += report.unexplained_heads

    positive = np.array(truth, dtype=bool)
    summary = {
        "person_score": settings.person_score,
        "positives": int(positive.sum()),
        "negatives": int((~positive).sum()),
    }

    for rule, values in flags.items():
        alarm = np.array(values, dtype=bool)
        summary[rule] = {
            "pd": float(alarm[positive].mean()) if positive.any() else float("nan"),
            "false_alarm_rate": float(alarm[~positive].mean()) if (~positive).any() else float("nan"),
        }

    summary["unexplained_camera_heads_per_passage"] = unexplained / max(len(results), 1)
    return summary
