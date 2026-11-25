"""Reconcile visible occupants (cameras) with persons found in the X-ray scan.

1. Cameras: every person detection defines a 3-D ray through the head position in its box. Head rays
   of the front camera and a side camera are triangulated; the 3-D head is assigned to the nearest
   seat of the identified vehicle model. Single-view detections fall back to the seats that camera
   can resolve. The result is the set of visible occupants with their seats.
2. Scan: person boxes (OCCUPANT or HIDDEN_PERSON) from the top transmission view are mapped to
   vehicle-frame (x, y) through the column grid and the fan geometry at a reference height.
3. The two sets are matched by distance (Hungarian with a gate). Scan persons without a visible
   counterpart are reported with their location as suspected hidden persons.
"""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy.optimize import linear_sum_assignment

from xray_detector.cameras.camera import OCCUPANT_CAMERAS, CameraPosition, CameraRig, StopPose
from xray_detector.cameras.person_detection import PersonDetection
from xray_detector.data.sample import ViewImage
from xray_detector.scanner.geometry import FanGeometry, row_to_lane_position
from xray_detector.scene.assets.vehicles import Seat, SeatPosition
from xray_detector.scene.labels import PERSON_CLASSES, DetectionClass

HEAD_FROM_HIP_M = np.array([-0.17, 0.0, 0.66])
"""Head centre of a seated adult relative to the seat hip point (reclined backrest)."""
HEAD_IN_BOX = 0.12
"""Head centre lies this fraction of the box height below the top edge of a person box."""
MAX_RAY_DISTANCE_M = 0.22
"""A detection supports a seat when its head ray passes this close to the seat's head point."""
MAX_TRIANGULATION_GAP_M = 0.20
"""Two head rays from different cameras belong to the same person if they pass this close to each other."""
SCAN_REFERENCE_HEIGHT_M = 0.85
"""Height at which top-view person boxes are back-projected (mid-torso of a seated adult)."""
MATCH_DISTANCE_M = 0.50


class PersonSource(Enum):
    CAMERA = "camera"
    SCAN = "scan"


@dataclass(frozen=True)
class LocatedPerson:
    x_m: float
    y_m: float
    source: PersonSource
    score: float
    label: DetectionClass | None = None
    seat: SeatPosition | None = None
    cameras: frozenset[CameraPosition] = frozenset()

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x_m, self.y_m])


@dataclass
class OccupancyReport:
    visible_count: int
    """Visible occupants located by the cameras."""
    scan_person_count: int
    matched: list[tuple[LocatedPerson, LocatedPerson, float]] = field(default_factory=list)
    """(camera person, scan person, distance [m])."""
    unexplained_in_scan: list[LocatedPerson] = field(default_factory=list)
    """Bodies in the scan without a visible counterpart: suspected hidden persons, with location."""
    unseen_by_scan: list[LocatedPerson] = field(default_factory=list)
    unexplained_camera_detections: int = 0
    """Camera detections not attributable to a seat (usually false alarms); shown to the officer, not counted."""

    @property
    def excess_persons(self) -> int:
        return max(0, self.scan_person_count - self.visible_count)

    @property
    def alarm(self) -> bool:
        return bool(self.unexplained_in_scan) or self.excess_persons > 0


class CameraOccupantLocator:
    """Turns per-camera person detections into visible occupants with vehicle-frame positions.

    The front camera and the side cameras look at roughly right angles, so pairing a front-camera
    head ray with a side-camera head ray triangulates the head in 3-D (resolving the front camera's
    front/rear and the side cameras' left/right ambiguity). Detections seen by one camera only fall back
    to the seats that camera can resolve: the front row for the front camera, the near-side rear seats
    for a side camera. Unexplained single-view detections are reported, not counted (mostly false alarms).
    """

    def __init__(
        self,
        rig: CameraRig,
        max_ray_distance_m: float = MAX_RAY_DISTANCE_M,
        max_triangulation_gap_m: float = MAX_TRIANGULATION_GAP_M,
    ) -> None:
        self.rig, self.max_ray_distance_m = rig, max_ray_distance_m
        self.max_triangulation_gap_m = max_triangulation_gap_m

    def head_ray(
        self, detection: PersonDetection, pose: StopPose, vehicle_length_m: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vehicle-frame origin and unit direction of the ray through the detection's head position."""
        x0, y0, x1, y1 = detection.box
        camera = self.rig.cameras[detection.camera]
        head = detection.head or (0.5 * (x0 + x1), y0 + HEAD_IN_BOX * (y1 - y0))
        origin_stop, direction = camera.ray_through(np.asarray(head))
        return pose.stop_to_vehicle(origin_stop, vehicle_length_m), direction

    @staticmethod
    def _single_view_resolves(camera: CameraPosition, seat: Seat) -> bool:
        """Seats a single camera can tell apart from the seats hidden behind them along its line of sight."""

        if camera == CameraPosition.FRONT:
            return seat.row == 1

        side = "left" if camera == CameraPosition.LEFT else "right"
        return seat.row > 1 and (seat.position.value.endswith(side) or seat.position.value.endswith("center"))

    def locate(
        self, detections: list[PersonDetection], seats: list[Seat], pose: StopPose, vehicle_length_m: float
    ) -> tuple[list[LocatedPerson], int]:
        """Visible occupants (one per occupied seat) and the number of unexplained detections."""
        detections = [d for d in detections if d.camera in OCCUPANT_CAMERAS]

        if not detections or not seats:
            return [], len(detections)

        rays = [self.head_ray(d, pose=pose, vehicle_length_m=vehicle_length_m) for d in detections]
        heads = np.array([s.h_point + HEAD_FROM_HIP_M for s in seats])
        seat_votes: dict[int, tuple[set[CameraPosition], float]] = {}
        explained: set[int] = set()

        for i, j, head in self._triangulated_heads(detections, rays):
            seat = int(np.argmin(np.linalg.norm(heads - head, axis=1)))

            if np.linalg.norm(heads[seat] - head) <= 2 * self.max_ray_distance_m:
                self._vote(seat_votes, seat, detections[i], detections[j])
                explained |= {i, j}

        for i, detection in enumerate(detections):
            if i in explained:
                continue

            distance = _ray_point_distance(*rays[i], heads)
            candidates = [k for k in np.argsort(distance) if distance[k] <= self.max_ray_distance_m]
            resolvable = [k for k in candidates if self._single_view_resolves(detection.camera, seats[k])]
            driver = next((k for k in candidates if seats[k].is_driver), None)

            if candidates and resolvable and resolvable[0] == candidates[0]:
                self._vote(seat_votes, int(resolvable[0]), detection)
                explained.add(i)

            elif driver is not None and driver not in seat_votes:  # A moving vehicle always has a driver.
                self._vote(seat_votes, int(driver), detection)
                explained.add(i)

            elif candidates and any(k in seat_votes for k in candidates):
                explained.add(i)  # Same person, already placed by a better view.

        located = [
            LocatedPerson(
                x_m=float(seats[k].h_point[0]),
                y_m=float(seats[k].h_point[1]),
                source=PersonSource.CAMERA,
                score=score,
                seat=seats[k].position,
                cameras=frozenset(cameras),
            )
            for k, (cameras, score) in seat_votes.items()
        ]
        return located, len(detections) - len(explained)

    def _triangulated_heads(
        self, detections: list[PersonDetection], rays: list[tuple[np.ndarray, np.ndarray]]
    ) -> list[tuple[int, int, np.ndarray]]:
        """3-D heads from front-camera / side-camera detection pairs whose rays nearly intersect.

        Pairs are matched one-to-one per side camera (Hungarian on the ray gap), which suppresses
        'ghost' intersections between the rays of two different people.
        """
        front = [i for i, d in enumerate(detections) if d.camera == CameraPosition.FRONT]
        heads = []

        for side in (CameraPosition.LEFT, CameraPosition.RIGHT):
            others = [j for j, d in enumerate(detections) if d.camera == side]

            if not front or not others:
                continue

            solutions = [[_closest_point(*rays[i], *rays[j]) for j in others] for i in front]
            gaps = np.array([[gap for _, gap in row] for row in solutions])
            rows, cols = linear_sum_assignment(np.where(np.isfinite(gaps), gaps, 1e6))

            for r, c in zip(rows, cols):
                if gaps[r, c] <= self.max_triangulation_gap_m:
                    heads.append((front[r], others[c], solutions[r][c][0]))

        return heads

    @staticmethod
    def _vote(votes: dict[int, tuple[set[CameraPosition], float]], seat: int, *supporting: PersonDetection) -> None:
        cameras, score = votes.get(seat, (set(), 0.0))
        votes[seat] = (cameras | {d.camera for d in supporting}, max([score] + [d.score for d in supporting]))


def _closest_point(o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Mid-point of the shortest segment between two rays and its length (None for near-parallel rays)."""
    w = o1 - o2
    b, d, e = d1 @ d2, d1 @ w, d2 @ w
    denominator = 1.0 - b * b

    if denominator < 1e-6:
        return None, float("inf")

    s, t = (b * e - d) / denominator, (e - b * d) / denominator

    if s <= 0 or t <= 0:
        return None, float("inf")

    p1, p2 = o1 + s * d1, o2 + t * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))


def _ray_point_distance(origin: np.ndarray, direction: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Perpendicular distance of points (N, 3) from a ray (only points in front of the origin count)."""
    offset = points - origin
    along = offset @ direction
    perpendicular = offset - along[:, None] * direction
    return np.where(along > 0, np.linalg.norm(perpendicular, axis=1), np.inf)


class ScanPersonLocator:
    """Maps person boxes of a top view to vehicle-frame positions."""

    def __init__(self, fan: FanGeometry, reference_height_m: float = SCAN_REFERENCE_HEIGHT_M) -> None:
        self.fan, self.reference_height_m = fan, reference_height_m

    def locate(
        self,
        boxes: np.ndarray,
        labels: np.ndarray,
        scores: np.ndarray,
        image: ViewImage,
        measured_lateral_offset_m: float,
    ) -> list[LocatedPerson]:
        people = []

        for box, label, score in zip(boxes, labels, scores):
            label = DetectionClass(int(label))

            if label not in PERSON_CLASSES:
                continue

            column = 0.5 * (box[0] + box[2]) - 0.5
            row = 0.5 * (box[1] + box[3])
            x = image.column_origin_m + column * image.column_pitch_m
            lane_y = float(row_to_lane_position(self.fan, row=row, reference=self.reference_height_m, top_view=True))
            people.append(
                LocatedPerson(
                    x_m=float(x),
                    y_m=lane_y - measured_lateral_offset_m,
                    source=PersonSource.SCAN,
                    score=float(score),
                    label=label,
                )
            )

        return people


class OccupancyReconciler:
    def __init__(self, match_distance_m: float = MATCH_DISTANCE_M) -> None:
        self.match_distance_m = match_distance_m

    def reconcile(
        self, visible: list[LocatedPerson], scanned: list[LocatedPerson], unexplained_camera_detections: int = 0
    ) -> OccupancyReport:
        report = OccupancyReport(
            len(visible), len(scanned), unexplained_camera_detections=unexplained_camera_detections
        )

        if visible and scanned:
            distance = np.linalg.norm(
                np.array([v.position for v in visible])[:, None] - np.array([s.position for s in scanned])[None],
                axis=-1,
            )
            rows, cols = linear_sum_assignment(distance)
            pairs = [(r, c) for r, c in zip(rows, cols) if distance[r, c] <= self.match_distance_m]

        else:
            distance, pairs = np.zeros((len(visible), len(scanned))), []

        matched_visible = {r for r, _ in pairs}
        matched_scan = {c for _, c in pairs}
        report.matched = [(visible[r], scanned[c], float(distance[r, c])) for r, c in pairs]
        report.unexplained_in_scan = [s for i, s in enumerate(scanned) if i not in matched_scan]
        report.unseen_by_scan = [v for i, v in enumerate(visible) if i not in matched_visible]
        return report
