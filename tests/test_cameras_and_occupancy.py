import numpy as np
import pytest

from xray_detector.cameras.camera import CameraPosition, CameraRig, PinholeCamera, StopPose
from xray_detector.cameras.occupancy import (
    HEAD_FROM_HIP_M,
    CameraOccupantLocator,
    LocatedPerson,
    OccupancyReconciler,
    PersonSource,
)
from xray_detector.cameras.person_detection import PersonDetection
from xray_detector.scene.assets.vehicles import SeatPosition, VehicleType, build_vehicle, sample_vehicle_model
from xray_detector.scene.labels import DetectionClass

POSE = StopPose(front_x_m=-0.3, lateral_offset_m=0.05)


@pytest.fixture(scope="module")
def rig(cpu) -> CameraRig:
    return CameraRig(device=cpu)


@pytest.fixture(scope="module")
def vehicle():
    return build_vehicle(sample_vehicle_model(VehicleType.SEDAN, 2))


def test_projection_and_back_projection_agree(rig):
    camera: PinholeCamera = rig.cameras[CameraPosition.FRONT]
    point = np.array([[-2.5, 0.3, 1.1]])
    pixel, depth = camera.project(point)
    origin, direction = camera.ray_through(pixel[0])
    assert np.allclose(origin + direction * np.linalg.norm(point[0] - origin), point[0], atol=1e-6)
    assert depth[0] > 0


def _perfect_detections(rig, vehicle, occupied: list[SeatPosition]) -> list[PersonDetection]:
    """Head-centred boxes of the occupied seats in every camera that sees them."""
    detections = []

    for position, camera in rig.cameras.items():
        for seat in vehicle.seats:
            if seat.position not in occupied:
                continue

            head = POSE.vehicle_to_stop((seat.h_point + HEAD_FROM_HIP_M)[None], vehicle.model.length)
            (u, v), depth = camera.project(head)[0][0], camera.project(head)[1][0]

            if depth <= 0:
                continue

            half = 0.25 * camera.focal_px / depth  # +-0.25 m box around the head
            box_height = 2 * half
            detections.append(
                PersonDetection(
                    camera=position, box=(u - half, v - 0.12 * box_height, u + half, v + 0.88 * box_height), score=0.9
                )
            )

    return detections


@pytest.mark.parametrize(
    "occupied",
    [
        [SeatPosition.FRONT_LEFT],
        [SeatPosition.FRONT_LEFT, SeatPosition.REAR_RIGHT],
        [SeatPosition.FRONT_LEFT, SeatPosition.FRONT_RIGHT, SeatPosition.REAR_LEFT],
    ],
)
def test_camera_locator_recovers_occupied_seats(rig, vehicle, occupied):
    located, unexplained = CameraOccupantLocator(rig).locate(
        _perfect_detections(rig, vehicle=vehicle, occupied=occupied), vehicle.seats, POSE, vehicle.model.length
    )
    assert {p.seat for p in located} == set(occupied)
    assert unexplained == 0


def test_reconciler_flags_bodies_without_a_visible_counterpart():
    visible = [LocatedPerson(x_m=2.4, y_m=0.37, source=PersonSource.CAMERA, score=0.9, seat=SeatPosition.FRONT_LEFT)]
    scanned = [
        LocatedPerson(x_m=2.5, y_m=0.40, source=PersonSource.SCAN, score=0.8, label=DetectionClass.OCCUPANT),
        LocatedPerson(x_m=0.6, y_m=-0.1, source=PersonSource.SCAN, score=0.7, label=DetectionClass.OCCUPANT),
    ]
    report = OccupancyReconciler().reconcile(visible, scanned)
    assert report.visible_count == 1 and report.scan_person_count == 2
    assert report.excess_persons == 1 and report.alarm
    assert len(report.matched) == 1 and report.unexplained_in_scan[0].x_m == pytest.approx(0.6)


def test_reconciler_is_quiet_when_counts_and_positions_agree():
    visible = [LocatedPerson(x_m=2.4, y_m=0.37, source=PersonSource.CAMERA, score=0.9)]
    scanned = [LocatedPerson(x_m=2.3, y_m=0.33, source=PersonSource.SCAN, score=0.8, label=DetectionClass.OCCUPANT)]
    assert not OccupancyReconciler().reconcile(visible, scanned).alarm


def test_rendered_frame_sees_the_driver_through_the_glass(rig, rng):
    from xray_detector.scene.randomizer import SceneRandomizer

    scene = SceneRandomizer().sample(np.random.default_rng(5))
    capture = rig.capture(scene, rng)
    driver = next(i for i, o in scene.labeled() if o.label == DetectionClass.OCCUPANT)
    front = capture.frames[CameraPosition.FRONT]
    assert front.image.shape == (300, 480)
    assert front.persons[driver].box is not None and front.persons[driver].visible_pixels > 50
