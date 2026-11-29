import numpy as np
import pytest

from xray_detector.cameras.camera import CameraPosition, CameraRig, PinholeCamera, StopPose
from xray_detector.cameras.occupancy import HeadRays, closest_point
from xray_detector.cameras.person_detection import PersonDetection
from xray_detector.scene.labels import DetectionClass
from xray_detector.scene.randomizer import SceneRandomizer

POSE = StopPose(front_x_m=-0.3, lateral_offset_m=0.05)


@pytest.fixture(scope="module")
def rig(cpu) -> CameraRig:
    return CameraRig(device=cpu)


def test_projection_and_back_projection_agree(rig):
    camera: PinholeCamera = rig.cameras[CameraPosition.FRONT]
    point = np.array([[-2.5, 0.3, 1.1]])
    pixel, depth = camera.project(point)
    origin, direction = camera.ray_through(pixel[0])
    assert np.allclose(origin + direction * np.linalg.norm(point[0] - origin), point[0], atol=1e-6)
    assert depth[0] > 0


HEAD_M = np.array([2.6, 0.38, 1.12])
"""A driver's head in the vehicle frame (x from the rear bumper)."""
LENGTH_M = 4.6
HEAD_STOP_M = HEAD_M + np.array([POSE.front_x_m - LENGTH_M, POSE.lateral_offset_m, 0.0])
"""The same head in the stop-line frame (inverse of `StopPose.stop_to_vehicle`)."""


def test_stop_to_vehicle_maps_the_stop_frame_head_back():
    assert np.allclose(POSE.stop_to_vehicle(HEAD_STOP_M[None], LENGTH_M)[0], HEAD_M)


def _head_detection(rig, position: CameraPosition) -> PersonDetection:
    """A box around the projection of HEAD_M, with its head keypoint."""
    camera = rig.cameras[position]
    pixel, depth = camera.project(HEAD_STOP_M[None])
    (u, v), half = pixel[0], 0.25 * camera.focal_px / depth[0]
    return PersonDetection(camera=position, box=(u - half, v - half, u + half, v + 3 * half), score=0.9, head=(u, v))


def test_head_rays_pass_through_the_head_and_two_of_them_meet_there(rig):
    rays = HeadRays(rig)
    front = rays.ray(_head_detection(rig, CameraPosition.FRONT), pose=POSE, vehicle_length_m=LENGTH_M)
    left = rays.ray(_head_detection(rig, CameraPosition.LEFT), pose=POSE, vehicle_length_m=LENGTH_M)

    for origin, direction in (front, left):
        offset = HEAD_M - origin
        assert np.linalg.norm(offset - (offset @ direction) * direction) < 1e-6

    head, gap = closest_point(*front, *left)
    assert gap < 1e-6 and np.allclose(head, HEAD_M, atol=1e-6)
    assert closest_point(*front, front[0], front[1])[0] is None  # Parallel rays do not meet.


def test_rendered_frame_sees_the_driver_through_the_glass(rig, rng):
    scene = SceneRandomizer().sample(np.random.default_rng(5))
    capture = rig.capture(scene, rng)
    driver = next(i for i, o in scene.labeled() if o.label == DetectionClass.OCCUPANT)
    front = capture.frames[CameraPosition.FRONT]
    assert front.image.shape == (300, 480)
    assert front.persons[driver].box is not None and front.persons[driver].visible_pixels > 50
