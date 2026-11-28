"""Lines of sight of the people the stop cameras see.

A camera's person detection becomes a ray in the vehicle frame, from the camera through the detected head (its
head keypoints, or a point near the top of the person box), placed with the measured stop pose. Rays of two
cameras that nearly meet give a 3-D head (`closest_point`). The occupancy fusion (`volumetric.occupancy`) checks
these heads and rays against the persons the X-ray found in 3-D.
"""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.cameras.camera import CameraRig, StopPose
from xray_detector.cameras.person_detection import PersonDetection

HEAD_IN_BOX: Final = 0.12
"""Without head keypoints, the head centre lies this fraction of the box height below the box's top edge."""
PARALLEL_LIMIT: Final = 1e-6
"""Rays whose directions are this close to parallel do not meet."""


class HeadRays:
    """Rays from the stop cameras through detected heads, in the vehicle frame."""

    def __init__(self, rig: CameraRig) -> None:
        self.rig = rig

    def ray(self, detection: PersonDetection, pose: StopPose, vehicle_length_m: float) -> tuple[NDArray, NDArray]:
        """Vehicle-frame origin and unit direction of the ray through the detection's head."""
        x0, y0, x1, y1 = detection.box
        camera = self.rig.cameras[detection.camera]
        head = detection.head or (0.5 * (x0 + x1), y0 + HEAD_IN_BOX * (y1 - y0))
        origin_stop, direction = camera.ray_through(np.asarray(head))
        return pose.stop_to_vehicle(origin_stop, vehicle_length_m), direction


def closest_point(o1: NDArray, d1: NDArray, o2: NDArray, d2: NDArray) -> tuple[NDArray | None, float]:
    """Mid-point of the shortest segment between two rays and its length (None for near-parallel rays or rays
    that meet behind a camera)."""
    w = o1 - o2
    b, d, e = d1 @ d2, d1 @ w, d2 @ w
    denominator = 1.0 - b * b

    if denominator < PARALLEL_LIMIT:
        return None, float("inf")

    s, t = (b * e - d) / denominator, (e - b * d) / denominator

    if s <= 0 or t <= 0:
        return None, float("inf")

    p1, p2 = o1 + s * d1, o2 + t * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))
