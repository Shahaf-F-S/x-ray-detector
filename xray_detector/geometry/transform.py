"""Rigid transforms (rotation + translation) in 3-D."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]

_PARALLEL_TOLERANCE = 1e-9


def as_vector(values: ArrayLike) -> Vector:
    """Convert to a float64 3-vector."""
    vector = np.asarray(values, dtype=np.float64).reshape(3)
    return vector


def rotation_from_euler(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> Matrix:
    """Intrinsic z-y-x rotation: yaw about z, then pitch about the new y, then roll about the new x [rad]."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def rotation_z_to(direction: ArrayLike) -> Matrix:
    """Rotation whose third column (local +z) points along `direction` (Rodrigues formula)."""
    target = as_vector(direction)
    target = target / np.linalg.norm(target)
    z_axis = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z_axis, target)
    sin_angle = np.linalg.norm(axis)
    cos_angle = float(np.dot(z_axis, target))

    if sin_angle < _PARALLEL_TOLERANCE:
        return np.eye(3) if cos_angle > 0 else np.diag([1.0, -1.0, -1.0])

    k = axis / sin_angle
    skew = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + sin_angle * skew + (1.0 - cos_angle) * skew @ skew


@dataclass(frozen=True)
class Pose:
    """Maps points from a child (local) frame into its parent frame: p_parent = R p_local + t."""

    rotation: Matrix = field(default_factory=lambda: np.eye(3))
    translation: Vector = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def from_euler(
        cls, translation: ArrayLike = (0.0, 0.0, 0.0), yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0
    ) -> Pose:
        return cls(rotation_from_euler(yaw, pitch=pitch, roll=roll), as_vector(translation))

    def compose(self, inner: Pose) -> Pose:
        """Pose of `inner`'s child frame expressed in this pose's parent frame (self after inner)."""
        return Pose(self.rotation @ inner.rotation, self.rotation @ inner.translation + self.translation)

    def apply(self, points: ArrayLike) -> NDArray[np.float64]:
        """Transform points of shape (..., 3)."""
        return np.asarray(points, dtype=np.float64) @ self.rotation.T + self.translation

    def apply_direction(self, directions: ArrayLike) -> NDArray[np.float64]:
        """Rotate direction vectors of shape (..., 3) (no translation)."""
        return np.asarray(directions, dtype=np.float64) @ self.rotation.T

    def inverse(self) -> Pose:
        return Pose(self.rotation.T, -self.rotation.T @ self.translation)
