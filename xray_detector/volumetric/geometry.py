"""Voxel grid of the vehicle frame and its projection into every view.

Vehicle frame: x along the vehicle from its rear, y to its left, z up from the road. A view's image column
follows x through the column grid; its row is where the ray from the view's source through the point
(lane coordinates: y + lateral offset, z) meets the view's sample path (detector array or backscatter
reference line). Points are given to `grid_sample` as normalised (column, row) coordinates.
"""

from dataclasses import dataclass, field
from functools import cached_property
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.geometry import rotation_from_euler
from xray_detector.scanner.geometry import FanGeometry

OUTSIDE: Final = -2.0
"""Normalised coordinate of points that do not project into a view (sampled as zero)."""


@dataclass(frozen=True)
class VolumeSpec:
    """Axis-aligned voxel grid in the vehicle frame; it holds every simulated vehicle with its contents."""

    minimum_m: tuple[float, float, float] = (-0.30, -1.10, -0.10)
    maximum_m: tuple[float, float, float] = (6.10, 1.10, 2.20)
    voxel_m: float = 0.05

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(round((hi - lo) / self.voxel_m)) for lo, hi in zip(self.minimum_m, self.maximum_m))

    @cached_property
    def centers(self) -> NDArray[np.float32]:
        """(nx * ny * nz, 3) voxel centres, x slowest."""
        axes = [lo + (np.arange(n) + 0.5) * self.voxel_m for lo, n in zip(self.minimum_m, self.shape)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        return grid.reshape(-1, 3).astype(np.float32)

    def to_voxels(self, points_m: NDArray) -> NDArray:
        """Vehicle-frame points -> continuous voxel coordinates (voxel i spans [i, i + 1))."""
        return (np.asarray(points_m) - np.asarray(self.minimum_m)) / self.voxel_m

    def to_metres(self, voxels: NDArray) -> NDArray:
        return np.asarray(voxels) * self.voxel_m + np.asarray(self.minimum_m)


@dataclass(frozen=True)
class GridTransform:
    """Where the canonical grid samples the vehicle: p = R (s q) + t about the grid centre.

    Identity for evaluation; a small random rotation, scale and shift for training, which moves the vehicle
    inside the grid consistently in every view (the images are untouched, so the views stay consistent).
    """

    rotation: NDArray = field(default_factory=lambda: np.eye(3))
    scale: float = 1.0
    shift_m: NDArray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def random(
        cls, rng: np.random.Generator, rotation_deg: tuple[float, float, float], scale: float, shift_m: tuple
    ) -> GridTransform:
        yaw, pitch, roll = (np.deg2rad(rng.uniform(-a, a)) for a in rotation_deg)
        return cls(
            rotation=rotation_from_euler(yaw=yaw, pitch=pitch, roll=roll),
            scale=float(1.0 + rng.uniform(-scale, scale)),
            shift_m=np.array([rng.uniform(-s, s) for s in shift_m]),
        )

    def sample_points(self, canonical: NDArray, center: NDArray) -> NDArray:
        """Vehicle-frame positions sampled by canonical grid points."""
        return ((canonical - center) * self.scale) @ self.rotation.T + center + self.shift_m

    def canonical(self, points: NDArray, center: NDArray) -> NDArray:
        """Inverse: where vehicle-frame points (labels) appear in the canonical grid."""
        return ((np.asarray(points) - center - self.shift_m) @ self.rotation) / self.scale + center


def fractional_rows(fan: FanGeometry, points_yz: NDArray) -> NDArray[np.float64]:
    """Image row (pixel units, NaN where none) where the ray from the source through each lane point meets the
    view's sample path. Row r is the sample at arc length (r + 0.5) * pitch along the path."""
    source = np.asarray(fan.source_yz, dtype=np.float64)
    directions = np.asarray(points_yz, dtype=np.float64) - source
    vertices = np.asarray(fan.path_yz, dtype=np.float64)
    arcs = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))])
    rows = np.full(len(directions), np.nan)
    nearest = np.full(len(directions), np.inf)

    for k in range(len(vertices) - 1):
        start, edge = vertices[k], vertices[k + 1] - vertices[k]
        offset = start - source
        determinant = directions[:, 1] * edge[0] - directions[:, 0] * edge[1]

        with np.errstate(divide="ignore", invalid="ignore"):
            t = (offset[1] * edge[0] - offset[0] * edge[1]) / determinant
            s = (offset[1] * directions[:, 0] - offset[0] * directions[:, 1]) / determinant

        hit = (np.abs(determinant) > 1e-12) & (t > 0) & (s >= 0) & (s <= 1) & (t < nearest)
        rows[hit] = (arcs[k] + s[hit] * np.linalg.norm(edge)) / fan.pitch_m - 0.5
        nearest[hit] = t[hit]

    return rows


@dataclass(frozen=True)
class ViewProjection:
    """Geometry of one view of one passage."""

    fan: FanGeometry
    column_origin_m: float
    column_pitch_m: float
    shape: tuple[int, int]
    """(rows, columns) of the image."""
    lateral_offset_m: float

    def pixel_box(self, points: NDArray) -> tuple[float, float, float, float] | None:
        """(x_min, y_min, x_max, y_max) pixel-edge box of vehicle-frame points (a 3-D box's corners) in this view,
        clipped to the image; None when no point projects into it."""
        n_rows, n_columns = self.shape
        columns = (points[:, 0] - self.column_origin_m) / self.column_pitch_m + 0.5
        rows = fractional_rows(self.fan, np.column_stack([points[:, 1] + self.lateral_offset_m, points[:, 2]])) + 0.5
        seen = np.isfinite(rows)

        if not np.any(seen):
            return None

        x = np.clip(columns[seen], 0.0, n_columns)
        y = np.clip(rows[seen], 0.0, n_rows)

        if x.max() <= x.min() or y.max() <= y.min():
            return None

        return float(x.min()), float(y.min()), float(x.max()), float(y.max())

    def normalised(self, points: NDArray) -> NDArray[np.float32]:
        """(N, 2) grid_sample coordinates (column, row) of vehicle-frame points; OUTSIDE where they miss."""
        n_rows, n_columns = self.shape
        columns = (points[:, 0] - self.column_origin_m) / self.column_pitch_m
        lane = np.column_stack([points[:, 1] + self.lateral_offset_m, points[:, 2]])
        rows = fractional_rows(self.fan, lane)
        u = (2.0 * columns + 1.0) / n_columns - 1.0
        v = (2.0 * rows + 1.0) / n_rows - 1.0
        inside = np.isfinite(v) & (np.abs(u) <= 1.0) & (np.abs(v) <= 1.0)
        return np.where(inside[:, None], np.column_stack([u, v]), OUTSIDE).astype(np.float32)
