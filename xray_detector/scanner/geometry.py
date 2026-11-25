"""Scan geometry: view identities, fan / pencil-beam ray layouts and pixel <-> vehicle mapping.

Lane frame: origin on the road surface at the lane centre line, in the scan plane; x along the
direction of travel, y to the driver's left, z up. All X-ray beams lie in the plane x_lane = 0.
A vehicle at lateral offset `dy` and with the scan plane at vehicle-frame position `x_v` maps lane
coordinates to vehicle coordinates as (x_v, y_lane - dy, z_lane).

Image convention (all views): columns run along the vehicle from rear (column 0) to front; rows
follow the fan / sweep line from its first sample: top -> bottom for side views, vehicle-left ->
vehicle-right for top views.
"""

from dataclasses import dataclass
from enum import Enum
from functools import cached_property

import numpy as np
import torch
from numpy.typing import NDArray

from xray_detector.scanner.tracing import RayBundle

RAY_PARALLEL_EPSILON = 1e-12
"""Stand-in for a zero direction component in slab intersections (the ray is parallel to that slab)."""


class Modality(Enum):
    TRANSMISSION = "transmission"
    BACKSCATTER = "backscatter"


class Direction(Enum):
    """Side of the vehicle on which the X-ray source stands."""

    LEFT = "left"
    RIGHT = "right"
    TOP = "top"


class ScanView(Enum):
    TRANSMISSION_SIDE = "transmission_side"
    TRANSMISSION_TOP = "transmission_top"
    BACKSCATTER_LEFT = "backscatter_left"
    BACKSCATTER_RIGHT = "backscatter_right"
    BACKSCATTER_TOP = "backscatter_top"

    @property
    def modality(self) -> Modality:
        return Modality.TRANSMISSION if self.value.startswith("transmission") else Modality.BACKSCATTER

    @property
    def is_top(self) -> bool:
        return self.value.endswith("top")


@dataclass(frozen=True)
class FanGeometry:
    """Rays in the scan plane from a point source to equally spaced samples along a polyline (lane y-z).

    For transmission the polyline is the detector array (straight, or L-shaped with a vertical and an
    overhead arm); for backscatter it is the reference line on which the swept pencil beam's spots are
    equally spaced. The first vertex corresponds to image row 0.
    """

    source_yz: tuple[float, float]
    path_yz: tuple[tuple[float, float], ...]
    pitch_m: float

    @cached_property
    def samples_yz(self) -> NDArray[np.float64]:
        vertices = np.asarray(self.path_yz, dtype=np.float64)
        segment_lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
        cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        n = int(cumulative[-1] / self.pitch_m)
        arc = (np.arange(n) + 0.5) * self.pitch_m
        return np.column_stack([np.interp(arc, cumulative, vertices[:, 0]), np.interp(arc, cumulative, vertices[:, 1])])

    @property
    def n_samples(self) -> int:
        return len(self.samples_yz)

    @property
    def sample_pitch_m(self) -> float:
        return self.pitch_m

    @cached_property
    def distances_m(self) -> NDArray[np.float64]:
        """Source-to-sample distance for every row."""
        return np.linalg.norm(self.samples_yz - np.asarray(self.source_yz), axis=1)

    @cached_property
    def directions(self) -> NDArray[np.float64]:
        """(n_samples, 3) unit ray directions in the lane frame (x component is zero)."""
        d = self.samples_yz - np.asarray(self.source_yz)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.column_stack([np.zeros(len(d)), d])

    @cached_property
    def neighbour_cosine(self) -> float:
        """Cosine of the largest angle between adjacent rays."""
        d = self.directions[:, 1:]
        return float(np.min(np.sum(d[1:] * d[:-1], axis=1)))

    def row_through(self, point_yz: tuple[float, float]) -> int:
        """Index of the sample ray passing closest to a point of the scan plane."""
        to_point = np.asarray(point_yz) - np.asarray(self.source_yz)
        return int(np.argmax(self.directions[:, 1:] @ (to_point / np.linalg.norm(to_point))))

    def rows_through(self, points_yz: NDArray) -> NDArray[np.int64]:
        """Rows of the rays closest to points (N, 2) of the scan plane; -1 for points outside the fan."""
        to_points = np.asarray(points_yz, dtype=np.float64) - np.asarray(self.source_yz)
        to_points /= np.linalg.norm(to_points, axis=1, keepdims=True)
        cosines = self.directions[:, 1:].astype(np.float32) @ to_points.T.astype(np.float32)
        rows = np.argmax(cosines, axis=0)
        best = cosines[rows, np.arange(len(rows))]
        return np.where(best >= self.neighbour_cosine, rows, -1)

    def chords_through(self, points_yz: NDArray, minimum_yz: NDArray, maximum_yz: NDArray) -> NDArray[np.float64]:
        """Length inside an axis-aligned rectangle of the rays from the source through points (N, 2)."""
        source = np.asarray(self.source_yz)
        directions = np.asarray(points_yz, dtype=np.float64) - source
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        directions[directions == 0.0] = RAY_PARALLEL_EPSILON
        t0 = (np.asarray(minimum_yz) - source) / directions
        t1 = (np.asarray(maximum_yz) - source) / directions
        near = np.maximum(np.minimum(t0, t1).max(axis=1), 0.0)
        far = np.maximum(t0, t1).min(axis=1)
        return np.maximum(far - near, 0.0)

    def magnification_at(self, point_yz: tuple[float, float]) -> float:
        """Source-to-detector over source-to-point distance along the ray through the point."""
        distance = np.linalg.norm(np.asarray(point_yz) - np.asarray(self.source_yz))
        return float(self.distances_m[self.row_through(point_yz)] / distance)


@dataclass(frozen=True)
class ColumnGrid:
    """Uniform output columns along the vehicle, in system-measured vehicle-frame x."""

    x_origin_m: float
    """Vehicle-frame x of the centre of column 0."""
    pitch_m: float
    n_columns: int

    @cached_property
    def centers(self) -> NDArray[np.float64]:
        return self.x_origin_m + self.pitch_m * np.arange(self.n_columns)

    def column_of(self, x_m: float | NDArray) -> NDArray:
        return (np.asarray(x_m) - self.x_origin_m) / self.pitch_m


def scan_rays(
    fan: FanGeometry, column_x: NDArray[np.float64], lateral_offset_m: float, device: torch.device
) -> RayBundle:
    """Vehicle-frame rays for every (acquisition column, row), column-major, built on `device`."""
    n_cols, n_rows = len(column_x), fan.n_samples
    x = torch.as_tensor(column_x, dtype=torch.float32, device=device).repeat_interleave(n_rows)
    y = torch.full_like(x, fan.source_yz[0] - lateral_offset_m)
    z = torch.full_like(x, fan.source_yz[1])
    directions = torch.as_tensor(fan.directions, dtype=torch.float32, device=device).repeat(n_cols, 1)
    return RayBundle(torch.stack([x, y, z], dim=1), directions)


def row_to_lane_position(fan: FanGeometry, row: float | NDArray, reference: float, top_view: bool) -> NDArray:
    """Lane coordinate (y for top views, z for side views) where the ray of `row` crosses a reference plane.

    For top views `reference` is a height z; for side views it is a lateral position y.
    """
    samples = fan.samples_yz
    rows = np.clip(np.asarray(row, dtype=float) - 0.5, 0, fan.n_samples - 1)
    y_line = np.interp(rows, np.arange(fan.n_samples), samples[:, 0])
    z_line = np.interp(rows, np.arange(fan.n_samples), samples[:, 1])
    sy, sz = fan.source_yz

    if top_view:
        t = (reference - sz) / (z_line - sz)
        return sy + t * (y_line - sy)

    t = (reference - sy) / (y_line - sy)
    return sz + t * (z_line - sz)


def project_region(
    fan: FanGeometry, grid: ColumnGrid, lateral_offset_m: float, minimum: NDArray, maximum: NDArray, n_rows: int
) -> tuple[slice, slice] | None:
    """Pixel rows and columns covered by a vehicle-frame box (bounding rectangle of its projection).

    Columns follow the box's extent along the vehicle; rows are the detector samples whose rays pass the
    box's four corners in the scan plane (lane coordinates: y + lateral offset). None if outside the image.
    """
    first = int(np.floor(grid.column_of(minimum[0]) + 0.5))
    last = int(np.ceil(grid.column_of(maximum[0]) + 0.5))
    corners = [(y + lateral_offset_m, z) for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])]
    rows = [fan.row_through(corner) for corner in corners]
    columns = slice(max(first, 0), min(last, grid.n_columns))
    row_slice = slice(max(min(rows), 0), min(max(rows) + 1, n_rows))

    if columns.start >= columns.stop or row_slice.start >= row_slice.stop:
        return None

    return row_slice, columns
