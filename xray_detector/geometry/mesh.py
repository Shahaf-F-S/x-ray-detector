"""Triangle-mesh solids: realistic parts (finite-element vehicles, anatomical bodies) beside the analytic primitives.

A `MeshSolid` is one homogeneous part in one of two forms:
* SHELL: a thin sheet of a given thickness (body panels, glass, trim). A ray crossing it travels
  thickness / |cos(incidence)|, limited at grazing incidence;
* CLOSED: a closed surface bounding a volume (foam blocks, castings, organs, bones). Entries and exits are
  paired along each ray (even-odd rule).

Its composition turns path length into the tracer's material columns, so a part may be a mixture at any density
(tyre rubber with steel belts, an engine of aluminium and iron), and it displaces the material it is embedded in
like an analytic solid (organs displace the body's soft tissue).

The mesh (vertices in the part's own frame) is shared by every placement of the part; a placement only adds a
pose, so a vehicle's two million elements are never copied per scene.
"""

from dataclasses import dataclass, field, replace
from enum import IntEnum
from functools import cached_property
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from xray_detector.geometry.mesh_queries import points_inside
from xray_detector.geometry.solids import AABB
from xray_detector.geometry.transform import Pose, as_vector
from xray_detector.physics.materials import Material

GRAZING_PATH_LIMIT: Final = 30.0
"""Longest path through a shell as a multiple of its thickness (incidence within 2 degrees of the sheet)."""
_FACE_CORNERS: Final = {
    (0, -1): ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
    (0, 1): ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
    (1, -1): ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
    (1, 1): ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
    (2, -1): ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
    (2, 1): ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
}
"""Unit-cube corners of each outward face (axis, direction)."""


class SurfaceKind(IntEnum):
    SHELL = 0
    CLOSED = 1


@dataclass(eq=False)
class TriangleMesh:
    """Vertices (V, 3) [m] and triangles (F, 3) of one part in its own frame; device structures are cached."""

    vertices: NDArray[np.float32]
    faces: NDArray[np.int32]
    device_cache: dict[Any, Any] = field(default_factory=dict, repr=False)
    """Hierarchies built for this mesh, by (device, winding-number support)."""
    """Per device: the ray-query structure built by `geometry.mesh_queries` (built once, reused by every scene)."""

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float32)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32)

    @cached_property
    def bounds(self) -> AABB:
        return AABB(self.vertices.min(axis=0).astype(np.float64), self.vertices.max(axis=0).astype(np.float64))

    @cached_property
    def triangle_corners(self) -> NDArray[np.float64]:
        return self.vertices[self.faces].astype(np.float64)

    @cached_property
    def area(self) -> float:
        p = self.triangle_corners
        return float(0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())

    @cached_property
    def enclosed_volume(self) -> float:
        """Volume bounded by the surface (divergence theorem; orientation-independent magnitude)."""
        p = self.triangle_corners
        return float(abs(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()) / 6.0)


@dataclass(frozen=True)
class MeshSolid:
    """One homogeneous mesh part placed in a parent frame."""

    mesh: TriangleMesh
    kind: SurfaceKind
    material: Material
    """Dominant material: the cameras' surface and the variation of nested parts use it."""
    thickness_m: float = 0.0
    """Sheet thickness of a SHELL."""
    density_scale: float = 1.0
    """Path-length weight of `material`: the part's partial density of it over the material's nominal density."""
    admixture: tuple[tuple[Material, float], ...] = ()
    """Further (material, path-length weight) columns of a mixture."""
    displaced: Material = Material.AIR
    pose: Pose = field(default_factory=Pose)
    """Part frame -> parent frame."""
    name: str = ""

    def transformed(self, pose: Pose) -> MeshSolid:
        return replace(self, pose=pose.compose(self.pose))

    def translated(self, offset: ArrayLike) -> MeshSolid:
        return replace(self, pose=Pose(self.pose.rotation, self.pose.translation + as_vector(offset)))

    def with_displaced(self, material: Material) -> MeshSolid:
        return replace(self, displaced=material)

    @cached_property
    def world_vertices(self) -> NDArray[np.float64]:
        return self.pose.apply(self.mesh.vertices)

    @cached_property
    def _bounds(self) -> AABB:
        vertices = self.world_vertices
        margin = 0.5 * self.thickness_m
        return AABB(vertices.min(axis=0) - margin, vertices.max(axis=0) + margin)

    def aabb(self) -> AABB:
        return self._bounds

    @property
    def center(self) -> NDArray[np.float64]:
        return self._bounds.center

    def composition(self) -> tuple[tuple[Material, float], ...]:
        """(material, path-length weight) columns, excluding the displaced material."""
        return ((self.material, self.density_scale), *self.admixture)

    def volume(self) -> float:
        if self.kind == SurfaceKind.SHELL:
            return self.mesh.area * self.thickness_m

        return self.mesh.enclosed_volume

    def contains(self, points: ArrayLike) -> NDArray[np.bool_]:
        """Point-in-part test for points (N, 3) in the parent frame (always False for a shell)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)

        if self.kind == SurfaceKind.SHELL or len(points) == 0:
            return np.zeros(len(points), dtype=bool)

        return points_inside(self.mesh, points=self.pose.inverse().apply(points))


def voxel_surface(
    filled: NDArray[np.bool_], origin: NDArray[np.float64], cell_m: float
) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """Closed triangle surface of a voxel set: every face between a filled and an empty cell."""
    padded = np.pad(filled, 1)
    quads = []

    for (axis, direction), corners in _FACE_CORNERS.items():
        neighbour = np.roll(padded, -direction, axis=axis)
        cells = np.argwhere(padded & ~neighbour) - 1
        quads.append(cells[:, None, :] + np.array(corners)[None])

    quad_corners = np.concatenate(quads).astype(np.float64)
    vertices = (origin + quad_corners.reshape(-1, 3) * cell_m).astype(np.float32)
    base = 4 * np.arange(len(quad_corners))[:, None]
    faces = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]]).astype(np.int32)
    return vertices, faces
