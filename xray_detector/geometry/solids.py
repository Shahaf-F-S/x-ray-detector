"""Analytic homogeneous solids: the geometric building blocks of every scene asset.

Nesting rule (keeps log-attenuation exactly additive along a ray):
a solid adds its own `material` along its chord and *removes* the `displaced` material it is
embedded in. A hollow steel box is therefore an outer STEEL box plus an inner AIR box that
displaces STEEL; lungs are LUNG ellipsoids displacing SOFT_TISSUE. Solids that both displace
AIR must not overlap (the scene randomizer enforces this between objects).
"""

from dataclasses import dataclass, field, replace
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from xray_detector.geometry.transform import Matrix, Pose, Vector, as_vector, rotation_z_to
from xray_detector.physics.materials import Material


class ShapeKind(IntEnum):
    """Primitive type. Half-extent semantics: BOX half sizes, ELLIPSOID semi-axes,
    CYLINDER (radius_x, radius_y, half length along local z)."""

    BOX = 0
    ELLIPSOID = 1
    CYLINDER = 2


@dataclass(frozen=True)
class AABB:
    """Axis-aligned bounding box."""

    minimum: Vector
    maximum: Vector

    @property
    def size(self) -> Vector:
        return self.maximum - self.minimum

    @property
    def center(self) -> Vector:
        return 0.5 * (self.minimum + self.maximum)

    def overlaps(self, other: AABB, margin: float = 0.0) -> bool:
        return bool(np.all(self.minimum < other.maximum + margin) and np.all(other.minimum < self.maximum + margin))

    def contains(self, other: AABB, tolerance: float = 1e-9) -> bool:
        return bool(
            np.all(other.minimum >= self.minimum - tolerance) and np.all(other.maximum <= self.maximum + tolerance)
        )

    def translated(self, offset: ArrayLike) -> AABB:
        shift = as_vector(offset)
        return AABB(self.minimum + shift, self.maximum + shift)

    @staticmethod
    def union(boxes: list[AABB]) -> AABB:
        return AABB(np.min([b.minimum for b in boxes], axis=0), np.max([b.maximum for b in boxes], axis=0))


@dataclass(frozen=True)
class Solid:
    """One homogeneous primitive placed in a parent frame."""

    shape: ShapeKind
    center: Vector
    half_extents: Vector
    material: Material
    rotation: Matrix = field(default_factory=lambda: np.eye(3))
    """Columns are the local axes expressed in the parent frame."""
    displaced: Material = Material.AIR

    def transformed(self, pose: Pose) -> Solid:
        """Express this solid in the parent frame of `pose`."""
        return replace(self, center=pose.apply(self.center), rotation=pose.rotation @ self.rotation)

    def with_displaced(self, material: Material) -> Solid:
        return replace(self, displaced=material)

    def translated(self, offset: ArrayLike) -> Solid:
        return replace(self, center=self.center + as_vector(offset))

    def aabb(self) -> AABB:
        """Exact axis-aligned bounds for boxes and ellipsoids, tight bounds for cylinders."""
        r = self.rotation
        h = self.half_extents

        match self.shape:
            case ShapeKind.BOX:
                extent = np.abs(r) @ h
            case ShapeKind.ELLIPSOID:
                extent = np.sqrt((r * h) ** 2 @ np.ones(3))
            case ShapeKind.CYLINDER:
                extent = np.hypot(r[:, 0] * h[0], r[:, 1] * h[1]) + np.abs(r[:, 2]) * h[2]

        return AABB(self.center - extent, self.center + extent)

    def contains(self, points: ArrayLike) -> NDArray[np.bool_]:
        """Point-in-solid test for points of shape (N, 3) in the parent frame."""
        local = (np.asarray(points, dtype=np.float64) - self.center) @ self.rotation / self.half_extents

        match self.shape:
            case ShapeKind.BOX:
                return np.all(np.abs(local) <= 1.0, axis=-1)
            case ShapeKind.ELLIPSOID:
                return (local**2).sum(axis=-1) <= 1.0
            case ShapeKind.CYLINDER:
                return ((local[..., :2] ** 2).sum(axis=-1) <= 1.0) & (np.abs(local[..., 2]) <= 1.0)

    def volume(self) -> float:
        h = self.half_extents

        match self.shape:
            case ShapeKind.BOX:
                return float(8.0 * h.prod())
            case ShapeKind.ELLIPSOID:
                return float(4.0 / 3.0 * np.pi * h.prod())
            case ShapeKind.CYLINDER:
                return float(np.pi * h[0] * h[1] * 2.0 * h[2])


# --------------------------------------------------------------------------- constructors


def box(
    center: ArrayLike,
    size: ArrayLike,
    material: Material,
    rotation: Matrix | None = None,
    displaced: Material = Material.AIR,
) -> Solid:
    """Box with full edge lengths `size` (x, y, z)."""
    return Solid(
        shape=ShapeKind.BOX,
        center=as_vector(center),
        half_extents=0.5 * as_vector(size),
        material=material,
        rotation=np.eye(3) if rotation is None else rotation,
        displaced=displaced,
    )


def ellipsoid(
    center: ArrayLike,
    semi_axes: ArrayLike,
    material: Material,
    rotation: Matrix | None = None,
    displaced: Material = Material.AIR,
) -> Solid:
    return Solid(
        shape=ShapeKind.ELLIPSOID,
        center=as_vector(center),
        half_extents=as_vector(semi_axes),
        material=material,
        rotation=np.eye(3) if rotation is None else rotation,
        displaced=displaced,
    )


def cylinder_between(
    start: ArrayLike,
    end: ArrayLike,
    radius: float | tuple[float, float],
    material: Material,
    displaced: Material = Material.AIR,
) -> Solid:
    """Cylinder whose axis runs from `start` to `end`; `radius` may be (rx, ry) for an elliptic section."""
    p0, p1 = as_vector(start), as_vector(end)
    rx, ry = (radius, radius) if np.isscalar(radius) else radius
    axis = p1 - p0
    return Solid(
        shape=ShapeKind.CYLINDER,
        center=0.5 * (p0 + p1),
        half_extents=np.array([rx, ry, 0.5 * np.linalg.norm(axis)]),
        material=material,
        rotation=rotation_z_to(axis),
        displaced=displaced,
    )


def cylinder_along(
    center: ArrayLike,
    axis: ArrayLike,
    radius: float,
    length: float,
    material: Material,
    displaced: Material = Material.AIR,
) -> Solid:
    """Circular cylinder of `length` centred at `center` with its axis along `axis`."""
    half = 0.5 * length * as_vector(axis) / np.linalg.norm(axis)
    c = as_vector(center)
    return cylinder_between(c - half, c + half, radius=radius, material=material, displaced=displaced)


def hollow_box(
    center: ArrayLike,
    size: ArrayLike,
    wall: float,
    material: Material,
    rotation: Matrix | None = None,
    displaced: Material = Material.AIR,
) -> list[Solid]:
    """Closed box shell of wall thickness `wall`; the cavity is air."""
    outer = box(center, size, material=material, rotation=rotation, displaced=displaced)
    inner = box(center, as_vector(size) - 2.0 * wall, material=Material.AIR, rotation=rotation, displaced=material)
    return [outer, inner]


def filled_shell(
    center: ArrayLike, size: ArrayLike, wall: float, shell: Material, fill: Material, rotation: Matrix | None = None
) -> list[Solid]:
    """Container of material `shell` completely filled with `fill`."""
    return [
        box(center, size, material=shell, rotation=rotation),
        box(center, as_vector(size) - 2.0 * wall, material=fill, rotation=rotation, displaced=shell),
    ]


def tube_between(
    start: ArrayLike,
    end: ArrayLike,
    outer_radius: float,
    wall: float,
    material: Material,
    fill: Material = Material.AIR,
) -> list[Solid]:
    """Pipe with wall thickness `wall`, open-ended cavity approximated as closed, filled with `fill`."""
    outer = cylinder_between(start, end, radius=outer_radius, material=material)
    inner = cylinder_between(start, end, radius=outer_radius - wall, material=fill, displaced=material)
    return [outer, inner]


def bounds_of(solids: list[Solid]) -> AABB:
    """Union AABB of a list of solids."""
    return AABB.union([s.aabb() for s in solids])
