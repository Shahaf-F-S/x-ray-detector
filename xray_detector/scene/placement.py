"""Collision-free placement of asset templates inside zones.

Objects rest on the zone floor or on top of previously placed objects whose footprint they overlap
(a gravity-settling approximation), never intersect other objects' footprints, and stay inside the
zone. Orientations are drawn from a small set (yaw, optionally on-edge) so thin zones such as door
cavities and roof liners can still receive objects.

A rigid object's footprint is its bounding box. A person's is the body's segments: the box of a whole
seated body spans from the back to the toes and from the floor to the head, so it would claim the seat
behind, the seat beside and the space under the seat that the body does not fill. Segments whose boxes
overlap are tested on a point grid inside both shapes, since the box of a tilted shin or a reclined trunk
is still much larger than the limb.
"""

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.geometry import AABB, MeshSolid, Pose, Solid
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import AssetTemplate, SceneObject, StructureGrid, Zone

_CONTACT_GAP = 0.002
"""Vertical clearance [m] left between a placed object and its support."""
_YAW_JITTER_RAD = np.deg2rad(4.0)
ARTICULATED: Final = frozenset({ObjectKind.HUMAN})
"""Kinds whose footprint is their parts. Rigid objects keep one box, so nothing is placed inside a container
except through its interior zone."""
CONTACT_RESOLUTION_M: Final = 0.01
"""Point spacing of the test between overlapping parts. Parts that overlap by less (soft tissue, clothing)
touch rather than collide."""
MAX_CONTACT_POINTS_PER_AXIS: Final = 12
STRUCTURE_PROBE_M: Final = 0.03
"""Spacing of the points of an object's boxes tested against a real vehicle's structure."""
MAX_PROBES_PER_AXIS: Final = 10
MAX_SURFACE_PROBES: Final = 3000
SOFT_CONTACT_M: Final = 0.01
"""Give of soft tissue and clothing per person where two people touch (shoulders three abreast): each body's parts
are tested shrunk by this much against another person, never against a rigid object."""


class OrientationMode(Enum):
    """Orientation freedom of a placed object."""

    UPRIGHT_AXIS_ALIGNED = "upright_axis_aligned"
    """Yaw in multiples of 90 degrees plus a small jitter (bodies, crates)."""
    RIGHT_ANGLES = "right_angles"
    """Yaw in exact multiples of 90 degrees (containers: their interior box stays exact)."""
    UPRIGHT_FREE_YAW = "upright_free_yaw"
    """Any yaw, resting on its base (loose items)."""
    ANY_FACE_DOWN = "any_face_down"
    """Any yaw, resting on any of its faces (weapons and small items, fits thin cavities)."""


def _rotated_bounds(bounds: AABB, rotation: np.ndarray) -> AABB:
    """Conservative AABB of a rotated AABB (exact for 90-degree rotations)."""
    center = rotation @ bounds.center
    extent = np.abs(rotation) @ (0.5 * bounds.size)
    return AABB(center - extent, center + extent)


def _orientation(mode: OrientationMode, rng: np.random.Generator) -> np.ndarray:
    match mode:
        case OrientationMode.UPRIGHT_AXIS_ALIGNED:
            yaw = rng.integers(4) * np.pi / 2 + rng.normal(0.0, _YAW_JITTER_RAD)
            return Pose.from_euler(yaw=yaw).rotation
        case OrientationMode.RIGHT_ANGLES:
            return Pose.from_euler(yaw=rng.integers(4) * np.pi / 2).rotation
        case OrientationMode.UPRIGHT_FREE_YAW:
            return Pose.from_euler(yaw=rng.uniform(0, 2 * np.pi)).rotation
        case OrientationMode.ANY_FACE_DOWN:
            roll, pitch = rng.choice([0.0, np.pi / 2]), rng.choice([0.0, np.pi / 2])
            return Pose.from_euler(yaw=rng.uniform(0, 2 * np.pi), pitch=pitch, roll=roll).rotation


@dataclass(frozen=True)
class Footprint:
    """Volume taken by one object: one box (rigid objects) or a set of solid parts with their boxes."""

    lower: NDArray[np.float64]
    """(N, 3) minimum corners of the part boxes."""
    upper: NDArray[np.float64]
    bounds: AABB
    """Box around all parts; for a placed object, the very `SceneObject.bounds` instance (see `ignore`)."""
    solids: tuple[Solid, ...] | None = None
    """The parts, aligned with the boxes; None when the box itself is the occupied volume."""

    @classmethod
    def of_box(cls, box: AABB) -> Footprint:
        return cls(lower=box.minimum[None], upper=box.maximum[None], bounds=box)

    @classmethod
    def of_parts(cls, solids: list[Solid], bounds: AABB) -> Footprint:
        boxes = [s.aabb() for s in solids]
        return cls(
            lower=np.array([b.minimum for b in boxes]),
            upper=np.array([b.maximum for b in boxes]),
            bounds=bounds,
            solids=tuple(solids),
        )

    @classmethod
    def of_object(cls, placed: SceneObject) -> Footprint:
        if placed.kind in ARTICULATED:
            return cls.of_parts(placed.solids, bounds=placed.bounds)

        return cls.of_box(placed.bounds)

    @classmethod
    def of_template(cls, template: AssetTemplate, rotation: np.ndarray) -> Footprint:
        """Footprint of `template` turned by `rotation` about its own origin."""

        if template.kind not in ARTICULATED:
            return cls.of_box(_rotated_bounds(template.bounds, rotation))

        turned = [s.transformed(Pose(rotation=rotation)) for s in template.solids]
        boxes = [s.aabb() for s in turned]
        return cls.of_parts(turned, bounds=AABB.union(boxes))

    def translated(self, offset: np.ndarray) -> Footprint:
        moved = None if self.solids is None else tuple(s.transformed(Pose(translation=offset)) for s in self.solids)
        return Footprint(
            lower=self.lower + offset, upper=self.upper + offset, bounds=self.bounds.translated(offset), solids=moved
        )

    def part(self, index: int) -> Solid | None:
        return None if self.solids is None else self.solids[index]

    def overlaps(self, other: Footprint) -> bool:
        if not self.bounds.overlaps(other.bounds):
            return False

        separated_below = self.lower[:, None, :] >= other.upper[None, :, :]
        separated_above = other.lower[None, :, :] >= self.upper[:, None, :]
        touching = ~np.any(separated_below | separated_above, axis=-1)

        if self.solids is None and other.solids is None:
            return bool(touching.any())

        give = SOFT_CONTACT_M if self.solids is not None and other.solids is not None else 0.0

        for i, j in zip(*np.nonzero(touching)):
            lower, upper = np.maximum(self.lower[i], other.lower[j]), np.minimum(self.upper[i], other.upper[j])
            part, other_part = _shrunk(self.part(i), give), _shrunk(other.part(j), give)

            if _parts_intersect(part, other=other_part, lower=lower, upper=upper):
                return True

        return False

    def top_within(self, column: AABB) -> float | None:
        """Highest top of the parts that overlap `column`, or None if none does."""
        inside = np.all((self.lower < column.maximum) & (column.minimum < self.upper), axis=-1)
        return float(self.upper[inside, 2].max()) if inside.any() else None


def _shrunk(part: Solid | MeshSolid | None, margin: float) -> Solid | MeshSolid | None:
    if part is None or margin <= 0.0 or isinstance(part, MeshSolid):
        return part

    return replace(part, half_extents=np.maximum(part.half_extents - margin, 0.25 * part.half_extents))


def _box_points(shape: Footprint, spacing: float) -> NDArray[np.float64]:
    """Points of a footprint tested against a vehicle's structure: a body's skin surface (its outline, not the
    box around a curled or lying person), otherwise points filling every box at about `spacing` (at most
    MAX_PROBES_PER_AXIS per axis)."""
    meshes = [s for s in shape.solids or () if isinstance(s, MeshSolid)]

    if meshes:
        outline = max(meshes, key=lambda s: float(np.prod(s.aabb().size)))
        return outline.world_vertices[:: max(len(outline.mesh.vertices) // MAX_SURFACE_PROBES, 1)]

    points = []

    for lower, upper in zip(shape.lower, shape.upper):
        size = upper - lower
        counts = np.clip(np.ceil(size / spacing), 2, MAX_PROBES_PER_AXIS).astype(int)
        axes = [np.linspace(lower[k], upper[k], counts[k]) for k in range(3)]
        points.append(np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3))

    return np.concatenate(points)


def _parts_intersect(part: Solid | None, other: Solid | None, lower: np.ndarray, upper: np.ndarray) -> bool:
    """Whether two parts share a point of a grid over the overlap of their boxes (None: the box is the part)."""
    size = upper - lower
    counts = np.clip(np.ceil(size / CONTACT_RESOLUTION_M), 1, MAX_CONTACT_POINTS_PER_AXIS).astype(int)
    axes = [lower[k] + (np.arange(counts[k]) + 0.5) * size[k] / counts[k] for k in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = np.ones(len(points), dtype=bool)

    for solid in (part, other):
        if solid is not None:
            inside &= solid.contains(points)

    return bool(inside.any())


@dataclass
class Placer:
    """Keeps track of occupied volume in one vehicle and finds free poses for new objects.

    `ignore` arguments name the bounds (`SceneObject.bounds`) of one placed object allowed to overlap: the
    container whose interior is the zone, or the object a cover is laid on.
    """

    rng: np.random.Generator
    attempts: int = 30
    occupied: list[Footprint] = field(default_factory=list)
    structure: StructureGrid | None = None
    """A real vehicle's occupied cells: objects settle on its floors and stay out of its parts."""

    def reserve(self, placed: SceneObject) -> None:
        self.occupied.append(Footprint.of_object(placed))

    def collides(self, placed: SceneObject, ignore: AABB | None = None) -> bool:
        footprint = Footprint.of_object(placed)
        return any(o.bounds is not ignore and footprint.overlaps(o) for o in self.occupied)

    def find_pose(
        self, template: AssetTemplate, zone: Zone, mode: OrientationMode, ignore: AABB | None = None
    ) -> Pose | None:
        """A pose placing `template` inside `zone`, or None if no free spot was found."""

        for _ in range(self.attempts):
            rotation = _orientation(mode, self.rng)
            shape = Footprint.of_template(template, rotation)

            if np.any(shape.bounds.size > zone.region.size):
                continue

            offset = self._try_position(shape, zone=zone, ignore=ignore)

            if offset is not None:
                return Pose(rotation, offset)

        return None

    def place(
        self, template: AssetTemplate, zone: Zone, mode: OrientationMode, label, ignore: AABB | None = None
    ) -> SceneObject | None:
        """Find a pose, build the SceneObject (displacing the zone's host material) and reserve its volume."""
        pose = self.find_pose(template, zone=zone, mode=mode, ignore=ignore)

        if pose is None:
            return None

        placed = SceneObject.place(template, pose=pose, label=label, zone=zone.kind, host=zone.host)
        self.reserve(placed)
        return placed

    def _try_position(self, shape: Footprint, zone: Zone, ignore: AABB | None) -> np.ndarray | None:
        """Translation that settles `shape` at a random spot of `zone` without overlap, or None."""
        region, local = zone.region, shape.bounds
        size = local.size
        xy_min = region.minimum[:2] + 0.5 * size[:2]
        xy_max = region.maximum[:2] - 0.5 * size[:2]
        center_xy = self.rng.uniform(xy_min, xy_max)
        column = AABB(
            np.r_[center_xy - 0.5 * size[:2], region.minimum[2]], np.r_[center_xy + 0.5 * size[:2], region.maximum[2]]
        )
        support = region.minimum[2]

        for other in self.occupied:
            top = other.top_within(column) if other.bounds is not ignore else None

            if top is not None:
                support = max(support, top + _CONTACT_GAP)

        if self.structure is not None:
            support = self._settled(shape, center_xy=center_xy, support=support, top=region.maximum[2])

            if support is None:
                return None

        if support + size[2] > region.maximum[2]:
            return None

        offset = np.r_[center_xy, support + 0.5 * size[2]] - local.center
        candidate = shape.translated(offset)

        if any(o.bounds is not ignore and candidate.overlaps(o) for o in self.occupied):
            return None

        return offset

    def _settled(self, shape: Footprint, center_xy: np.ndarray, support: float, top: float) -> float | None:
        """Lowest base height from `support` up at which the shape's boxes are clear of the vehicle's structure
        (the object rests on the floor, a wheel arch or a ledge), or None if it never is below `top`."""
        local = shape.bounds
        cell = self.structure.cell_m
        probes = _box_points(shape, spacing=STRUCTURE_PROBE_M)
        base = support

        while base + local.size[2] <= top:
            offset = np.r_[center_xy, base + 0.5 * local.size[2]] - local.center

            if not self.structure.blocked(probes + offset).any():
                return base

            base += cell

        return None
