"""Scene entities: asset templates, placed objects, zones and the full scene."""

from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from xray_detector.geometry import AABB, Pose, Solid, bounds_of
from xray_detector.physics.materials import Material
from xray_detector.scene.labels import DetectionClass, ObjectKind, ZoneKind

if TYPE_CHECKING:
    from xray_detector.scene.assets.vehicles import Vehicle


@dataclass(frozen=True)
class Zone:
    """A free volume in the vehicle (vehicle frame) that can receive objects."""

    name: str
    kind: ZoneKind
    region: AABB
    host: Material = Material.AIR
    """Material filling the zone; objects placed here displace it (AIR for cavities, FABRIC in packed bags)."""


@dataclass(frozen=True)
class AssetTemplate:
    """An asset in its own local frame, before placement."""

    kind: ObjectKind
    asset_id: str
    solids: tuple[Solid, ...]
    interior: AABB | None = None
    """Free volume inside a container (local frame) that may receive a concealed object."""
    interior_host: Material = Material.AIR

    @cached_property
    def bounds(self) -> AABB:
        return bounds_of(list(self.solids))


@dataclass
class SceneObject:
    """An asset placed in the vehicle frame."""

    kind: ObjectKind
    asset_id: str
    solids: list[Solid]
    label: DetectionClass | None
    """Detection class, or None for unlabeled clutter."""
    zone: ZoneKind | None = None
    interior: Zone | None = None

    @cached_property
    def bounds(self) -> AABB:
        return bounds_of(self.solids)

    @property
    def center(self) -> np.ndarray:
        return self.bounds.center

    @classmethod
    def place(
        cls,
        template: AssetTemplate,
        pose: Pose,
        label: DetectionClass | None,
        zone: ZoneKind | None,
        host: Material = Material.AIR,
    ) -> SceneObject:
        """Transform a template into the vehicle frame; outermost solids displace the zone's host material."""
        solids = [_rehost(s.transformed(pose), host) for s in template.solids]
        interior = None

        if template.interior is not None:
            corners = _corners(template.interior)
            moved = pose.apply(corners)
            interior = Zone(
                name=f"{template.asset_id}/interior",
                kind=ZoneKind.LUGGAGE,
                region=AABB(moved.min(axis=0), moved.max(axis=0)),
                host=template.interior_host,
            )

        return cls(
            kind=template.kind, asset_id=template.asset_id, solids=solids, label=label, zone=zone, interior=interior
        )


def _rehost(solid: Solid, host: Material) -> Solid:
    return solid.with_displaced(host) if solid.displaced == Material.AIR and host != Material.AIR else solid


def _corners(box: AABB) -> np.ndarray:
    lo, hi = box.minimum, box.maximum
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


VEHICLE_OBJECT_INDEX = -1
"""Object index assigned to vehicle-structure solids in traced scenes."""


@dataclass
class Scene:
    """A vehicle with everything placed inside it."""

    vehicle: Vehicle
    objects: list[SceneObject] = field(default_factory=list)
    license_plate: str = ""
    """Registration number shown on the front plate object (if the scene has one)."""

    def flattened(self) -> tuple[list[Solid], np.ndarray]:
        """All solids and, per solid, the index of its object (VEHICLE_OBJECT_INDEX for the vehicle)."""
        solids = list(self.vehicle.solids)
        owners = [VEHICLE_OBJECT_INDEX] * len(solids)

        for index, obj in enumerate(self.objects):
            solids.extend(obj.solids)
            owners.extend([index] * len(obj.solids))

        return solids, np.asarray(owners, dtype=np.int64)

    def labeled(self) -> list[tuple[int, SceneObject]]:
        """(object index, object) for objects carrying a detection label."""
        return [(i, o) for i, o in enumerate(self.objects) if o.label is not None]

    def count(self, label: DetectionClass) -> int:
        return sum(1 for o in self.objects if o.label == label)
