"""Differences between a scanned vehicle and its model's empty reference scan.

A reference scan shows one vehicle of the model, empty, in a known state. The vehicles at the lane differ from
it in ways that registration cannot fully remove:
* assembly tolerances: every part sits slightly differently (panel gaps, bracket and trim positions);
* stance: the suspension compresses under the load, tyre pressure and spring ageing change the ride height,
  and uneven load pitches and rolls the body (a pitch is not an image shift: it moves rows by a different
  amount at each column);
* accessories that the reference does not have: tow bars, roof rails, floor mats.

Without this every simulated vehicle would match its reference exactly, and every reference-based check (and
every network that receives the reference as input) would look better in simulation than at the lane. The
magnitudes are engineering estimates (verify against repeated scans of real vehicles of one model).
"""

from dataclasses import dataclass, replace

import numpy as np

from xray_detector.geometry import AABB, Pose
from xray_detector.geometry.solids import Solid, box, cylinder_between, ellipsoid
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.vehicles import Vehicle
from xray_detector.scene.labels import ObjectKind, ZoneKind
from xray_detector.scene.objects import Scene, SceneObject


@dataclass(frozen=True, slots=True)
class VariationSpec:
    part_shift_sigma_m: float = 0.001
    """Assembly tolerance of each part position (panel gap and flush tolerances are 1 - 2 mm). Parts nested in
    another part (contents of a tank, the frame inside a seat cushion) move with it."""
    sag_per_kg_m: float = 8e-5
    """Suspension compression per kg of load (8 mm per 100 kg)."""
    ride_height_sigma_m: float = 0.006
    """Tyre pressure, spring ageing and aftermarket suspensions."""
    pitch_sigma_rad: float = 0.003
    """Uneven load and suspension asymmetry (1.3 cm height difference over 4.5 m)."""
    roll_sigma_rad: float = 0.002
    person_mass_kg: float = 75.0
    object_mass_kg: float = 8.0
    """Mean mass of a carried object (cargo, luggage, contraband) for the suspension load."""
    tow_bar_probability: float = 0.15
    roof_rails_probability: float = 0.25
    floor_mats_probability: float = 0.60


TOW_BAR_HEIGHT_M = 0.20
"""Tow bar centre line above the ground clearance."""
TOW_BAR_LENGTH_M = (0.10, 0.30)
"""Overhang behind the vehicle's rear-most point and reach into the body."""
TOW_BAR_RADIUS_M, TOW_BALL_RADIUS_M, CROSS_MEMBER_HALF_WIDTH_M = 0.025, 0.025, 0.45
ROOF_RAIL_RADIUS_M, ROOF_RAIL_INSET_M, ROOF_RAIL_SPAN = 0.012, 0.12, (0.30, 0.75)
"""Rail tube radius, inset from the body side, and the rails' extent as fractions of the vehicle length."""
FLOOR_MAT_THICKNESS_M = 0.006


def vary(scene: Scene, rng: np.random.Generator, spec: VariationSpec = VariationSpec()) -> Scene:
    """The scene as scanned: accessories added, every part shifted by its tolerance, and the body (with its
    contents) moved by the stance of this vehicle and its load."""
    vehicle = scene.vehicle
    parts = _shifted(
        vehicle.solids + _accessories(vehicle, rng=rng, spec=spec), rng=rng, sigma_m=spec.part_shift_sigma_m
    )
    body = _stance(scene, rng=rng, spec=spec)
    varied = replace(vehicle, solids=[s.transformed(body) for s in parts])
    objects = [_moved(o, body) for o in scene.objects]
    return replace(scene, vehicle=varied, objects=objects)


def _shifted(solids: list[Solid], rng: np.random.Generator, sigma_m: float) -> list[Solid]:
    """Solids shifted by their assembly tolerance; nested solids move with their container."""
    roots = _containers(solids)
    offsets = {root: rng.normal(0.0, sigma_m, 3) for root in sorted(set(roots))}
    return [replace(solid, center=solid.center + offsets[root]) for solid, root in zip(solids, roots)]


def _containers(solids: list[Solid]) -> list[int]:
    """Per solid, the index of its outermost container: a solid that displaces material M is nested in the
    smallest solid of material M whose bounds contain it (or is its own container)."""
    bounds = [solid.aabb() for solid in solids]
    volumes = [float(np.prod(b.size)) for b in bounds]
    parents = list(range(len(solids)))

    for index, solid in enumerate(solids):
        if solid.displaced == Material.AIR:
            continue

        hosts = [
            other
            for other, candidate in enumerate(solids)
            if other != index and candidate.material == solid.displaced and bounds[other].contains(bounds[index])
        ]
        parents[index] = min(hosts, key=volumes.__getitem__, default=index)

    return [_root(parents, index) for index in range(len(solids))]


def _root(parents: list[int], index: int) -> int:
    while parents[index] != index:
        index = parents[index]

    return index


def _moved(scene_object: SceneObject, pose: Pose) -> SceneObject:
    interior = scene_object.interior
    return replace(
        scene_object,
        solids=[s.transformed(pose) for s in scene_object.solids],
        interior=replace(interior, region=_moved_box(interior.region, pose)) if interior else None,
    )


def _moved_box(region: AABB, pose: Pose) -> AABB:
    """Axis-aligned bounds of a moved box."""
    corners = np.array(np.meshgrid(*zip(region.minimum, region.maximum), indexing="ij")).reshape(3, -1).T
    moved = pose.apply(corners)
    return AABB(moved.min(axis=0), moved.max(axis=0))


def _load_kg(objects: list[SceneObject], spec: VariationSpec) -> float:
    persons = sum(o.kind == ObjectKind.HUMAN for o in objects)
    things = sum(o.kind not in (ObjectKind.HUMAN, ObjectKind.LICENSE_PLATE) for o in objects)
    return persons * spec.person_mass_kg + things * spec.object_mass_kg


def _stance(scene: Scene, rng: np.random.Generator, spec: VariationSpec) -> Pose:
    """Body pose: lowered by the load and the ride height, pitched and rolled about the vehicle's centre."""
    center = np.array([0.5 * scene.vehicle.model.length, 0.0, 0.0])
    drop = spec.sag_per_kg_m * _load_kg(scene.objects, spec) - rng.normal(0.0, spec.ride_height_sigma_m)
    tilt = Pose.from_euler(pitch=rng.normal(0.0, spec.pitch_sigma_rad), roll=rng.normal(0.0, spec.roll_sigma_rad))
    return Pose(translation=center - np.array([0.0, 0.0, drop])).compose(tilt).compose(Pose(translation=-center))


def _accessories(vehicle: Vehicle, rng: np.random.Generator, spec: VariationSpec) -> list[Solid]:
    parts = []

    if rng.random() < spec.tow_bar_probability:
        parts += _tow_bar(vehicle)

    if rng.random() < spec.roof_rails_probability:
        parts += _roof_rails(vehicle)

    if rng.random() < spec.floor_mats_probability:
        parts += _floor_mats(vehicle)

    return parts


def _tow_bar(vehicle: Vehicle) -> list[Solid]:
    """Draw bar with ball behind the rear bumper, and its cross member inside the bumper."""
    z = vehicle.model.ground_clearance + TOW_BAR_HEIGHT_M
    overhang, reach = TOW_BAR_LENGTH_M
    return [
        cylinder_between((-overhang, 0.0, z), (reach, 0.0, z), radius=TOW_BAR_RADIUS_M, material=Material.STEEL),
        ellipsoid((-overhang, 0.0, z + TOW_BALL_RADIUS_M), np.full(3, TOW_BALL_RADIUS_M), material=Material.STEEL),
        cylinder_between(
            (reach, -CROSS_MEMBER_HALF_WIDTH_M, z),
            (reach, CROSS_MEMBER_HALF_WIDTH_M, z),
            radius=TOW_BAR_RADIUS_M,
            material=Material.STEEL,
        ),
    ]


def _roof_rails(vehicle: Vehicle) -> list[Solid]:
    model = vehicle.model
    start, end = (fraction * model.length for fraction in ROOF_RAIL_SPAN)
    y, z = 0.5 * model.width - ROOF_RAIL_INSET_M, model.height + ROOF_RAIL_RADIUS_M
    return [
        cylinder_between(
            (start, side * y, z), (end, side * y, z), radius=ROOF_RAIL_RADIUS_M, material=Material.ALUMINIUM
        )
        for side in (-1.0, 1.0)
    ]


def _floor_mats(vehicle: Vehicle) -> list[Solid]:
    mats = []

    for zone in vehicle.zones_of(ZoneKind.FOOTWELL):
        size = np.array([zone.region.size[0], zone.region.size[1], FLOOR_MAT_THICKNESS_M])
        center = np.array([*zone.region.center[:2], zone.region.minimum[2] + 0.5 * FLOOR_MAT_THICKNESS_M])
        mats.append(box(center, size, material=Material.RUBBER))

    return mats
