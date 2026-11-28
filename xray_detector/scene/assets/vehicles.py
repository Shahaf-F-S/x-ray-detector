"""Procedural passenger vehicles with internal structure and per-part material assignment.

A vehicle *model* (catalogue entry) fixes the dimensions; *options* (fuel level, spare wheel,
false floor) vary per sample. The builder lays out body panels, glazing, doors, seats, dashboard,
powertrain, fuel system, wheels and underbody, and records the free volumes (zones) and seats
consistently with the geometry it creates.

Vehicle frame: x forward (0 = rear-most point), y to the left, z up (0 = road surface).
The driver sits on the left (FRONT_LEFT).
"""

from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property

import numpy as np

from xray_detector.geometry import (
    AABB,
    MeshSolid,
    Solid,
    bounds_of,
    box,
    cylinder_along,
    cylinder_between,
    filled_shell,
    hollow_box,
    rotation_from_euler,
    tube_between,
)
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import asset_id, variant_rng
from xray_detector.scene.labels import ZoneKind
from xray_detector.scene.objects import CeilingMap, StructureGrid, Zone

Range = tuple[float, float]
AnySolid = Solid | MeshSolid
Y_AXIS = np.array([0.0, 1.0, 0.0])
X_AXIS = np.array([1.0, 0.0, 0.0])
Z_AXIS = np.array([0.0, 0.0, 1.0])


class VehicleType(Enum):
    SEDAN = "sedan"
    HATCHBACK = "hatchback"
    SUV = "suv"
    PICKUP = "pickup"
    VAN = "van"


class Powertrain(Enum):
    COMBUSTION = "combustion"
    HYBRID = "hybrid"
    ELECTRIC = "electric"


class SeatPosition(Enum):
    FRONT_LEFT = "front_left"
    FRONT_RIGHT = "front_right"
    REAR_LEFT = "rear_left"
    REAR_CENTER = "rear_center"
    REAR_RIGHT = "rear_right"
    THIRD_LEFT = "third_left"
    THIRD_CENTER = "third_center"
    THIRD_RIGHT = "third_right"


_ROW_SEATS = {
    1: (SeatPosition.FRONT_LEFT, SeatPosition.FRONT_RIGHT),
    2: (SeatPosition.REAR_LEFT, SeatPosition.REAR_CENTER, SeatPosition.REAR_RIGHT),
    3: (SeatPosition.THIRD_LEFT, SeatPosition.THIRD_CENTER, SeatPosition.THIRD_RIGHT),
}


# --------------------------------------------------------------------------- settings


@dataclass(frozen=True, slots=True)
class TypeProfile:
    """Dimension ranges [m] of one vehicle type, from which catalogue models are drawn."""

    width: Range
    height: Range
    wheelbase: Range
    rear_overhang: Range
    front_overhang: Range
    ground_clearance: Range
    wheel_radius: Range
    tire_width: Range
    belt_height: Range
    """Height of the window sill line above the road."""
    hood_height: Range
    """Height of the hood's leading edge above the road."""
    h_point_rise: Range
    """Seated hip-point height above the cabin floor."""
    firewall_behind_front_axle: float
    third_row_probability: float = 0.0
    separate_trunk: bool = False
    open_bed: bool = False


TYPE_PROFILES: dict[VehicleType, TypeProfile] = {
    VehicleType.SEDAN: TypeProfile(
        width=(1.75, 1.86),
        height=(1.40, 1.48),
        wheelbase=(2.65, 2.88),
        rear_overhang=(0.95, 1.10),
        front_overhang=(0.85, 1.00),
        ground_clearance=(0.13, 0.16),
        wheel_radius=(0.31, 0.34),
        tire_width=(0.205, 0.245),
        belt_height=(0.95, 1.02),
        hood_height=(0.70, 0.78),
        h_point_rise=(0.26, 0.30),
        firewall_behind_front_axle=0.40,
        separate_trunk=True,
    ),
    VehicleType.HATCHBACK: TypeProfile(
        width=(1.70, 1.80),
        height=(1.42, 1.52),
        wheelbase=(2.50, 2.68),
        rear_overhang=(0.65, 0.78),
        front_overhang=(0.78, 0.90),
        ground_clearance=(0.13, 0.16),
        wheel_radius=(0.30, 0.32),
        tire_width=(0.185, 0.225),
        belt_height=(0.93, 1.00),
        hood_height=(0.70, 0.78),
        h_point_rise=(0.27, 0.31),
        firewall_behind_front_axle=0.40,
    ),
    VehicleType.SUV: TypeProfile(
        width=(1.82, 1.95),
        height=(1.65, 1.80),
        wheelbase=(2.65, 2.90),
        rear_overhang=(0.85, 1.05),
        front_overhang=(0.85, 1.00),
        ground_clearance=(0.18, 0.22),
        wheel_radius=(0.35, 0.38),
        tire_width=(0.225, 0.265),
        belt_height=(1.08, 1.18),
        hood_height=(0.88, 0.98),
        h_point_rise=(0.32, 0.36),
        firewall_behind_front_axle=0.40,
        third_row_probability=0.3,
    ),
    VehicleType.PICKUP: TypeProfile(
        width=(1.85, 1.98),
        height=(1.75, 1.90),
        wheelbase=(3.10, 3.40),
        rear_overhang=(1.10, 1.30),
        front_overhang=(0.90, 1.05),
        ground_clearance=(0.21, 0.25),
        wheel_radius=(0.37, 0.40),
        tire_width=(0.245, 0.275),
        belt_height=(1.20, 1.30),
        hood_height=(1.00, 1.10),
        h_point_rise=(0.34, 0.38),
        firewall_behind_front_axle=0.40,
        open_bed=True,
    ),
    VehicleType.VAN: TypeProfile(
        width=(1.90, 2.00),
        height=(1.85, 2.05),
        wheelbase=(2.95, 3.20),
        rear_overhang=(0.85, 1.00),
        front_overhang=(0.85, 1.05),
        ground_clearance=(0.16, 0.19),
        wheel_radius=(0.33, 0.36),
        tire_width=(0.205, 0.235),
        belt_height=(1.05, 1.15),
        hood_height=(0.95, 1.05),
        h_point_rise=(0.36, 0.40),
        firewall_behind_front_axle=0.25,
        third_row_probability=0.6,
    ),
}

POWERTRAIN_WEIGHTS: dict[Powertrain, float] = {
    Powertrain.COMBUSTION: 0.65,
    Powertrain.HYBRID: 0.15,
    Powertrain.ELECTRIC: 0.20,
}


@dataclass(frozen=True, slots=True)
class Construction:
    """Fixed construction constants [m] shared by all models (typical automotive values)."""

    body_gauge_range: Range = (0.0007, 0.0010)
    structural_gauge: float = 0.0015
    """Sills, pillars and rails: thicker hot-formed sections."""
    glass_side: float = 0.004
    glass_windshield: float = 0.005
    door_depth: float = 0.12
    trim_thickness: float = 0.0025
    carpet_thickness: float = 0.008
    floor_raise_electric: float = 0.17
    """Cabin floor above the ground clearance for EVs (battery pack underneath)."""
    floor_raise_combustion: float = 0.07
    front_to_rear_seat: float = 0.80
    rear_to_third_seat: float = 0.78
    front_seat_to_firewall: float = 1.00
    tunnel_height: float = 0.12
    fuel_tank_height: float = 0.20
    spare_well_depth: float = 0.20
    false_floor_height: float = 0.26
    cushion_thickness: float = 0.10
    cushion_below_h_point: float = 0.07
    """Seat cushion top surface below the hip point (compressed by the occupant)."""
    roof_liner_gap: float = 0.05
    min_spare_radius: float = 0.25
    """Smallest space-saver spare wheel; shorter wells hold a tyre repair kit instead."""


CONSTRUCTION = Construction()


@dataclass(frozen=True)
class VehicleModel:
    """A catalogue vehicle model: fixed dimensions and powertrain."""

    model_id: str
    vehicle_type: VehicleType
    powertrain: Powertrain
    width: float
    height: float
    wheelbase: float
    rear_overhang: float
    front_overhang: float
    ground_clearance: float
    wheel_radius: float
    tire_width: float
    belt_height: float
    hood_height: float
    h_point_rise: float
    seat_rows: int
    rear_bench_seats: int
    backrest_angle_rad: float
    body_gauge: float
    engine_block: Material

    @property
    def length(self) -> float:
        return self.rear_overhang + self.wheelbase + self.front_overhang


@dataclass(frozen=True, slots=True)
class VehicleOptions:
    """Per-sample configuration of one vehicle."""

    fuel_level: float = 0.5
    """Fraction of the fuel tank filled (0..1)."""
    spare_wheel: bool = True
    false_floor: bool = False
    """Raised cargo floor creating a hidden compartment (aftermarket or smuggling modification)."""
    front_seat_track_m: tuple[float, float] = (0.0, 0.0)
    """(left, right) front seat position on its track from the model's design position (+ forward)."""
    front_seat_recline_rad: tuple[float, float] = (0.0, 0.0)
    """(left, right) front seat back recline beyond the design angle (+ rearwards)."""


@dataclass(frozen=True)
class Seat:
    position: SeatPosition
    row: int
    h_point: np.ndarray
    """Hip-joint reference point of a seated adult (vehicle frame)."""
    floor_z: float
    """Footwell floor height in front of the seat."""
    knee_room_x: float
    """Largest x an occupant's knees may reach (dashboard or seat ahead)."""
    is_driver: bool = False
    backrest_rad: float | None = None
    """This seat's backrest angle from vertical (real vehicles); None: the model's design angle."""


@dataclass
class Vehicle:
    model: VehicleModel
    options: VehicleOptions
    solids: list[AnySolid]
    seats: list[Seat]
    zones: list[Zone]
    structure: StructureGrid | None = None
    """Occupied cells of a real vehicle (placed objects stay out); procedural vehicles place by zones only."""
    ceiling: CeilingMap | None = None

    @cached_property
    def bounds(self) -> AABB:
        return bounds_of(self.solids)

    def backrest_of(self, seat: Seat) -> float:
        return self.model.backrest_angle_rad if seat.backrest_rad is None else seat.backrest_rad

    def ceiling_z(self, x: float, y: float) -> float | None:
        """Height of the cabin ceiling above (x, y): measured for a real vehicle, the roof liner otherwise."""

        if self.ceiling is not None:
            return self.ceiling.at(x, y)

        liners = [z for z in self.zones_of(ZoneKind.ROOF_LINER) if z.region.minimum[0] <= x <= z.region.maximum[0]]
        return min((z.region.minimum[2] for z in liners), default=None)

    def zones_of(self, kind: ZoneKind) -> list[Zone]:
        return [z for z in self.zones if z.kind == kind]

    def seat(self, position: SeatPosition) -> Seat | None:
        return next((s for s in self.seats if s.position == position), None)


# --------------------------------------------------------------------------- catalogue sampling


def sample_vehicle_model(vehicle_type: VehicleType, variant: int) -> VehicleModel:
    """Deterministic catalogue model `variant` of `vehicle_type`."""
    family = f"vehicle_{vehicle_type.value}"
    rng = variant_rng(family, variant)
    p = TYPE_PROFILES[vehicle_type]
    draw = lambda r: float(rng.uniform(*r))  # noqa: E731
    powertrains = list(POWERTRAIN_WEIGHTS)
    weights = np.array([POWERTRAIN_WEIGHTS[k] for k in powertrains])
    return VehicleModel(
        model_id=asset_id(family, variant),
        vehicle_type=vehicle_type,
        powertrain=powertrains[rng.choice(len(powertrains), p=weights / weights.sum())],
        width=draw(p.width),
        height=draw(p.height),
        wheelbase=draw(p.wheelbase),
        rear_overhang=draw(p.rear_overhang),
        front_overhang=draw(p.front_overhang),
        ground_clearance=draw(p.ground_clearance),
        wheel_radius=draw(p.wheel_radius),
        tire_width=draw(p.tire_width),
        belt_height=draw(p.belt_height),
        hood_height=draw(p.hood_height),
        h_point_rise=draw(p.h_point_rise),
        seat_rows=3 if rng.random() < p.third_row_probability else 2,
        rear_bench_seats=2 if (vehicle_type == VehicleType.PICKUP and rng.random() < 0.3) else 3,
        backrest_angle_rad=np.deg2rad(rng.uniform(20.0, 27.0)),
        body_gauge=draw(CONSTRUCTION.body_gauge_range),
        engine_block=Material.CAST_IRON if rng.random() < 0.4 else Material.ALUMINIUM,
    )


def model_from_id(model_id: str) -> VehicleModel:
    """Catalogue model from its id, e.g. 'vehicle_suv/017' (stands in for make / model recognition)."""
    family, variant = model_id.split("/")
    return sample_vehicle_model(VehicleType(family.removeprefix("vehicle_")), int(variant))


def build_vehicle(model: VehicleModel, options: VehicleOptions = VehicleOptions()) -> Vehicle:
    return _VehicleBuilder(model, options).build()


# --------------------------------------------------------------------------- part helpers


def _panel_between(
    x0: float, z0: float, x1: float, z1: float, y_center: float, width: float, thickness: float, material: Material
) -> Solid:
    """Flat panel in the x-z plane from (x0, z0) to (x1, z1), extending `width` along y."""
    dx, dz = x1 - x0, z1 - z0
    length = float(np.hypot(dx, dz))
    pitch = -np.arctan2(dz, dx)
    return box(
        ((x0 + x1) / 2, y_center, (z0 + z1) / 2), (length, width, thickness), material, rotation_from_euler(pitch=pitch)
    )


def _span(a: float, b: float) -> tuple[float, float]:
    """(center, size) of an interval given by its two ends in any order."""
    return 0.5 * (a + b), abs(b - a)


def _aabb(x: Range, y: Range, z: Range) -> AABB:
    return AABB(np.array([min(x), min(y), min(z)]), np.array([max(x), max(y), max(z)]))


def _box_between(x: Range, y: Range, z: Range, material: Material, displaced: Material = Material.AIR) -> Solid:
    (cx, sx), (cy, sy), (cz, sz) = _span(*x), _span(*y), _span(*z)
    return box((cx, cy, cz), (sx, sy, sz), material, displaced=displaced)


def _hollow_between(x: Range, y: Range, z: Range, wall: float, material: Material) -> list[Solid]:
    (cx, sx), (cy, sy), (cz, sz) = _span(*x), _span(*y), _span(*z)
    return hollow_box((cx, cy, cz), (sx, sy, sz), wall, material)


BALANCE_WEIGHT_SIZE_M = (0.05, 0.008, 0.012)
"""Clip-on lead wheel weight (~50 g): tangential, radial, axial extent. A regular high-Z vehicle part."""


def _balance_weight(center: np.ndarray, axis: np.ndarray, rim_inner_radius: float, half_width: float) -> Solid:
    """Lead weight clipped inside the rim barrel, at an angle that depends on the wheel (balancing varies)."""
    reference = Z_AXIS if abs(axis @ Z_AXIS) < 0.9 else X_AXIS
    u = np.cross(axis, reference)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angle = float(np.mod(7.0 * center[0] + 13.0 * center[1], 2 * np.pi))
    radial = np.cos(angle) * u + np.sin(angle) * v
    tangential = np.cross(axis, radial)
    position = (
        center + radial * (rim_inner_radius - 0.5 * BALANCE_WEIGHT_SIZE_M[1] - 0.001) - axis * (half_width - 0.06)
    )
    return box(position, BALANCE_WEIGHT_SIZE_M, Material.LEAD, np.column_stack([tangential, radial, axis]))


def wheel_solids(
    center: np.ndarray,
    axis: np.ndarray,
    radius: float,
    width: float,
    rim_material: Material = Material.ALUMINIUM,
    with_brake: bool = True,
) -> list[Solid]:
    """Tyre (rubber, steel belt, air cavity), rim barrel and disc, brake disc and hub."""
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * width
    tread = 0.015
    belt_outer, belt_inner = radius - 0.006, radius - 0.0075
    rim_radius = radius - 0.11
    solids = [
        cylinder_along(center, axis, radius, width, Material.RUBBER),
        cylinder_along(center, axis, belt_outer, width - 0.03, Material.STEEL, displaced=Material.RUBBER),
        cylinder_along(center, axis, belt_inner, width - 0.03, Material.RUBBER, displaced=Material.STEEL),
        cylinder_along(center, axis, radius - tread, width - 0.02, Material.AIR, displaced=Material.RUBBER),
        # Rim barrel (annulus) and wheel disc, inside the tyre cavity.
        cylinder_along(center, axis, rim_radius, width - 0.03, rim_material),
        cylinder_along(center, axis, rim_radius - 0.006, width - 0.03, Material.AIR, displaced=rim_material),
    ]
    disc_center = center + axis * (half - 0.04)
    solids.append(cylinder_along(disc_center, axis, rim_radius - 0.007, 0.02, rim_material))
    solids.append(_balance_weight(center, axis=axis, rim_inner_radius=rim_radius - 0.006, half_width=half))

    if with_brake:
        brake_center = center - axis * 0.01
        solids.append(cylinder_along(brake_center, axis, min(0.15, rim_radius - 0.03), 0.025, Material.CAST_IRON))
        hub_center = center - axis * (half - 0.04)
        solids.append(cylinder_along(hub_center, axis, 0.05, 0.05, Material.STEEL))

    return solids


# --------------------------------------------------------------------------- builder


@dataclass
class _VehicleBuilder:
    model: VehicleModel
    options: VehicleOptions
    c: Construction = CONSTRUCTION
    solids: list[Solid] = field(default_factory=list)
    zones: list[Zone] = field(default_factory=list)
    seats: list[Seat] = field(default_factory=list)

    def __post_init__(self) -> None:
        m, c = self.model, self.c
        self.profile = TYPE_PROFILES[m.vehicle_type]
        self.electric = m.powertrain == Powertrain.ELECTRIC
        self.length = m.length
        self.half_w = m.width / 2
        self.x_rear_axle = m.rear_overhang
        self.x_front_axle = m.rear_overhang + m.wheelbase
        self.x_firewall = self.x_front_axle - self.profile.firewall_behind_front_axle
        self.front_hx = self.x_firewall - c.front_seat_to_firewall
        self.rear_hx = self.front_hx - c.front_to_rear_seat
        self.third_hx = self.rear_hx - c.rear_to_third_seat
        self.last_hx = self.third_hx if m.seat_rows == 3 else self.rear_hx
        raise_ = c.floor_raise_electric if self.electric else c.floor_raise_combustion
        self.floor_z = m.ground_clearance + raise_
        self.floor_top = self.floor_z + c.carpet_thickness
        self.belt = m.belt_height
        self.roof = m.height
        self.tunnel_half_width = 0.0 if self.electric else 0.13
        self.raised_floor_z = (
            self.floor_z if self.electric else max(self.floor_z, m.ground_clearance + 0.02 + c.fuel_tank_height + 0.002)
        )
        self.rear_seat_front_x = self.rear_hx + 0.28
        # Longitudinal end of the passenger cabin (bulkhead / last backrest).
        self.cabin_rear_x = self.last_hx - (0.55 if self.profile.open_bed else 0.48)
        self.cargo_floor_z = (
            m.ground_clearance + 0.33
            if self.profile.separate_trunk
            else 2 * m.wheel_radius + 0.04
            if self.profile.open_bed
            else self.floor_z + 0.12
        )
        self.roof_front_x = self.front_hx + (
            0.30 if m.vehicle_type in (VehicleType.SEDAN, VehicleType.HATCHBACK) else 0.45
        )
        self.roof_rear_x = (
            self.rear_hx - 0.30
            if self.profile.separate_trunk
            else self.cabin_rear_x + 0.05
            if self.profile.open_bed
            else 0.20
        )
        self.deck_x = self.rear_hx - 0.85
        # Front end of the flat cabin floor: the firewall, or the front wheel houses on short-nosed vans.
        self.cabin_front_x = min(self.x_firewall, self.x_front_axle - self.model.wheel_radius - 0.03)
        # Cargo floor width is limited by the rear wheel houses.
        self.cargo_half_width = self.half_w - 0.08 - self.model.tire_width

    # ------------------------------------------------------------------ orchestration
    def build(self) -> Vehicle:
        self._body_shell()
        self._wheel_houses()
        self._glazing_and_pillars()
        self._doors()
        self._cabin_floor()
        self._dashboard_and_steering()
        self._seats()
        self._rear_structure()
        self._bumpers()
        self._wheels_and_axles()

        if self.electric:
            self._electric_drive()

        else:
            self._combustion_drive()

        self._fuel_or_battery_storage()
        self._cabin_zones()
        return Vehicle(model=self.model, options=self.options, solids=self.solids, seats=self.seats, zones=self.zones)

    def _add(self, *parts: Solid | list[Solid]) -> None:
        for part in parts:
            self.solids.extend(part if isinstance(part, list) else [part])

    def _zone(
        self,
        name: str,
        kind: ZoneKind,
        x: Range,
        y: Range,
        z: Range,
        host: Material = Material.AIR,
        min_size: float = 0.03,
    ) -> None:
        region = _aabb(x, y=y, z=z)

        if np.all(region.size >= min_size):
            self.zones.append(Zone(name=name, kind=kind, region=region, host=host))

    # ------------------------------------------------------------------ body
    def _body_shell(self) -> None:
        m, c, hw, g = self.model, self.c, self.half_w, self.model.body_gauge
        arch_top = 2 * m.wheel_radius + 0.04
        sill_top = self.floor_z + 0.06
        arches = [
            (self.x_rear_axle - m.wheel_radius - 0.04, self.x_rear_axle + m.wheel_radius + 0.04),
            (self.x_front_axle - m.wheel_radius - 0.04, self.x_front_axle + m.wheel_radius + 0.04),
        ]
        lower_segments = [(0.12, arches[0][0]), (arches[0][1], arches[1][0]), (arches[1][1], self.length - 0.2)]

        for side in (1.0, -1.0):
            y_skin = (side * (hw - g), side * hw)
            top = self.belt if not self.profile.open_bed else self.cargo_floor_z + 0.48
            self._add(_box_between((0.12, self.length - 0.2), y_skin, (arch_top, top), material=Material.STEEL))

            if self.profile.open_bed and self.belt > top + 0.01:  # Cab sides above the bed rail.
                self._add(
                    _box_between(
                        (self.cabin_rear_x, self.length - 0.2),
                        y_skin,
                        (self.cargo_floor_z + 0.48, self.belt),
                        material=Material.STEEL,
                    )
                )

            for x0, x1 in lower_segments:
                if x1 - x0 > 0.05:
                    self._add(_box_between((x0, x1), y_skin, (sill_top, arch_top), material=Material.STEEL))

            sill_y = (side * (hw - 0.13), side * (hw - 0.01))
            self._add(
                _hollow_between(
                    (arches[0][1], arches[1][0]),
                    sill_y,
                    (m.ground_clearance + 0.01, sill_top),
                    wall=c.structural_gauge,
                    material=Material.STEEL,
                )
            )

        # Roof panel, side roof rails and headliner.
        roof_x = (self.roof_rear_x, self.roof_front_x)
        self._add(_box_between(roof_x, (-hw + 0.06, hw - 0.06), (self.roof - g, self.roof), material=Material.STEEL))

        for side in (1.0, -1.0):
            self._add(
                _hollow_between(
                    roof_x,
                    (side * (hw - 0.10), side * (hw - 0.04)),
                    (self.roof - 0.07, self.roof - 0.01),
                    wall=c.structural_gauge,
                    material=Material.STEEL,
                )
            )

        liner_z = self.roof - c.roof_liner_gap
        self._add(
            _box_between(roof_x, (-hw + 0.11, hw - 0.11), (liner_z - 0.004, liner_z), material=Material.POLYPROPYLENE)
        )
        self._zone(
            "roof_liner",
            ZoneKind.ROOF_LINER,
            x=(roof_x[0] + 0.05, roof_x[1] - 0.05),
            y=(-hw + 0.12, hw - 0.12),
            z=(liner_z + 0.002, self.roof - g - 0.002),
            min_size=0.02,
        )
        # Hood (sloping) and firewall.
        cowl_z = self.belt - 0.03
        self._add(
            _panel_between(
                x0=self.length - 0.15,
                z0=m.hood_height,
                x1=self.x_firewall + 0.15,
                z1=cowl_z,
                y_center=0.0,
                width=2 * hw - 0.12,
                thickness=g,
                material=Material.STEEL,
            )
        )
        firewall_half = hw - 0.08 - m.tire_width
        self._add(
            _box_between(
                (self.x_firewall, self.x_firewall + 0.001),
                (-firewall_half, firewall_half),
                (self.floor_z, cowl_z - 0.05),
                material=Material.STEEL,
            )
        )

    def hood_z_at(self, x: float) -> float:
        """Underside height of the hood at longitudinal position x."""
        x_front, x_rear = self.length - 0.15, self.x_firewall + 0.15
        t = np.clip((x - x_rear) / (x_front - x_rear), 0.0, 1.0)
        return float((self.belt - 0.03) + t * (self.model.hood_height - (self.belt - 0.03)))

    def _glazing_and_pillars(self) -> None:
        c, hw, sg = self.c, self.half_w, self.c.structural_gauge
        top = self.roof - 0.03
        # Windshield and A-pillars.
        ws_base = (self.x_firewall + 0.15, self.belt + 0.02)
        self._add(
            _panel_between(*ws_base, self.roof_front_x, top, 0.0, 2 * hw - 0.22, c.glass_windshield, Material.GLASS)
        )

        for side in (1.0, -1.0):
            y = side * (hw - 0.07)
            self._add(_panel_between(*ws_base, self.roof_front_x, top, y, 0.06, 0.06, Material.STEEL))

        # Rear glazing: sedan backlight + C-pillars, otherwise near-vertical hatch / cab glass.
        if self.profile.separate_trunk:
            self._add(
                _panel_between(
                    x0=self.roof_rear_x,
                    z0=top,
                    x1=self.deck_x,
                    z1=self.belt + 0.03,
                    y_center=0.0,
                    width=2 * hw - 0.22,
                    thickness=c.glass_side,
                    material=Material.GLASS,
                )
            )

            for side in (1.0, -1.0):
                self._add(
                    _panel_between(
                        x0=self.roof_rear_x,
                        z0=top,
                        x1=self.deck_x,
                        z1=self.belt + 0.03,
                        y_center=side * (hw - 0.07),
                        width=0.06,
                        thickness=0.06,
                        material=Material.STEEL,
                    )
                )

        else:
            x_back = self.cabin_rear_x if self.profile.open_bed else 0.12
            x_top = x_back + (0.02 if self.profile.open_bed else 0.08)
            self._add(
                _panel_between(
                    x0=x_back + 0.01,
                    z0=self.belt + 0.04,
                    x1=x_top,
                    z1=top,
                    y_center=0.0,
                    width=2 * hw - 0.22,
                    thickness=c.glass_side,
                    material=Material.GLASS,
                )
            )

            for side in (1.0, -1.0):
                self._add(
                    _hollow_between(
                        (x_back - 0.03, x_back + 0.05),
                        (side * (hw - 0.10), side * (hw - 0.04)),
                        (self.belt, top),
                        wall=sg,
                        material=Material.STEEL,
                    )
                )

        # B-pillars and side windows.
        b_x = (self.front_hx - 0.32, self.front_hx - 0.24)
        window_front = (b_x[1] + 0.01, self.roof_front_x + 0.25)

        if self.profile.separate_trunk:
            window_rear = (self.roof_rear_x, b_x[0] - 0.01)
            self._c_pillar_panels()

        elif self.profile.open_bed:
            window_rear = (self.cabin_rear_x + 0.06, b_x[0] - 0.01)

        else:  # Rear door glass continues as quarter glass up to the D-pillar.
            window_rear = (0.18, b_x[0] - 0.01)

        for side in (1.0, -1.0):
            self._add(
                _hollow_between(
                    b_x,
                    (side * (hw - 0.11), side * (hw - 0.01)),
                    (self.floor_z + 0.06, top),
                    wall=sg,
                    material=Material.STEEL,
                )
            )
            y_glass = (side * (hw - 0.027), side * (hw - 0.027 + c.glass_side))

            for x_range in (window_front, window_rear):
                if x_range[1] - x_range[0] > 0.1:
                    self._add(_box_between(x_range, y_glass, (self.belt, top - 0.02), material=Material.GLASS))

    def _c_pillar_panels(self, steps: int = 4) -> None:
        """Sedan side panels between the sloping backlight and the rear side window (staircase approximation)."""
        hw, g = self.half_w, self.model.body_gauge
        top = self.roof - 0.03
        step = (top - self.belt) / steps

        for side in (1.0, -1.0):
            y = (side * (hw - g), side * hw)

            for k in range(steps):
                z_mid = self.belt + (k + 0.5) * step
                x_line = self.deck_x + (z_mid - self.belt) / (top - self.belt) * (self.roof_rear_x - self.deck_x)

                if self.roof_rear_x - x_line > 0.01:
                    self._add(
                        _box_between(
                            (x_line, self.roof_rear_x),
                            y,
                            (self.belt + k * step, self.belt + (k + 1) * step),
                            material=Material.STEEL,
                        )
                    )

    def _wheel_houses(self) -> None:
        """Inner wheel-house panels closing the wheel arches towards the cabin and cargo area."""
        m, hw, g = self.model, self.half_w, self.model.body_gauge
        arch_top = 2 * m.wheel_radius + 0.04
        inner = hw - 0.055 - m.tire_width

        for x_axle in (self.x_rear_axle, self.x_front_axle):
            x = (x_axle - m.wheel_radius - 0.04, x_axle + m.wheel_radius + 0.04)

            for side in (1.0, -1.0):
                self._add(
                    _box_between(
                        x,
                        (side * inner, side * (inner + g)),
                        (m.ground_clearance + 0.05, arch_top),
                        material=Material.STEEL,
                    )
                )
                self._add(
                    _box_between(
                        x, (side * (inner + g), side * (hw - g)), (arch_top - g, arch_top), material=Material.STEEL
                    )
                )

    def _doors(self) -> None:
        c, hw = self.c, self.half_w
        front_door_end = min(self.x_firewall + 0.05, self.x_front_axle - self.model.wheel_radius - 0.06)
        door_ranges = [(self.front_hx - 0.24, front_door_end), (self.rear_hx - 0.25, self.front_hx - 0.32)]
        beam_z = self.floor_z + 0.30

        for side, side_name in ((1.0, "left"), (-1.0, "right")):
            y_inner = side * (hw - c.door_depth)

            for door_index, (x0, x1) in enumerate(door_ranges):
                self._add(
                    _box_between(
                        (x0, x1),
                        (y_inner, y_inner + side * self.model.body_gauge),
                        (self.floor_z + 0.065, self.belt - 0.01),
                        material=Material.STEEL,
                    )
                )
                y_trim = y_inner - side * 0.004
                self._add(
                    _box_between(
                        (x0, x1),
                        (y_trim, y_trim - side * c.trim_thickness),
                        (self.floor_z + 0.07, self.belt),
                        material=Material.POLYPROPYLENE,
                    )
                )
                y_beam = side * (hw - 0.045)
                self._add(
                    tube_between((x0 + 0.05, y_beam, beam_z), (x1 - 0.05, y_beam, beam_z), 0.018, 0.002, Material.STEEL)
                )

                if door_index == 0:  # Loudspeaker magnet low in the front door.
                    self._add(
                        cylinder_along(
                            (x1 - 0.15, side * (hw - 0.08), self.floor_z + 0.13), Y_AXIS, 0.04, 0.025, Material.STEEL
                        )
                    )

                y_zone = (side * (hw - c.door_depth + 0.004), side * (hw - 0.006))
                self._zone(
                    f"door_{'front' if door_index == 0 else 'rear'}_{side_name}",
                    ZoneKind.DOOR_CAVITY,
                    x=(x0 + 0.05, x1 - 0.05),
                    y=y_zone,
                    z=(beam_z + 0.03, self.belt - 0.04),
                )

    def _cabin_floor(self) -> None:
        c, hw = self.c, self.half_w
        x_main = (self.rear_seat_front_x, self.cabin_front_x)
        inner_y = (-hw + 0.13, hw - 0.13)
        self._add(_box_between(x_main, inner_y, (self.floor_z - 0.001, self.floor_z), material=Material.STEEL))
        # Raised floor (heel kick) over the fuel tank under the rear seat, between the rear wheel houses.
        x_raised = (self.cabin_rear_x, self.rear_seat_front_x)
        raised_y = (-self.cargo_half_width, self.cargo_half_width)
        self._add(
            _box_between(
                x_raised, raised_y, (self.raised_floor_z, self.raised_floor_z + 0.001), material=Material.STEEL
            )
        )

        if self.raised_floor_z > self.floor_z + 0.01:
            self._add(
                _box_between(
                    (self.rear_seat_front_x, self.rear_seat_front_x + 0.001),
                    raised_y,
                    (self.floor_z, self.raised_floor_z),
                    material=Material.STEEL,
                )
            )

        # Carpet either side of the transmission tunnel.
        for side in (1.0, -1.0):
            y = (side * (self.tunnel_half_width + 0.002), side * (hw - 0.135))
            self._add(_box_between(x_main, y, (self.floor_z + 0.0005, self.floor_top), material=Material.FABRIC))
            harness_y = side * (hw - 0.16)
            harness_start = max(self.cabin_rear_x, self.x_rear_axle + self.model.wheel_radius + 0.05)
            self._add(
                cylinder_between(
                    (harness_start, harness_y, self.floor_top + 0.01),
                    (self.cabin_front_x - 0.05, harness_y, self.floor_top + 0.01),
                    0.008,
                    Material.COPPER,
                )
            )

        if self.tunnel_half_width > 0:
            self._add(
                _hollow_between(
                    x_main,
                    (-self.tunnel_half_width, self.tunnel_half_width),
                    (self.floor_z + 0.001, self.floor_z + c.tunnel_height),
                    wall=0.001,
                    material=Material.STEEL,
                )
            )

    def _dashboard_and_steering(self) -> None:
        hw, fw, belt = self.half_w, self.x_firewall, self.belt
        self._add(
            _hollow_between(
                (fw - 0.50, fw - 0.002),
                (-hw + 0.135, hw - 0.135),
                (belt - 0.33, belt + 0.02),
                wall=0.003,
                material=Material.POLYPROPYLENE,
            )
        )
        self._add(
            tube_between(
                (fw - 0.28, -hw + 0.15, belt - 0.10), (fw - 0.28, hw - 0.15, belt - 0.10), 0.03, 0.002, Material.STEEL
            )
        )
        self._add(
            _hollow_between(
                (fw - 0.24, fw - 0.02),
                (-0.20, 0.20),
                (belt - 0.31, belt - 0.14),
                wall=0.003,
                material=Material.POLYPROPYLENE,
            )
        )
        y_driver, y_passenger = self.seat_y(SeatPosition.FRONT_LEFT), self.seat_y(SeatPosition.FRONT_RIGHT)
        self._add(
            _box_between(
                (fw - 0.47, fw - 0.37),
                (y_driver - 0.15, y_driver + 0.15),
                (belt - 0.12, belt - 0.01),
                material=Material.ELECTRONICS,
            )
        )
        self._add(
            _box_between(
                (fw - 0.475, fw - 0.325),
                (y_passenger - 0.125, y_passenger + 0.125),
                (belt - 0.10, belt - 0.01),
                material=Material.STEEL,
            )
        )
        self._add(
            _hollow_between(
                (fw - 0.49, fw - 0.31),
                (y_passenger - 0.175, y_passenger + 0.175),
                (belt - 0.315, belt - 0.165),
                wall=0.003,
                material=Material.POLYPROPYLENE,
            )
        )
        self._zone(
            "dashboard",
            ZoneKind.DASHBOARD,
            x=(fw - 0.30, fw - 0.01),
            y=(-hw + 0.145, -0.21),
            z=(belt - 0.32, belt - 0.14),
        )
        # Steering column and wheel (rim ring + airbag hub), tilted ~25 degrees from vertical.
        wheel_center = np.array([self.front_hx + 0.40, y_driver, belt - 0.04])
        axis = np.array([np.cos(np.deg2rad(25.0)), 0.0, np.sin(np.deg2rad(25.0))])
        self._add(
            tube_between(wheel_center + 0.04 * axis, (fw - 0.10, y_driver, belt - 0.18), 0.022, 0.002, Material.STEEL)
        )
        self._add(
            cylinder_along(wheel_center, axis, 0.19, 0.03, Material.POLYAMIDE),
            cylinder_along(wheel_center, axis, 0.16, 0.03, Material.AIR, displaced=Material.POLYAMIDE),
            cylinder_along(wheel_center, axis, 0.08, 0.06, Material.ALUMINIUM),
        )

    # ------------------------------------------------------------------ seats
    def seat_y(self, position: SeatPosition) -> float:
        outboard = 0.205 * self.model.width

        if position.value.endswith("left"):
            return outboard

        if position.value.endswith("right"):
            return -outboard

        return 0.0

    def _footwell_z(self, row: int) -> float:
        """Floor under an occupant's feet. The raised floor over the fuel tank starts at the front edge of the
        second-row seat (`_cabin_floor`): front and second-row feet rest on the main floor, third-row feet on it."""
        return self.floor_top if row <= 2 else max(self.floor_top, self.raised_floor_z)

    def _row_positions(self, row: int) -> tuple[SeatPosition, ...]:
        seats = _ROW_SEATS[row]
        three_abreast = (row == 2 and self.model.rear_bench_seats == 3) or (
            row == 3 and self.model.vehicle_type == VehicleType.VAN
        )
        return seats if three_abreast or row == 1 else tuple(s for s in seats if "center" not in s.value)

    def _seats(self) -> None:
        rows = [(1, self.front_hx, self.floor_z + self.model.h_point_rise)]
        rear_hz = max(
            self.floor_z + self.model.h_point_rise + 0.03,
            self.raised_floor_z + 0.004 + self.c.cushion_below_h_point + self.c.cushion_thickness + 0.002,
        )
        rows.append((2, self.rear_hx, rear_hz))

        if self.model.seat_rows == 3:
            rows.append((3, self.third_hx, rear_hz + 0.05))

        for row, hx, hz in rows:
            positions = self._row_positions(row)
            knee_room = (self.x_firewall - 0.50) if row == 1 else (rows[row - 2][1] - 0.22)

            for position in positions:
                hy = self.seat_y(position)
                self.seats.append(
                    Seat(
                        position=position,
                        row=row,
                        h_point=np.array([hx, hy, hz]),
                        floor_z=self._footwell_z(row),
                        knee_room_x=knee_room,
                        is_driver=position == SeatPosition.FRONT_LEFT,
                    )
                )

            if row == 1:
                for position in positions:
                    self._bucket_seat(hx, hy=self.seat_y(position), hz=hz)

            else:
                self._bench(row, hx=hx, hz=hz, positions=positions)

    def _cushion_z(self, hz: float) -> Range:
        top = hz - self.c.cushion_below_h_point
        return top - self.c.cushion_thickness, top

    def _backrest(self, hx: float, hy: float, hz: float, width: float, foam: Material) -> tuple[np.ndarray, np.ndarray]:
        """Add a reclined backrest with frame tubes; return (top-centre point, backrest up-axis)."""
        beta = self.model.backrest_angle_rad
        up = np.array([-np.sin(beta), 0.0, np.cos(beta)])
        forward = np.array([np.cos(beta), 0.0, np.sin(beta)])
        bottom_front = np.array([hx - 0.12, hy, self._cushion_z(hz)[1]])
        height, thickness = 0.60, 0.10
        center = bottom_front - 0.5 * thickness * forward + 0.5 * height * up
        rotation = rotation_from_euler(pitch=-beta)
        self._add(box(center, (thickness, width, height), foam, rotation))

        for dy in (-0.5 * width + 0.03, 0.5 * width - 0.03):
            frame = tube_between(
                center + (0, dy, 0) - 0.27 * up, center + (0, dy, 0) + 0.27 * up, 0.01, 0.0015, Material.STEEL
            )
            self._add([frame[0].with_displaced(foam), frame[1]])

        return center + 0.5 * height * up, up

    def _headrest(self, top: np.ndarray, up: np.ndarray, hy: float) -> None:
        head_center = top + 0.14 * up
        self._add(
            box(
                (head_center[0], hy, head_center[2]),
                (0.10, 0.26, 0.18),
                Material.POLYURETHANE_FOAM,
                rotation_from_euler(pitch=-self.model.backrest_angle_rad),
            )
        )

        for dy in (-0.07, 0.07):
            self._add(
                cylinder_between(
                    (top[0], hy + dy, top[2] + 0.002),
                    (head_center[0] - 0.09 * up[0], hy + dy, head_center[2] - 0.09 * up[2]),
                    0.006,
                    Material.STEEL,
                )
            )

    def _bucket_seat(self, hx: float, hy: float, hz: float) -> None:
        z_cushion = self._cushion_z(hz)
        self._add(
            _box_between((hx - 0.11, hx + 0.37), (hy - 0.25, hy + 0.25), z_cushion, material=Material.POLYURETHANE_FOAM)
        )
        pan_z = (z_cushion[0] - 0.003, z_cushion[0] - 0.001)
        self._add(_box_between((hx - 0.10, hx + 0.34), (hy - 0.23, hy + 0.23), pan_z, material=Material.STEEL))
        rail_z = (self.floor_top + 0.001, self.floor_top + 0.04)

        for dy in (-0.19, 0.19):
            self._add(
                _box_between(
                    (hx - 0.175, hx + 0.375), (hy + dy - 0.015, hy + dy + 0.015), rail_z, material=Material.STEEL
                )
            )
            self._add(
                _box_between(
                    (hx - 0.12, hx + 0.32),
                    (hy + dy - 0.0015, hy + dy + 0.0015),
                    (rail_z[1] + 0.001, pan_z[0] - 0.001),
                    material=Material.STEEL,
                )
            )

        top, up = self._backrest(hx, hy=hy, hz=hz, width=0.50, foam=Material.POLYURETHANE_FOAM)
        self._headrest(top, up=up, hy=hy)
        self._zone(
            f"under_seat_{'left' if hy > 0 else 'right'}",
            ZoneKind.UNDER_FRONT_SEAT,
            x=(hx - 0.10, hx + 0.30),
            y=(hy - 0.17, hy + 0.17),
            z=(rail_z[1] + 0.003, pan_z[0] - 0.003),
        )
        self._zone(
            f"seat_surface_front_{'left' if hy > 0 else 'right'}",
            ZoneKind.SEAT_SURFACE,
            x=(hx - 0.05, hx + 0.35),
            y=(hy - 0.22, hy + 0.22),
            z=(z_cushion[1] + 0.002, z_cushion[1] + 0.40),
        )

        if hy < 0:  # Passenger footwell.
            self._zone(
                "footwell_front_right",
                ZoneKind.FOOTWELL,
                x=(hx + 0.42, self.x_firewall - 0.08),
                y=(hy - 0.20, hy + 0.20),
                z=(self.floor_top + 0.002, self.belt - 0.34),
            )

    def _bench(self, row: int, hx: float, hz: float, positions: tuple[SeatPosition, ...]) -> None:
        hw = self.half_w
        over_wheels = hx - 0.50 < self.x_rear_axle + self.model.wheel_radius + 0.05
        width = 2 * (self.cargo_half_width - 0.02) if over_wheels else 2 * hw - 0.40
        z_cushion = self._cushion_z(hz)
        self._add(
            _box_between(
                (hx - 0.11, hx + 0.37), (-width / 2, width / 2), z_cushion, material=Material.POLYURETHANE_FOAM
            )
        )
        pan_z = (z_cushion[0] - 0.003, z_cushion[0] - 0.001)
        self._add(
            _box_between((hx - 0.10, hx + 0.34), (-width / 2 + 0.02, width / 2 - 0.02), pan_z, material=Material.STEEL)
        )
        top, up = self._backrest(hx, hy=0.0, hz=hz, width=width, foam=Material.POLYURETHANE_FOAM)

        for position in positions:
            self._headrest(top, up=up, hy=self.seat_y(position))

        support_z = self.raised_floor_z + 0.002 if row == 2 else self.cargo_floor_z + 0.002
        self._zone(
            f"under_seat_row{row}",
            ZoneKind.UNDER_REAR_SEAT,
            x=(hx - 0.08, hx + 0.32),
            y=(-width / 2 + 0.05, width / 2 - 0.05),
            z=(support_z + 0.002, pan_z[0] - 0.003),
            min_size=0.04,
        )

        for position in positions:
            hy = self.seat_y(position)
            self._zone(
                f"seat_surface_{position.value}",
                ZoneKind.SEAT_SURFACE,
                x=(hx - 0.05, hx + 0.35),
                y=(hy - 0.20, hy + 0.20),
                z=(z_cushion[1] + 0.002, z_cushion[1] + 0.40),
            )

        if row == self.model.seat_rows:
            return

        self._zone(
            f"rear_seat_area_row{row}",
            ZoneKind.REAR_SEAT_AREA,
            x=(hx - 0.12, hx + 0.48),
            y=(-width / 2 + 0.02, width / 2 - 0.02),
            z=(z_cushion[1] + 0.003, min(z_cushion[1] + 0.48, self.roof - 0.10)),
        )

    # ------------------------------------------------------------------ rear structure / cargo
    def _rear_structure(self) -> None:
        m, c, hw, g = self.model, self.c, self.half_w, self.model.body_gauge
        inner_y = (-hw + 0.12, hw - 0.12)
        rear_x = 0.185

        if self.profile.open_bed:
            self._pickup_bed()
            return

        # Rear panel behind the bumper beam; for hatches it is the lower tailgate.
        self._add(
            _box_between(
                (rear_x, rear_x + g), inner_y, (m.ground_clearance + 0.30, self.belt + 0.02), material=Material.STEEL
            )
        )
        cargo_front = (self.rear_hx - 0.50) if self.profile.separate_trunk else (self.last_hx - 0.48)
        inner_y = (-self.cargo_half_width, self.cargo_half_width)

        if self.profile.separate_trunk:
            self._add(
                _box_between(
                    (rear_x, self.deck_x),
                    (-hw + 0.06, hw - 0.06),
                    (self.belt + 0.02, self.belt + 0.02 + g),
                    material=Material.STEEL,
                )
            )
            self._add(
                _box_between(
                    (cargo_front - 0.001, cargo_front),
                    inner_y,
                    (self.cargo_floor_z, self.belt - 0.05),
                    material=Material.STEEL,
                )
            )
            self._add(
                _box_between(
                    (self.deck_x, cargo_front), inner_y, (self.belt, self.belt + 0.008), material=Material.PAPER
                )
            )
            cargo_top = self.belt - 0.01

        else:
            cargo_top = self.roof - 0.10 if m.vehicle_type == VehicleType.VAN else self.belt + 0.05

        floor_z = self.cargo_floor_z
        x_cargo = (rear_x + 0.01, cargo_front - 0.005)
        self._add(_box_between(x_cargo, inner_y, (floor_z - 0.006, floor_z), material=Material.WOOD))
        has_well = not self.electric and m.vehicle_type in (VehicleType.SEDAN, VehicleType.HATCHBACK, VehicleType.SUV)

        if has_well:
            self._spare_well(rear_x + 0.02, floor_z - 0.006)

        if self.options.false_floor and m.vehicle_type in (VehicleType.SUV, VehicleType.VAN):
            false_z = floor_z + c.false_floor_height
            self._add(_box_between(x_cargo, inner_y, (false_z, false_z + 0.012), material=Material.WOOD))
            self._zone(
                "false_floor",
                ZoneKind.FALSE_FLOOR,
                x=(x_cargo[0] + 0.01, x_cargo[1] - 0.01),
                y=(inner_y[0] + 0.01, inner_y[1] - 0.01),
                z=(floor_z + 0.002, false_z - 0.002),
            )
            floor_z = false_z + 0.012

        self._zone(
            "cargo_area",
            ZoneKind.CARGO_AREA,
            x=(x_cargo[0] + 0.01, x_cargo[1] - 0.01),
            y=(inner_y[0] + 0.02, inner_y[1] - 0.02),
            z=(floor_z + 0.002, cargo_top),
        )

    def _spare_well(self, x_start: float, top_z: float) -> None:
        m, g = self.model, self.model.body_gauge
        # The well must end in front of the rear axle beam.
        spare_radius = min(0.85 * m.wheel_radius, 0.5 * (self.x_rear_axle - 0.07 - x_start - 0.06))
        fits_spare = spare_radius >= self.c.min_spare_radius
        depth = self.c.spare_well_depth
        x = (x_start, x_start + 2 * spare_radius + 0.06)
        y = (-spare_radius - 0.03, spare_radius + 0.03)
        bottom = top_z - depth
        self._add(_box_between(x, y, (bottom - g, bottom), material=Material.STEEL))

        for wall_x in (x[0], x[1] - g):
            self._add(_box_between((wall_x, wall_x + g), y, (bottom, top_z - 0.001), material=Material.STEEL))

        for wall_y in (y[0], y[1] - g):
            self._add(
                _box_between(
                    (x[0] + g, x[1] - g), (wall_y, wall_y + g), (bottom, top_z - 0.001), material=Material.STEEL
                )
            )

        inner_x, inner_y = (x[0] + g + 0.002, x[1] - g - 0.002), (y[0] + g + 0.002, y[1] - g - 0.002)
        zone_bottom = bottom + 0.002

        if self.options.spare_wheel and fits_spare and m.powertrain != Powertrain.HYBRID:
            width = 0.125
            center = np.array([(x[0] + x[1]) / 2, 0.0, bottom + width / 2 + 0.002])
            self._add(
                wheel_solids(
                    center, axis=Z_AXIS, radius=spare_radius, width=width, rim_material=Material.STEEL, with_brake=False
                )
            )
            zone_bottom = bottom + width + 0.006

        elif m.powertrain == Powertrain.HYBRID:  # Hybrid: fuel tank sits in the well.
            tank = _hollow_between(
                inner_x, inner_y, (bottom + 0.005, top_z - 0.02), wall=0.004, material=Material.POLYPROPYLENE
            )
            wall = 0.004
            self._add(
                tank,
                self._fuel_fill(
                    (inner_x[0] + wall, inner_x[1] - wall),
                    y=(inner_y[0] + wall, inner_y[1] - wall),
                    z_bottom=bottom + 0.005 + wall,
                    z_top=top_z - 0.02 - wall,
                ),
            )
            return

        else:  # Tyre repair kit (compressor) in a corner.
            self._add(
                _box_between(
                    (inner_x[1] - 0.20, inner_x[1]),
                    (inner_y[1] - 0.15, inner_y[1]),
                    (bottom + 0.002, bottom + 0.10),
                    material=Material.POLYPROPYLENE,
                )
            )
            inner_y = (inner_y[0], inner_y[1] - 0.16)

        self._zone("spare_wheel_well", ZoneKind.SPARE_WHEEL_WELL, x=inner_x, y=inner_y, z=(zone_bottom, top_z - 0.004))

    def _pickup_bed(self) -> None:
        hw, g = self.half_w, self.model.body_gauge
        bed_x = (0.08, self.cabin_rear_x - 0.05)
        bed_floor, bed_top = self.cargo_floor_z, self.cargo_floor_z + 0.48
        inner_y = (-hw + 0.06, hw - 0.06)
        self._add(_box_between(bed_x, inner_y, (bed_floor - 0.0015, bed_floor), material=Material.STEEL))
        self._add(
            _hollow_between((bed_x[0], bed_x[0] + 0.03), inner_y, (bed_floor, bed_top), wall=g, material=Material.STEEL)
        )
        self._add(
            _box_between(
                (self.cabin_rear_x - 0.001, self.cabin_rear_x),
                (-hw + 0.02, hw - 0.02),
                (bed_floor, self.belt),
                material=Material.STEEL,
            )
        )

        for side in (1.0, -1.0):  # Inner bed walls.
            self._add(
                _box_between(
                    bed_x, (side * (hw - 0.05), side * (hw - 0.05 - g)), (bed_floor, bed_top), material=Material.STEEL
                )
            )

        self._add(
            _box_between(
                bed_x, (-hw + 0.02, hw - 0.02), (bed_top + 0.005, bed_top + 0.008), material=Material.ALUMINIUM
            )
        )
        floor_top = bed_floor

        if self.options.false_floor:
            false_z = bed_floor + self.c.false_floor_height
            self._add(
                _box_between((bed_x[0] + 0.035, bed_x[1]), inner_y, (false_z, false_z + 0.012), material=Material.WOOD)
            )
            self._zone(
                "false_floor",
                ZoneKind.FALSE_FLOOR,
                x=(bed_x[0] + 0.04, bed_x[1] - 0.01),
                y=(inner_y[0] + 0.02, inner_y[1] - 0.02),
                z=(bed_floor + 0.002, false_z - 0.002),
            )
            floor_top = false_z + 0.012

        self._zone(
            "cargo_area",
            ZoneKind.CARGO_AREA,
            x=(bed_x[0] + 0.04, bed_x[1] - 0.01),
            y=(inner_y[0] + 0.02, inner_y[1] - 0.02),
            z=(floor_top + 0.002, bed_top),
        )

    def _bumpers(self) -> None:
        m, hw = self.model, self.half_w
        z_beam = (m.ground_clearance + 0.24, m.ground_clearance + 0.36)
        z_fascia = (m.ground_clearance + 0.08, min(m.hood_height - 0.05, m.ground_clearance + 0.50))

        for name, x_fascia, x_beam, x_zone in (
            (
                "front",
                (self.length - 0.003, self.length),
                (self.length - 0.17, self.length - 0.09),
                (self.length - 0.085, self.length - 0.006),
            ),
            ("rear", (0.0, 0.003), (0.09, 0.17), (0.006, 0.085)),
        ):
            self._add(_box_between(x_fascia, (-hw + 0.05, hw - 0.05), z_fascia, material=Material.POLYPROPYLENE))
            self._add(
                _hollow_between(
                    x_beam,
                    (-hw + 0.15, hw - 0.15),
                    z_beam,
                    wall=0.002,
                    material=Material.ALUMINIUM if name == "front" else Material.STEEL,
                )
            )
            self._zone(
                f"bumper_{name}",
                ZoneKind.BUMPER,
                x=x_zone,
                y=(-hw + 0.25, hw - 0.25),
                z=(m.ground_clearance + 0.10, z_fascia[1] - 0.02),
            )

    def _wheels_and_axles(self) -> None:
        m, hw = self.model, self.half_w
        y_wheel = hw - 0.02 - m.tire_width / 2

        for x_axle in (self.x_rear_axle, self.x_front_axle):
            for side in (1.0, -1.0):
                center = np.array([x_axle, side * y_wheel, m.wheel_radius])
                self._add(wheel_solids(center, axis=side * Y_AXIS, radius=m.wheel_radius, width=m.tire_width))

        # Front frame rails and rear axle beam / subframe.
        rail_y = hw - 0.11 - m.tire_width - 0.04
        z_rail = (m.ground_clearance + 0.20, m.ground_clearance + 0.30)

        for side in (1.0, -1.0):
            self._add(
                _hollow_between(
                    (self.x_firewall + 0.002, self.length - 0.18),
                    (side * (rail_y - 0.04), side * (rail_y + 0.04)),
                    z_rail,
                    wall=0.0018,
                    material=Material.STEEL,
                )
            )

        if not self.electric:
            self._add(
                _hollow_between(
                    (self.x_rear_axle - 0.05, self.x_rear_axle + 0.05),
                    (-hw + 0.30, hw - 0.30),
                    (m.wheel_radius - 0.05, m.wheel_radius + 0.05),
                    wall=0.003,
                    material=Material.STEEL,
                )
            )

    # ------------------------------------------------------------------ powertrain
    def _combustion_drive(self) -> None:
        m = self.model
        hybrid = m.powertrain == Powertrain.HYBRID
        block_y = 0.42 if hybrid else 0.50
        x_c = self.x_front_axle - 0.05
        gc = m.ground_clearance
        block_x, block_z = (x_c - 0.15, x_c + 0.15), (gc + 0.22, gc + 0.55)
        y0 = -0.43
        y_block = (y0, y0 + block_y)
        block = m.engine_block
        self._add(_box_between(block_x, y_block, block_z, material=block))

        for i in range(4):  # Cylinder bores.
            y_bore = y_block[0] + (i + 0.5) * block_y / 4
            self._add(
                cylinder_between(
                    (x_c, y_bore, block_z[1] - 0.16),
                    (x_c, y_bore, block_z[1] - 0.005),
                    0.85 * block_y / 8,
                    Material.AIR,
                    displaced=block,
                )
            )

        self._add(
            cylinder_between(
                (x_c, y_block[0] + 0.01, block_z[0] + 0.05),
                (x_c, y_block[1] - 0.01, block_z[0] + 0.05),
                0.03,
                Material.STEEL,
                displaced=block,
            )
        )
        self._add(
            _hollow_between(
                (x_c - 0.13, x_c + 0.13),
                y_block,
                (block_z[1] + 0.001, block_z[1] + 0.12),
                wall=0.006,
                material=Material.ALUMINIUM,
            )
        )
        self._add(
            _hollow_between(
                (x_c - 0.14, x_c + 0.14),
                (y_block[0] + 0.02, y_block[1] - 0.02),
                (gc + 0.13, block_z[0] - 0.001),
                wall=0.001,
                material=Material.STEEL,
            )
        )
        self._add(
            _box_between(
                (x_c - 0.13, x_c + 0.13),
                (y_block[0] + 0.022, y_block[1] - 0.022),
                (gc + 0.132, gc + 0.17),
                material=Material.GASOLINE,
            )
        )
        gearbox_y = (y_block[1] + 0.005, y_block[1] + 0.305)
        gearbox_z = (gc + 0.20, gc + 0.48)
        self._add(_box_between((x_c - 0.14, x_c + 0.14), gearbox_y, gearbox_z, material=Material.ALUMINIUM))
        self._add(
            cylinder_between(
                (x_c, gearbox_y[0] + 0.02, gc + 0.34),
                (x_c, gearbox_y[1] - 0.02, gc + 0.34),
                0.08,
                Material.STEEL,
                displaced=Material.ALUMINIUM,
            )
        )
        self._engine_bay_common(x_c + 0.16)
        # Exhaust line along the underbody and muffler behind the rear axle.
        y_exhaust = -0.30 * m.width
        z_ex = gc + 0.04
        self._add(tube_between((x_c - 0.18, y_exhaust, z_ex), (0.62, y_exhaust, z_ex), 0.025, 0.0015, Material.STEEL))
        self._add(
            tube_between((0.22, y_exhaust, gc + 0.11), (0.60, y_exhaust, gc + 0.11), 0.09, 0.0012, Material.STEEL)
        )

        if m.vehicle_type in (VehicleType.PICKUP, VehicleType.VAN):  # Rear-wheel drive line.
            z_shaft = self.floor_z + 0.06
            self._add(
                tube_between(
                    (x_c - 0.20, 0.0, z_shaft), (self.x_rear_axle + 0.12, 0.0, z_shaft), 0.04, 0.002, Material.STEEL
                )
            )
            self._add(box((self.x_rear_axle, 0.0, m.wheel_radius - 0.12), (0.20, 0.26, 0.10), Material.CAST_IRON))

    def _engine_bay_common(self, engine_front_x: float) -> None:
        """Radiator, 12 V battery and the free engine-bay volume in front of the engine."""
        gc = self.model.ground_clearance
        radiator_x = self.length - 0.25
        self._add(
            filled_shell((radiator_x, 0.0, gc + 0.40), (0.03, 0.70, 0.40), 0.002, Material.ALUMINIUM, Material.WATER)
        )
        battery_x = (self.x_front_axle + 0.15, self.x_front_axle + 0.40)
        battery_y = (0.37, 0.54)
        battery_z = (gc + 0.35, gc + 0.54)
        self._add(_hollow_between(battery_x, battery_y, battery_z, wall=0.004, material=Material.POLYPROPYLENE))
        inner = (battery_x[0] + 0.005, battery_x[1] - 0.005), (battery_y[0] + 0.005, battery_y[1] - 0.005)
        self._add(_box_between(*inner, (battery_z[0] + 0.005, battery_z[1] - 0.03), Material.BATTERY_ACID))
        self._add(
            _box_between(
                (inner[0][0] + 0.02, inner[0][1] - 0.02),
                (inner[1][0] + 0.01, inner[1][1] - 0.01),
                (battery_z[0] + 0.01, battery_z[1] - 0.04),
                material=Material.LEAD,
                displaced=Material.BATTERY_ACID,
            )
        )
        zone_x = (engine_front_x + 0.03, radiator_x - 0.04)
        top = min(self.hood_z_at(zone_x[0]), self.hood_z_at(zone_x[1])) - 0.03
        self._zone("engine_bay", ZoneKind.ENGINE_BAY, x=zone_x, y=(-0.40, 0.30), z=(gc + 0.33, top))

    def _electric_drive(self) -> None:
        m, gc = self.model, self.model.ground_clearance
        motor_axles = [self.x_rear_axle] + ([self.x_front_axle] if m.width > 1.83 else [])

        for x_axle in motor_axles:
            center = np.array([x_axle + (-0.05 if x_axle == self.x_rear_axle else -0.12), 0.0, m.wheel_radius])
            self._add(
                cylinder_along(center, Y_AXIS, 0.11, 0.32, Material.ALUMINIUM),
                cylinder_along(center, Y_AXIS, 0.085, 0.26, Material.COPPER, displaced=Material.ALUMINIUM),
                cylinder_along(center, Y_AXIS, 0.045, 0.24, Material.STEEL, displaced=Material.COPPER),
            )

        self._add(
            filled_shell(
                (self.x_front_axle + 0.25, 0.0, gc + 0.42),
                (0.25, 0.35, 0.12),
                0.003,
                Material.ALUMINIUM,
                Material.ELECTRONICS,
            )
        )
        self._engine_bay_common(self.x_front_axle + 0.38)

    def _fuel_fill(self, x: Range, y: Range, z_bottom: float, z_top: float) -> Solid:
        level = z_bottom + self.options.fuel_level * (z_top - z_bottom)
        return _box_between(x, y, (z_bottom, max(level, z_bottom + 0.002)), material=Material.GASOLINE)

    def _fuel_or_battery_storage(self) -> None:
        m, gc = self.model, self.model.ground_clearance

        if self.electric:
            x = (self.x_rear_axle + 0.35, self.x_front_axle - 0.45)
            y = (-self.half_w + 0.15, self.half_w - 0.15)
            z = (gc + 0.01, self.floor_z - 0.005)
            self._add(_hollow_between(x, y, z, wall=0.003, material=Material.ALUMINIUM))
            n_modules = max(2, int((x[1] - x[0]) / 0.40))
            pitch = (x[1] - x[0] - 0.02) / n_modules

            for i in range(n_modules):
                for y_side in ((y[0] + 0.02, -0.01), (0.01, y[1] - 0.02)):
                    x0 = x[0] + 0.01 + i * pitch
                    self._add(
                        _box_between(
                            (x0 + 0.01, x0 + pitch - 0.01),
                            y_side,
                            (z[0] + 0.01, z[1] - 0.015),
                            material=Material.LI_ION_CELL,
                        )
                    )

            return

        x = (max(self.rear_hx - 0.25, self.x_rear_axle + 0.10), self.rear_hx + 0.25)
        rear_wheel_drive = m.vehicle_type in (VehicleType.PICKUP, VehicleType.VAN)
        y = (0.06, 0.33 * m.width) if rear_wheel_drive else (-0.18 * m.width, 0.33 * m.width)
        z = (gc + 0.02, gc + 0.02 + self.c.fuel_tank_height)

        if m.powertrain == Powertrain.HYBRID:  # Traction battery under the rear seat.
            self._add(
                filled_shell(
                    (sum(x) / 2, sum(y) / 2, sum(z) / 2),
                    (x[1] - x[0], y[1] - y[0], z[1] - z[0]),
                    0.003,
                    Material.ALUMINIUM,
                    Material.LI_ION_CELL,
                )
            )
            return

        shell, wall = (Material.STEEL, 0.001) if rear_wheel_drive else (Material.POLYPROPYLENE, 0.004)
        self._add(_hollow_between(x, y, z, wall=wall, material=shell))
        self._add(
            self._fuel_fill(
                (x[0] + wall, x[1] - wall),
                y=(y[0] + wall, y[1] - wall),
                z_bottom=z[0] + wall,
                z_top=z[1] - wall,
            )
        )

    # ------------------------------------------------------------------ remaining zones
    def _cabin_zones(self) -> None:
        hw = self.half_w
        rear_cushion_front = self.rear_hx + 0.37
        front_seat_back = self.front_hx - 0.18

        for side in (1.0, -1.0):
            y = (side * (self.tunnel_half_width + 0.01), side * (hw - 0.14))
            self._zone(
                f"footwell_rear_{'left' if side > 0 else 'right'}",
                ZoneKind.FOOTWELL,
                x=(rear_cushion_front + 0.01, front_seat_back - 0.01),
                y=y,
                z=(self.floor_top + 0.002, self.floor_top + 0.18),
            )
