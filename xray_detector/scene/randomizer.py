"""Domain randomization of complete vehicle scenes (spec section 4.4).

Per sample: vehicle model and options, the driver and 0..N passengers in seats, benign cargo, and
with configured probabilities a hidden person and/or weapons and explosives. Concealment locations
follow an expert distribution per class, mixed with a uniform "anywhere physically possible"
component so the model does not overfit to known hiding places.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property

import numpy as np

from xray_detector.geometry import AABB, Pose, rotation_from_euler
from xray_detector.scene.assets.anatomy import (
    AnatomicalBody,
    SeatGeometry,
    anatomy_available,
    build_anatomical_human,
    head_top,
    hidden_pose,
    seated_hands,
    seated_pose,
)
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.clutter import spread_blanket
from xray_detector.scene.assets.fleet import build_vehicle, model_from_id, resolve_vehicle_id
from xray_detector.scene.assets.humans import (
    REFERENCE_STATURE,
    BodyShape,
    HumanPose,
    SeatFit,
    build_human,
    sample_pose_angles,
)
from xray_detector.scene.assets.library import AssetLibrary
from xray_detector.scene.assets.plates import front_plate, random_plate_text
from xray_detector.scene.assets.real_vehicles import VehicleSplit, available_keys
from xray_detector.scene.assets.shielding import LEAD_THICKNESS_RANGE_M, case_for, lead_sheet
from xray_detector.scene.assets.vehicles import (
    Seat,
    SeatPosition,
    Vehicle,
    VehicleOptions,
    VehicleType,
)
from xray_detector.scene.labels import DetectionClass, ObjectKind, ZoneKind
from xray_detector.scene.objects import AssetTemplate, Scene, SceneObject, Zone
from xray_detector.scene.placement import OrientationMode, Placer
from xray_detector.scene.variation import VariationSpec, vary

Weights = Mapping


def _frozen(mapping: dict) -> Mapping:
    """Default-table helper. Plain dicts keep configurations picklable for worker processes."""
    return dict(mapping)


@dataclass(frozen=True)
class ThreatRates:
    """Probabilities that a sample contains each threat class (controlled positive fraction, spec 5.4)."""

    hidden_person: float = 0.30
    """Requested rate; about half of the requests fit somewhere, giving ~15 % of samples."""
    weapon: float = 0.40
    explosive: float = 0.35
    """Weapons and explosives are the hardest classes (small, dense or organic among the vehicle's own parts), so
    they appear often enough to learn them; about a quarter of the samples still carry no threat."""
    additional_item: float = 0.40
    """Probability of one more item of the same class (geometric count)."""
    max_items_per_class: int = 3


@dataclass(frozen=True)
class ShieldingRates:
    """How often concealment uses lead shielding (a known way to defeat X-ray inspection, spec 7)."""

    given_threat: float = 0.30
    """Probability that a weapon or explosive is shielded with lead."""
    case_share: float = 0.60
    """Share of shielded items concealed in a lead-lined case (the rest is covered by a lead sheet)."""
    decoy: float = 0.03
    """Probability per scene of lead shielding with nothing behind it."""


class Realism(Enum):
    """Which vehicles and people scenes are made of."""

    AUTO = "auto"
    """Real vehicles and anatomical people when their converted models are present, procedural otherwise."""
    REAL = "real"
    PROCEDURAL = "procedural"


@dataclass(frozen=True)
class SeatingSpec:
    """How occupants sit: small per-passage deviations from the seat's design position, and head room."""

    offset_sigma_m: tuple[float, float, float] = (0.015, 0.012, 0.005)
    """1-sigma hip-point offset (along, across, up): seat track, posture and cushion compression."""
    yaw_sigma_rad: float = float(np.deg2rad(3.0))
    """Body turned on the seat."""
    head_clearance_m: float = 0.015
    """Smallest gap between the top of the head and the roof liner."""
    extra_recline_rad: tuple[float, ...] = tuple(float(np.deg2rad(d)) for d in (0.0, 4.0, 8.0, 12.0))
    """Recline beyond the backrest tried in turn when the head would touch the roof (tall occupants slouch)."""
    body_attempts: int = 3
    """Bodies tried for a seat before it stays empty."""
    track_sigma_m: float = 0.035
    """Front seat position on its track (real vehicles), 1 sigma from the model's design position."""
    recline_sigma_rad: float = float(np.deg2rad(3.0))
    """Front seat back recline beyond its design angle (real vehicles), 1 sigma."""
    recline_limit_rad: float = float(np.deg2rad(10.0))


@dataclass(frozen=True)
class RandomizationConfig:
    threats: ThreatRates = ThreatRates()
    shielding: ShieldingRates = ShieldingRates()
    vehicle_types: Weights = field(
        default_factory=lambda: _frozen(
            {
                VehicleType.SEDAN: 0.30,
                VehicleType.HATCHBACK: 0.22,
                VehicleType.SUV: 0.28,
                VehicleType.PICKUP: 0.10,
                VehicleType.VAN: 0.10,
            }
        )
    )
    passenger_count: tuple[float, ...] = (0.40, 0.30, 0.17, 0.09, 0.04)
    """P(number of passengers besides the driver = 0, 1, 2, ...)."""
    child_passenger: float = 0.15
    """Probability that a rear-seat passenger is a child."""
    clutter_mean_count: float = 4.0
    blanket_cover: float = 0.85
    """Probability that a hidden person in an open area is covered by a blanket."""
    benign_false_floor: float = 0.08
    """Aftermarket raised floors in benign vehicles (prevents 'false floor => threat' shortcuts)."""
    false_floor_given_threat: float = 0.25
    spare_wheel: float = 0.70
    uniform_zone_fraction: float = 0.20
    """Share of placements drawn uniformly over every zone the object fits ('anywhere possible')."""
    zone_weights: Mapping[DetectionClass, Weights] = field(
        default_factory=lambda: _frozen(
            {
                DetectionClass.HIDDEN_PERSON: _frozen(
                    {
                        ZoneKind.CARGO_AREA: 0.55,
                        ZoneKind.REAR_SEAT_AREA: 0.20,
                        ZoneKind.FALSE_FLOOR: 0.20,
                        ZoneKind.ENGINE_BAY: 0.05,
                    }
                ),
                DetectionClass.WEAPON: _frozen(
                    {
                        ZoneKind.UNDER_FRONT_SEAT: 0.15,
                        ZoneKind.UNDER_REAR_SEAT: 0.08,
                        ZoneKind.DASHBOARD: 0.12,
                        ZoneKind.DOOR_CAVITY: 0.15,
                        ZoneKind.SPARE_WHEEL_WELL: 0.08,
                        ZoneKind.LUGGAGE: 0.15,
                        ZoneKind.CARGO_AREA: 0.07,
                        ZoneKind.ROOF_LINER: 0.04,
                        ZoneKind.BUMPER: 0.04,
                        ZoneKind.ENGINE_BAY: 0.04,
                        ZoneKind.FALSE_FLOOR: 0.04,
                        ZoneKind.SEAT_SURFACE: 0.02,
                        ZoneKind.FOOTWELL: 0.02,
                    }
                ),
                DetectionClass.EXPLOSIVE: _frozen(
                    {
                        ZoneKind.LUGGAGE: 0.15,
                        ZoneKind.CARGO_AREA: 0.15,
                        ZoneKind.SPARE_WHEEL_WELL: 0.12,
                        ZoneKind.DOOR_CAVITY: 0.12,
                        ZoneKind.UNDER_FRONT_SEAT: 0.08,
                        ZoneKind.UNDER_REAR_SEAT: 0.08,
                        ZoneKind.DASHBOARD: 0.08,
                        ZoneKind.BUMPER: 0.07,
                        ZoneKind.ENGINE_BAY: 0.07,
                        ZoneKind.FALSE_FLOOR: 0.05,
                        ZoneKind.ROOF_LINER: 0.03,
                    }
                ),
            }
        )
    )
    weapon_kinds: Weights = field(
        default_factory=lambda: _frozen(
            {
                ObjectKind.HANDGUN: 0.40,
                ObjectKind.RIFLE: 0.15,
                ObjectKind.KNIFE: 0.15,
                ObjectKind.GRENADE: 0.07,
                ObjectKind.MAGAZINE: 0.13,
                ObjectKind.AMMUNITION_BOX: 0.10,
            }
        )
    )
    explosive_kinds: Weights = field(
        default_factory=lambda: _frozen(
            {
                ObjectKind.PLASTIC_EXPLOSIVE: 0.28,
                ObjectKind.PIPE_BOMB: 0.22,
                ObjectKind.ANFO_CHARGE: 0.13,
                ObjectKind.TNT_BLOCK: 0.11,
                ObjectKind.DYNAMITE: 0.11,
                ObjectKind.LANDMINE: 0.06,
                ObjectKind.GUNPOWDER: 0.09,
            }
        )
    )
    clutter_kinds: Weights = field(
        default_factory=lambda: _frozen(
            {
                ObjectKind.SUITCASE: 0.12,
                ObjectKind.BACKPACK: 0.11,
                ObjectKind.TOOLBOX: 0.06,
                ObjectKind.CAR_JACK: 0.04,
                ObjectKind.WATER_PACK: 0.06,
                ObjectKind.GROCERIES: 0.07,
                ObjectKind.CHILD_SEAT: 0.03,
                ObjectKind.GAS_CYLINDER: 0.03,
                ObjectKind.GRAIN_SACK: 0.04,
                ObjectKind.BOOKS: 0.05,
                ObjectKind.BLANKET: 0.06,
                ObjectKind.SUBWOOFER: 0.03,
                ObjectKind.POWER_DRILL: 0.07,
                # Explosive look-alikes (23 %): dense organic goods with an explosive's effective atomic number.
                ObjectKind.SUGAR: 0.04,
                ObjectKind.FLOUR: 0.03,
                ObjectKind.CHEESE: 0.03,
                ObjectKind.CHOCOLATE: 0.03,
                ObjectKind.SOAP: 0.03,
                ObjectKind.CANDLES: 0.02,
                ObjectKind.HONEY: 0.02,
                ObjectKind.FERTILIZER: 0.03,
            }
        )
    )
    clutter_zones: Weights = field(
        default_factory=lambda: _frozen(
            {ZoneKind.CARGO_AREA: 0.60, ZoneKind.SEAT_SURFACE: 0.25, ZoneKind.FOOTWELL: 0.15}
        )
    )
    hidden_poses: Mapping[ZoneKind, tuple[HumanPose, ...]] = field(
        default_factory=lambda: _frozen(
            {
                ZoneKind.CARGO_AREA: (HumanPose.CURLED, HumanPose.CROUCHED, HumanPose.LYING),
                ZoneKind.REAR_SEAT_AREA: (HumanPose.CURLED, HumanPose.LYING),
                ZoneKind.FALSE_FLOOR: (HumanPose.LYING,),
                ZoneKind.ENGINE_BAY: (HumanPose.CURLED,),
            }
        )
    )
    variation: VariationSpec | None = field(default_factory=VariationSpec)
    """Differences of the scanned vehicle from its model's reference (None: the vehicle is exactly the model)."""
    plate_pattern: str = "DD-DDD-DD"
    """Registration number format: D = digit, L = letter, other characters literal."""
    person_attempts: int = 12
    seating: SeatingSpec = SeatingSpec()
    realism: Realism = Realism.AUTO
    vehicle_models: tuple[str, ...] = ()
    """Vehicle models drawn from, uniformly (`python -m xray_detector catalog` lists them): converted models by key
    or id (`toyota_camry_2012`, `real_sedan/toyota_camry_2012`) or procedural ones by id (`vehicle_suv/007`).
    Empty: every model of the `vehicle_types`. The list is used as given in every split."""
    vehicle_split: VehicleSplit = VehicleSplit.HELD_OUT
    """Whether validation and test scenes use converted vehicles of their own, which no training scene uses
    (`real_vehicles.HELD_OUT_VEHICLES`), or every split uses every model."""
    bodies: tuple[int, ...] = ()
    """Catalogue bodies (variant numbers) people are drawn from. Empty: the split's own bodies. The list is used as
    given in every split, so one that mixes splits gives up evaluation on unseen bodies."""
    real_threat_share: float = 0.7
    """Share of weapons and explosives drawn from converted 3-D models (realistic scenes, kinds that have them);
    the rest are parametric variants, which keep the shapes varied."""
    tall_driver_seat_shift: float = 0.40
    """Front seats slide back by this many metres per metre of stature above the reference."""


_THREAT_ORIENTATION = OrientationMode.ANY_FACE_DOWN
ZONE_ATTEMPTS = 6
"""Candidate zones tried for one object before giving up."""
COVER_GAP_M = 0.002
BLANKET_OVERHANG_M = 0.10
LEAD_SHEET_OVERHANG_M = 0.06
_COVERED_ZONES = frozenset({ZoneKind.REAR_SEAT_AREA, ZoneKind.CARGO_AREA})
BENCH_SQUEEZE_M = 0.15
"""Largest outward slide of an outboard passenger sharing a full three-seat row with a middle passenger (the head
stays within the head region the occupancy fusion credits camera sight lines to, `volumetric.occupancy`)."""
TRIM_CLEARANCE_M = 0.01
"""Smallest gap left between a squeezed passenger and the door trim."""
NO_LINER_MARGIN_M = 0.08
"""Ceiling below the roof top where no roof liner covers a seat (roof skin, bows, trim)."""


def _choose(weights: Weights, rng: np.random.Generator):
    keys = list(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


@dataclass
class SceneRandomizer:
    """Samples complete scenes from one asset split."""

    config: RandomizationConfig = field(default_factory=RandomizationConfig)
    library: AssetLibrary = field(default_factory=AssetLibrary)

    @classmethod
    def for_split(cls, split: AssetSplit, config: RandomizationConfig | None = None) -> SceneRandomizer:
        config = config or RandomizationConfig()
        return cls(config, AssetLibrary(split, bodies=tuple(config.bodies), vehicle_split=config.vehicle_split))

    @cached_property
    def realistic(self) -> bool:
        """Whether scenes use real vehicles and anatomical people."""
        present = bool(available_keys()) and anatomy_available()

        if self.config.realism == Realism.REAL and not present:
            raise RuntimeError("Real vehicles or the anatomy are not converted (python -m xray_detector import-models)")

        return present and self.config.realism != Realism.PROCEDURAL

    def sample(self, rng: np.random.Generator) -> Scene:
        threat_counts = self._threat_counts(rng)
        vehicle = self._vehicle(rng, has_threat=any(threat_counts.values()))
        builder = _SceneBuilder(self.config, library=self.library, vehicle=vehicle, rng=rng, anatomical=self.realistic)
        builder.seat_driver()
        builder.add_hidden_persons(threat_counts[DetectionClass.HIDDEN_PERSON])
        builder.add_passengers()
        builder.add_clutter()

        for label in (DetectionClass.WEAPON, DetectionClass.EXPLOSIVE):
            builder.add_threats(label, threat_counts[label])

        builder.add_shielding_decoy()
        builder.add_license_plate()
        variation = self.config.variation
        return vary(builder.scene, rng=rng, spec=variation) if variation else builder.scene

    def _threat_counts(self, rng: np.random.Generator) -> dict[DetectionClass, int]:
        rates = self.config.threats
        counts = {}

        for label, p in (
            (DetectionClass.HIDDEN_PERSON, rates.hidden_person),
            (DetectionClass.WEAPON, rates.weapon),
            (DetectionClass.EXPLOSIVE, rates.explosive),
        ):
            n = 0

            if rng.random() < p:
                n = 1

                while n < rates.max_items_per_class and rng.random() < rates.additional_item:
                    n += 1

            counts[label] = n

        counts[DetectionClass.HIDDEN_PERSON] = min(counts[DetectionClass.HIDDEN_PERSON], 2)
        return counts

    def _vehicle(self, rng: np.random.Generator, has_threat: bool) -> Vehicle:
        c = self.config

        if c.vehicle_models:
            model = model_from_id(resolve_vehicle_id(c.vehicle_models[int(rng.integers(len(c.vehicle_models)))]))

        elif self.realistic:
            model = self.library.real_vehicle_model(c.vehicle_types, rng)

        else:
            model = self.library.vehicle_model(_choose(c.vehicle_types, rng), rng)

        p_false_floor = c.false_floor_given_threat if has_threat else c.benign_false_floor
        seating = c.seating
        recline = np.clip(
            rng.normal(0.0, seating.recline_sigma_rad, 2), -seating.recline_limit_rad, seating.recline_limit_rad
        )
        options = VehicleOptions(
            fuel_level=float(rng.uniform(0.05, 1.0)),
            spare_wheel=rng.random() < c.spare_wheel,
            false_floor=rng.random() < p_false_floor,
            front_seat_track_m=tuple(float(t) for t in rng.normal(0.0, seating.track_sigma_m, 2)),
            front_seat_recline_rad=tuple(float(r) for r in recline),
        )
        return build_vehicle(model, options)


class _SceneBuilder:
    """Stateful helper assembling one scene; placement order: driver, hidden persons, passengers, cargo, threats."""

    def __init__(
        self,
        config: RandomizationConfig,
        library: AssetLibrary,
        vehicle: Vehicle,
        rng: np.random.Generator,
        anatomical: bool = False,
    ) -> None:
        self.c, self.library, self.vehicle, self.rng = config, library, vehicle, rng
        self.anatomical = anatomical
        self.scene = Scene(vehicle)
        self.placer = Placer(rng, structure=vehicle.structure)
        self.occupied_seats: set[SeatPosition] = set()

    # ------------------------------------------------------------------ zones
    def _zones_for(self, label: DetectionClass) -> list[Zone]:
        """Candidate zones for one object, from the expert distribution or uniformly over all zones."""
        weights = self.c.zone_weights[label]
        zones = self.vehicle.zones + [o.interior for o in self.scene.objects if o.interior is not None]
        allowed = [z for z in zones if z.kind in weights]

        if not allowed:
            return []

        if self.rng.random() < self.c.uniform_zone_fraction:
            return list(self.rng.permutation(np.array(allowed, dtype=object)))

        kinds = list(dict.fromkeys(z.kind for z in allowed))  # Ordered: set order varies between processes.
        kind = _choose({k: weights[k] for k in kinds}, self.rng)
        chosen = [z for z in allowed if z.kind == kind]
        rest = [z for z in allowed if z.kind != kind]
        return list(self.rng.permutation(np.array(chosen, dtype=object))) + list(
            self.rng.permutation(np.array(rest, dtype=object))
        )

    def _container_bounds(self, zone: Zone) -> AABB | None:
        owner = next((o for o in self.scene.objects if o.interior is zone), None)
        return owner.bounds if owner is not None else None

    # ------------------------------------------------------------------ persons
    def add_hidden_persons(self, count: int) -> None:
        for _ in range(count):
            self._add_hidden_person()

    def _add_hidden_person(self) -> None:
        for zone in self._zones_for(DetectionClass.HIDDEN_PERSON)[:3]:
            poses = self.c.hidden_poses[zone.kind]

            for attempt in range(self.c.person_attempts):
                child = attempt >= self.c.person_attempts // 2  # Fall back to smaller bodies.
                pose = poses[self.rng.integers(len(poses))]

                if self.anatomical:
                    person = self._hidden_anatomical(zone, kind=pose, child=child)

                else:
                    shape = self.library.body_shape(self.rng, child=True if child else None)
                    angles = sample_pose_angles(pose, self.rng)
                    template = build_human(shape, angles=angles, pose=pose, rng=self.rng)
                    person = self.placer.place(
                        template, zone, OrientationMode.UPRIGHT_AXIS_ALIGNED, DetectionClass.HIDDEN_PERSON
                    )

                if person is not None:
                    self.scene.objects.append(person)
                    self._cover_with_blanket(person, zone)
                    return

    def _hidden_anatomical(self, zone: Zone, kind: HumanPose, child: bool) -> SceneObject | None:
        """An anatomical body in a hiding pose: a place is searched with its skin alone, then the whole body (with
        its organs, the same outline) is put there."""
        body = self.library.anatomical_body(self.rng, child=True if child else None)
        pose = hidden_pose(kind, rng=self.rng)
        outline = build_anatomical_human(body, pose, organs=False)
        found = self.placer.find_pose(outline, zone=zone, mode=OrientationMode.UPRIGHT_AXIS_ALIGNED)

        if found is None:
            return None

        template = build_anatomical_human(body, pose)
        person = SceneObject.place(
            template, pose=found, label=DetectionClass.HIDDEN_PERSON, zone=zone.kind, host=zone.host
        )
        self.placer.reserve(person)
        return person

    def _cover_with_blanket(self, person: SceneObject, zone: Zone) -> None:
        trunk_lid = self.vehicle.model.vehicle_type == VehicleType.SEDAN and zone.kind == ZoneKind.CARGO_AREA

        if zone.kind not in _COVERED_ZONES or trunk_lid or self.rng.random() > self.c.blanket_cover:
            return

        b = person.bounds
        self._cover(
            person,
            zone=zone,
            cover=spread_blanket(b.size[0] + BLANKET_OVERHANG_M, b.size[1] + BLANKET_OVERHANG_M),
            label=None,
        )

    def _cover(self, covered: SceneObject, zone: Zone, cover: AssetTemplate, label: DetectionClass | None) -> bool:
        """Lay a flat `cover` on top of `covered` if it fits in the zone and touches nothing else."""
        b = covered.bounds
        center_z = b.maximum[2] + COVER_GAP_M + 0.5 * cover.bounds.size[2]
        placed = SceneObject.place(
            cover,
            pose=Pose(translation=np.array([b.center[0], b.center[1], center_z])),
            label=label,
            zone=zone.kind,
            host=zone.host,
        )
        inside = zone.region.contains(placed.bounds, tolerance=0.02)

        if not inside or self.placer.collides(placed, ignore=b):
            return False

        self.scene.objects.append(placed)
        self.placer.reserve(placed)
        return True

    def seat_driver(self) -> None:
        """Seated before anything else is placed, so every vehicle has a driver."""
        self._seat_person(next(s for s in self.vehicle.seats if s.is_driver), child=False)

    def add_passengers(self) -> None:
        others = [s for s in self.vehicle.seats if not s.is_driver]
        n_extra = int(
            self.rng.choice(
                len(self.c.passenger_count), p=np.array(self.c.passenger_count) / sum(self.c.passenger_count)
            )
        )
        chosen = [others[i] for i in self.rng.permutation(len(others))[:n_extra]]
        full_rows = self._full_rows(chosen)

        for seat in sorted(chosen, key=lambda s: s.position.value.endswith("center")):  # Middle seats are taken last.
            child = seat.row > 1 and self.rng.random() < self.c.child_passenger
            self._seat_person(seat, child, squeeze=seat.row in full_rows)

    def _full_rows(self, passengers: list[Seat]) -> set[int]:
        """Rows of three seats that all get an occupant."""
        taken = {s.position for s in passengers} | {s.position for s in self.vehicle.seats if s.is_driver}
        rows: dict[int, set[SeatPosition]] = {}

        for seat in self.vehicle.seats:
            rows.setdefault(seat.row, set()).add(seat.position)

        return {row for row, positions in rows.items() if len(positions) >= 3 and positions <= taken}

    def _seat_person(self, seat: Seat, child: bool, squeeze: bool = False) -> None:
        """Seat a person if one fits (a few bodies are tried); with `squeeze`, an outboard passenger slides toward
        the door."""
        occupant = None

        for _ in range(self.c.seating.body_attempts):
            if self.anatomical:
                body = self.library.anatomical_body(self.rng, child=child)
                occupant = self._seated_anatomical(seat, body=body, squeeze=squeeze)

            else:
                occupant = self._seated(seat, shape=self.library.body_shape(self.rng, child=child), squeeze=squeeze)

            if occupant is not None:
                break

        if occupant is None or self.placer.collides(occupant):
            return

        self.scene.objects.append(occupant)
        self.placer.reserve(occupant)
        self.occupied_seats.add(seat.position)

    def _seated(self, seat: Seat, shape: BodyShape, squeeze: bool) -> SceneObject | None:
        """`shape` sitting on `seat` with a little offset and turn, leaning on the backrest; reclined further when
        the head would touch the roof liner, None when it still does."""
        spec = self.c.seating
        h_point = seat.h_point + self.rng.normal(0.0, spec.offset_sigma_m)

        if seat.row == 1:
            h_point[0] -= max(0.0, shape.stature - REFERENCE_STATURE) * self.c.tall_driver_seat_shift

        template = None

        for extra in spec.extra_recline_rad:
            fit = SeatFit(
                hip_above_floor=float(h_point[2] - seat.floor_z),
                is_driver=seat.is_driver,
                backrest_rad=self.vehicle.model.backrest_angle_rad + extra,
                outboard_side=float(np.sign(seat.h_point[1])),
                crowded=squeeze,
            )
            angles = sample_pose_angles(HumanPose.SEATED, rng=self.rng, seat=fit, shape=shape)
            candidate = build_human(shape, angles=angles, pose=HumanPose.SEATED, rng=self.rng)

            if self._head_room(candidate, h_point=h_point) >= spec.head_clearance_m:
                template = candidate
                break

        if template is None:
            return None

        if squeeze and seat.h_point[1] != 0.0:
            h_point[1] = self._squeezed_y(seat, template=template)

        pose = Pose(rotation_from_euler(yaw=self.rng.normal(0.0, spec.yaw_sigma_rad)), h_point)
        return SceneObject.place(template, pose=pose, label=DetectionClass.OCCUPANT, zone=ZoneKind.SEAT_SURFACE)

    def _seated_anatomical(self, seat: Seat, body: AnatomicalBody, squeeze: bool) -> SceneObject | None:
        """An anatomical body in `seat` (a little offset and turn), its trunk on the seat's backrest; reclined
        further while its head would touch the ceiling, None when it still does."""
        spec = self.c.seating
        h_point = seat.h_point + self.rng.normal(0.0, spec.offset_sigma_m)
        hands = seated_hands(
            seat.is_driver, outboard_side=float(np.sign(seat.h_point[1])), crowded=squeeze, rng=self.rng
        )
        pose = None

        for extra in spec.extra_recline_rad:
            geometry = SeatGeometry(
                backrest=self.vehicle.backrest_of(seat) + extra,
                hip_above_floor=float(h_point[2] - seat.floor_z),
                knee_room=float(seat.knee_room_x - h_point[0]),
            )
            candidate = seated_pose(body, seat=geometry, hands=hands, rng=self.rng)
            top = h_point + head_top(body, candidate)

            if self._ceiling(float(top[0]), float(top[1])) - float(top[2]) >= spec.head_clearance_m:
                pose = candidate
                break

        if pose is None:
            return None

        template = build_anatomical_human(body, pose)

        if squeeze and seat.h_point[1] != 0.0:
            h_point[1] = self._squeezed_y(seat, template=template)

        turn = Pose(rotation_from_euler(yaw=self.rng.normal(0.0, spec.yaw_sigma_rad)), h_point)
        return SceneObject.place(template, pose=turn, label=DetectionClass.OCCUPANT, zone=ZoneKind.SEAT_SURFACE)

    def _ceiling(self, x: float, y: float) -> float:
        """Height of the cabin ceiling above (x, y), or the roof less a margin where nothing covers it."""
        ceiling = self.vehicle.ceiling_z(x, y)
        return ceiling if ceiling is not None else self.vehicle.model.height - NO_LINER_MARGIN_M

    def _head_room(self, template: AssetTemplate, h_point: np.ndarray) -> float:
        """Gap between the top of a seated body (its highest part, the head) and the roof liner above it."""
        top = max(template.solids, key=lambda s: s.aabb().maximum[2])
        x, y = float(h_point[0] + top.center[0]), float(h_point[1] + top.center[1])
        return self._ceiling(x, y) - float(h_point[2] + top.aabb().maximum[2])

    def _squeezed_y(self, seat: Seat, template: AssetTemplate) -> float:
        """Lateral hip position of an outboard passenger as close to the door trim as the body allows."""
        seat_y = abs(float(seat.h_point[1]))
        half_width = max(-float(template.bounds.minimum[1]), float(template.bounds.maximum[1]))
        room = self._trim_half_width() - TRIM_CLEARANCE_M - half_width
        return float(np.sign(seat.h_point[1])) * float(np.clip(room, seat_y, seat_y + BENCH_SQUEEZE_M))

    def _trim_half_width(self) -> float:
        """Distance from the centre line to the inner door trim (0 without doors: no room to slide)."""
        doors = self.vehicle.zones_of(ZoneKind.DOOR_CAVITY)
        return min((min(abs(z.region.minimum[1]), abs(z.region.maximum[1])) for z in doors), default=0.0)

    # ------------------------------------------------------------------ cargo and threats
    def add_clutter(self) -> None:
        count = int(self.rng.poisson(self.c.clutter_mean_count))

        for _ in range(count):
            kind = _choose(self.c.clutter_kinds, self.rng)
            zone_kind = _choose(self.c.clutter_zones, self.rng)
            zones = [z for z in self.vehicle.zones_of(zone_kind) if not self._seat_taken(z)]

            if not zones:
                continue

            zone = zones[self.rng.integers(len(zones))]
            template = self.library.template(kind, self.rng)
            mode = OrientationMode.RIGHT_ANGLES if template.interior is not None else OrientationMode.UPRIGHT_FREE_YAW
            placed = self.placer.place(template, zone, mode, None)

            if placed is not None:
                self.scene.objects.append(placed)

    def _seat_taken(self, zone: Zone) -> bool:
        if zone.kind != ZoneKind.SEAT_SURFACE:
            return False

        return any(zone.name.endswith(p.value) for p in self.occupied_seats)

    def add_threats(self, label: DetectionClass, count: int) -> None:
        kinds = self.c.weapon_kinds if label == DetectionClass.WEAPON else self.c.explosive_kinds

        for _ in range(count):
            template = self.library.template(
                _choose(kinds, self.rng), self.rng, real_share=self.c.real_threat_share if self.anatomical else 0.0
            )
            shielded = self.rng.random() < self.c.shielding.given_threat

            if (
                shielded
                and self.rng.random() < self.c.shielding.case_share
                and self._place_in_lead_case(template, label)
            ):
                continue

            placed = self._place_threat(template, label)

            if placed is not None and shielded:
                self._cover_with_lead_sheet(placed)

    def _place_threat(self, template: AssetTemplate, label: DetectionClass) -> SceneObject | None:
        for zone in self._zones_for(label)[:ZONE_ATTEMPTS]:
            placed = self.placer.place(template, zone, _THREAT_ORIENTATION, label, self._container_bounds(zone))

            if placed is not None:
                self.scene.objects.append(placed)
                return placed

        return None

    def _place_in_lead_case(self, content: AssetTemplate, label: DetectionClass) -> bool:
        """Conceal `content` in a lead-lined case made for it; the case is labeled HEAVY_METAL."""
        case = case_for(
            content,
            self.library.catalog.sample_variant(
                ObjectKind.LEAD_LINED_CASE.value, split=self.library.split, rng=self.rng
            ),
        )

        for zone in self._zones_for(label)[:ZONE_ATTEMPTS]:
            pose = self.placer.find_pose(
                case, zone=zone, mode=OrientationMode.RIGHT_ANGLES, ignore=self._container_bounds(zone)
            )

            if pose is None:
                continue

            case_object = SceneObject.place(
                case, pose=pose, label=DetectionClass.HEAVY_METAL, zone=zone.kind, host=zone.host
            )
            centred = Pose(translation=case.bounds.center - content.bounds.center)
            self.scene.objects.append(case_object)
            content_object = SceneObject.place(content, pose=pose.compose(centred), label=label, zone=ZoneKind.LUGGAGE)
            self.scene.objects.append(content_object)
            self.placer.reserve(case_object)
            self.placer.reserve(content_object)  # The case interior is now occupied.
            return True

        return False

    def _cover_with_lead_sheet(self, threat: SceneObject) -> None:
        zone = next(
            (
                z
                for z in self.vehicle.zones + [o.interior for o in self.scene.objects if o.interior]
                if z.kind == threat.zone and z.region.contains(threat.bounds, tolerance=0.01)
            ),
            None,
        )

        if zone is None:
            return

        b = threat.bounds
        thickness = self.rng.uniform(*LEAD_THICKNESS_RANGE_M)
        sheet = lead_sheet(
            b.size[0] + LEAD_SHEET_OVERHANG_M,
            size_y=b.size[1] + LEAD_SHEET_OVERHANG_M,
            thickness=thickness,
            identity=f"{ObjectKind.LEAD_SHEET.value}/cover",
        )
        self._cover(threat, zone=zone, cover=sheet, label=DetectionClass.HEAVY_METAL)

    def add_license_plate(self) -> None:
        model = self.vehicle.model
        self.scene.license_plate = random_plate_text(self.c.plate_pattern, self.rng)
        self.scene.objects.append(
            front_plate(model.length, ground_clearance_m=model.ground_clearance, text=self.scene.license_plate)
        )

    def add_shielding_decoy(self) -> None:
        """Lead with nothing behind it, so a model cannot learn 'lead implies a threat'."""

        if self.rng.random() >= self.c.shielding.decoy:
            return

        kind = ObjectKind.LEAD_SHEET if self.rng.random() < 0.5 else ObjectKind.LEAD_LINED_CASE
        template = self.library.template(kind, self.rng)
        zones = self.vehicle.zones_of(ZoneKind.CARGO_AREA) + self.vehicle.zones_of(ZoneKind.UNDER_FRONT_SEAT)

        for zone in self.rng.permutation(np.array(zones, dtype=object)):
            placed = self.placer.place(template, zone, OrientationMode.RIGHT_ANGLES, DetectionClass.HEAVY_METAL)

            if placed is not None:
                self.scene.objects.append(placed)
                return
