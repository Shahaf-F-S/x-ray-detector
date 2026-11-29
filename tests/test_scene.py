import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from xray_detector.importers.fe_vehicle import REAL_VEHICLE_SOURCES
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import HUMAN_FAMILY, AssetCatalog, AssetSplit
from xray_detector.scene.assets.humans import (
    HIP_JOINT_ABOVE_SEAT,
    REFERENCE_STATURE,
    ArmAngles,
    BodyShape,
    HumanPose,
    LegAngles,
    PoseAngles,
    SeatFit,
    Sex,
    build_human,
    sample_body_shape,
    sample_pose_angles,
    seated_height,
)
from xray_detector.scene.assets.library import BUILDERS, AssetLibrary
from xray_detector.scene.assets.real_vehicles import HELD_OUT_VEHICLES, vehicle_split_of
from xray_detector.scene.assets.vehicles import VehicleOptions, VehicleType, build_vehicle, sample_vehicle_model
from xray_detector.scene.labels import DetectionClass, ObjectKind, ZoneKind
from xray_detector.scene.objects import SceneObject
from xray_detector.scene.placement import ARTICULATED, OrientationMode
from xray_detector.scene.randomizer import (
    RandomizationConfig,
    SceneRandomizer,
    ShieldingRates,
    ThreatRates,
    _SceneBuilder,
)

MAX_VEHICLE_CONFLICT_CM3 = 1000.0
"""Tolerated volume where vehicle parts overlap (welded joints and approximations), per vehicle."""
MAX_SHARED_VOLUME_CM3 = 60.0
MAX_PERSON_CONTACT_CM3 = 500.0
"""Two people may share more: each gives 1 cm of soft tissue where they touch (`placement.SOFT_CONTACT_M`)."""
"""Tolerated volume shared by a person and another object: the placer tests body parts on a 1 cm grid, so
touching parts may share a sliver thinner than that (soft tissue and clothing give way by more)."""


def _conflict_volume_cm3(solids, rng, n_points=60000) -> float:
    bounds = [s.aabb() for s in solids]
    lo, hi = np.min([b.minimum for b in bounds], 0), np.max([b.maximum for b in bounds], 0)
    points = rng.uniform(lo, hi, (n_points, 3))
    net = np.zeros((n_points, len(Material)))

    for s in solids:
        inside = s.contains(points)
        net[inside, s.material] += 1
        net[inside, s.displaced] -= 1

    net[:, Material.AIR] = 0
    bad = ((net > 0.5).sum(1) > 1) | (net > 1.5).any(1) | (net < -0.5).any(1)
    return float(bad.mean() * np.prod(hi - lo) * 1e6)


@pytest.mark.parametrize("vehicle_type", list(VehicleType))
def test_vehicle_is_physically_consistent(vehicle_type, rng):
    vehicle = build_vehicle(
        sample_vehicle_model(vehicle_type, 3), VehicleOptions(fuel_level=0.5, spare_wheel=True, false_floor=True)
    )
    assert 150 < len(vehicle.solids) < 400
    assert any(s.is_driver for s in vehicle.seats)
    assert _conflict_volume_cm3(vehicle.solids, rng) < MAX_VEHICLE_CONFLICT_CM3

    for zone in vehicle.zones:
        assert vehicle.bounds.contains(zone.region, tolerance=0.05), zone.name


def test_catalog_splits_are_disjoint_and_deterministic():
    catalog = AssetCatalog()
    splits = {s: set(catalog.variants("handgun", s)) for s in AssetSplit}
    assert not (splits[AssetSplit.TRAIN] & splits[AssetSplit.TEST])
    assert sample_vehicle_model(VehicleType.SUV, 7) == sample_vehicle_model(VehicleType.SUV, 7)


def test_held_out_vehicles_are_known_models_and_look_alikes_share_a_split():
    held_out = [key for keys in HELD_OUT_VEHICLES.values() for key in keys]
    sources = {source.key: source for source in REAL_VEHICLE_SOURCES}
    assert set(held_out) <= set(sources) and len(held_out) == len(set(held_out))
    assert vehicle_split_of("toyota_camry_2012") == AssetSplit.TRAIN
    assert vehicle_split_of("honda_accord_2014") == AssetSplit.TEST
    splits_of_label = {}

    for key, source in sources.items():
        splits_of_label.setdefault(source.recognition_label, set()).add(vehicle_split_of(key))

    assert all(len(splits) == 1 for splits in splits_of_label.values())  # A camera cannot tell these apart.

    for split, keys in HELD_OUT_VEHICLES.items():
        types = {sources[key].vehicle_type for key in keys}
        assert {"sedan", "suv", "pickup"} <= types, split


@pytest.mark.parametrize("pose", list(HumanPose))
def test_adult_phantom_volume_is_plausible(pose, rng):
    shape = BodyShape(asset_id="human/test", stature=1.75, girth=1.0, is_child=False)
    template = build_human(shape, angles=sample_pose_angles(pose, rng), pose=pose, rng=rng, carry_items=False)
    tissue_volume = sum(
        s.volume() for s in template.solids if s.material == Material.SOFT_TISSUE and s.displaced == Material.AIR
    )
    assert 0.045 < tissue_volume < 0.110  # m^3, a 70 kg adult is ~0.07 m^3 (doubled joints included)


NOT_IN_LIBRARY = (ObjectKind.HUMAN, ObjectKind.LICENSE_PLATE)
"""Humans have their own parametric builder; plates are built per vehicle (`plates.front_plate`)."""


@pytest.mark.parametrize("kind", [k for k in ObjectKind if k not in NOT_IN_LIBRARY])
def test_every_asset_builder_produces_solids(kind, rng):
    template = BUILDERS[kind](0, rng)
    assert template.kind == kind and len(template.solids) > 0
    assert np.all(template.bounds.size > 0) and np.all(template.bounds.size < 1.2)


def _shared_volume_cm3(a: SceneObject, b: SceneObject, rng, n_points=20000) -> float:
    """Monte-Carlo volume inside a solid of both objects (independent of the placer's own test)."""
    lo, hi = np.maximum(a.bounds.minimum, b.bounds.minimum), np.minimum(a.bounds.maximum, b.bounds.maximum)

    if np.any(lo >= hi):
        return 0.0

    points = rng.uniform(lo, hi, (n_points, 3))
    inside_a = np.any([s.contains(points) for s in a.solids], axis=0)
    inside_b = np.any([s.contains(points) for s in b.solids], axis=0)
    return float((inside_a & inside_b).mean() * np.prod(hi - lo) * 1e6)


def test_randomized_scenes_are_deterministic_and_collision_free(rng):
    # Placement is checked before the vehicle's stance (a rigid tilt) is applied: tilting touching boxes makes
    # their axis-aligned bounds overlap by fractions of a millimetre without any real intersection.
    randomizer = SceneRandomizer(config=RandomizationConfig(variation=None))

    for seed in range(15):
        scene = randomizer.sample(np.random.default_rng(seed))
        again = randomizer.sample(np.random.default_rng(seed))
        assert [o.asset_id for o in scene.objects] == [o.asset_id for o in again.objects]
        assert scene.count(DetectionClass.OCCUPANT) >= 1  # The driver.
        objects = scene.objects

        for i, a in enumerate(objects):
            for b in objects[i + 1 :]:
                nested = (a.interior and a.interior.region.contains(b.bounds)) or (
                    b.interior and b.interior.region.contains(a.bounds)
                )

                if nested:
                    continue

                if a.kind in ARTICULATED and b.kind in ARTICULATED:
                    assert _shared_volume_cm3(a, b, rng=rng) < MAX_PERSON_CONTACT_CM3, (seed, a.asset_id, b.asset_id)

                elif a.kind in ARTICULATED or b.kind in ARTICULATED:
                    assert _shared_volume_cm3(a, b, rng=rng) < MAX_SHARED_VOLUME_CM3, (seed, a.asset_id, b.asset_id)

                else:
                    assert not a.bounds.overlaps(b.bounds)


FULL_CAR = RandomizationConfig(
    threats=ThreatRates(hidden_person=0.0, weapon=0.0, explosive=0.0),
    shielding=ShieldingRates(decoy=0.0),
    passenger_count=(0.0, 0.0, 0.0, 0.0, 1.0),
    child_passenger=0.0,
    clutter_mean_count=0.0,
    variation=None,
)
"""Four adult passengers: every seat of a five-seat car is asked for."""


@pytest.mark.parametrize("vehicle_type", [VehicleType.SEDAN, VehicleType.HATCHBACK, VehicleType.SUV])
def test_rear_passengers_sit_behind_occupied_front_seats(vehicle_type):
    config = replace(FULL_CAR, vehicle_types={vehicle_type: 1.0})
    randomizer = SceneRandomizer.for_split(AssetSplit.TRAIN, config)
    counts = [randomizer.sample(np.random.default_rng(seed)).count(DetectionClass.OCCUPANT) for seed in range(16)]
    # Driver, front passenger and both outboard rear passengers in nearly every car (a tall driver's seat can leave a
    # tall passenger behind no room); the middle seat when the bodies leave room.
    assert np.mean(np.array(counts) >= 4) >= 0.85 and min(counts) >= 3


def test_every_vehicle_has_a_driver_even_with_a_person_hidden_behind():
    config = RandomizationConfig(
        threats=ThreatRates(hidden_person=1.0, weapon=0.0, explosive=0.0),
        uniform_zone_fraction=0.0,
        zone_weights={DetectionClass.HIDDEN_PERSON: {ZoneKind.REAR_SEAT_AREA: 1.0}},
        vehicle_types={VehicleType.SUV: 0.5, VehicleType.VAN: 0.5},
        variation=None,
    )
    randomizer = SceneRandomizer.for_split(AssetSplit.TRAIN, config)
    hidden = 0

    for seed in range(12):
        scene = randomizer.sample(np.random.default_rng(seed))
        driver = next(s for s in scene.vehicle.seats if s.is_driver)
        occupants = [o for o in scene.objects if o.label == DetectionClass.OCCUPANT]
        assert any(np.linalg.norm(o.bounds.center[1:] - driver.h_point[1:]) < 0.5 for o in occupants), seed
        hidden += scene.count(DetectionClass.HIDDEN_PERSON)

    assert hidden > 0


def test_seated_soles_rest_on_the_footwell_floor(rng):
    shape = BodyShape(asset_id="human/test", stature=1.80, girth=1.0, is_child=False)

    for hip_above_floor in (0.25, 0.32, 0.40):
        seat = SeatFit(hip_above_floor=hip_above_floor, is_driver=False)
        angles = sample_pose_angles(HumanPose.SEATED, rng=rng, seat=seat, shape=shape)
        template = build_human(shape, angles=angles, pose=HumanPose.SEATED, rng=rng, carry_items=False)
        lowest = min(s.aabb().minimum[2] for s in template.solids)
        assert lowest == pytest.approx(-hip_above_floor, abs=0.015)


def test_the_space_under_an_occupied_front_seat_can_hold_an_object(rng):
    vehicle = build_vehicle(sample_vehicle_model(VehicleType.SEDAN, 3))
    builder = _SceneBuilder(RandomizationConfig(), library=AssetLibrary(), vehicle=vehicle, rng=rng)
    builder.seat_driver()
    under_driver = next(z for z in vehicle.zones_of(ZoneKind.UNDER_FRONT_SEAT) if z.region.center[1] > 0)
    handgun = BUILDERS[ObjectKind.HANDGUN](0, rng)
    assert builder.placer.find_pose(handgun, zone=under_driver, mode=OrientationMode.ANY_FACE_DOWN) is not None


def test_threat_rates_produce_a_controlled_positive_fraction():
    randomizer = SceneRandomizer()
    positives = [
        any(o.label is not None and o.label.is_threat for o in randomizer.sample(np.random.default_rng(s)).objects)
        for s in range(120)
    ]
    assert 0.55 < np.mean(positives) < 0.85  # About a quarter of the samples carry no threat.


def test_scenes_are_identical_across_processes():
    """Datasets must be reproducible in any process (hash randomization must not influence sampling)."""
    script = (
        "import numpy as np; from xray_detector.scene.randomizer import SceneRandomizer; "
        "print([o.asset_id + str(o.zone) for s in range(6) "
        "for o in SceneRandomizer().sample(np.random.default_rng(s)).objects])"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


def test_body_catalogue_spans_sexes_ages_and_builds():
    shapes = [sample_body_shape(v) for v in range(AssetCatalog().count(HUMAN_FAMILY))]
    adults = [s for s in shapes if not s.is_child]
    assert 0.1 < np.mean([s.is_child for s in shapes]) < 0.3
    assert {s.sex for s in adults} == set(Sex)
    women = np.mean([s.stature for s in adults if s.sex == Sex.FEMALE])
    men = np.mean([s.stature for s in adults if s.sex == Sex.MALE])
    assert 0.08 < men - women < 0.18
    assert max(s.abdomen for s in adults) > 1.4 and max(s.girth for s in adults) > 1.25
    assert min(s.stature for s in shapes if s.is_child) < 1.1


@pytest.mark.parametrize("variant", [0, 7, 21, 90, 180, 333])
def test_upright_seated_height_matches_the_sitting_ratio(variant):
    shape = sample_body_shape(variant)
    upright = PoseAngles(
        trunk_pitch=0.0,
        left_arm=ArmAngles(upper=0.0, fore=0.0),
        right_arm=ArmAngles(upper=0.0, fore=0.0),
        left_leg=LegAngles(thigh=np.pi / 2, shank=0.0),
        right_leg=LegAngles(thigh=np.pi / 2, shank=0.0),
    )
    template = build_human(
        shape, angles=upright, pose=HumanPose.SEATED, rng=np.random.default_rng(0), carry_items=False
    )
    vertex = template.bounds.maximum[2] + HIP_JOINT_ABOVE_SEAT * shape.stature / REFERENCE_STATURE
    assert vertex == pytest.approx(seated_height(shape), abs=0.005)
    assert 0.45 < shape.sitting_ratio < 0.6


def test_seated_limbs_and_head_vary_on_their_own(rng):
    seat = SeatFit(hip_above_floor=0.3, is_driver=False, outboard_side=1.0)
    poses = [sample_pose_angles(HumanPose.SEATED, rng=rng, seat=seat) for _ in range(20)]
    assert any(p.left_arm != p.right_arm for p in poses)
    assert any(p.left_leg.thigh != p.right_leg.thigh for p in poses)
    assert np.std([p.head_yaw for p in poses]) > np.deg2rad(5.0)
    assert np.std([p.trunk_roll for p in poses]) > np.deg2rad(1.0)


def test_occupants_heads_clear_the_roof_liner():
    randomizer = SceneRandomizer.for_split(AssetSplit.TRAIN, replace(FULL_CAR, vehicle_types={VehicleType.SEDAN: 1.0}))
    margin = RandomizationConfig().seating.head_clearance_m

    for seed in range(10):
        rng = np.random.default_rng(seed)
        scene = randomizer.sample(rng)
        builder = _SceneBuilder(randomizer.config, library=randomizer.library, vehicle=scene.vehicle, rng=rng)

        for occupant in (o for o in scene.objects if o.label == DetectionClass.OCCUPANT):
            head = max(occupant.solids, key=lambda s: s.aabb().maximum[2])
            assert (
                head.aabb().maximum[2]
                <= builder._ceiling(float(head.center[0]), float(head.center[1])) - margin + 0.005
            ), seed
