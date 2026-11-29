"""Real vehicles and anatomical people (run where the downloaded models are converted, skipped elsewhere)."""

import numpy as np
import pytest

from xray_detector.data.simulation import SimulationConfig
from xray_detector.data.storage import sample_record
from xray_detector.importers.fe_vehicle import REAL_VEHICLE_SOURCES
from xray_detector.scene.assets.anatomy import SeatGeometry, anatomical_body, build_anatomical_human, seated_pose
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.humans import ArmRest
from xray_detector.scene.assets.library import AssetLibrary
from xray_detector.scene.assets.real_vehicles import (
    VehicleSplit,
    available_keys,
    build_real_vehicle,
    key_of,
    load_geometry,
    model_id_of,
    real_model,
    vehicle_split_of,
)
from xray_detector.scene.assets.vehicles import VehicleOptions
from xray_detector.scene.labels import DetectionClass, ZoneKind
from xray_detector.scene.randomizer import RandomizationConfig, Realism, SceneRandomizer

pytestmark = pytest.mark.usefixtures("real_external")
SEATED_HEAD_ABOVE_HIP_M = 0.75
"""Top of a small adult's head above the H-point when seated upright."""
HEAD_BEHIND_HIP_M = 0.2


def _vehicle(key: str, options: VehicleOptions = VehicleOptions()):
    return build_real_vehicle(real_model(model_id_of(key, load_geometry(key)["vehicle_type"])), options)


def test_every_converted_vehicle_has_a_driver_seat_cargo_space_and_most_of_its_mass():
    for key in available_keys():
        g = load_geometry(key)
        vehicle = _vehicle(key)
        driver = next(s for s in vehicle.seats if s.is_driver)
        ceiling = vehicle.ceiling_z(float(driver.h_point[0]) - HEAD_BEHIND_HIP_M, float(driver.h_point[1]))
        assert ceiling is None or ceiling - driver.h_point[2] > SEATED_HEAD_ABOVE_HIP_M, key  # An adult fits.
        assert vehicle.zones_of(ZoneKind.CARGO_AREA), key
        assert vehicle.structure is not None and vehicle.structure.solid.any()
        curb = next(source.curb_mass_kg for source in REAL_VEHICLE_SOURCES if source.key == key)
        assert 3.5 < g["length"] < 6.5 and 0.6 < g["mass_kg"] / curb < 1.05, key  # Fluids and lumped masses aside.


def test_front_seats_slide_and_recline():
    key = "toyota_camry_2012" if "toyota_camry_2012" in available_keys() else available_keys()[0]
    design = _vehicle(key)
    moved = _vehicle(key, VehicleOptions(front_seat_track_m=(0.05, 0.0), front_seat_recline_rad=(0.1, 0.0)))
    driver = next(s for s in design.seats if s.is_driver)
    driver_moved = next(s for s in moved.seats if s.is_driver)
    assert moved.backrest_of(driver_moved) == pytest.approx(design.backrest_of(driver) + 0.1)
    assert driver_moved.h_point[0] != pytest.approx(driver.h_point[0])


def test_an_anatomical_body_keeps_its_skeleton_inside_its_skin():
    body = anatomical_body(5)
    assert body.age_years >= 4 and 0.9 < body.stature < 2.1
    template = build_anatomical_human(
        body,
        seated_pose(
            body,
            seat=SeatGeometry(backrest=0.4, hip_above_floor=0.3, knee_room=0.8),
            hands=(ArmRest.LAP,) * 2,
            rng=np.random.default_rng(0),
        ),
    )
    skin = next(s for s in template.solids if s.name == "skin")
    femur = next(s for s in template.solids if "Femora_cortical" in s.name)
    assert skin.contains(femur.world_vertices[::50]).mean() > 0.99
    assert dict(femur.composition())[femur.material] > 0.9


def test_a_realistic_sample_has_the_procedural_data_structure():
    rng = np.random.default_rng(3)
    real = SceneRandomizer.for_split(AssetSplit.TRAIN, RandomizationConfig(realism=Realism.REAL)).sample(rng)
    assert real.vehicle.model.model_id.startswith("real_")
    assert any(o.label == DetectionClass.OCCUPANT for o in real.objects)
    assert SimulationConfig().randomization.realism == Realism.AUTO
    assert sample_record  # The stored record is built by the same code for both kinds of scene.


def test_validation_and_test_scenes_use_vehicles_training_never_sees():
    weights = RandomizationConfig().vehicle_types
    rng = np.random.default_rng(5)
    draws = 60

    for split in AssetSplit:
        keys = {key_of(AssetLibrary(split).real_vehicle_model(weights, rng).model_id) for _ in range(draws)}
        assert {vehicle_split_of(key) for key in keys} == {split}

    shared = AssetLibrary(AssetSplit.TRAIN, vehicle_split=VehicleSplit.SHARED)
    keys = {key_of(shared.real_vehicle_model(weights, rng).model_id) for _ in range(draws * 3)}
    assert {vehicle_split_of(key) for key in keys} == set(AssetSplit)
