"""Model-aware checks: cavity geometry, the filled-cavity check and scan-based model verification."""

import numpy as np
import pytest

from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.detection.empty_space import (
    NORMALLY_EMPTY,
    CavityGrid,
    EmptySpaceInspector,
    FillMaterial,
    occupiable_interior,
    vehicle_zones,
)
from xray_detector.detection.heavy_metal import HeavyMetalInspector, OffsetSearch
from xray_detector.detection.reference import REFERENCE_OPTIONS, VehicleVerifier, VerificationSettings
from xray_detector.geometry import box
from xray_detector.physics.materials import Material
from xray_detector.scanner.geometry import ScanView
from xray_detector.scene.assets.vehicles import build_vehicle, model_from_id
from xray_detector.scene.labels import DetectionClass, ObjectKind, ZoneKind
from xray_detector.scene.objects import Scene, SceneObject

MODEL = "vehicle_sedan/052"
OTHER_MODEL = "vehicle_sedan/017"
VIEWS = (ScanView.TRANSMISSION_TOP, ScanView.TRANSMISSION_SIDE)
DOOR = "door_front_left"
PREVIEW_VERIFICATION = VerificationSettings(max_mismatch=0.3)
"""Preview scans are 4x coarser: the full-resolution calibration of the verification limit does not apply."""


def _zone(name: str):
    return next(z for z in vehicle_zones(MODEL) if z.name == name)


@pytest.fixture(scope="module")
def portal_spec(preview_portal_spec):
    return preview_portal_spec.with_views(*VIEWS)


@pytest.fixture(scope="module")
def inspector(portal_spec, cpu) -> EmptySpaceInspector:
    return EmptySpaceInspector(HeavyMetalInspector(portal_spec, cpu, offset_search=OffsetSearch(0.0, (0.01,))))


@pytest.fixture(scope="module")
def simulator(portal_spec, cpu) -> SampleSimulator:
    return SampleSimulator(SimulationConfig(portal=portal_spec, cameras=None, lateral_sensor_sigma_m=0.0), cpu)


def _sample(simulator, contents: list[SceneObject]):
    scene = Scene(build_vehicle(model_from_id(MODEL), REFERENCE_OPTIONS), contents)
    return simulator.simulate_scene(scene, np.random.default_rng(3))


def _door_filling() -> SceneObject:
    """A 6 L block of plastic explosive stand-in (water) in the front-left door cavity."""
    region = _zone(DOOR).region
    center, size = region.center, np.minimum(region.size * 0.7, (0.40, 0.08, 0.25))
    return SceneObject(
        kind=ObjectKind.PLASTIC_EXPLOSIVE,
        asset_id="test/door",
        solids=[box(center, size, Material.WATER)],
        label=DetectionClass.EXPLOSIVE,
        zone=ZoneKind.DOOR_CAVITY,
    )


def test_cavity_grid_covers_the_zone_volume():
    zone = _zone("roof_liner")
    grid = CavityGrid.of(zone, 0.01)
    assert grid.points_yz.shape == (grid.shape[0] * grid.shape[1], 2)
    assert grid.voxel_volume_m3 * np.prod(grid.shape) == pytest.approx(np.prod(zone.region.size))
    assert np.all(grid.points_yz >= zone.region.minimum[1:]) and np.all(grid.points_yz <= zone.region.maximum[1:])


def test_cavities_are_the_normally_empty_zones_and_the_interior_holds_the_seats():
    cavities = EmptySpaceInspector.cavities(MODEL)
    assert cavities and all(z.kind in NORMALLY_EMPTY for z in cavities)
    seat = _zone("seat_surface_front_left").region
    interior = occupiable_interior(MODEL, np.array([seat.center[0]]))
    assert len(interior) == 1
    assert np.all(interior[0].minimum_yz <= seat.minimum[1:]) and np.all(interior[0].maximum_yz >= seat.maximum[1:])
    assert interior[0].maximum_yz[1] >= _zone("roof_liner").region.minimum[2]


def test_from_above_a_door_cavity_is_exclusive_and_the_roof_liner_is_not(inspector, simulator):
    sample = _sample(simulator, [])
    analysis = inspector.heavy_metal.analyses(sample, MODEL)
    shares = {}

    for name in (DOOR, "roof_liner"):
        grid = CavityGrid.of(_zone(name), inspector.settings.voxel_m)
        views = inspector._samples(
            sample, model_id=MODEL, zone=_zone(name), grid=grid, analyses=analysis, person_boxes={}
        )
        shares[name] = float(views[ScanView.TRANSMISSION_TOP].exclusive.mean())

    assert shares[DOOR] > 0.3
    assert shares["roof_liner"] < 0.5 * shares[DOOR]


def test_empty_vehicle_has_no_filled_cavity(inspector, simulator):
    assert inspector.inspect(_sample(simulator, []), MODEL) == []


def test_filled_door_cavity_is_found_at_its_position(inspector, simulator):
    filling = _door_filling()
    findings = inspector.inspect(_sample(simulator, [filling]), MODEL)
    assert [f.zone for f in findings] == [DOOR]
    assert findings[0].center_m == pytest.approx(tuple(filling.bounds.center), abs=0.15)
    assert findings[0].volume_m3 >= 0.5 * np.prod(filling.bounds.size)
    assert findings[0].material == FillMaterial.ORGANIC
    assert not findings[0].possible_lead_cover


def test_verifier_prefers_the_true_model(inspector, simulator):
    heavy_metal = inspector.heavy_metal
    verifier = VehicleVerifier(
        heavy_metal.references,
        settings=PREVIEW_VERIFICATION,
        registration=heavy_metal.analyzers[ScanView.TRANSMISSION_TOP].pixels.registration.registered,
    )
    verification = verifier.verify(_sample(simulator, [_door_filling()]), [OTHER_MODEL, MODEL])
    assert verification.model_id == MODEL
    assert verification.verified
    assert verification.mismatch[OTHER_MODEL] > verification.mismatch[MODEL]
