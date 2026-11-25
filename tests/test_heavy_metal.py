import numpy as np
import pytest

from xray_detector.data.sample import ViewImage
from xray_detector.detection.heavy_metal import FindingKind, HeavyMetalAnalyzer
from xray_detector.detection.material import BACKGROUND_STEEL_M
from xray_detector.geometry import Pose, box
from xray_detector.physics.materials import Material
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import Portal, ScannerState
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.shielding import case_for, lead_sheet
from xray_detector.scene.assets.threats import build_handgun
from xray_detector.scene.assets.vehicles import Vehicle, VehicleOptions, VehicleType, sample_vehicle_model
from xray_detector.scene.labels import DetectionClass, ObjectKind
from xray_detector.scene.objects import Scene, SceneObject
from xray_detector.scene.randomizer import RandomizationConfig, SceneRandomizer, ShieldingRates, ThreatRates

VIEW = ScanView.TRANSMISSION_TOP
CARGO_CENTER = np.array([1.0, 0.0, 0.6])


def _scene(cargo: SceneObject | None) -> Scene:
    """A 'vehicle' made of a steel floor and roof (background), with optional cargo between them."""
    model = sample_vehicle_model(VehicleType.SEDAN, 0)
    shell = [
        box((model.length / 2, 0.0, 0.3), (4.0, 1.4, 0.001), Material.STEEL),
        box((model.length / 2, 0.0, 1.4), (4.0, 1.4, 0.0008), Material.STEEL),
    ]
    scene = Scene(Vehicle(model=model, options=VehicleOptions(), solids=shell, seats=[], zones=[]))

    if cargo is not None:
        scene.objects.append(cargo)

    return scene


def _cargo(material: Material, size: tuple[float, float, float], kind: ObjectKind) -> SceneObject:
    return SceneObject(kind=kind, asset_id="test/0", solids=[box(CARGO_CENTER, size, material)], label=None)


@pytest.fixture(scope="module")
def portal(preview_portal_spec, cpu) -> Portal:
    return Portal(preview_portal_spec.with_views(VIEW), cpu)


@pytest.fixture(scope="module")
def analyzer(portal) -> HeavyMetalAnalyzer:
    return HeavyMetalAnalyzer(portal.spec.views[VIEW])


def _findings(portal, analyzer, cargo: SceneObject | None) -> list:
    state = ScannerState.nominal(portal.spec)
    scan = portal.scan(_scene(cargo), rng=np.random.default_rng(1), state=state).views[VIEW]
    reference = portal.scan(_scene(None), rng=np.random.default_rng(2), state=state).views[VIEW].image
    image = ViewImage(
        view=VIEW, data=scan.image, column_origin_m=scan.grid.x_origin_m, column_pitch_m=scan.grid.pitch_m
    )
    return analyzer.analyze(image, reference)


def test_lead_sheet_is_flagged_as_high_z_at_its_location(portal, analyzer):
    findings = _findings(
        portal, analyzer=analyzer, cargo=_cargo(Material.LEAD, size=(0.40, 0.30, 0.0015), kind=ObjectKind.LEAD_SHEET)
    )
    high_z = [f for f in findings if f.kind == FindingKind.HIGH_Z]
    assert len(high_z) == 1
    assert high_z[0].x_m == pytest.approx(CARGO_CENTER[0], abs=0.08)
    assert high_z[0].across_m == pytest.approx(CARGO_CENTER[1], abs=0.08)
    assert high_z[0].lead_equivalent_mm == pytest.approx(1.5, rel=0.35)


def test_organic_block_of_similar_attenuation_is_not_flagged(portal, analyzer):
    assert (
        _findings(
            portal, analyzer=analyzer, cargo=_cargo(Material.WATER, size=(0.40, 0.30, 0.22), kind=ObjectKind.GRAIN_SACK)
        )
        == []
    )


def test_empty_vehicle_gives_no_findings(portal, analyzer):
    assert _findings(portal, analyzer=analyzer, cargo=None) == []


def test_lead_and_organic_curves_swap_order_behind_thick_steel(analyzer):
    """In the open beam lead has the lowest ratio; a hardened beam (behind steel) reverses the K-edge contrast."""
    calibration = analyzer.calibration
    residual = np.full(len(BACKGROUND_STEEL_M), 3.0)
    background = np.arange(len(BACKGROUND_STEEL_M), dtype=float)
    lead = calibration.residual_ratio(Material.LEAD, residual_a_high=residual, background_index=background)
    organic = calibration.residual_ratio(Material.WATER, residual_a_high=residual, background_index=background)
    assert lead[0] < organic[0] - 0.015
    assert lead[-1] > organic[-1] + 0.015
    assert organic[-1] < organic[0]  # Beam hardening by the background lowers the organic ratio.


def test_lead_lined_case_fits_its_content(rng):
    gun = build_handgun(0, rng)
    case = case_for(gun, 0)
    assert case.interior.contains(gun.bounds.translated(case.bounds.center - gun.bounds.center))
    assert any(s.material == Material.LEAD for s in case.solids)
    sheet = lead_sheet(0.3, size_y=0.2, thickness=0.002, identity="lead_sheet/test")
    assert sheet.bounds.size == pytest.approx([0.3, 0.2, 0.002])


def test_randomizer_conceals_threats_in_lead_cases():
    config = RandomizationConfig(
        threats=ThreatRates(hidden_person=0.0, weapon=1.0, explosive=0.0),
        shielding=ShieldingRates(given_threat=1.0, case_share=1.0, decoy=0.0),
    )
    randomizer = SceneRandomizer.for_split(AssetSplit.TRAIN, config)
    shielded = 0

    for seed in range(10):
        scene = randomizer.sample(np.random.default_rng(seed))
        cases = [o for o in scene.objects if o.kind == ObjectKind.LEAD_LINED_CASE]
        weapons = [o for o in scene.objects if o.label == DetectionClass.WEAPON]
        assert all(c.label == DetectionClass.HEAVY_METAL for c in cases)
        shielded += sum(any(c.bounds.contains(w.bounds, tolerance=1e-6) for c in cases) for w in weapons)

    assert shielded >= 5


def test_pose_compose_keeps_content_centred_in_case(rng):
    gun = build_handgun(1, rng)
    case = case_for(gun, 1)
    pose = Pose.from_euler((1.0, 0.2, 0.5), yaw=np.pi / 2)
    placed_case = SceneObject.place(case, pose=pose, label=DetectionClass.HEAVY_METAL, zone=None)
    placed_gun = SceneObject.place(
        gun,
        pose=pose.compose(Pose(translation=case.bounds.center - gun.bounds.center)),
        label=DetectionClass.WEAPON,
        zone=None,
    )
    assert placed_case.interior.region.contains(placed_gun.bounds, tolerance=1e-6)
