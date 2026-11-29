from dataclasses import replace

import numpy as np
import pytest

from xray_detector.cameras.camera import CameraRigSpec
from xray_detector.data.generation import (
    REUSED_ENTRY,
    REUSED_ID_OFFSET,
    check_vehicle_split,
    generate_dataset,
    generate_splits,
    reuse_samples,
)
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.storage import SampleStore, StoredSamples
from xray_detector.geometry import box
from xray_detector.physics.attenuation import material_attenuation_table
from xray_detector.physics.materials import Material
from xray_detector.scanner.geometry import ScanView, row_to_lane_position
from xray_detector.scanner.portal import Portal, ScannerState
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.vehicles import Vehicle, VehicleOptions, VehicleType, sample_vehicle_model
from xray_detector.scene.labels import DetectionClass, ObjectKind
from xray_detector.scene.objects import Scene, SceneObject

PLATE_THICKNESS_M = 0.004


def _calibration_scene(with_weapon: bool = False) -> Scene:
    """A 'vehicle' that is only a horizontal steel plate (step-wedge style test object)."""
    model = sample_vehicle_model(VehicleType.SEDAN, 0)
    plate = box((model.length / 2, 0.0, 0.8), (2.0, 1.2, PLATE_THICKNESS_M), Material.STEEL)
    scene = Scene(Vehicle(model=model, options=VehicleOptions(), solids=[plate], seats=[], zones=[]))

    if with_weapon:
        scene.objects.append(
            SceneObject(
                kind=ObjectKind.HANDGUN,
                asset_id="test/0",
                solids=[box((model.length / 2 - 0.5, 0.3, 1.0), (0.2, 0.12, 0.03), Material.STEEL)],
                label=DetectionClass.WEAPON,
            )
        )

    return scene


@pytest.fixture(scope="module")
def portal(preview_portal_spec, cpu) -> Portal:
    return Portal(preview_portal_spec, cpu)


def test_view_images_have_the_specified_shape(portal, rng):
    scan = portal.scan(_calibration_scene(), rng=rng, state=ScannerState.nominal(portal.spec))

    for view, view_scan in scan.views.items():
        spec = portal.spec.views[view]
        channels = 2 if view.modality.value == "transmission" else 1
        n_columns = int(round(portal.spec.motion.window_length_m / spec.output_pitch_m))
        assert view_scan.image.shape == (channels, spec.fan.n_samples, n_columns)
        assert np.all(np.isfinite(view_scan.image))


def test_steel_plate_attenuation_matches_polychromatic_beer_lambert(portal, rng):
    scan = portal.scan(_calibration_scene(), rng=rng, state=ScannerState.nominal(portal.spec))
    view = portal.spec.views[ScanView.TRANSMISSION_TOP]
    image = scan.views[ScanView.TRANSMISSION_TOP].image
    grid = scan.views[ScanView.TRANSMISSION_TOP].grid
    columns = np.abs(grid.centers - _calibration_scene().vehicle.model.length / 2) < 0.5
    rows = (
        np.abs(row_to_lane_position(view.fan, row=np.arange(view.fan.n_samples) + 0.5, reference=0.8, top_view=True))
        < 0.4
    )
    measured = image[:, rows][:, :, columns].mean(axis=(1, 2))
    energies = view.energy_grid.key
    transmitted = np.exp(-material_attenuation_table(energies)[Material.STEEL] * PLATE_THICKNESS_M)
    photons = view.spectrum().fluence_per_mas_m2
    expected = [
        -np.log((photons * transmitted * r).sum() / (photons * r).sum()) for r in view.detector.responses(energies)
    ]
    assert measured == pytest.approx(expected, rel=0.03)
    assert measured[0] > measured[1]  # Low-energy layer attenuates more (beam hardening / dual energy).


def test_label_box_contains_the_object_projection(portal, rng):
    scene = _calibration_scene(with_weapon=True)
    scan = portal.scan(scene, rng=rng, state=ScannerState.nominal(portal.spec))
    top = scan.views[ScanView.TRANSMISSION_TOP]
    x0, y0, x1, y1 = top.footprints[0].box
    center = scene.objects[0].center
    column = (center[0] - top.grid.x_origin_m) / top.grid.pitch_m + 0.5
    fan = portal.spec.views[ScanView.TRANSMISSION_TOP].fan
    row = fan.row_through((center[1], center[2])) + 0.5
    assert x0 <= column <= x1 and y0 <= row <= y1
    assert top.footprints[0].visibility > 0.5


def test_simulated_sample_survives_a_storage_round_trip(preview_portal_spec, cpu, tmp_path):
    rig = CameraRigSpec(cameras=tuple(replace(c, resolution=(96, 60)) for c in CameraRigSpec().cameras))
    simulator = SampleSimulator(SimulationConfig(portal=preview_portal_spec, cameras=rig), cpu)
    sample = simulator.simulate(3)
    store = SampleStore(tmp_path)
    store.write(sample)
    loaded = store.read(3)
    assert loaded.metadata == sample.metadata
    assert [o.boxes for o in loaded.objects] == [o.boxes for o in sample.objects]

    for view, image in sample.views.items():
        assert np.abs(loaded.views[view].data - image.data).max() < 2e-4

    assert set(loaded.cameras.frames) == set(sample.cameras.frames)
    again = simulator.simulate(3)
    assert np.array_equal(again.views[ScanView.TRANSMISSION_TOP].data, sample.views[ScanView.TRANSMISSION_TOP].data)


def test_a_dataset_grows_in_place_and_trains_on_its_first_samples(preview_portal_spec, tmp_path):
    portal = preview_portal_spec.with_views(ScanView.TRANSMISSION_TOP)
    config = SimulationConfig(portal=portal, cameras=None)
    generate_dataset(config, tmp_path, n_samples=2, device="cpu", show_progress=False)
    generate_dataset(config, tmp_path, n_samples=1, start_id=2, device="cpu", show_progress=False)
    manifest = SampleStore(tmp_path).read_manifest()
    assert (manifest["first_id"], manifest["count"]) == (0, 3)
    assert StoredSamples(tmp_path, limit=2).ids == [0, 1] and len(StoredSamples(tmp_path)) == 3

    with pytest.raises(ValueError):
        StoredSamples(tmp_path, limit=4)

    with pytest.raises(ValueError):
        generate_dataset(replace(config, base_seed=9), tmp_path, n_samples=1, start_id=3, show_progress=False)


def test_generated_splits_use_their_own_vehicles_and_resume(preview_portal_spec, tmp_path):
    config = SimulationConfig(portal=preview_portal_spec.with_views(ScanView.TRANSMISSION_TOP), cameras=None)
    counts = {AssetSplit.TRAIN: 2, AssetSplit.VALIDATION: 1, AssetSplit.TEST: 1}
    models = generate_splits(config, root=tmp_path, counts=counts, chunk=2, device="cpu")
    assert set(models) == set(AssetSplit) and all(models.values())
    stamps = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.npz")}
    assert len(stamps) == 4 and SampleStore(tmp_path / "test").read_manifest()["split"] == "test"
    generate_splits(config, root=tmp_path, counts=counts, chunk=2, device="cpu")  # Complete: nothing to redo.
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.npz")} == stamps
    topped_up = tmp_path / "topped_up"
    bigger = {**counts, AssetSplit.TRAIN: 3}
    generate_splits(config, root=topped_up, counts=bigger, chunk=2, device="cpu", reuse=tmp_path)
    train = SampleStore(topped_up / "train")
    assert train.sample_ids() == [0, REUSED_ID_OFFSET, REUSED_ID_OFFSET + 1]  # Two reused, one simulated.
    assert train.read_manifest()[REUSED_ENTRY]["count"] == 2
    assert SampleStore(topped_up / "test").sample_ids() == [REUSED_ID_OFFSET]


def test_reuse_copies_only_passages_whose_vehicle_belongs_to_the_split(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    config = SimulationConfig(cameras=None)
    SampleStore(source).write_manifest(
        {"split": "train", "views": [v.value for v in config.portal.views], "cameras": False}
    )
    (source / "samples").mkdir()

    for sample_id, model_id in enumerate(["vehicle_sedan/000", "vehicle_sedan/001", "vehicle_sedan/002"]):
        record = f'{{"metadata": {{"sample_id": {sample_id}, "vehicle_model_id": "{model_id}"}}}}'
        (source / "samples" / f"{sample_id:06d}.json").write_text(record, encoding="utf-8")
        (source / "samples" / f"{sample_id:06d}.npz").write_bytes(bytes([sample_id]))

    assert reuse_samples(source, target, config=config, limit=5) == 2  # Sedan 1 is a test vehicle.
    store = SampleStore(target)
    assert store.sample_ids() == [REUSED_ID_OFFSET, REUSED_ID_OFFSET + 2]
    assert store.read_record(REUSED_ID_OFFSET + 2)["metadata"]["sample_id"] == REUSED_ID_OFFSET + 2
    assert (target / "samples" / f"{REUSED_ID_OFFSET + 2:06d}.npz").read_bytes() == bytes([2])

    with pytest.raises(ValueError, match="cameras"):
        reuse_samples(source, target, config=SimulationConfig(), limit=5)


def test_a_vehicle_model_in_training_and_test_is_reported(tmp_path):
    for split, model_id in [("train", "real_sedan/a"), ("test", "real_sedan/a"), ("validation", "real_suv/b")]:
        folder = tmp_path / split / "samples"
        folder.mkdir(parents=True)
        (folder / "000000.json").write_text(f'{{"metadata": {{"vehicle_model_id": "{model_id}"}}}}', encoding="utf-8")

    with pytest.raises(ValueError, match="test: real_sedan/a"):
        check_vehicle_split(tmp_path)
