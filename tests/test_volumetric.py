"""The 3-D multi-view detector: geometry, consistent augmentation, model, objective, evaluation and camera fusion."""

import json

import numpy as np
import pytest
import torch

from xray_detector.cameras.camera import CameraPosition, CameraRig
from xray_detector.cameras.person_detection import PersonDetection
from xray_detector.cli import _augmentation, build_parser
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.detection.encoding import BACKSCATTER_CHANNELS, TRANSMISSION_CHANNELS
from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.labels import DetectionClass
from xray_detector.volumetric.dataset import (
    CLASSES,
    VIEWS,
    VolumeAugmentation,
    VolumeDataset,
    dropped_lines,
    volume_collate,
)
from xray_detector.volumetric.evaluation import PassageResult, average_precision, evaluate
from xray_detector.volumetric.geometry import GridTransform, ViewProjection, VolumeSpec, fractional_rows
from xray_detector.volumetric.input_volume import BACKSCATTER_LAYERS, VolumeLayer, input_volume
from xray_detector.volumetric.model import VolumeDetector, VolumeModelConfig
from xray_detector.volumetric.objective import Detections, decode, detection_losses, heatmap_targets
from xray_detector.volumetric.occupancy import (
    FusedPerson,
    OccupancyFusion,
    SightLine,
    _credit_sight_lines,
    entry_distance,
    roof_height_m,
)
from xray_detector.volumetric.training import EPOCH_REPORT, EPOCH_WEIGHTS, VolumeTrainer, VolumeTrainingConfig

COARSE = VolumeSpec(voxel_m=0.2)
"""A coarse grid keeps the CPU tests fast."""
SMALL = VolumeModelConfig(width=8, view_features=8, volume_width=8, groups=4)


@pytest.fixture(scope="module")
def portal(preview_portal_spec):
    return preview_portal_spec.__class__().scaled(4.0)


@pytest.fixture(scope="module")
def samples(portal, cpu):
    simulator = SampleSimulator(SimulationConfig(portal=portal), device=cpu)
    return [simulator.simulate(i) for i in (1, 2, 3)]


def test_views_are_encoded_into_their_input_channels(samples, portal):
    item = VolumeDataset(samples, portal=portal, volume=COARSE)[0]
    channels = {Modality.TRANSMISSION: TRANSMISSION_CHANNELS, Modality.BACKSCATTER: BACKSCATTER_CHANNELS}
    assert all(image.shape[0] == channels[view.modality] for view, image in item.images.items())
    assert all(0.0 <= image.min() and image.max() <= 1.0 for image in item.images.values())


def test_the_input_volume_lifts_every_view_into_the_grid(samples, portal):
    volume = input_volume(samples[0], portal=portal, volume=COARSE)
    layers = volume.layers
    assert set(layers) == set(VolumeLayer)
    assert all(v.shape == COARSE.shape and 0.0 <= v.min() and v.max() <= 1.0 for v in layers.values())
    top, side = layers[VolumeLayer.TRANSMISSION_TOP], layers[VolumeLayer.TRANSMISSION_SIDE]
    assert np.array_equal(layers[VolumeLayer.TRANSMISSION_BOTH], np.minimum(top, side))
    backscatter = np.max([layers[layer] for layer in BACKSCATTER_LAYERS], axis=0)
    assert np.array_equal(layers[VolumeLayer.BACKSCATTER_ANY], backscatter)
    assert set(volume.material) == {layer for layer in VolumeLayer if layer.is_transmission}
    # A person is dense in both transmission views; most of the grid (air, thin panels) is not.
    person = next(o for o in samples[0].objects if o.label in (DetectionClass.OCCUPANT, DetectionClass.HIDDEN_PERSON))
    voxel = tuple(COARSE.to_voxels(np.asarray(person.center_m)).astype(int))
    both = layers[VolumeLayer.TRANSMISSION_BOTH]
    assert both[voxel] > np.median(both)


def test_the_input_volume_needs_the_portal_the_passage_was_scanned_with(samples):
    with pytest.raises(ValueError, match="another portal"):
        input_volume(samples[0], portal=PortalSpec(), volume=COARSE)


@pytest.mark.parametrize("view", VIEWS)
def test_fractional_rows_agree_with_the_nearest_ray(portal, view):
    fan = portal.views[view].fan
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(-0.9, 0.9, 300), rng.uniform(0.1, 1.9, 300)])
    rows = fractional_rows(fan, points)
    inside = np.isfinite(rows)
    nearest = np.array([fan.row_through(tuple(p)) for p in points[inside]])
    assert inside.mean() > 0.95
    # Sub-row agreement; at the corner of an L-shaped array nearest-by-angle and by-arc differ slightly more.
    assert np.abs(rows[inside] - nearest).max() <= 0.6


def test_object_centres_project_into_their_top_view_boxes(samples, portal):
    view = ScanView.TRANSMISSION_TOP
    inside = []

    for sample in samples:
        image = sample.views[view]
        projection = ViewProjection(
            fan=portal.views[view].fan,
            column_origin_m=image.column_origin_m,
            column_pitch_m=image.column_pitch_m,
            shape=image.data.shape[1:],
            lateral_offset_m=sample.metadata.lateral_offset_m,
        )

        for obj in sample.objects:
            if view in obj.boxes and obj.boxes[view].visibility > 0.3:
                u, v = projection.normalised(np.array([obj.center_m]))[0]
                column = (u + 1) * image.data.shape[2] / 2 - 0.5
                row = (v + 1) * image.data.shape[1] / 2 - 0.5
                x0, y0, x1, y1 = obj.boxes[view].box
                inside.append(x0 - 1 <= column <= x1 + 1 and y0 - 1 <= row <= y1 + 1)

    assert inside and np.mean(inside) > 0.9


def test_grid_transform_inverts():
    transform = GridTransform.random(
        np.random.default_rng(3), rotation_deg=(2, 1, 1), scale=0.03, shift_m=(0.2, 0.05, 0.03)
    )
    center = np.array([3.0, 0.0, 1.0])
    points = np.random.default_rng(1).normal(size=(20, 3))
    assert np.allclose(
        transform.canonical(transform.sample_points(points, center=center), center=center), points, atol=1e-9
    )


def test_augmentation_is_per_epoch_and_moves_labels_with_the_views(samples, portal):
    dataset = VolumeDataset(samples, portal=portal, volume=COARSE, augmentation=VolumeAugmentation())
    dataset.set_epoch(1)
    first, again = dataset[0], dataset[0]
    dataset.set_epoch(2)
    second = dataset[0]
    assert torch.equal(first.grids, again.grids) and torch.equal(first.centers, again.centers)
    assert not torch.equal(first.grids, second.grids)
    assert not torch.equal(first.images[ScanView.TRANSMISSION_TOP], second.images[ScanView.TRANSMISSION_TOP])
    plain = VolumeDataset(samples, portal=portal, volume=COARSE)[0]
    assert len(plain.centers) == len(samples[0].objects)
    assert set(first.images) == set(VIEWS) and first.grids.shape == (len(VIEWS), *COARSE.shape, 2)


def test_targets_peak_at_object_centres():
    weapon = DetectionClass.WEAPON
    centers, sizes = [torch.tensor([[5.3, 4.6, 6.2]])], [torch.tensor([[0.3, 0.2, 0.1]])]
    target = heatmap_targets(
        centers,
        sizes=sizes,
        labels=[torch.tensor([int(weapon)])],
        shape=(12, 10, 12),
        voxel_m=0.05,
        classes=len(CLASSES),
    )
    channel = CLASSES.index(weapon)
    assert target[0, channel, 5, 4, 6] == pytest.approx(1.0)
    assert target.max() == pytest.approx(1.0) and target[0, :channel].max() == 0.0


def test_model_learns_and_decodes(samples, portal):
    torch.manual_seed(0)
    dataset = VolumeDataset(samples, portal=portal, volume=COARSE)
    batch = volume_collate([dataset[0], dataset[1]])
    model = VolumeDetector(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []

    for _ in range(12):
        outputs = model(batch.images, batch.grids)
        loss = detection_losses(outputs, batch, voxel_m=COARSE.voxel_m).total
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert np.isfinite(losses).all() and losses[-1] < losses[0]
    detections = decode(model(batch.images, batch.grids), minimum_m=COARSE.minimum_m, voxel_m=COARSE.voxel_m)
    assert len(detections) == 2 and set(detections[0].class_scores) == set(CLASSES)
    assert set(np.unique(detections[0].labels)) <= {int(c) for c in CLASSES}


def _perfect(result_id: int, centers: np.ndarray, labels: np.ndarray) -> PassageResult:
    detections = Detections(
        centers_m=centers,
        sizes_m=np.full((len(centers), 3), 0.3),
        labels=labels,
        scores=np.ones(len(centers)),
        class_scores={c: float(np.any(labels == int(c))) for c in CLASSES},
    )
    return PassageResult(sample_id=result_id, detections=detections, true_centers_m=centers, true_labels=labels)


def test_evaluation_of_perfect_detections():
    weapon, person = int(DetectionClass.WEAPON), int(DetectionClass.HIDDEN_PERSON)
    results = [
        _perfect(0, centers=np.array([[1.0, 0.2, 0.5]]), labels=np.array([weapon])),
        _perfect(1, centers=np.array([[2.0, -0.3, 0.6]]), labels=np.array([person])),
        _perfect(2, centers=np.zeros((0, 3)), labels=np.zeros(0, dtype=np.int64)),
    ]
    report = evaluate(results)
    assert report.average_precision["weapon"] == pytest.approx(1.0)
    assert report.passage["any_threat"]["auc"] == pytest.approx(1.0)
    assert average_precision(np.array([0.9, 0.8]), np.array([False, True]), positives=1) == pytest.approx(0.5)


def test_a_line_of_sight_credits_only_the_first_person_it_enters():
    near, far = np.array([2.0, 0.4, 1.1]), np.array([1.94, -0.4, 1.04])
    origin = np.array([2.2, 3.0, 1.3])
    line = SightLine(camera="left", origin=origin, direction=(near - origin) / np.linalg.norm(near - origin))
    regions = [(far - 0.1, far + 0.1), (near - 0.1, near + 0.1)]
    assert all(entry_distance(line, low=low, high=high) is not None for low, high in regions)
    persons = [
        FusedPerson(center_m=c, size_m=np.ones(3), label=DetectionClass.OCCUPANT, score=1.0, expected_visible=True)
        for c in (far, near)
    ]
    _credit_sight_lines([line], persons=persons, regions=regions)
    assert persons[1].seen_by == ["left"] and persons[0].unseen


def test_the_roof_height_is_read_from_the_side_view(samples, portal):
    for sample in samples:
        geometry_height = sample.objects and max(o.center_m[2] + 0.5 * o.size_m[2] for o in sample.objects)
        roof = roof_height_m(sample, portal=portal)
        assert 1.0 < roof < 2.6
        assert roof > geometry_height - 0.15  # The occupants are inside the vehicle (coarse preview scans).


def test_fusion_reports_a_person_the_cameras_should_see_but_do_not(samples, portal):
    sample = next(s for s in samples if s.cameras is not None)
    occupant = next(o for o in sample.objects if o.label == DetectionClass.OCCUPANT)
    xray = Detections(
        centers_m=np.array([occupant.center_m]),
        sizes_m=np.array([occupant.size_m]),
        labels=np.array([int(DetectionClass.OCCUPANT)]),
        scores=np.array([0.9]),
        class_scores=dict.fromkeys(CLASSES, 0.0),
    )
    fusion = OccupancyFusion(CameraRig())
    roof = roof_height_m(sample, portal=portal)
    unseen = fusion.fuse(xray, camera_detections=[], capture=sample.cameras, roof_height_m=roof)
    assert unseen.persons[0].expected_visible and unseen.alarm
    unknown = fusion.fuse(xray, camera_detections=[], capture=sample.cameras, roof_height_m=None)
    assert not unknown.persons[0].expected_visible  # No window line: only the X-ray's classes count.
    frame = sample.cameras.frames[CameraPosition.LEFT]
    seen_boxes = [p.box for p in frame.persons.values() if p.box is not None]

    if seen_boxes:
        detection = PersonDetection(camera=CameraPosition.LEFT, box=seen_boxes[0], score=0.9)
        seen = fusion.fuse(xray, camera_detections=[detection], capture=sample.cameras, roof_height_m=roof)
        assert seen.persons[0].seen_by


def test_trainer_writes_weights_and_a_report_every_epoch(samples, portal, tmp_path):
    train = VolumeDataset(samples[:2], portal=portal, volume=COARSE, augmentation=VolumeAugmentation())
    validation = VolumeDataset(samples[2:], portal=portal, volume=COARSE)
    config = VolumeTrainingConfig(
        epochs=2, batch_size=2, accumulation=1, num_workers=0, output_dir=str(tmp_path), model=SMALL
    )
    history = VolumeTrainer(train, validation_set=validation, config=config, device=torch.device("cpu")).train()
    assert [h["epoch"] for h in history] == [1, 2]

    for epoch in (1, 2):
        assert (tmp_path / EPOCH_WEIGHTS.format(epoch=epoch)).exists()
        report = json.loads((tmp_path / EPOCH_REPORT.format(epoch=epoch)).read_text())
        assert "average_precision" in report and "passage" in report

    assert (tmp_path / "best.pt").exists() and (tmp_path / "best_report.json").exists()


def test_lane_error_modes_change_their_inputs_only(samples, portal):
    plain = VolumeDataset(samples, portal=portal, volume=COARSE, augmentation=VolumeAugmentation())
    lane = VolumeAugmentation(lateral_error_sigma_m=0.05, speed_error_sigma=0.01, dropped_lines_max=2)
    errors = VolumeDataset(samples, portal=portal, volume=COARSE, augmentation=lane)
    a, b = plain[0], errors[0]
    # The geometry and labels come from the unchanged stream: only the projections and the signal differ.
    assert torch.equal(a.centers, b.centers) and torch.equal(a.labels, b.labels)
    assert not torch.equal(a.grids, b.grids)
    assert torch.equal(plain[0].grids, a.grids) and torch.equal(errors[0].grids, b.grids)


def test_dropped_lines_repeat_the_last_good_column():
    lost = dropped_lines(np.arange(50.0)[None], rng=np.random.default_rng(3), count_max=3)
    repeated = np.flatnonzero(np.diff(lost[0]) == 0)
    assert len(repeated) > 0 and np.all(np.diff(lost[0]) >= 0)


def test_the_command_line_sets_augmentation_modes():
    args = build_parser().parse_args(
        ["train-volume", "--train", "d", "--augment", "dropped_lines_max=2", "shift_m=0.3,0.06,0.04"]
    )
    augmentation = _augmentation(VolumeAugmentation(), args=args)
    assert augmentation.dropped_lines_max == 2 and augmentation.shift_m == (0.3, 0.06, 0.04)

    with pytest.raises(SystemExit):
        _augmentation(
            VolumeAugmentation(),
            args=build_parser().parse_args(["train-volume", "--train", "d", "--augment", "blurr=1"]),
        )
