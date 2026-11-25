from dataclasses import replace

import numpy as np
import pytest
import torch

from xray_detector.data.generation import SimulatedSamples
from xray_detector.data.sample import ViewImage
from xray_detector.data.simulation import SimulationConfig
from xray_detector.detection.datasets import TargetInfo, ViewDetectionDataset, detection_collate
from xray_detector.detection.encoding import AugmentationSpec, augment, encode_view
from xray_detector.detection.evaluation import (
    ImageResult,
    average_precision,
    detection_at_false_alarm,
    evaluate_results,
    roc_auc,
)
from xray_detector.detection.model import Architecture, DetectorConfig, build_detector
from xray_detector.scanner.geometry import ScanView

INFO = TargetInfo(
    sample_id=0,
    vehicle_type="sedan",
    threat_flags={2: True, 3: False, 4: False},
    object_attributes=[{"kind": "human", "zone": "cargo_area", "visibility": 0.5}],
    difficult_boxes=np.zeros((0, 4), np.float32),
    difficult_labels=np.zeros(0, np.int64),
)


def _result(pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels, info=INFO) -> ImageResult:
    as_array = lambda a, dtype=np.float32: np.asarray(a, dtype=dtype)  # noqa: E731
    return ImageResult(
        pred_boxes=as_array(pred_boxes).reshape(-1, 4),
        pred_labels=as_array(pred_labels, np.int64),
        pred_scores=as_array(pred_scores),
        gt_boxes=as_array(gt_boxes).reshape(-1, 4),
        gt_labels=as_array(gt_labels, np.int64),
        info=info,
    )


def test_transmission_encoding_is_bounded_and_three_channel(rng):
    data = np.abs(rng.normal(1.0, 1.0, (2, 20, 30))).astype(np.float32)
    encoded = encode_view(data, ScanView.TRANSMISSION_TOP)
    assert encoded.shape == (3, 20, 30) and encoded.min() >= 0 and encoded.max() <= 1


def test_augmentation_keeps_boxes_consistent(rng):
    image = ViewImage(
        view=ScanView.TRANSMISSION_TOP,
        data=np.ones((2, 50, 200), np.float32),
        column_origin_m=0.0,
        column_pitch_m=0.005,
    )
    boxes = np.array([[10, 5, 40, 20]], np.float32)
    data, new_boxes, _ = augment(image, boxes=boxes, rng=rng, spec=AugmentationSpec(lateral_flip_probability=1.0))
    assert np.all(new_boxes[:, [0, 2]] <= data.shape[2]) and np.all(new_boxes[:, [1, 3]] <= data.shape[1])
    assert new_boxes[0, 1] == pytest.approx(30) and new_boxes[0, 3] == pytest.approx(45)


def test_average_precision_perfect_and_with_false_positive():
    gt = [[0, 0, 10, 10]]
    assert average_precision(
        [_result(gt, pred_labels=[2], pred_scores=[0.9], gt_boxes=gt, gt_labels=[2])], 2
    ) == pytest.approx(1.0)
    noisy = _result(
        [[50, 50, 60, 60], [0, 0, 10, 10]], pred_labels=[2, 2], pred_scores=[0.95, 0.9], gt_boxes=gt, gt_labels=[2]
    )
    assert average_precision([noisy], 2) == pytest.approx(0.5)


def test_roc_auc_and_detection_at_false_alarm():
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    positives = np.array([True, True, False, True, False, False])
    assert roc_auc(scores, positives) == pytest.approx(8 / 9)
    pd, threshold = detection_at_false_alarm(scores, positives, false_alarm_rate=0.0)
    assert threshold == pytest.approx(0.7) and pd == pytest.approx(2 / 3)


def test_evaluation_report_on_synthetic_results():
    negative = replace(INFO, threat_flags={2: False, 3: False, 4: False}, object_attributes=[])
    results = [
        _result([[0, 0, 10, 10]], pred_labels=[2], pred_scores=[0.9], gt_boxes=[[0, 0, 10, 10]], gt_labels=[2]),
        _result([], pred_labels=[], pred_scores=[], gt_boxes=[], gt_labels=[], info=negative),
    ]
    report = evaluate_results(results)
    assert report.average_precision["hidden_person"] == pytest.approx(1.0)
    assert report.image_level["hidden_person"]["auc"] == pytest.approx(1.0)
    assert report.recall_breakdown["zone"]["cargo_area"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "architecture", [Architecture.FASTER_RCNN_MOBILENET_V3_FPN, Architecture.RETINANET_RESNET50_FPN]
)
def test_detector_trains_and_predicts_on_three_channel_images(architecture):
    model = build_detector(DetectorConfig(architecture=architecture, min_size=128, max_size=256))
    images = [torch.rand(3, 100, 220), torch.rand(3, 100, 220)]
    targets = [
        {"boxes": torch.tensor([[10.0, 10.0, 50.0, 60.0]]), "labels": torch.tensor([3])},
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros(0, dtype=torch.int64)},
    ]
    losses = model(images, targets)
    assert all(torch.isfinite(v) for v in losses.values())
    model.eval()

    with torch.no_grad():
        outputs = model(images)

    assert {"boxes", "labels", "scores"} <= set(outputs[0])


@pytest.mark.slow
def test_on_the_fly_dataset_feeds_a_training_step(preview_portal_spec):
    config = SimulationConfig(portal=preview_portal_spec.with_views(ScanView.TRANSMISSION_TOP), cameras=None)
    dataset = ViewDetectionDataset(
        SimulatedSamples(config, length=2, device="cpu"), ScanView.TRANSMISSION_TOP, augmentation=AugmentationSpec()
    )
    images, targets, infos = detection_collate([dataset[0], dataset[1]])
    model = build_detector(
        DetectorConfig(architecture=Architecture.FASTER_RCNN_MOBILENET_V3_FPN, min_size=128, max_size=320)
    )
    loss = sum(model(images, targets).values())
    loss.backward()
    assert torch.isfinite(loss)
    assert len(infos) == 2 and images[0].shape[0] == 3
