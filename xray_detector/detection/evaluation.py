"""Evaluation metrics (spec 5.5): mAP@0.5, ROC AUC, Pd at fixed Pfa, calibration, breakdowns, latency."""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from xray_detector.detection.datasets import TargetInfo
from xray_detector.scene.labels import THREAT_CLASSES, DetectionClass

IOU_THRESHOLD: Final = 0.5
OPERATING_FALSE_ALARM_RATES: Final = (0.01, 0.05)
CALIBRATION_BINS: Final = 10
VISIBILITY_BINS: Final = (0.0, 0.1, 0.3, 1.01)


@dataclass
class ImageResult:
    """Predictions and ground truth of one evaluated image."""

    pred_boxes: np.ndarray
    pred_labels: np.ndarray
    pred_scores: np.ndarray
    gt_boxes: np.ndarray
    gt_labels: np.ndarray
    info: TargetInfo


def average_precision(results: list[ImageResult], label: int, iou_threshold: float = IOU_THRESHOLD) -> float:
    """VOC all-point AP of one class; predictions overlapping 'difficult' objects are ignored."""
    records, n_positive = [], 0

    for image_index, r in enumerate(results):
        n_positive += int((r.gt_labels == label).sum())

        for box, score in zip(r.pred_boxes[r.pred_labels == label], r.pred_scores[r.pred_labels == label]):
            records.append((float(score), image_index, box))

    if n_positive == 0:
        return float("nan")

    records.sort(key=lambda t: -t[0])
    matched = defaultdict(set)
    tp, fp = np.zeros(len(records)), np.zeros(len(records))

    for k, (_, image_index, box) in enumerate(records):
        r = results[image_index]
        gt = r.gt_boxes[r.gt_labels == label]
        best_iou, best = 0.0, -1

        if len(gt):
            ious = box_iou(torch.as_tensor(box[None]), torch.as_tensor(gt))[0].numpy()
            best, best_iou = int(ious.argmax()), float(ious.max())

        if best_iou >= iou_threshold and best not in matched[image_index]:
            tp[k] = 1
            matched[image_index].add(best)

        elif not _overlaps_difficult(box, label=label, info=r.info, iou_threshold=iou_threshold):
            fp[k] = 1

    recall = np.cumsum(tp) / n_positive
    precision = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1e-9)
    precision = np.maximum.accumulate(np.concatenate([[0.0], precision, [0.0]])[::-1])[::-1]
    recall = np.concatenate([[0.0], recall, [1.0]])
    steps = np.flatnonzero(recall[1:] != recall[:-1])
    return float(((recall[steps + 1] - recall[steps]) * precision[steps + 1]).sum())


def _overlaps_difficult(box: np.ndarray, label: int, info: TargetInfo, iou_threshold: float) -> bool:
    difficult = info.difficult_boxes[info.difficult_labels == label]

    if len(difficult) == 0:
        return False

    return bool(box_iou(torch.as_tensor(box[None]), torch.as_tensor(difficult)).max() >= iou_threshold)


def roc_auc(scores: np.ndarray, positives: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U statistic, ties counted half)."""
    pos, neg = scores[positives], scores[~positives]

    if len(pos) == 0 or len(neg) == 0:
        return float("nan")

    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def detection_at_false_alarm(scores: np.ndarray, positives: np.ndarray, false_alarm_rate: float) -> tuple[float, float]:
    """(Pd, threshold): the lowest threshold whose false-alarm rate on negatives does not exceed the target."""
    negatives = np.sort(scores[~positives])[::-1]

    if len(negatives) == 0 or positives.sum() == 0:
        return float("nan"), float("nan")

    allowed = int(np.floor(false_alarm_rate * len(negatives)))
    threshold = float(negatives[allowed]) if allowed < len(negatives) else float(negatives[-1]) - 1e-9
    return float((scores[positives] > threshold).mean()), threshold


def expected_calibration_error(scores: np.ndarray, positives: np.ndarray, bins: int = CALIBRATION_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(scores, edges) - 1, 0, bins - 1)
    error = 0.0

    for b in range(bins):
        members = index == b

        if members.any():
            error += members.mean() * abs(scores[members].mean() - positives[members].mean())

    return float(error)


@dataclass
class EvaluationReport:
    average_precision: dict[str, float] = field(default_factory=dict)
    mean_average_precision: float = float("nan")
    image_level: dict[str, dict[str, float]] = field(default_factory=dict)
    """Per threat class and 'any_threat': auc, ece, pd@pfa=..., threshold@pfa=..."""
    recall_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)
    """Object recall at the 5 % Pfa operating point by zone, kind, vehicle type and visibility."""
    latency_ms: float = float("nan")
    images: int = 0

    def summary(self) -> str:
        lines = [f"images={self.images}  mAP@0.5={self.mean_average_precision:.3f}  latency={self.latency_ms:.1f} ms"]
        lines += [f"  AP {name:14s} {ap:.3f}" for name, ap in self.average_precision.items()]

        for name, metrics in self.image_level.items():
            lines.append(f"  {name:14s} " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

        for group, values in self.recall_breakdown.items():
            lines.append(f"  recall by {group}: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(values.items())))

        return "\n".join(lines)


@torch.no_grad()
def predict_dataset(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[ImageResult], float]:
    """Run the model over a loader; returns per-image results and the mean latency per image [ms]."""
    model.eval()
    results, elapsed, count = [], 0.0, 0

    for images, targets, infos in loader:
        images = [image.to(device) for image in images]

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        outputs = model(images)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed += time.perf_counter() - start
        count += len(images)

        for output, target, info in zip(outputs, targets, infos):
            results.append(
                ImageResult(
                    pred_boxes=output["boxes"].cpu().numpy(),
                    pred_labels=output["labels"].cpu().numpy(),
                    pred_scores=output["scores"].cpu().numpy(),
                    gt_boxes=target["boxes"].numpy(),
                    gt_labels=target["labels"].numpy(),
                    info=info,
                )
            )

    return results, 1000.0 * elapsed / max(count, 1)


def _image_scores(results: list[ImageResult], classes: list[DetectionClass]) -> np.ndarray:
    return np.array(
        [max([float(s) for s, l in zip(r.pred_scores, r.pred_labels) if int(l) in classes] or [0.0]) for r in results]
    )


def _recall_breakdown(results: list[ImageResult], thresholds: dict[int, float]) -> dict[str, dict[str, float]]:
    hits: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))

    for r in results:
        for k, (box, label) in enumerate(zip(r.gt_boxes, r.gt_labels)):
            if int(label) not in thresholds:
                continue

            keep = (r.pred_labels == label) & (r.pred_scores > thresholds[int(label)])
            found = bool(
                len(r.pred_boxes[keep])
                and box_iou(torch.as_tensor(box[None]), torch.as_tensor(r.pred_boxes[keep])).max() >= IOU_THRESHOLD
            )
            attributes = r.info.object_attributes[k]
            visibility_bin = np.digitize(attributes["visibility"], VISIBILITY_BINS) - 1

            for group, value in (
                ("zone", attributes["zone"]),
                ("kind", attributes["kind"]),
                ("vehicle", r.info.vehicle_type),
                ("visibility", f"{VISIBILITY_BINS[visibility_bin]:.1f}+"),
            ):
                hits[group][value].append(found)

    return {g: {k: float(np.mean(v)) for k, v in values.items()} for g, values in hits.items()}


def evaluate_results(results: list[ImageResult], latency_ms: float = float("nan")) -> EvaluationReport:
    report = EvaluationReport(latency_ms=latency_ms, images=len(results))

    for label in DetectionClass:
        report.average_precision[label.name.lower()] = average_precision(results, int(label))

    valid = [ap for ap in report.average_precision.values() if not np.isnan(ap)]
    report.mean_average_precision = float(np.mean(valid)) if valid else float("nan")
    thresholds: dict[int, float] = {}
    groups = {c.name.lower(): [c] for c in sorted(THREAT_CLASSES)} | {"any_threat": sorted(THREAT_CLASSES)}

    for name, classes in groups.items():
        scores = _image_scores(results, classes)
        positives = np.array([any(r.info.threat_flags.get(int(c), False) for c in classes) for r in results])
        metrics = {"auc": roc_auc(scores, positives), "ece": expected_calibration_error(scores, positives)}

        for pfa in OPERATING_FALSE_ALARM_RATES:
            pd, threshold = detection_at_false_alarm(scores, positives=positives, false_alarm_rate=pfa)
            metrics[f"pd@pfa={pfa:g}"] = pd
            metrics[f"threshold@pfa={pfa:g}"] = threshold

        report.image_level[name] = metrics

        if len(classes) == 1:
            thresholds[int(classes[0])] = metrics[f"threshold@pfa={OPERATING_FALSE_ALARM_RATES[-1]:g}"]

    report.recall_breakdown = _recall_breakdown(
        results, {k: (v if not np.isnan(v) else 0.5) for k, v in thresholds.items()}
    )
    return report
