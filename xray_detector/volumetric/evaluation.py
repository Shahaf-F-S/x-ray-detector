"""Evaluation of the 3-D detector on held-out passages.

- **Object level:** average precision per class. A detection finds an object of its class when its centre is
  within the class's radius of the object's centre (each object found once, highest score first).
- **Passage level** (the operational question, "does this vehicle carry a threat?"): the passage score of a
  class is its highest centre probability; ROC area and detection rate at fixed false-alarm rates, per threat
  class and for any threat.
"""

import time
from dataclasses import asdict, dataclass, field
from typing import Final

import numpy as np
import torch
from torch.utils.data import DataLoader

from xray_detector.detection.evaluation import OPERATING_FALSE_ALARM_RATES, detection_at_false_alarm, roc_auc
from xray_detector.scene.labels import THREAT_CLASSES, DetectionClass
from xray_detector.volumetric.dataset import CLASSES, VolumeBatch
from xray_detector.volumetric.geometry import VolumeSpec
from xray_detector.volumetric.model import VolumeDetector
from xray_detector.volumetric.objective import Detections, decode

FOUND_RADIUS_M: Final = {
    DetectionClass.OCCUPANT: 0.5,
    DetectionClass.HIDDEN_PERSON: 0.5,
    DetectionClass.WEAPON: 0.25,
    DetectionClass.EXPLOSIVE: 0.25,
    DetectionClass.HEAVY_METAL: 0.25,
}
"""A detection within this distance of an object's centre finds it."""
PASSAGE_CLASSES: Final = tuple(c for c in CLASSES if c in THREAT_CLASSES)


@dataclass
class PassageResult:
    sample_id: int
    detections: Detections
    true_centers_m: np.ndarray
    true_labels: np.ndarray


@dataclass
class VolumeReport:
    average_precision: dict[str, float]
    mean_average_precision_threats: float
    passage: dict[str, dict[str, float]]
    localisation_error_m: dict[str, float]
    passages: int
    seconds_per_passage: float
    counts: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict:
        return asdict(self)


@torch.no_grad()
def predict(
    model: VolumeDetector, loader: DataLoader, volume: VolumeSpec, device: torch.device
) -> tuple[list[PassageResult], float]:
    model.eval()
    results, elapsed, passages = [], 0.0, 0

    for batch in loader:
        batch: VolumeBatch = batch.to(device)
        start = time.perf_counter()

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outputs = model(batch.images, batch.grids)

        detections = decode(outputs, minimum_m=volume.minimum_m, voxel_m=volume.voxel_m)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed += time.perf_counter() - start
        passages += len(detections)

        for info, found, centers, labels in zip(batch.info, detections, batch.centers, batch.labels):
            results.append(
                PassageResult(
                    sample_id=info["sample_id"],
                    detections=found,
                    true_centers_m=volume.to_metres(centers.cpu().numpy()),
                    true_labels=labels.cpu().numpy(),
                )
            )

    return results, elapsed / max(passages, 1)


def _matches(result: PassageResult, label: int, radius: float) -> tuple[np.ndarray, np.ndarray, int, list[float]]:
    """(scores, hit flags) of the detections of `label`, the number of objects, and the hit distances."""
    d = result.detections
    mine = np.nonzero(d.labels == label)[0]
    mine = mine[np.argsort(-d.scores[mine])]
    truth = result.true_centers_m[result.true_labels == label]
    used = np.zeros(len(truth), dtype=bool)
    hits, distances = np.zeros(len(mine), dtype=bool), []

    for n, index in enumerate(mine):
        if len(truth) == 0:
            break

        distance = np.linalg.norm(truth - d.centers_m[index], axis=1)
        distance[used] = np.inf
        best = int(np.argmin(distance))

        if distance[best] <= radius:
            used[best], hits[n] = True, True
            distances.append(float(distance[best]))

    return d.scores[mine], hits, len(truth), distances


def average_precision(scores: np.ndarray, hits: np.ndarray, positives: int) -> float:
    if positives == 0:
        return float("nan")

    order = np.argsort(-scores)
    hits = hits[order]
    true_positives, false_positives = np.cumsum(hits), np.cumsum(~hits)
    recall = true_positives / positives
    precision = true_positives / np.maximum(true_positives + false_positives, 1)
    envelope = np.maximum.accumulate(np.concatenate([precision, [0.0]])[::-1])[::-1]
    steps = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(steps * envelope[: len(steps)]))


def evaluate(results: list[PassageResult], seconds_per_passage: float = float("nan")) -> VolumeReport:
    ap, errors, counts = {}, {}, {}

    for label, cls in enumerate(CLASSES):
        parts = [_matches(r, label=label, radius=FOUND_RADIUS_M[cls]) for r in results]
        scores = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
        hits = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, dtype=bool)
        positives = sum(p[2] for p in parts)
        distances = [d for p in parts for d in p[3]]
        ap[cls.name.lower()] = average_precision(scores, hits=hits, positives=positives)
        errors[cls.name.lower()] = float(np.median(distances)) if distances else float("nan")
        counts[cls.name.lower()] = positives

    threat_ap = [ap[c.name.lower()] for c in PASSAGE_CLASSES if not np.isnan(ap[c.name.lower()])]
    return VolumeReport(
        average_precision=ap,
        mean_average_precision_threats=float(np.mean(threat_ap)) if threat_ap else float("nan"),
        passage=_passage_metrics(results),
        localisation_error_m=errors,
        passages=len(results),
        seconds_per_passage=seconds_per_passage,
        counts=counts,
    )


def _passage_metrics(results: list[PassageResult]) -> dict[str, dict[str, float]]:
    metrics = {}
    columns = [CLASSES.index(c) for c in PASSAGE_CLASSES]
    scores = np.array([r.detections.class_scores for r in results]).reshape(len(results), -1)
    present = np.array([[np.any(r.true_labels == k) for k in range(len(CLASSES))] for r in results]).reshape(
        len(results), -1
    )
    groups = {c.name.lower(): ([CLASSES.index(c)]) for c in PASSAGE_CLASSES} | {"any_threat": columns}

    for name, cols in groups.items():
        score, positive = scores[:, cols].max(axis=1), present[:, cols].any(axis=1)
        entry = {"auc": roc_auc(score, positive), "positives": int(positive.sum()), "negatives": int((~positive).sum())}

        for rate in OPERATING_FALSE_ALARM_RATES:
            pd, threshold = detection_at_false_alarm(score, positives=positive, false_alarm_rate=rate)
            entry[f"pd@pfa={rate:g}"], entry[f"threshold@pfa={rate:g}"] = pd, threshold

        metrics[name] = entry

    return metrics
