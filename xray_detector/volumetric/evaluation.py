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
OPERATING_FALSE_ALARM_RATES: Final = (0.01, 0.05)
"""False-alarm rates the passage-level detection rate and threshold are reported at."""


@dataclass
class PassageResult:
    sample_id: int
    detections: Detections
    true_centers_m: np.ndarray
    true_labels: np.ndarray
    """`DetectionClass` value of every labelled object."""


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


def _matches(
    result: PassageResult, label: DetectionClass, radius: float
) -> tuple[np.ndarray, np.ndarray, int, list[float]]:
    """(scores, hit flags) of the detections of `label`, the number of objects, and the hit distances."""
    d = result.detections
    mine = np.nonzero(d.labels == int(label))[0]
    mine = mine[np.argsort(-d.scores[mine])]
    truth = result.true_centers_m[result.true_labels == int(label)]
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


def roc_auc(scores: np.ndarray, positives: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney U statistic, ties counted half)."""
    pos, neg = scores[positives], scores[~positives]

    if len(pos) == 0 or len(neg) == 0:
        return float("nan")

    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def detection_at_false_alarm(scores: np.ndarray, positives: np.ndarray, false_alarm_rate: float) -> tuple[float, float]:
    """(Pd, threshold): the lowest threshold whose false-alarm rate on negatives does not exceed the target. A
    passage is flagged when its score is above the threshold."""
    negatives = np.sort(scores[~positives])[::-1]

    if len(negatives) == 0 or positives.sum() == 0:
        return float("nan"), float("nan")

    allowed = int(np.floor(false_alarm_rate * len(negatives)))
    threshold = float(negatives[allowed]) if allowed < len(negatives) else float(negatives[-1]) - 1e-9
    return float((scores[positives] > threshold).mean()), threshold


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

    for cls in CLASSES:
        parts = [_matches(r, label=cls, radius=FOUND_RADIUS_M[cls]) for r in results]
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
    groups = {c.name.lower(): (c,) for c in PASSAGE_CLASSES} | {"any_threat": PASSAGE_CLASSES}

    for name, classes in groups.items():
        score = np.array([max(r.detections.class_scores[c] for c in classes) for r in results])
        positive = np.array([any(np.any(r.true_labels == int(c)) for c in classes) for r in results])
        entry = {"auc": roc_auc(score, positive), "positives": int(positive.sum()), "negatives": int((~positive).sum())}

        for rate in OPERATING_FALSE_ALARM_RATES:
            pd, threshold = detection_at_false_alarm(score, positives=positive, false_alarm_rate=rate)
            entry[f"pd@pfa={rate:g}"], entry[f"threshold@pfa={rate:g}"] = pd, threshold

        metrics[name] = entry

    return metrics


PERCENT: Final = 100.0
CM_PER_M: Final = 100.0
OCCUPANCY_RULES: Final = {
    "xray_class": "X-ray classes a person as hidden",
    "cameras": "a person in the scan that no camera sees",
    "combined": "either (the lane's OCCUPANCY alarm)",
}


def describe_report(report: dict) -> str:
    """A plain-language reading of an `evaluate-volume` report (`python -m xray_detector report`)."""
    detection = report.get("detection", report)  # A test report, or a per-epoch validation report.
    rates = OPERATING_FALSE_ALARM_RATES
    lines = [
        f"3-D detector on {detection['passages']} passages ({detection['seconds_per_passage']:.2f} s per passage), "
        f"{report.get('unrecognized_share', 0.0) * PERCENT:g} % of them as unrecognized vehicles (no model prior)",
        "",
        "Does the vehicle carry it? (per passage; Pd = share of the vehicles carrying the class that are flagged",
        "when the score threshold is set so that the given share of vehicles without it is flagged)",
        f"  {'class':<15}{'carrying':>10}{'AUC':>7}"
        + "".join(f"{f'Pd at {r * PERCENT:g} % FA':>16}" for r in rates)
        + f"{f'threshold at {rates[-1] * PERCENT:g} %':>18}",
    ]

    for name, m in detection["passage"].items():
        carrying = f"{m['positives']}/{m['positives'] + m['negatives']}"
        lines.append(
            f"  {name:<15}{carrying:>10}{m['auc']:>7.2f}"
            + "".join(f"{m[f'pd@pfa={r:g}'] * PERCENT:>15.0f}%" for r in rates)
            + f"{m[f'threshold@pfa={rates[-1]:g}']:>18.2f}"
        )

    lines += [
        "",
        "Where is it? (per object; a detection finds an object within 0.5 m for people, 0.25 m otherwise)",
        f"  {'class':<15}{'objects':>10}{'AP':>7}{'median centre error':>22}",
    ]

    for name, ap in detection["average_precision"].items():
        error = detection["localisation_error_m"].get(name, float("nan"))
        lines.append(f"  {name:<15}{detection['counts'].get(name, 0):>10}{ap:>7.2f}{error * CM_PER_M:>19.1f} cm")

    lines.append(f"  mean AP of the threat classes: {detection['mean_average_precision_threats']:.2f}")
    occupancy = report.get("occupancy")

    if occupancy:
        lines += [
            "",
            f"Hidden people by occupancy ({occupancy['positives']} passages with one, {occupancy['negatives']} without; "
            f"person score {occupancy['person_score']:g}):",
        ]
        lines += [
            f"  {text:<46}Pd {occupancy[rule]['pd'] * PERCENT:5.1f} %   false alarms "
            f"{occupancy[rule]['false_alarm_rate'] * PERCENT:5.1f} %"
            for rule, text in OCCUPANCY_RULES.items()
            if rule in occupancy
        ]

    lines += [
        "",
        "How to read it: AUC 0.5 is chance and 1.0 perfect separation of vehicles with and without the class.",
        "Pd at a false-alarm rate is the operating question: how many carrying vehicles are stopped when that share",
        "of clean ones is stopped too. AP scores the boxes: high only when detections land on the objects.",
    ]
    return "\n".join(lines)
