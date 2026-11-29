"""Person detection in occupant-camera frames.

Two interchangeable detectors implement the same protocol:
* KeypointPersonDetector    - an existing COCO-trained detector (Keypoint R-CNN) for real NIR / RGB frames, which
  also returns the head point (nose, eyes, ears) used to triangulate heads in 3-D;
* SimulatedPersonDetector  - a calibrated sensor model for synthetic frames, driven by the exact
  ground-truth visibility of every person (detection probability, box noise, false alarms).
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn

from xray_detector.cameras.camera import CameraFrame, CameraPosition

Box = tuple[float, float, float, float]
COCO_PERSON_LABEL = 1


@dataclass(frozen=True, slots=True)
class PersonDetection:
    camera: CameraPosition
    box: Box
    score: float
    head: tuple[float, float] | None = None
    """Head point (pixels) when the detector locates it (keypoints); otherwise it is estimated from the box."""


class PersonDetector(Protocol):
    def detect(self, frame: CameraFrame) -> list[PersonDetection]: ...


@dataclass(frozen=True, slots=True)
class SimulatedDetectorSpec:
    """Operating characteristics of a modern person detector on in-cabin NIR imagery."""

    min_visible_pixels: int = 60
    """Smallest visible person area detected, at the rendered resolution (about 1000 px on a 1920x1200 sensor)."""
    min_visible_fraction: float = 0.02
    """Slivers below this fraction of the unoccluded silhouette are never detected."""
    detection_probability: float = 0.97
    box_jitter: float = 0.04
    """Box-edge noise as a fraction of box size (1 sigma)."""
    false_positives_per_frame: float = 0.02
    score_range: tuple[float, float] = (0.70, 0.99)


class SimulatedPersonDetector:
    def __init__(self, rng: np.random.Generator, spec: SimulatedDetectorSpec = SimulatedDetectorSpec()) -> None:
        self.rng, self.spec = rng, spec

    def detect(self, frame: CameraFrame) -> list[PersonDetection]:
        s, rng = self.spec, self.rng
        detections = []

        for person in frame.persons.values():
            if (
                person.box is None
                or person.visible_pixels < s.min_visible_pixels
                or person.visible_fraction < s.min_visible_fraction
            ):
                continue

            if rng.random() > s.detection_probability:
                continue

            x0, y0, x1, y1 = person.box
            w, h = x1 - x0, y1 - y0
            noise = rng.normal(0.0, s.box_jitter, 4) * np.array([w, h, w, h])
            detections.append(
                PersonDetection(
                    camera=frame.camera,
                    box=tuple(float(v) for v in np.add(person.box, noise)),
                    score=float(rng.uniform(*s.score_range)),
                )
            )

        if rng.random() < s.false_positives_per_frame:
            height, width = frame.image.shape
            x, y = rng.uniform(0, width * 0.8), rng.uniform(0, height * 0.6)
            detections.append(
                PersonDetection(
                    camera=frame.camera,
                    box=(x, y, x + 0.15 * width, y + 0.35 * height),
                    score=float(rng.uniform(s.score_range[0], 0.85)),
                )
            )

        return detections


HEAD_KEYPOINTS = slice(0, 5)
"""COCO keypoints of the head: nose, left and right eye, left and right ear."""
MIN_KEYPOINT_SCORE = 2.0
"""Keypoint R-CNN keypoint logit above which a head keypoint counts as located."""


class KeypointPersonDetector:
    """COCO-pretrained Keypoint R-CNN (ResNet-50 FPN): persons and their head keypoints.

    Weights: torchvision `KeypointRCNN_ResNet50_FPN_Weights.COCO_V1` (box mAP 54.6, keypoint mAP 65.0 on COCO),
    cached by torchvision after the first download. Trained on photographs: it is meant for real camera frames,
    not for the simulator's untextured renders (use SimulatedPersonDetector there).
    """

    def __init__(self, score_threshold: float = 0.6, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
        self.model = keypointrcnn_resnet50_fpn(weights=weights).eval().to(self.device)
        self.score_threshold = score_threshold

    @torch.no_grad()
    def detect(self, frame: CameraFrame) -> list[PersonDetection]:
        image = torch.as_tensor(frame.image, dtype=torch.float32, device=self.device) / 255.0
        image = image[None].expand(3, -1, -1) if image.dim() == 2 else image.permute(2, 0, 1)
        output = self.model([image])[0]
        keep = (output["labels"] == COCO_PERSON_LABEL) & (output["scores"] >= self.score_threshold)
        boxes, scores = output["boxes"][keep].cpu().numpy(), output["scores"][keep].cpu().numpy()
        keypoints = output["keypoints"][keep][:, HEAD_KEYPOINTS].cpu().numpy()
        keypoint_scores = output["keypoints_scores"][keep][:, HEAD_KEYPOINTS].cpu().numpy()
        # noinspection bad-argument-type
        return [
            PersonDetection(
                camera=frame.camera, box=tuple(float(v) for v in box),
                score=float(score), head=_head(k, ks)
            )
            for box, score, k, ks in zip(boxes, scores, keypoints, keypoint_scores)
        ]


def _head(keypoints: np.ndarray, scores: np.ndarray) -> tuple[float, float] | None:
    located = scores >= MIN_KEYPOINT_SCORE
    # noinspection bad-return
    return (
        tuple(float(v) for v in keypoints[located, :2].mean(axis=0))
        if located.any() else None
    )
