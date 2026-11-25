"""Detector construction (torchvision) and multi-view late fusion."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, ResNet50_Weights
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
    retinanet_resnet50_fpn,
)

from xray_detector.data.sample import ModelPrior, ScanSample
from xray_detector.detection.encoding import ENCODED_CHANNELS, PRIOR_CHANNELS, EncodingSpec, encode_view
from xray_detector.scanner.geometry import ScanView
from xray_detector.scene.labels import NUM_CLASSES_WITH_BACKGROUND, THREAT_CLASSES, DetectionClass

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
UNIT_MEAN, UNIT_STD = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)


class Architecture(Enum):
    FASTER_RCNN_RESNET50_FPN = "faster_rcnn_resnet50_fpn"
    """Two-stage, accurate (spec 5.2); the default."""
    FASTER_RCNN_RESNET50_FPN_V2 = "faster_rcnn_resnet50_fpn_v2"
    """Larger heads (4 conv + FC box head, conv RPN head, group norm): for large training sets."""
    FASTER_RCNN_MOBILENET_V3_FPN = "faster_rcnn_mobilenet_v3_fpn"
    """Light two-stage model for CPU tests and edge devices."""
    RETINANET_RESNET50_FPN = "retinanet_resnet50_fpn"
    """One-stage with focal loss (class imbalance)."""


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    architecture: Architecture = Architecture.FASTER_RCNN_RESNET50_FPN
    num_classes: int = NUM_CLASSES_WITH_BACKGROUND
    pretrained_backbone: bool = False
    """ImageNet backbone weights (downloaded by torchvision on first use)."""
    min_size: int = 500
    """Shorter image side after the model's internal resize (500 keeps the top view at native resolution)."""
    max_size: int = 1400
    trainable_backbone_layers: int = 5
    box_score_threshold: float = 0.05
    detections_per_image: int = 50
    in_channels: int = ENCODED_CHANNELS
    """Input channels: 3 for the scan encoding, 5 with the model prior."""


EXTRA_CHANNEL_MEAN, EXTRA_CHANNEL_STD = 0.5, 0.25
"""Normalisation of input channels beyond the three of a pretrained backbone."""


def build_detector(config: DetectorConfig = DetectorConfig()) -> nn.Module:
    pretrained = config.pretrained_backbone
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if pretrained else (UNIT_MEAN, UNIT_STD)
    extra = config.in_channels - ENCODED_CHANNELS
    mean = mean + (EXTRA_CHANNEL_MEAN if pretrained else 0.0,) * extra
    std = std + (EXTRA_CHANNEL_STD if pretrained else 1.0,) * extra
    common = dict(
        weights=None,
        num_classes=config.num_classes,
        min_size=config.min_size,
        max_size=config.max_size,
        image_mean=mean,
        image_std=std,
        detections_per_img=config.detections_per_image,
        # Freezing layers only makes sense for pretrained backbones.
        trainable_backbone_layers=config.trainable_backbone_layers if pretrained else None,
    )

    return _with_input_channels(_architecture(config, common), in_channels=config.in_channels)


def _architecture(config: DetectorConfig, common: dict) -> nn.Module:
    pretrained = config.pretrained_backbone

    match config.architecture:
        case Architecture.FASTER_RCNN_RESNET50_FPN:
            return fasterrcnn_resnet50_fpn(
                weights_backbone=ResNet50_Weights.DEFAULT if pretrained else None,
                box_score_thresh=config.box_score_threshold,
                **common,
            )
        case Architecture.FASTER_RCNN_RESNET50_FPN_V2:
            return fasterrcnn_resnet50_fpn_v2(
                weights_backbone=ResNet50_Weights.DEFAULT if pretrained else None,
                box_score_thresh=config.box_score_threshold,
                **common,
            )
        case Architecture.FASTER_RCNN_MOBILENET_V3_FPN:
            trainable = min(config.trainable_backbone_layers, 6) if pretrained else None
            return fasterrcnn_mobilenet_v3_large_fpn(
                weights_backbone=MobileNet_V3_Large_Weights.DEFAULT if pretrained else None,
                box_score_thresh=config.box_score_threshold,
                **{**common, "trainable_backbone_layers": trainable},
            )
        case Architecture.RETINANET_RESNET50_FPN:
            return retinanet_resnet50_fpn(
                weights_backbone=ResNet50_Weights.DEFAULT if pretrained else None,
                score_thresh=config.box_score_threshold,
                **common,
            )


def _first_convolution(model: nn.Module) -> tuple[str, nn.Conv2d]:
    return next((name, m) for name, m in model.backbone.body.named_modules() if isinstance(m, nn.Conv2d))


def input_channels(model: nn.Module) -> int:
    return _first_convolution(model)[1].in_channels


def _with_input_channels(model: nn.Module, in_channels: int) -> nn.Module:
    """Replace the backbone's first convolution to accept `in_channels` (its existing weights are kept for the
    first channels, e.g. pretrained ImageNet filters)."""
    name, conv = _first_convolution(model)

    if conv.in_channels == in_channels:
        return model

    wider = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )

    with torch.no_grad():
        shared = min(in_channels, conv.in_channels)
        wider.weight[:, :shared] = conv.weight[:, :shared]

    parent, _, child = name.rpartition(".")
    setattr(model.backbone.body.get_submodule(parent) if parent else model.backbone.body, child, wider)
    return model


def encoding_for(model: nn.Module) -> EncodingSpec:
    """The input encoding a detector was built for (the model prior adds channels)."""
    return EncodingSpec(model_prior=input_channels(model) == ENCODED_CHANNELS + PRIOR_CHANNELS)


Prediction = tuple[np.ndarray, np.ndarray, np.ndarray]
"""(boxes (N, 4), labels (N,), scores (N,)) in view pixel coordinates."""


class MultiViewDetector:
    """One trained detector per view; image-level scores fuse views by taking the maximum (late fusion)."""

    def __init__(
        self, models: dict[ScanView, nn.Module], device: torch.device, encoding: EncodingSpec | None = None
    ) -> None:
        """`encoding` defaults to the one the models were built for (all views share one encoding)."""
        self.models = {view: model.eval().to(device) for view, model in models.items()}
        self.device = device
        self.encoding = encoding or encoding_for(next(iter(self.models.values())))

    @property
    def uses_model_prior(self) -> bool:
        return self.encoding.model_prior

    @torch.no_grad()
    def predict(
        self, sample: ScanSample, priors: dict[ScanView, ModelPrior] | None = None
    ) -> dict[ScanView, Prediction]:
        """Detections per view; `priors` (identified model) for prior-aware detectors, None if not identified."""
        predictions = {}

        for view, model in self.models.items():
            prior = (priors or {}).get(view)
            image = encode_view(sample.views[view].data, view=view, spec=self.encoding, prior=prior).to(self.device)
            output = model([image])[0]
            predictions[view] = (
                output["boxes"].cpu().numpy(),
                output["labels"].cpu().numpy(),
                output["scores"].cpu().numpy(),
            )

        return predictions

    @staticmethod
    def threat_scores(predictions: dict[ScanView, Prediction]) -> dict[DetectionClass, float]:
        return threat_scores(predictions)


class GroundTruthDetector:
    """Oracle with the MultiViewDetector interface for simulated samples: the ground-truth boxes (score 1).

    Isolates the downstream logic (localisation, reconciliation, alarms) in demos and tests.
    """

    def __init__(self, views: Sequence[ScanView]) -> None:
        self.views = tuple(views)

    def predict(
        self, sample: ScanSample, priors: dict[ScanView, ModelPrior] | None = None
    ) -> dict[ScanView, Prediction]:
        return {view: self._view(sample, view) for view in self.views if view in sample.views}

    @staticmethod
    def _view(sample: ScanSample, view: ScanView) -> Prediction:
        boxes, labels = sample.targets(view, include_difficult=True)
        return boxes.reshape(-1, 4), labels, np.ones(len(labels), dtype=np.float32)


def threat_scores(predictions: dict[ScanView, Prediction]) -> dict[DetectionClass, float]:
    """Image-level score per threat class: the highest detection score over all views."""
    scores = {c: 0.0 for c in THREAT_CLASSES}

    for _, labels, view_scores in predictions.values():
        for label, score in zip(labels, view_scores):
            label = DetectionClass(int(label))

            if label in scores:
                scores[label] = max(scores[label], float(score))

    return scores
