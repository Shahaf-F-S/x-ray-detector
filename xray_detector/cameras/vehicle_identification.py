"""Vehicle make / model recognition (MMR) from the front camera.

The identified model selects the reference scan and the known empty volumes the scan is checked against.
Two interchangeable identifiers implement the same protocol:
* ImageVehicleIdentifier     - an existing fine-grained classifier (torchvision backbone) fine-tuned on the
                               catalogue of models seen at the crossing;
* SimulatedVehicleIdentifier - a sensor model: correct with a given accuracy, otherwise confused with
                               another model of the same body type (the realistic failure mode).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import torchvision

from xray_detector.cameras.camera import CameraCapture, CameraPosition
from xray_detector.scene.assets.catalog import AssetCatalog
from xray_detector.scene.assets.fleet import model_from_id
from xray_detector.scene.assets.real_vehicles import is_real, real_models_by_type

CLASSIFIER_INPUT_SIZE = 224
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@dataclass(frozen=True, slots=True)
class VehicleIdentification:
    model_id: str | None
    confidence: float
    candidates: tuple[tuple[str, float], ...]
    """Ranked (model id, score) alternatives, best first; the scan verifier chooses among them."""


class VehicleIdentifier(Protocol):
    def identify(self, capture: CameraCapture) -> VehicleIdentification: ...


@dataclass(frozen=True, slots=True)
class SimulatedIdentifierSpec:
    accuracy: float = 0.93
    """Top-1 accuracy of a fine-grained MMR model on front views (verify on the crossing's own fleet)."""
    true_in_top_k: float = 0.8
    """When top-1 is wrong, probability that the true model is still among the candidates."""
    top_k: int = 3


class SimulatedVehicleIdentifier:
    def __init__(
        self,
        rng: np.random.Generator,
        spec: SimulatedIdentifierSpec = SimulatedIdentifierSpec(),
        catalog: AssetCatalog = AssetCatalog(),
    ) -> None:
        self.rng, self.spec, self.catalog = rng, spec, catalog

    def identify(self, capture: CameraCapture) -> VehicleIdentification:
        truth = capture.true_model_id

        if not truth:
            return VehicleIdentification(model_id=None, confidence=0.0, candidates=())

        others = self._confusable(truth)

        if self.rng.random() < self.spec.accuracy:
            ranked = [truth] + others[: self.spec.top_k - 1]

        elif self.rng.random() < self.spec.true_in_top_k:
            ranked = [others[0], truth] + others[1 : self.spec.top_k - 1]

        else:
            ranked = others[: self.spec.top_k]

        ranked = ranked or [truth]
        scores = np.sort(self.rng.dirichlet(np.full(len(ranked), 0.5)))[::-1]
        candidates = tuple((model, float(score)) for model, score in zip(ranked, scores))
        return VehicleIdentification(model_id=candidates[0][0], confidence=candidates[0][1], candidates=candidates)

    def _confusable(self, truth: str) -> list[str]:
        """Other models of the same family (vehicle type) in random order: the ones a recogniser confuses."""
        family, variant = truth.split("/")

        if is_real(truth):
            same_type = real_models_by_type().get(model_from_id(truth).vehicle_type, [])
            return [m for m in self.rng.permutation(same_type) if m != truth][: self.spec.top_k]

        variants = self.rng.permutation(self.catalog.variants_per_family)
        return [f"{family}/{v:03d}" for v in variants if v != int(variant)][: self.spec.top_k]


class ImageVehicleIdentifier:
    """A ResNet-50 make/model classifier; `checkpoint` holds weights fine-tuned on `model_ids` (one per class)."""

    def __init__(
        self,
        checkpoint: str,
        model_ids: Sequence[str],
        camera: CameraPosition = CameraPosition.FRONT,
        top_k: int = 3,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torchvision.models.resnet50(weights=None, num_classes=len(model_ids))
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        self.model = self.model.eval().to(self.device)
        self.model_ids, self.camera, self.top_k = list(model_ids), camera, top_k

    @torch.no_grad()
    def identify(self, capture: CameraCapture) -> VehicleIdentification:
        image = torch.as_tensor(capture.frames[self.camera].image, dtype=torch.float32, device=self.device) / 255.0
        image = image[None].expand(3, -1, -1) if image.dim() == 2 else image.permute(2, 0, 1)
        image = torch.nn.functional.interpolate(
            image[None], size=(CLASSIFIER_INPUT_SIZE, CLASSIFIER_INPUT_SIZE), mode="bilinear", align_corners=False
        )
        mean = torch.tensor(IMAGENET_MEAN, device=self.device)[None, :, None, None]
        std = torch.tensor(IMAGENET_STD, device=self.device)[None, :, None, None]
        probabilities = torch.softmax(self.model((image - mean) / std)[0], dim=0)
        scores, indices = probabilities.topk(min(self.top_k, len(self.model_ids)))
        candidates = tuple((self.model_ids[i], float(s)) for s, i in zip(scores.tolist(), indices.tolist()))
        return VehicleIdentification(model_id=candidates[0][0], confidence=candidates[0][1], candidates=candidates)
