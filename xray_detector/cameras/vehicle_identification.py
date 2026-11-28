"""Vehicle make / model recognition (MMR) from the front camera.

The identified model selects the reference scan and the known empty volumes the scan is checked against. Three
interchangeable identifiers implement the same protocol and name vehicles with the same labels
(`cameras.vehicle_labels`):
* SimulatedVehicleIdentifier - a sensor model for simulated passages: correct with a given accuracy, otherwise
                               confused with another model of the same body type (the realistic failure mode);
* ImageVehicleIdentifier     - a ResNet-50 classifier trained on the library's models (`train-identifier`): a
                               closed set, it can only name the models it was trained on;
* ZeroShotVehicleIdentifier  - an OpenCLIP vision-language model that compares the frame with text: it names any
                               vehicle of its vocabulary (the library's labels plus `configs/vehicle_names.txt`),
                               and needs no training on the library.
Every identification ranks library models (the candidates the scan verification checks) and gives the label it
recognised, which may be a vehicle the library has no model of.
"""

import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import torch
import torchvision
from numpy.typing import NDArray

from xray_detector.cameras.camera import CameraCapture, CameraPosition
from xray_detector.cameras.vehicle_labels import models_by_label, open_vocabulary, read_vocabulary, vehicle_label
from xray_detector.scene.assets.catalog import AssetCatalog
from xray_detector.scene.assets.fleet import model_from_id
from xray_detector.scene.assets.real_vehicles import is_real, real_models_by_type

CLASSIFIER_INPUT_SIZE: Final = 224
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
GREY_MAX: Final = 255.0
CLASSIFIER_WEIGHTS: Final = "best.pt"
CLASSIFIER_MODEL_IDS: Final = "model_ids.txt"
"""Files of a trained classifier run: the weights and the model id of every class, one per line."""


@dataclass(frozen=True, slots=True)
class VehicleIdentification:
    model_id: str | None
    """The best library model, or None when the vehicle is recognised as one the library has no model of."""
    confidence: float
    candidates: tuple[tuple[str, float], ...]
    """Ranked (library model id, score) alternatives, best first; the scan verifier chooses among them."""
    label: str = ""
    """What the camera recognised (make, model, year), also for vehicles outside the library."""


class VehicleIdentifier(Protocol):
    def identify(self, capture: CameraCapture) -> VehicleIdentification: ...


class IdentifierKind(Enum):
    """The identifiers a lane can run (`make_identifier`)."""

    SIMULATED = "simulated"
    """The sensor model: simulated passages only (it reads the simulation's ground truth)."""
    CLASSIFIER = "classifier"
    """The ResNet-50 classifier trained on the library's models (closed set)."""
    ZERO_SHOT = "zero-shot"
    """The OpenCLIP zero-shot identifier (open vocabulary)."""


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
        candidates = tuple((model, float(score)) for model, score in zip(ranked, scores, strict=True))
        return VehicleIdentification(
            model_id=candidates[0][0],
            confidence=candidates[0][1],
            candidates=candidates,
            label=vehicle_label(candidates[0][0]),
        )

    def _confusable(self, truth: str) -> list[str]:
        """Other models of the same family (vehicle type) in random order: the ones a recogniser confuses."""
        family, variant = truth.split("/")

        if is_real(truth):
            same_type = real_models_by_type().get(model_from_id(truth).vehicle_type, [])
            return [m for m in self.rng.permutation(same_type) if m != truth][: self.spec.top_k]

        variants = self.rng.permutation(self.catalog.variants_per_family)
        return [f"{family}/{v:03d}" for v in variants if v != int(variant)][: self.spec.top_k]


class ImageVehicleIdentifier:
    """A ResNet-50 make / model classifier; `checkpoint` holds weights trained on `model_ids` (one per class)."""

    def __init__(
        self,
        checkpoint: str | Path,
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

    @classmethod
    def from_run(cls, folder: str | Path, device: torch.device | None = None) -> ImageVehicleIdentifier:
        """The classifier a `train-identifier` run saved (its best weights and class list)."""
        folder = Path(folder)
        model_ids = (folder / CLASSIFIER_MODEL_IDS).read_text(encoding="utf-8").split()
        return cls(folder / CLASSIFIER_WEIGHTS, model_ids=model_ids, device=device)

    @torch.no_grad()
    def identify(self, capture: CameraCapture) -> VehicleIdentification:
        probabilities = torch.softmax(
            self.model(classifier_input(capture.frames[self.camera].image, self.device))[0], 0
        )
        scores, indices = probabilities.topk(min(self.top_k, len(self.model_ids)))
        candidates = tuple(
            (self.model_ids[i], float(s)) for s, i in zip(scores.tolist(), indices.tolist(), strict=True)
        )
        return VehicleIdentification(
            model_id=candidates[0][0],
            confidence=candidates[0][1],
            candidates=candidates,
            label=vehicle_label(candidates[0][0]),
        )


class ImageTextEncoder(Protocol):
    """A vision-language model: images and texts in one embedding space (unit vectors)."""

    input_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    def encode_images(self, images: torch.Tensor) -> torch.Tensor: ...

    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor: ...


class OpenClipEncoder:
    """An OpenCLIP model (`pip install .[openclip]`; its weights download from Hugging Face on first use)."""

    def __init__(self, model: str, pretrained: str, device: torch.device) -> None:
        try:
            open_clip = importlib.import_module("open_clip")

        except ImportError as error:
            raise ImportError("the zero-shot identifier needs OpenCLIP: pip install .[openclip]") from error

        self.model, _, _ = open_clip.create_model_and_transforms(model, pretrained=pretrained, device=device)
        self.model = self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model)
        self.device = device
        size = self.model.visual.image_size
        self.input_size = int(size[0] if isinstance(size, tuple | list) else size)
        self.mean = tuple(getattr(self.model.visual, "image_mean", None) or open_clip.OPENAI_DATASET_MEAN)
        self.std = tuple(getattr(self.model.visual, "image_std", None) or open_clip.OPENAI_DATASET_STD)

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            features = self.model.encode_image(images.to(self.device))

        return torch.nn.functional.normalize(features.float(), dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            features = self.model.encode_text(self.tokenizer(list(texts)).to(self.device))

        return torch.nn.functional.normalize(features.float(), dim=-1)


@dataclass(frozen=True)
class ZeroShotSettings:
    model: str = "ViT-L-14"
    pretrained: str = "datacomp_xl_s13b_b90k"
    """OpenCLIP model and weights: 428 M parameters, 93.0 % zero-shot on Stanford Cars (OpenCLIP's benchmark).
    Larger: ("ViT-H-14", "laion2b_s32b_b79k"); more accurate per size: ("ViT-L-14-quickgelu", "dfn2b")."""
    templates: tuple[str, ...] = (
        "a photo of a {}.",
        "a black and white photo of a {}.",
        "a front view of a {}.",
        "an infrared camera image of a {}, front view.",
    )
    """Prompts per vehicle name; their text embeddings are averaged (prompt ensemble)."""
    logit_scale: float = 100.0
    """CLIP's temperature: cosine similarities times this before the softmax over the vocabulary."""
    top_k: int = 3


class ZeroShotVehicleIdentifier:
    """Names the vehicle in the front frame from an open vocabulary by comparing it with text."""

    def __init__(
        self,
        model_ids: Sequence[str],
        vocabulary: Sequence[str] = (),
        settings: ZeroShotSettings = ZeroShotSettings(),
        encoder: ImageTextEncoder | None = None,
        camera: CameraPosition = CameraPosition.FRONT,
        device: torch.device | None = None,
    ) -> None:
        """`model_ids`: the library's models (named by their labels); `vocabulary`: further vehicle names
        (`read_vocabulary()`), which a library label already containing them leaves out."""
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.settings, self.camera = settings, camera
        self.groups = models_by_label(model_ids)
        self.labels = list(self.groups) + open_vocabulary(list(self.groups), names=vocabulary)
        self.encoder = encoder or OpenClipEncoder(settings.model, pretrained=settings.pretrained, device=self.device)
        prompts = [template.format(label) for label in self.labels for template in settings.templates]
        texts = self.encoder.encode_texts(prompts).reshape(len(self.labels), len(settings.templates), -1)
        self.text = torch.nn.functional.normalize(texts.mean(dim=1), dim=-1)

    def identify(self, capture: CameraCapture) -> VehicleIdentification:
        e = self.encoder
        image = letterboxed_input(capture.frames[self.camera].image, size=e.input_size, mean=e.mean, std=e.std)
        features = self.encoder.encode_images(image)[0]
        similarity = self.text.to(features.device) @ features
        probabilities = torch.softmax(self.settings.logit_scale * similarity, dim=0).cpu().numpy()
        best = int(np.argmax(probabilities))
        ranked = [
            (model_id, float(probabilities[i]))
            for i in np.argsort(-probabilities)
            if self.labels[i] in self.groups
            for model_id in self.groups[self.labels[i]]
        ][: self.settings.top_k]
        in_library = self.labels[best] in self.groups
        return VehicleIdentification(
            model_id=ranked[0][0] if in_library and ranked else None,
            confidence=float(probabilities[best]),
            candidates=tuple(ranked),
            label=self.labels[best],
        )


def classifier_input(image: NDArray[np.uint8], device: torch.device | None = None) -> torch.Tensor:
    """What the make / model classifier sees: the front camera's frame (grey or colour), resized to 224 x 224 and
    normalised as for ImageNet backbones, as a (1, 3, 224, 224) batch."""
    tensor = torch.as_tensor(image, dtype=torch.float32, device=device) / GREY_MAX
    tensor = tensor[None].expand(3, -1, -1) if tensor.dim() == 2 else tensor.permute(2, 0, 1)
    tensor = torch.nn.functional.interpolate(
        tensor[None], size=(CLASSIFIER_INPUT_SIZE, CLASSIFIER_INPUT_SIZE), mode="bilinear", align_corners=False
    )
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, device=tensor.device)[None, :, None, None]
    return (tensor - mean) / std


def letterboxed_input(image: NDArray[np.uint8], size: int, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """What the zero-shot identifier sees: the whole frame padded with black to a square (a centre crop would cut
    off the sides of the vehicle), resized to `size` and normalised, as a (1, 3, size, size) batch."""
    tensor = torch.as_tensor(image, dtype=torch.float32) / GREY_MAX
    tensor = tensor[None].expand(3, -1, -1) if tensor.dim() == 2 else tensor.permute(2, 0, 1)
    height, width = tensor.shape[1:]
    side = max(height, width)
    square = torch.zeros((3, side, side))
    top, left = (side - height) // 2, (side - width) // 2
    square[:, top : top + height, left : left + width] = tensor
    square = torch.nn.functional.interpolate(square[None], size=(size, size), mode="bicubic", align_corners=False)
    return (square.clamp(0.0, 1.0) - torch.tensor(mean)[None, :, None, None]) / torch.tensor(std)[None, :, None, None]


@dataclass(frozen=True)
class IdentifierOptions:
    """What `make_identifier` needs for each kind."""

    classifier_run: str | None = None
    """A `train-identifier` run folder (the classifier)."""
    vocabulary: str | Path | None = None
    """An open vocabulary file (the zero-shot identifier; default: configs/vehicle_names.txt)."""
    zero_shot: ZeroShotSettings = field(default_factory=ZeroShotSettings)


def make_identifier(
    kind: IdentifierKind,
    rng: np.random.Generator,
    options: IdentifierOptions = IdentifierOptions(),
    device: torch.device | None = None,
) -> VehicleIdentifier:
    """An identifier of the given kind over the converted library (`catalog` lists it)."""

    if kind == IdentifierKind.SIMULATED:
        return SimulatedVehicleIdentifier(rng)

    if kind == IdentifierKind.CLASSIFIER:
        if not options.classifier_run:
            raise ValueError("the classifier needs a trained run folder (python -m xray_detector train-identifier)")

        return ImageVehicleIdentifier.from_run(options.classifier_run, device=device)

    library = [model for models in real_models_by_type().values() for model in models]
    names = read_vocabulary(options.vocabulary) if options.vocabulary else read_vocabulary()
    return ZeroShotVehicleIdentifier(library, vocabulary=names, settings=options.zero_shot, device=device)
