"""Vehicle make / model recognition (MMR) from the front camera: the zero-shot identifier, an optional add-on of
the lane pipeline whose result goes into the inspection record.

The recognised make and model is stored with the passage in the inspection database, next to the plate, to search
the records and to check the vehicle against the plate's registration; the scan analysis does not use it.
`ZeroShotVehicleIdentifier` compares the front frame with a text prompt per vehicle name (OpenCLIP), so it names any vehicle of its vocabulary without training: the names of
`configs/vehicle_names.txt` and the library vehicles' labels (`zero_shot_names`).

    identifier = ZeroShotVehicleIdentifier.from_vocabulary()
    identification = identifier.identify(capture)          # label, confidence and the ranked alternatives
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import open_clip
import torch
from numpy.typing import NDArray

from xray_detector.cameras.camera import CameraCapture, CameraPosition
from xray_detector.cameras.vehicle_labels import library_labels, open_vocabulary, read_vocabulary

GREY_MAX: Final = 255.0


@dataclass(frozen=True, slots=True)
class VehicleIdentification:
    label: str
    """What the camera recognised (make, model, year); empty when nothing was recognised."""
    confidence: float
    candidates: tuple[tuple[str, float], ...] = ()
    """Ranked (label, score) alternatives, best first (the first is `label`)."""


NOT_IDENTIFIED: Final = VehicleIdentification(label="", confidence=0.0)
"""The identification of a passage without a front camera frame."""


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
        names: Sequence[str],
        settings: ZeroShotSettings = ZeroShotSettings(),
        encoder: ImageTextEncoder | None = None,
        camera: CameraPosition = CameraPosition.FRONT,
        device: torch.device | None = None,
    ) -> None:
        """`names`: the vocabulary, one vehicle name each (`zero_shot_names` builds the usual one)."""
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.settings, self.camera = settings, camera
        self.labels = list(dict.fromkeys(names))
        self.encoder = encoder or OpenClipEncoder(
            settings.model, pretrained=settings.pretrained, device=self.device
        )
        prompts = [
            template.format(label) for label in self.labels
            for template in settings.templates
        ]
        texts = self.encoder.encode_texts(prompts).reshape(
            len(self.labels), len(settings.templates), -1
        )
        self.text = torch.nn.functional.normalize(texts.mean(dim=1), dim=-1)

    @classmethod
    def from_vocabulary(
        cls,
        vocabulary: str | Path | None = None,
        settings: ZeroShotSettings = ZeroShotSettings(),
        device: torch.device | None = None,
    ) -> ZeroShotVehicleIdentifier:
        """The usual identifier: the names of `vocabulary` (default: configs/vehicle_names.txt) and the library
        vehicles' labels (`zero_shot_names`)."""
        return cls(zero_shot_names(vocabulary), settings=settings, device=device)

    def identify(self, capture: CameraCapture) -> VehicleIdentification:
        e = self.encoder
        image = letterboxed_input(
            capture.frames[self.camera].image, size=e.input_size, mean=e.mean, std=e.std
        )
        features = self.encoder.encode_images(image)[0]
        similarity = self.text.to(features.device) @ features
        probabilities = torch.softmax(
            self.settings.logit_scale * similarity, dim=0
        ).cpu().numpy()
        ranked = np.argsort(-probabilities)[: self.settings.top_k]
        candidates = tuple(
            (self.labels[i], float(probabilities[i])) for i in ranked
        )
        return VehicleIdentification(
            label=candidates[0][0], confidence=candidates[0][1],
            candidates=candidates
        )


def zero_shot_names(vocabulary: str | Path | None = None, library: bool = True) -> list[str]:
    """The zero-shot identifier's vocabulary: the vehicle names of `vocabulary` (default:
    configs/vehicle_names.txt) and, with `library`, the library vehicles' labels, so that simulated passages can be
    named exactly; a vocabulary name a library label already contains is left out."""
    names = read_vocabulary(vocabulary) if vocabulary else read_vocabulary()

    if not library:
        return names

    labels = library_labels()
    return labels + open_vocabulary(labels, names=names)


def letterboxed_input(
    image: NDArray[np.uint8],
    size: int,
    mean: Sequence[float],
    std: Sequence[float]
) -> torch.Tensor:
    """What the zero-shot identifier sees: the whole frame padded with black to a square (a centre crop would cut
    off the sides of the vehicle), resized to `size` and normalised, as a (1, 3, size, size) batch."""
    tensor = torch.as_tensor(image, dtype=torch.float32) / GREY_MAX
    tensor = tensor[None].expand(3, -1, -1) if tensor.dim() == 2 else tensor.permute(2, 0, 1)
    height, width = tensor.shape[1:]
    side = max(height, width)
    square = torch.zeros((3, side, side))
    top, left = (side - height) // 2, (side - width) // 2
    square[:, top: top + height, left: left + width] = tensor
    square = torch.nn.functional.interpolate(
        square[None], size=(size, size),
        mode="bicubic", align_corners=False
    )
    return (
        square.clamp(0.0, 1.0) -
        torch.tensor(mean)[None, :, None, None]
    ) / torch.tensor(std)[None, :, None, None]
