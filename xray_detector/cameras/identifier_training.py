"""Training the closed-set vehicle classifier (`ImageVehicleIdentifier`) on the front frames of stored passages.

The classifier is a ResNet-50 with one class per library model seen in the training split. Its backbone starts
from the ResNet-50 of torchvision's COCO keypoint detector (the person detector's weights, cached on first use),
so no other weights are needed. Training adds a horizontal flip and brightness, contrast and shift jitter;
the best epoch by validation top-1 accuracy is kept as `best.pt`, with `model_ids.txt` naming the classes.

    python -m xray_detector train-identifier --train data/xray3d/train --val data/xray3d/validation --out runs/identifier
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import numpy as np
import torch
import torchvision
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from xray_detector.cameras.camera import CameraPosition
from xray_detector.cameras.vehicle_identification import CLASSIFIER_MODEL_IDS, CLASSIFIER_WEIGHTS, classifier_input
from xray_detector.data.storage import SampleStore

BACKBONE_PREFIX: Final = "backbone.body."
"""Prefix of the ResNet-50 layers in the keypoint detector's state dict."""
HISTORY: Final = "history.json"
BRIGHTNESS: Final = 0.15
CONTRAST: Final = 0.15
SHIFT_PX: Final = 12
"""Largest jitter of the training frames (fraction of the range, and pixels)."""


@dataclass(frozen=True)
class IdentifierTrainingConfig:
    epochs: int = 6
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    pretrained: bool = True
    """Start from the COCO keypoint detector's ResNet-50 (False: random weights, for tests)."""
    camera: CameraPosition = CameraPosition.FRONT
    seed: int = 0


def front_frames(root: str | Path, camera: CameraPosition = CameraPosition.FRONT) -> tuple[NDArray, list[str]]:
    """The frames of one camera of every stored passage, and each passage's true vehicle model id."""
    store = SampleStore(root)
    frames, models = [], []

    for sample_id in store.sample_ids():
        capture = store.read_cameras(sample_id)

        if capture is None or camera not in capture.frames:
            continue

        frames.append(capture.frames[camera].image)
        models.append(capture.true_model_id)

    return np.stack(frames), models


class FrameDataset(Dataset):
    """Frames with class indices; `augment` jitters them (flip, brightness, contrast, shift)."""

    def __init__(self, frames: NDArray, classes: NDArray, augment: bool, seed: int = 0) -> None:
        self.frames, self.classes, self.augment, self.seed = frames, classes, augment, seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        frame = self.frames[index].astype(np.float32)

        if self.augment:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            frame = frame[:, ::-1] if rng.random() < 0.5 else frame
            frame = (frame - frame.mean()) * (1.0 + rng.uniform(-CONTRAST, CONTRAST)) + frame.mean()
            frame = frame + rng.uniform(-BRIGHTNESS, BRIGHTNESS) * 255.0
            frame = np.roll(frame, shift=tuple(int(s) for s in rng.integers(-SHIFT_PX, SHIFT_PX + 1, 2)), axis=(0, 1))

        image = np.clip(frame, 0.0, 255.0).astype(np.uint8)
        return classifier_input(np.ascontiguousarray(image))[0], int(self.classes[index])


def classifier_network(classes: int, pretrained: bool) -> torch.nn.Module:
    """A ResNet-50 with `classes` outputs, its backbone from the COCO keypoint detector when `pretrained`."""
    model = torchvision.models.resnet50(weights=None, num_classes=classes)

    if pretrained:
        weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
        state = weights.get_state_dict(progress=False)
        backbone = {k.removeprefix(BACKBONE_PREFIX): v for k, v in state.items() if k.startswith(BACKBONE_PREFIX)}
        model.load_state_dict(backbone, strict=False)

    return model


def train_image_identifier(
    train: str | Path,
    validation: str | Path,
    out: str | Path,
    config: IdentifierTrainingConfig = IdentifierTrainingConfig(),
    device: torch.device | None = None,
) -> list[dict]:
    """Train the classifier on the front frames of `train`, keep the best epoch on `validation` in `out`."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train_frames, train_models = front_frames(train, camera=config.camera)
    validation_frames, validation_models = front_frames(validation, camera=config.camera)
    model_ids = sorted(set(train_models))
    index = {model: i for i, model in enumerate(model_ids)}
    (out / CLASSIFIER_MODEL_IDS).write_text("\n".join(model_ids) + "\n", encoding="utf-8")

    train_set = FrameDataset(train_frames, np.array([index[m] for m in train_models]), augment=True, seed=config.seed)
    known = [i for i, m in enumerate(validation_models) if m in index]
    validation_set = FrameDataset(
        validation_frames[known], np.array([index[validation_models[i]] for i in known]), augment=False
    )
    model = classifier_network(len(model_ids), pretrained=config.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))
    history, best = [], -1.0

    for epoch in range(1, config.epochs + 1):
        train_set.epoch = epoch
        loss = _train_epoch(
            model, DataLoader(train_set, config.batch_size, shuffle=True), optimizer=optimizer, device=device
        )
        accuracy = _accuracy(model, DataLoader(validation_set, config.batch_size), device=device)
        schedule.step()
        history.append({"epoch": epoch, "loss": loss, "validation_top1": accuracy})
        print(f"epoch {epoch}: loss {loss:.3f}, validation top-1 {accuracy:.3f}", flush=True)

        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), out / CLASSIFIER_WEIGHTS)

    (out / HISTORY).write_text(
        json.dumps({"config": asdict(config) | {"camera": config.camera.value}, "history": history}, indent=2),
        encoding="utf-8",
    )
    return history


def _train_epoch(
    model: torch.nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device
) -> float:
    model.train()
    losses = []

    for images, classes in loader:
        loss = torch.nn.functional.cross_entropy(model(images.to(device)), classes.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    return float(np.mean(losses))


@torch.no_grad()
def _accuracy(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    hits, total = 0, 0

    for images, classes in loader:
        hits += int((model(images.to(device)).argmax(dim=1).cpu() == classes).sum())
        total += len(classes)

    return hits / max(total, 1)
