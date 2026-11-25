"""Training loop for one view's detector (spec 5.4).

SGD with momentum, linear warm-up then cosine decay, mixed precision on GPU, gradient clipping.
The checkpoint with the best operational metric (Pd of 'any threat' at 5 % Pfa, ties broken by
mAP) on the validation split is kept, along with every epoch's weights and a resumable checkpoint.
"""

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from xray_detector.detection.datasets import ViewDetectionDataset, detection_collate
from xray_detector.detection.evaluation import EvaluationReport, evaluate_results, predict_dataset
from xray_detector.detection.model import DetectorConfig, build_detector

SELECTION_METRIC = ("any_threat", "pd@pfa=0.05")
CHECKPOINT = "checkpoint.pt"
"""Model, optimizer, schedule and history after the last finished epoch; a resumed run continues from it."""
EPOCH_WEIGHTS = "epoch_{epoch:02d}.pt"
"""Model weights after each epoch, kept so any epoch can be evaluated or chosen later (not only `best.pt`)."""


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 12
    batch_size: int = 4
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    warmup_iterations: int = 300
    gradient_clip_norm: float = 10.0
    mixed_precision: bool = True
    num_workers: int = 4
    evaluate_every_epochs: int = 1
    log_every_iterations: int = 50
    output_dir: str = "runs/detector"
    detector: DetectorConfig = field(default_factory=DetectorConfig)


@dataclass
class EpochLog:
    epoch: int
    train_loss: float
    learning_rate: float
    validation: dict | None = None


def make_loader(
    dataset: ViewDetectionDataset, batch_size: int, shuffle: bool, num_workers: int, keep_workers: bool = True
) -> DataLoader:
    """`keep_workers=False` starts the workers anew for every pass, so they see the dataset's current epoch."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=detection_collate,
        persistent_workers=keep_workers and num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


class Trainer:
    def __init__(
        self,
        train_set: ViewDetectionDataset,
        validation_set: ViewDetectionDataset | None,
        config: TrainingConfig = TrainingConfig(),
        device: torch.device | None = None,
        model: nn.Module | None = None,
    ) -> None:
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = (model or build_detector(config.detector)).to(self.device)
        self.train_set = train_set
        self.train_loader = make_loader(
            train_set, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers, keep_workers=False
        )
        self.validation_loader = (
            make_loader(validation_set, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
            if validation_set is not None
            else None
        )
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.SGD(
            parameters, lr=config.learning_rate, momentum=config.momentum, weight_decay=config.weight_decay
        )
        total = max(1, config.epochs * len(self.train_loader))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: self._lr_factor(step, total))
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=config.mixed_precision and self.device.type == "cuda"
        )
        self.output_dir = Path(config.output_dir)
        self.history: list[EpochLog] = []
        self.best_score = -math.inf

    def _lr_factor(self, step: int, total: int) -> float:
        warmup = self.config.warmup_iterations

        if step < warmup:
            return (step + 1) / warmup

        return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    def train(self, resume: bool = False) -> list[EpochLog]:
        """Train for the configured epochs. With `resume`, continue after the last epoch saved in the output
        directory; the run must use the same configuration and data, since the schedule depends on them."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        finished = self._resume() if resume else 0

        for epoch in range(finished + 1, self.config.epochs + 1):
            self.train_set.set_epoch(epoch)  # A new augmentation of every sample.
            log = EpochLog(
                epoch=epoch, train_loss=self.train_one_epoch(), learning_rate=self.optimizer.param_groups[0]["lr"]
            )

            if self.validation_loader is not None and epoch % self.config.evaluate_every_epochs == 0:
                report = self.validate()
                log.validation = {"map": report.mean_average_precision, **report.image_level.get("any_threat", {})}
                self._keep_if_best(report)

            self.history.append(log)
            self._write_history()
            self._save_checkpoint(epoch)
            print(
                f"epoch {epoch}: loss={log.train_loss:.4f} lr={log.learning_rate:.5f} val={log.validation}", flush=True
            )

        torch.save(self.model.state_dict(), self.output_dir / "last.pt")
        return self.history

    def train_one_epoch(self) -> float:
        self.model.train()
        losses = []
        start = time.perf_counter()

        for iteration, (images, targets, _) in enumerate(self.train_loader, start=1):
            images = [image.to(self.device, non_blocking=True) for image in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            with torch.autocast(self.device.type, enabled=self.scaler.is_enabled()):
                loss = sum(self.model(images, targets).values())

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
            scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scaler.get_scale() >= scale:  # The step was not skipped for overflowing gradients.
                self.scheduler.step()

            losses.append(float(loss.detach()))

            if iteration % self.config.log_every_iterations == 0:
                rate = iteration * self.config.batch_size / (time.perf_counter() - start)
                print(
                    f"  iteration {iteration}/{len(self.train_loader)} loss={np.mean(losses[-50:]):.4f} "
                    f"{rate:.1f} images/s",
                    flush=True,
                )

        return float(np.mean(losses)) if losses else float("nan")

    def validate(self) -> EvaluationReport:
        results, latency = predict_dataset(self.model, loader=self.validation_loader, device=self.device)
        return evaluate_results(results, latency)

    def _keep_if_best(self, report: EvaluationReport) -> None:
        group, metric = SELECTION_METRIC
        primary = report.image_level.get(group, {}).get(metric, float("nan"))
        score = (0.0 if np.isnan(primary) else primary) + 1e-3 * np.nan_to_num(report.mean_average_precision)

        if score > self.best_score:
            self.best_score = score
            torch.save(self.model.state_dict(), self.output_dir / "best.pt")

    def _write_history(self) -> None:
        record = {"config": asdict(self.config), "history": [asdict(h) for h in self.history]}
        (self.output_dir / "history.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")

    def _save_checkpoint(self, epoch: int) -> None:
        torch.save(self.model.state_dict(), self.output_dir / EPOCH_WEIGHTS.format(epoch=epoch))
        state = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_score": self.best_score,
            "history": [asdict(h) for h in self.history],
        }
        path = self.output_dir / CHECKPOINT
        partial = path.with_suffix(".partial")
        torch.save(state, partial)
        partial.replace(path)  # An interruption while saving leaves the previous checkpoint intact.

    def _resume(self) -> int:
        """Restore the state saved after the last finished epoch; return that epoch (0 without a checkpoint)."""
        path = self.output_dir / CHECKPOINT

        if not path.exists():
            return 0

        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.best_score = state["best_score"]
        self.history = [EpochLog(**h) for h in state["history"]]
        print(f"resuming after epoch {state['epoch']} from {path}", flush=True)
        return state["epoch"]


CLASSIFIER_WEIGHT_KEYS = ("roi_heads.box_predictor.cls_score.weight", "head.classification_head.cls_logits.weight")
"""State-dict entries whose first dimension reveals the number of classes (Faster R-CNN, RetinaNet)."""


def load_detector(
    path: str | Path, config: DetectorConfig = DetectorConfig(), device: torch.device | None = None
) -> nn.Module:
    """Load trained weights; class and input-channel counts are taken from the checkpoint."""
    state = torch.load(path, map_location=device or "cpu", weights_only=True)
    in_channels = next(v.shape[1] for k, v in state.items() if k.startswith("backbone.body.") and v.dim() == 4)
    model = build_detector(replace(config, num_classes=_checkpoint_classes(state, config), in_channels=in_channels))
    model.load_state_dict(state)
    return model.to(device or "cpu").eval()


def _checkpoint_classes(state: dict[str, torch.Tensor], config: DetectorConfig) -> int:
    key = next((k for k in CLASSIFIER_WEIGHT_KEYS if k in state), None)

    if key is None:
        return config.num_classes

    outputs = state[key].shape[0]

    if key.startswith("head."):  # RetinaNet: one logit per class and anchor.
        anchors = state["head.regression_head.bbox_reg.weight"].shape[0] // 4
        return outputs // anchors

    return outputs
