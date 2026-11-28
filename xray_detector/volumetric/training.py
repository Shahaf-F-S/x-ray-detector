"""Training of the 3-D detector: AdamW, warm-up then cosine decay, bf16 mixed precision, gradient accumulation.

After every epoch the run directory receives:
- `epoch_NN.pt` and `report_epoch_NN.json`: that epoch's weights and its validation report;
- `best.pt` and `best_report.json`: the epoch with the highest passage-level detection of any threat at a 5 %
  false-alarm rate (ties broken by the mean average precision of the threat classes);
- `checkpoint.pt` (resumable) and `history.json`.
"""

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from xray_detector.volumetric.dataset import VolumeAugmentation, VolumeBatch, VolumeDataset, volume_collate
from xray_detector.volumetric.evaluation import VolumeReport, evaluate, predict
from xray_detector.volumetric.model import VolumeDetector, VolumeModelConfig, parameter_count
from xray_detector.volumetric.objective import detection_losses

SELECTION: Final = ("any_threat", "pd@pfa=0.05")
TIE_BREAK_WEIGHT: Final = 1e-3
EPOCH_WEIGHTS: Final = "epoch_{epoch:02d}.pt"
EPOCH_REPORT: Final = "report_epoch_{epoch:02d}.json"
CHECKPOINT: Final = "checkpoint.pt"


@dataclass(frozen=True)
class VolumeTrainingConfig:
    epochs: int = 20
    batch_size: int = 2
    accumulation: int = 8
    """Batches per optimiser step: the effective batch is batch_size x accumulation."""
    learning_rate: float = 1e-3
    weight_decay: float = 0.05
    warmup_fraction: float = 0.05
    gradient_clip_norm: float = 5.0
    num_workers: int = 6
    log_every_steps: int = 20
    output_dir: str = "runs/volume"
    model: VolumeModelConfig = field(default_factory=VolumeModelConfig)
    augmentation: VolumeAugmentation = field(default_factory=VolumeAugmentation)
    initial_weights: str | None = None
    """Trained weights to start from (fine-tuning) instead of a random initialisation."""


def make_loader(
    dataset: VolumeDataset, batch_size: int, shuffle: bool, num_workers: int, keep_workers: bool = False
) -> DataLoader:
    """`keep_workers` only for data that does not change between epochs: augmented training data needs fresh
    workers each epoch to see the new augmentation epoch."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=volume_collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=keep_workers and num_workers > 0,
    )


def selection_score(report: VolumeReport) -> float:
    group, metric = SELECTION
    primary = report.passage.get(group, {}).get(metric, float("nan"))
    tie = report.mean_average_precision_threats
    return (0.0 if math.isnan(primary) else primary) + TIE_BREAK_WEIGHT * (0.0 if math.isnan(tie) else tie)


class VolumeTrainer:
    def __init__(
        self,
        train_set: VolumeDataset,
        validation_set: VolumeDataset | None,
        config: VolumeTrainingConfig = VolumeTrainingConfig(),
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = self.device.type == "cuda"  # Fixed input sizes: tune convolutions once.
        self.train_set, self.validation_set = train_set, validation_set
        self.model = VolumeDetector(config.model).to(self.device)

        if config.initial_weights:
            state = torch.load(config.initial_weights, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)

        self.train_loader = make_loader(train_set, config.batch_size, shuffle=True, num_workers=config.num_workers)
        self.validation_loader = (
            make_loader(
                validation_set, config.batch_size, shuffle=False, num_workers=config.num_workers, keep_workers=True
            )
            if validation_set is not None
            else None
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        steps = max(1, config.epochs * math.ceil(len(self.train_loader) / config.accumulation))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: self._lr_factor(step, steps))
        self.output_dir = Path(config.output_dir)
        self.history: list[dict] = []
        self.best_score = -math.inf
        self.mixed = self.device.type == "cuda"

    def _lr_factor(self, step: int, total: int) -> float:
        warmup = max(1, int(self.config.warmup_fraction * total))

        if step < warmup:
            return (step + 1) / warmup

        return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    def train(self, resume: bool = False) -> list[dict]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        finished = self._resume() if resume else 0
        print(
            f"model: {parameter_count(self.model) / 1e6:.2f} M parameters; {len(self.train_set)} training passages",
            flush=True,
        )

        for epoch in range(finished + 1, self.config.epochs + 1):
            self.train_set.set_epoch(epoch)
            start = time.perf_counter()
            losses = self.train_one_epoch()
            entry = {"epoch": epoch, "seconds": round(time.perf_counter() - start, 1), **losses}

            if self.validation_loader is not None:
                report = self.validate()
                entry["validation"] = _brief(report)
                self._save_epoch(epoch, report)

            torch.save(self.model.state_dict(), self.output_dir / EPOCH_WEIGHTS.format(epoch=epoch))
            self.history.append(entry)
            self._write_history()
            self._save_checkpoint(epoch)
            print(f"epoch {epoch}: {json.dumps(entry)}", flush=True)

        return self.history

    def train_one_epoch(self) -> dict[str, float]:
        self.model.train()
        totals = {"loss": 0.0, "heatmap": 0.0, "offset": 0.0, "size": 0.0}
        start, batches = time.perf_counter(), 0
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self.train_loader, start=1):
            batch: VolumeBatch = batch.to(self.device)

            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed):
                outputs = self.model(batch.images, batch.grids)

            losses = detection_losses(outputs, batch, voxel_m=self.train_set.volume.voxel_m)
            (losses.total / self.config.accumulation).backward()

            if step % self.config.accumulation == 0 or step == len(self.train_loader):
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()

            batches += 1

            for name, value in (
                ("loss", losses.total),
                ("heatmap", losses.heatmap),
                ("offset", losses.offset),
                ("size", losses.size),
            ):
                totals[name] += float(value.detach())

            if step % self.config.log_every_steps == 0:
                rate = step * self.config.batch_size / (time.perf_counter() - start)
                print(
                    f"  step {step}/{len(self.train_loader)} loss={totals['loss'] / batches:.4f} {rate:.1f} passages/s",
                    flush=True,
                )

        return {name: round(value / max(batches, 1), 5) for name, value in totals.items()}

    def validate(self) -> VolumeReport:
        results, seconds = predict(
            self.model, self.validation_loader, volume=self.validation_set.volume, device=self.device
        )
        return evaluate(results, seconds_per_passage=seconds)

    def _save_epoch(self, epoch: int, report: VolumeReport) -> None:
        summary = report.summary()
        (self.output_dir / EPOCH_REPORT.format(epoch=epoch)).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        score = selection_score(report)

        if score > self.best_score:
            self.best_score = score
            torch.save(self.model.state_dict(), self.output_dir / "best.pt")
            best = {"epoch": epoch, **summary}
            (self.output_dir / "best_report.json").write_text(json.dumps(best, indent=2), encoding="utf-8")

    def _write_history(self) -> None:
        record = {"config": asdict(self.config), "history": self.history}
        (self.output_dir / "history.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")

    def _save_checkpoint(self, epoch: int) -> None:
        state = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_score": self.best_score,
            "history": json.dumps(self.history),
        }
        path = self.output_dir / CHECKPOINT
        partial = path.with_suffix(".partial")
        torch.save(state, partial)
        partial.replace(path)

    def _resume(self) -> int:
        path = self.output_dir / CHECKPOINT

        if not path.exists():
            return 0

        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.best_score = state["best_score"]
        self.history = json.loads(state["history"])
        print(f"resuming after epoch {state['epoch']}", flush=True)
        return int(state["epoch"])


def _brief(report: VolumeReport) -> dict:
    """The numbers worth a line in the log."""
    any_threat = report.passage.get("any_threat", {})
    return {
        "map_threats": _round(report.mean_average_precision_threats),
        "ap": {k: _round(v) for k, v in report.average_precision.items()},
        "any_threat_auc": _round(any_threat.get("auc", float("nan"))),
        "any_threat_pd@pfa=0.05": _round(any_threat.get("pd@pfa=0.05", float("nan"))),
    }


def _round(value: float) -> float | None:
    return None if value is None or np.isnan(value) else round(float(value), 4)


def load_volume_detector(
    path: str | Path, config: VolumeModelConfig = VolumeModelConfig(), device: torch.device | None = None
) -> VolumeDetector:
    model = VolumeDetector(config)
    model.load_state_dict(torch.load(path, map_location=device or "cpu", weights_only=True))
    return model.to(device or "cpu").eval()
