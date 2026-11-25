"""Torch datasets over scan samples, from disk or simulated on the fly.

Use `StoredSamples` for generated datasets or `SimulatedSamples` (xray_detector.data.generation) for
on-the-fly simulation: an unlimited, deterministic dataset where item `i` is always the same sample.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch.utils.data import Dataset

from xray_detector.data.generation import SimulatedSamples  # noqa: F401  (re-exported)
from xray_detector.data.sample import ModelPrior, ScanSample
from xray_detector.data.storage import SampleStore
from xray_detector.detection.encoding import AugmentationSpec, EncodingSpec, augment, encode_view
from xray_detector.scanner.geometry import Modality, ScanView


class SampleSource(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> ScanSample: ...


class StoredSamples:
    """Samples written by `generate_dataset`."""

    def __init__(self, root: str | Path, limit: int | None = None) -> None:
        """`limit` keeps the first samples by id, e.g. to train on a growing share of one dataset."""
        self.store = SampleStore(root)
        ids = self.store.sample_ids()

        if limit is not None and limit > len(ids):
            raise ValueError(f"{root} holds {len(ids)} samples, fewer than the {limit} asked for")

        self.ids = ids[:limit]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> ScanSample:
        return self.store.read(self.ids[index])


@dataclass(frozen=True)
class TargetInfo:
    """Per-image attributes used by evaluation breakdowns (not seen by the model)."""

    sample_id: int
    vehicle_type: str
    threat_flags: dict[int, bool]
    object_attributes: list[dict[str, Any]]
    """Per non-difficult target: kind, zone and visibility, aligned with the target boxes."""
    difficult_boxes: np.ndarray
    difficult_labels: np.ndarray


class ViewDetectionDataset(Dataset):
    """(image, target, info) triples of one view for torchvision detection models.

    The augmentation of item `i` depends on (seed, epoch, i): each epoch draws a new augmentation of every
    sample, and a given epoch is reproducible. Call `set_epoch` before iterating; loader workers must be
    started after the call to see it (no persistent workers).
    """

    def __init__(
        self,
        source: SampleSource,
        view: ScanView,
        encoding: EncodingSpec = EncodingSpec(),
        augmentation: AugmentationSpec | None = None,
        seed: int = 0,
    ) -> None:
        self.source, self.view, self.encoding, self.augmentation, self.seed = source, view, encoding, augmentation, seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], TargetInfo]:
        sample = self.source[index]
        image = sample.views[self.view]
        boxes, labels = sample.targets(self.view)
        data, prior = image.data, self._prior(sample)

        if self.augmentation is not None:
            data, boxes, prior = augment(
                image,
                boxes=boxes,
                rng=np.random.default_rng([self.seed, self.epoch, index]),
                spec=self.augmentation,
                prior=prior,
            )

        target = {"boxes": torch.from_numpy(boxes).reshape(-1, 4), "labels": torch.from_numpy(labels)}
        return encode_view(data, view=self.view, spec=self.encoding, prior=prior), target, self._info(sample)

    def _prior(self, sample: ScanSample) -> ModelPrior | None:
        if not self.encoding.model_prior or self.view.modality != Modality.TRANSMISSION:
            return None

        if sample.priors is None or self.view not in sample.priors:
            raise ValueError(
                "model-prior encoding needs samples with priors (ModelPriorSamples, generate --model-prior)"
            )

        return sample.priors[self.view]

    def _info(self, sample: ScanSample) -> TargetInfo:
        attributes, difficult_boxes, difficult_labels = [], [], []

        for obj in sample.objects:
            box = obj.boxes.get(self.view)

            if box is None:
                continue

            if box.difficult:
                difficult_boxes.append(box.box)
                difficult_labels.append(int(obj.label))

            else:
                attributes.append(
                    {
                        "kind": obj.kind.value,
                        "zone": obj.zone.value if obj.zone else "none",
                        "visibility": box.visibility,
                    }
                )

        return TargetInfo(
            sample_id=sample.metadata.sample_id,
            vehicle_type=sample.metadata.vehicle_type,
            threat_flags={int(k): v for k, v in sample.threat_flags.items()},
            object_attributes=attributes,
            difficult_boxes=np.asarray(difficult_boxes, dtype=np.float32).reshape(-1, 4),
            difficult_labels=np.asarray(difficult_labels, dtype=np.int64),
        )


def detection_collate(batch: list) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]], list[TargetInfo]]:
    images, targets, infos = zip(*batch)
    return list(images), list(targets), list(infos)
