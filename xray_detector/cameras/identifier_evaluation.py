"""Comparing vehicle identifiers on stored passages: accuracy, speed and memory (`evaluate-identifier`).

Every identifier sees the same front frames and names vehicles with the same labels (`cameras.vehicle_labels`):
* top-1 / top-k: the true vehicle's label is the recognised one / among the ranked alternatives (models with the
  same exterior share a label);
* outside library: the identifier named a vehicle the library has no model of (for a library vehicle, a miss);
* speed: milliseconds per frame (after loading, including preprocessing); memory: the network's parameters and,
  on a GPU, the peak memory allocated while identifying.
"""

import time
from collections.abc import Callable, Collection, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import torch

from xray_detector.cameras.camera import CameraCapture
from xray_detector.cameras.vehicle_identification import VehicleIdentifier
from xray_detector.cameras.vehicle_labels import vehicle_label
from xray_detector.data.storage import SampleStore

MB: Final = 1e6
MS_PER_S: Final = 1000.0
PERCENT: Final = 100.0


@dataclass
class IdentifierReport:
    name: str
    passages: int
    top1: float
    topk: float
    outside_library: float
    ms_per_frame: float
    load_seconds: float
    parameters_m: float
    peak_gpu_mb: float
    per_label_top1: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict:
        return asdict(self)


def stored_captures(root: str | Path) -> Iterable[CameraCapture]:
    """The stop-camera captures of a stored split (with each passage's true model id)."""
    store = SampleStore(root)

    for sample_id in store.sample_ids():
        capture = store.read_cameras(sample_id)

        if capture is not None:
            yield capture


def evaluate_identifier(
    name: str,
    build: Callable[[], VehicleIdentifier],
    captures: Iterable[CameraCapture],
    library: Collection[str],
    device: torch.device | None = None,
) -> IdentifierReport:
    """Build an identifier (timed) and identify every capture (timed, peak GPU memory measured); `library`: the
    library vehicles' labels (`library_labels`)."""
    cuda = device is not None and device.type == "cuda"

    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    identifier = build()
    load_seconds = time.perf_counter() - start
    truths, results, seconds = [], [], 0.0

    for capture in captures:
        start = time.perf_counter()
        result = identifier.identify(capture)

        if cuda:
            torch.cuda.synchronize(device)

        seconds += time.perf_counter() - start
        truths.append(vehicle_label(capture.true_model_id))
        results.append(result)

    n = max(len(results), 1)
    top1 = [r.label == t for r, t in zip(results, truths, strict=True)]
    per_label: dict[str, list[bool]] = {}

    for hit, truth in zip(top1, truths, strict=True):
        per_label.setdefault(truth, []).append(hit)

    return IdentifierReport(
        name=name,
        passages=len(results),
        top1=float(np.mean(top1)) if results else float("nan"),
        topk=sum(t in [c[0] for c in r.candidates] for r, t in zip(results, truths, strict=True)) / n,
        outside_library=sum(r.label not in library for r in results) / n,
        ms_per_frame=seconds / n * MS_PER_S,
        load_seconds=load_seconds,
        parameters_m=_parameters(identifier) / MB,
        peak_gpu_mb=torch.cuda.max_memory_allocated(device) / MB if cuda else float("nan"),
        per_label_top1={label: float(np.mean(hits)) for label, hits in sorted(per_label.items())},
    )


def _parameters(identifier: VehicleIdentifier) -> int:
    """Parameters of the identifier's network (0 for the simulated sensor model)."""
    network = getattr(identifier, "model", None) or getattr(getattr(identifier, "encoder", None), "model", None)
    return sum(p.numel() for p in network.parameters()) if isinstance(network, torch.nn.Module) else 0


def describe_identifiers(reports: list[IdentifierReport]) -> str:
    """A comparison table of identifier reports."""
    lines = [
        f"{'identifier':<26}{'passages':>9}{'top-1':>8}{'top-3':>8}{'outside':>9}{'ms/frame':>10}"
        f"{'load s':>8}{'params M':>10}{'GPU MB':>9}"
    ]

    for r in reports:
        lines.append(
            f"{r.name:<26}{r.passages:>9}{r.top1 * PERCENT:>7.1f}%{r.topk * PERCENT:>7.1f}%"
            f"{r.outside_library * PERCENT:>8.1f}%{r.ms_per_frame:>10.1f}"
            f"{r.load_seconds:>8.1f}{r.parameters_m:>10.1f}{r.peak_gpu_mb:>9.0f}"
        )

    return "\n".join(lines)
