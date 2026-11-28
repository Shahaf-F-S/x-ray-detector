"""Dataset generation: simulated samples, on demand or written to disk in parallel."""

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from xray_detector.data.sample import ScanSample
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.storage import SampleStore, to_jsonable

IDENTITY_KEYS: Final = ("split", "base_seed", "views", "cameras", "randomization", "prepared")
"""Manifest entries that must match when samples are added to an existing dataset."""


class SimulatedSamples:
    """`length` samples of a simulation configuration, generated when indexed (deterministic per index).

    Each process (e.g. every DataLoader worker) builds its own simulator lazily.
    """

    def __init__(self, config: SimulationConfig, length: int, device: str | None = None) -> None:
        self.config, self.length, self.device = config, length, device
        self._simulator: SampleSimulator | None = None

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> ScanSample:
        if self._simulator is None:
            self._simulator = SampleSimulator(self.config, torch.device(self.device) if self.device else None)

        return self._simulator.simulate(index)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_simulator": None}


def _identity(sample: ScanSample) -> ScanSample:
    return sample


def _extended(store: SampleStore, description: dict[str, Any]) -> dict[str, Any]:
    """`description` of new samples, widened to the whole id range when they extend the dataset in `store`."""
    existing = store.read_manifest()
    new = json.loads(json.dumps(to_jsonable(description)))

    if existing is None:
        return new

    differing = [key for key in IDENTITY_KEYS if existing.get(key) != new[key]]

    if differing:
        raise ValueError(f"{store.root} holds samples of another configuration: {', '.join(differing)} differ")

    first = min(existing["first_id"], new["first_id"])
    end = max(existing["first_id"] + existing["count"], new["first_id"] + new["count"])
    return {**new, "first_id": first, "count": end - first}


def generate_dataset(
    config: SimulationConfig,
    root: str | Path,
    n_samples: int,
    start_id: int = 0,
    workers: int = 0,
    device: str | None = None,
    show_progress: bool = True,
    prepare: Callable[[ScanSample], ScanSample] | None = None,
) -> SampleStore:
    """Simulate samples [start_id, start_id + n_samples) and write them to `root`.

    workers == 0 simulates in this process on `device` (GPU recommended); workers > 0 simulates in that
    many CPU processes while this process writes. `prepare` runs on each sample before it is written (in this
    process), e.g. to attach model priors. Samples added to an existing dataset must share its configuration; the
    manifest then covers the whole id range.
    """
    store = SampleStore(root)
    description = {
        "split": config.split.value,
        "base_seed": config.base_seed,
        "views": [v.value for v in config.portal.views],
        "cameras": config.cameras is not None,
        "first_id": start_id,
        "count": n_samples,
        "randomization": asdict(config.randomization),
        "prepared": getattr(prepare, "__qualname__", None),
    }
    store.write_manifest(_extended(store, description=description))
    worker_device = device if workers == 0 else "cpu"
    source = SimulatedSamples(config, length=start_id + n_samples, device=worker_device)
    ids = range(start_id, start_id + n_samples)

    if workers == 0:
        iterator = (source[i] for i in ids)

    else:
        iterator = iter(
            DataLoader(
                Subset(source, list(ids)), batch_size=None, num_workers=workers, collate_fn=_identity, prefetch_factor=2
            )
        )

    for sample in tqdm(iterator, total=n_samples, disable=not show_progress, desc="simulating"):
        store.write(prepare(sample) if prepare else sample)

    return store
