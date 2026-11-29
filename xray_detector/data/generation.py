"""Dataset generation: simulated samples, on demand or written to disk in parallel."""

import json
import multiprocessing
import shutil
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from xray_detector.data.sample import ScanSample
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.storage import SampleStore, to_jsonable
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.fleet import split_of_vehicle

IDENTITY_KEYS: Final = ("split", "base_seed", "views", "cameras", "randomization")
"""Manifest entries that must match when samples are added to an existing dataset."""
SPLIT_COUNTS: Final = MappingProxyType({AssetSplit.TRAIN: 2000, AssetSplit.VALIDATION: 500, AssetSplit.TEST: 500})
"""Default size of each split of a generated dataset."""
CHUNK_SAMPLES: Final = 200
"""Samples simulated per process by `generate_splits`: a long run in one process slows down as the models it has
used pile up in its caches, so every chunk starts in a fresh process."""
REUSED_ID_OFFSET: Final = 100_000
"""Passages reused from another dataset are numbered from this offset plus their id there, apart from the
simulated ones (numbered from 0)."""
REUSED_ENTRY: Final = "reused"
"""Manifest entry naming the dataset that reused passages come from."""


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
) -> SampleStore:
    """Simulate samples [start_id, start_id + n_samples) and write them to `root`.

    workers == 0 simulates in this process on `device` (GPU recommended); workers > 0 simulates in that
    many CPU processes while this process writes. Samples added to an existing dataset must share its
    configuration; the manifest then covers the whole id range.
    """
    store = SampleStore(root)
    description = dataset_description(config, start_id=start_id, n_samples=n_samples)
    store.write_manifest(_extended(store, description=description))
    worker_device = device if workers == 0 else "cpu"
    source = SimulatedSamples(config, length=start_id + n_samples, device=worker_device)
    ids = range(start_id, start_id + n_samples)

    if workers == 0:
        iterator = (source[i] for i in ids)

    else:
        iterator = iter(
            DataLoader(
                Subset(source, list(ids)),
                batch_size=None, num_workers=workers,
                collate_fn=_identity, prefetch_factor=2
            )
        )

    for sample in tqdm(iterator, total=n_samples, disable=not show_progress, desc="simulating"):
        store.write(sample)

    return store


def dataset_description(config: SimulationConfig, start_id: int, n_samples: int) -> dict[str, Any]:
    """The manifest entries of samples [start_id, start_id + n_samples) of a configuration."""
    return {
        "split": config.split.value,
        "base_seed": config.base_seed,
        "views": [v.value for v in config.portal.views],
        "cameras": config.cameras is not None,
        "first_id": start_id,
        "count": n_samples,
        "randomization": asdict(config.randomization),
    }


def generate_splits(
    config: SimulationConfig,
    root: str | Path,
    counts: Mapping[AssetSplit, int] = SPLIT_COUNTS,
    chunk: int = CHUNK_SAMPLES,
    device: str | None = None,
    reuse: str | Path | None = None,
) -> dict[AssetSplit, set[str]]:
    """Simulate a dataset of `counts` samples per split under `root` (`root/<split>/`, `config.split` ignored)
    and check that its validation and test splits use no vehicle model of the training split.

    Each split draws its own assets: procedural vehicles, bodies and threat models by the catalogue, converted
    vehicles by `real_vehicles.HELD_OUT_VEHICLES` (with the default `vehicle_split`). With `reuse`, a dataset of
    the same layout, the passages of each of its splits whose vehicle belongs to that split are copied first
    (`reuse_samples`) and only the rest of `counts` is simulated. Chunks of `chunk` samples run one after
    another, each in a fresh process on `device`, from the chunk's first sample not yet on disk, so an
    interrupted run resumes where it stopped. Raises ValueError when a split ends up with another number of
    passages than asked for. Returns the vehicle models of each split.
    """
    root = Path(root)
    context = multiprocessing.get_context("spawn")

    for split, count in counts.items():
        store = SampleStore(root / split.value)
        split_config = replace(config, split=split)
        source = Path(reuse) / split.value if reuse is not None else None
        reused = reuse_samples(source, store.root, config=split_config, limit=count) if source is not None else 0
        simulated = count - reused
        done = set(store.sample_ids())

        for start in range(0, simulated, chunk):
            ids = range(start, min(start + chunk, simulated))
            missing = [i for i in ids if i not in done]

            if not missing:
                continue

            first = missing[0]
            print(f"{split.value}: samples {first} to {ids.stop - 1} of {simulated} to simulate", flush=True)

            with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
                pool.submit(
                    generate_dataset,
                    split_config,
                    root=store.root,
                    n_samples=ids.stop - first,
                    start_id=first,
                    device=device,
                ).result()

        if source is not None:
            manifest = store.read_manifest() or dataset_description(split_config, start_id=0, n_samples=0)
            reuse_entry = {"source": str(source), "count": reused, "first_id": REUSED_ID_OFFSET}
            store.write_manifest({**manifest, REUSED_ENTRY: reuse_entry})

        held = len(store.sample_ids())

        if held != count:
            raise ValueError(f"{store.root} holds {held} passages, not the {count} asked for")

    return check_vehicle_split(root)


def reuse_samples(source: str | Path, target: str | Path, config: SimulationConfig, limit: int) -> int:
    """Copy to `target` up to `limit` passages of the dataset split `source` whose vehicle model belongs to
    `config.split` (by id order), numbered REUSED_ID_OFFSET plus their id in `source`; returns how many there are.

    `source` must be a dataset of the same split recorded with the same views and cameras; passages already in
    `target` are not copied again.
    """
    origin, store = SampleStore(source), SampleStore(target)
    manifest = origin.read_manifest() or {}
    wanted = dataset_description(config, start_id=0, n_samples=0)
    differing = [key for key in ("split", "views", "cameras") if manifest.get(key) != wanted[key]]

    if differing:
        raise ValueError(f"{source} cannot be reused for {target}: {', '.join(differing)} differ")

    fitting = [
        i
        for i in origin.sample_ids()
        if split_of_vehicle(origin.read_record(i)["metadata"]["vehicle_model_id"]) == config.split
    ][:limit]
    store.samples_dir.mkdir(parents=True, exist_ok=True)
    existing = set(store.sample_ids())

    for i in fitting:
        new_id = REUSED_ID_OFFSET + i

        if new_id in existing:
            continue

        record = origin.read_record(i)
        record["metadata"]["sample_id"] = new_id
        stem = store.samples_dir / f"{new_id:06d}"
        shutil.copyfile(origin.samples_dir / f"{i:06d}.npz", stem.with_suffix(".npz"))
        stem.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")

    return len(fitting)


def vehicle_models(store: SampleStore) -> set[str]:
    """Vehicle model ids of the samples in `store`."""
    return {store.read_record(i)["metadata"]["vehicle_model_id"] for i in store.sample_ids()}


def check_vehicle_split(root: str | Path) -> dict[AssetSplit, set[str]]:
    """The vehicle models of each split of the dataset under `root`; raises ValueError when a validation or test
    split shares a model with the training split."""
    folders = {split: Path(root) / split.value for split in AssetSplit}
    models = {split: vehicle_models(SampleStore(folder)) for split, folder in folders.items() if folder.exists()}
    seen = models.get(AssetSplit.TRAIN, set())
    shared = {split: sorted(m & seen) for split, m in models.items() if split != AssetSplit.TRAIN and m & seen}

    if shared:
        listed = "; ".join(f"{split.value}: {', '.join(ids)}" for split, ids in shared.items())
        raise ValueError(f"{root}: splits share vehicle models with the training split ({listed})")

    return models
