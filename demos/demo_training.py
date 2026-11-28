"""Demo: train the 3-D detector on a small generated dataset and read its evaluation.

Generates train, validation and test splits with model priors (unless --data names existing ones), trains a small
3-D detector for a few epochs and prints the plain-language report. A model this small and this briefly trained
detects little; the demo shows the workflow and the files a run leaves.

    python demos/demo_training.py --count 12 --epochs 2 --out outputs/demo_training
    python demos/demo_training.py --data data/xray3d --epochs 3
"""

import argparse
from pathlib import Path
from typing import Final

import torch

from xray_detector.data.generation import generate_dataset
from xray_detector.data.simulation import SimulationConfig
from xray_detector.data.storage import StoredSamples
from xray_detector.detection.model_prior import ModelPriorProvider
from xray_detector.detection.reference import ReferenceScans
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.volumetric.dataset import VolumeDataset
from xray_detector.volumetric.evaluation import describe_report, evaluate, predict
from xray_detector.volumetric.model import VolumeModelConfig
from xray_detector.volumetric.training import VolumeTrainer, VolumeTrainingConfig, load_volume_detector, make_loader

SMALL: Final = VolumeModelConfig(width=16, view_features=8, volume_width=16, groups=4)
"""A quarter of the default model's channels: trains in minutes."""
SPLIT_SHARE: Final = {AssetSplit.TRAIN: 1.0, AssetSplit.VALIDATION: 0.34, AssetSplit.TEST: 0.34}
"""Passages per split relative to --count."""


def generate(root: Path, count: int, device: torch.device) -> None:
    priors = ModelPriorProvider(ReferenceScans(SimulationConfig().portal, device=device))

    for split, share in SPLIT_SHARE.items():
        config = SimulationConfig(split=split, base_seed=1)
        n = max(2, round(count * share))
        generate_dataset(config, root=root / split.value, n_samples=n, device=device.type, prepare=priors.attach)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="folder with train/ validation/ test/ (default: generate them in --out)")
    parser.add_argument("--count", type=int, default=12, help="training passages to generate")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--out", default="outputs/demo_training")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    data = Path(args.data) if args.data else out / "data"

    if not args.data:
        generate(data, count=args.count, device=device)

    config = VolumeTrainingConfig(
        epochs=args.epochs, batch_size=2, accumulation=1, num_workers=0, output_dir=str(out / "run"), model=SMALL
    )
    train = VolumeDataset(StoredSamples(data / "train"), augmentation=config.augmentation)
    validation = VolumeDataset(StoredSamples(data / "validation"))
    VolumeTrainer(train, validation_set=validation, config=config, device=device).train()

    model = load_volume_detector(out / "run" / "best.pt", config=SMALL, device=device)
    test = VolumeDataset(StoredSamples(data / "test"))
    results, seconds = predict(
        model, make_loader(test, 2, shuffle=False, num_workers=0), volume=test.volume, device=device
    )
    print(describe_report({"detection": evaluate(results, seconds_per_passage=seconds).summary()}))
    print(f"\nweights, per-epoch reports and history in {out / 'run'}")


if __name__ == "__main__":
    main()
