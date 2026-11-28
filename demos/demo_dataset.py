"""Demo: generate a small dataset split with model priors, summarise it, and read it back as the 3-D detector's
training batches.

    python demos/demo_dataset.py --count 6 --out outputs/demo_dataset --settings configs/scenes/hidden_people_in_vans.toml
"""

import argparse
import time
from dataclasses import replace

import torch

from xray_detector.data.generation import generate_dataset
from xray_detector.data.simulation import SimulationConfig
from xray_detector.data.storage import StoredSamples
from xray_detector.data.summary import describe_dataset
from xray_detector.detection.model_prior import ModelPriorProvider
from xray_detector.detection.reference import ReferenceScans
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.labels import DetectionClass
from xray_detector.scene.settings import load_scene_settings
from xray_detector.volumetric.dataset import VolumeAugmentation, VolumeDataset, volume_collate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--out", default="outputs/demo_dataset")
    parser.add_argument("--settings", help="scene settings file (default: the default scenes)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = SimulationConfig(split=AssetSplit.TRAIN, base_seed=1)

    if args.settings:
        config = replace(config, randomization=load_scene_settings(args.settings))

    priors = ModelPriorProvider(ReferenceScans(config.portal, device=device))
    start = time.perf_counter()
    generate_dataset(config, root=args.out, n_samples=args.count, device=device.type, prepare=priors.attach)
    print(f"generated {args.count} passages in {time.perf_counter() - start:.0f} s -> {args.out}\n")
    print(describe_dataset(args.out))

    dataset = VolumeDataset(StoredSamples(args.out), augmentation=VolumeAugmentation())
    batch = volume_collate([dataset[i] for i in range(min(2, len(dataset)))])
    print("\nA training batch of the 3-D detector:")

    for view, images in batch.images.items():
        print(f"  {view.value:<18} {tuple(images.shape)}  (batch, channels, rows, columns)")

    print(f"  grids              {tuple(batch.grids.shape)}  (batch, views, voxels x, y, z, image position)")

    for info, labels in zip(batch.info, batch.labels, strict=True):
        names = [DetectionClass(int(label)).name for label in labels]
        print(f"  passage {info['sample_id']} ({info['vehicle_type']}): {len(names)} labelled objects {names}")


if __name__ == "__main__":
    main()
