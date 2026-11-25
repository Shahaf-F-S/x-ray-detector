"""Demo: generate a small dataset split to disk, read it back through the torch dataset, show statistics.

python demos/demo_dataset.py --count 40 --out outputs/demo_dataset
"""

import argparse
import collections
import time

from torch.utils.data import DataLoader

from xray_detector.data.generation import generate_dataset
from xray_detector.data.simulation import SimulationConfig
from xray_detector.detection.datasets import StoredSamples, ViewDetectionDataset, detection_collate
from xray_detector.detection.encoding import AugmentationSpec
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.labels import DetectionClass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--out", default="outputs/demo_dataset")
    parser.add_argument("--workers", type=int, default=0, help="CPU simulation processes (0: this process)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    view = ScanView.TRANSMISSION_TOP
    config = SimulationConfig(
        split=AssetSplit.TRAIN,
        portal=PortalSpec().with_views(view),
        cameras=None
    )
    start = time.perf_counter()
    generate_dataset(
        config, root=args.out, n_samples=args.count,
        workers=args.workers, device=args.device
    )
    print(f"generated {args.count} samples in {time.perf_counter() - start:.1f} s -> {args.out}")

    samples = StoredSamples(args.out)
    counts, positives = collections.Counter(), 0

    for i in range(len(samples)):
        sample = samples[i]
        counts.update(o.label.name for o in sample.objects)
        positives += sample.hidden_flag

    print(f"object labels: {dict(counts)}; positive samples: {positives}/{len(samples)}")

    dataset = ViewDetectionDataset(samples, view, augmentation=AugmentationSpec())
    loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=detection_collate)
    images, targets, infos = next(iter(loader))
    print(f"batch: {len(images)} images of shape {tuple(images[0].shape)} (3 channels in [0, 1])")

    for target, info in zip(targets, infos):
        names = [DetectionClass(int(label)).name for label in target["labels"]]
        print(f"  sample {info.sample_id} ({info.vehicle_type}): boxes {target['boxes'].shape[0]} {names}")


if __name__ == "__main__":
    main()
