"""Demo: the training / evaluation API on a tiny on-the-fly dataset (minutes on a CPU).

For real training use the CLI on a generated dataset, e.g.
    python -m xray_detector generate --out data/top/train --split train --count 20000 --views transmission_top --no-cameras
    python -m xray_detector train --train data/top/train --val data/top/validation --view transmission_top

    python demos/demo_training.py --train-count 24 --epochs 2
"""

import argparse

from xray_detector.data.generation import SimulatedSamples
from xray_detector.data.simulation import SimulationConfig
from xray_detector.detection.datasets import ViewDetectionDataset
from xray_detector.detection.encoding import AugmentationSpec
from xray_detector.detection.evaluation import evaluate_results, predict_dataset
from xray_detector.detection.model import Architecture, DetectorConfig
from xray_detector.detection.training import Trainer, TrainingConfig, make_loader
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.catalog import AssetSplit

PREVIEW_SCALE = 2.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=24)
    parser.add_argument("--val-count", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--out", default="outputs/demo_training")
    args = parser.parse_args()

    view = ScanView.TRANSMISSION_TOP
    portal = PortalSpec().with_views(view).scaled(PREVIEW_SCALE)
    config = lambda split: SimulationConfig(split=split, portal=portal, cameras=None)  # noqa: E731
    train = ViewDetectionDataset(
        SimulatedSamples(config(AssetSplit.TRAIN), length=args.train_count, device="cpu"),
        view,
        augmentation=AugmentationSpec(),
    )
    validation = ViewDetectionDataset(
        SimulatedSamples(config(AssetSplit.VALIDATION), length=args.val_count, device="cpu"), view
    )
    training = TrainingConfig(
        epochs=args.epochs,
        batch_size=2,
        warmup_iterations=10,
        num_workers=2,
        log_every_iterations=5,
        output_dir=args.out,
        detector=DetectorConfig(architecture=Architecture.FASTER_RCNN_MOBILENET_V3_FPN, min_size=256, max_size=704),
    )
    trainer = Trainer(train, validation_set=validation, config=training)
    trainer.train()
    results, latency = predict_dataset(
        trainer.model, loader=make_loader(validation, batch_size=2, shuffle=False, num_workers=0), device=trainer.device
    )
    print(evaluate_results(results, latency).summary())
    print(f"checkpoints and history in {args.out} (a demo this small is not expected to detect anything yet)")


if __name__ == "__main__":
    main()
