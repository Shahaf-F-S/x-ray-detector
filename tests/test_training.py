"""Checkpointing and resumption of the training loop."""

import torch

from xray_detector.data.generation import SimulatedSamples
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.detection.datasets import ViewDetectionDataset
from xray_detector.detection.encoding import AugmentationSpec
from xray_detector.detection.model import Architecture, DetectorConfig
from xray_detector.detection.training import CHECKPOINT, EPOCH_WEIGHTS, Trainer, TrainingConfig, load_detector
from xray_detector.scanner.geometry import ScanView

VIEW = ScanView.TRANSMISSION_TOP
SMALL_DETECTOR = DetectorConfig(architecture=Architecture.FASTER_RCNN_MOBILENET_V3_FPN, min_size=128, max_size=320)


def _trainer(portal_spec, epochs: int, output_dir) -> Trainer:
    config = SimulationConfig(portal=portal_spec.with_views(VIEW), cameras=None)
    dataset = ViewDetectionDataset(
        SimulatedSamples(config, length=2, device="cpu"), VIEW, augmentation=AugmentationSpec()
    )
    training = TrainingConfig(
        epochs=epochs,
        batch_size=2,
        warmup_iterations=1,
        mixed_precision=False,
        num_workers=0,
        output_dir=str(output_dir),
        detector=SMALL_DETECTOR,
    )
    return Trainer(dataset, validation_set=None, config=training, device=torch.device("cpu"))


def test_augmentation_changes_between_epochs_and_repeats_within_one(preview_portal_spec, cpu):
    config = SimulationConfig(portal=preview_portal_spec.with_views(VIEW), cameras=None)
    samples = [SampleSimulator(config, device=cpu).simulate(1)]
    dataset = ViewDetectionDataset(samples, VIEW, augmentation=AugmentationSpec())
    images = {}

    for epoch in (1, 1, 2):
        dataset.set_epoch(epoch)
        images.setdefault(epoch, []).append(dataset[0][0])

    assert torch.equal(images[1][0], images[1][1])
    assert not torch.equal(images[1][0], images[2][0])


def test_a_resumed_run_continues_after_the_last_saved_epoch(preview_portal_spec, tmp_path):
    first = _trainer(preview_portal_spec, epochs=1, output_dir=tmp_path)
    first.train()
    assert (tmp_path / CHECKPOINT).exists()

    resumed = _trainer(preview_portal_spec, epochs=2, output_dir=tmp_path)
    resumed._resume()
    restored = resumed.model.state_dict()
    assert all(torch.equal(restored[k], v) for k, v in first.model.state_dict().items())
    assert resumed.scheduler.last_epoch == first.scheduler.last_epoch

    trainer = _trainer(preview_portal_spec, epochs=2, output_dir=tmp_path)
    history = trainer.train(resume=True)
    assert [log.epoch for log in history] == [1, 2]
    assert trainer.train_set.epoch == 2  # Each epoch was augmented anew.
    assert torch.load(tmp_path / CHECKPOINT, weights_only=True)["epoch"] == 2


def test_the_weights_of_every_epoch_are_kept(preview_portal_spec, tmp_path):
    trainer = _trainer(preview_portal_spec, epochs=2, output_dir=tmp_path)
    trainer.train()
    final = trainer.model.state_dict()

    for epoch in (1, 2):
        assert (tmp_path / EPOCH_WEIGHTS.format(epoch=epoch)).exists()

    last_epoch = load_detector(tmp_path / EPOCH_WEIGHTS.format(epoch=2), config=SMALL_DETECTOR).state_dict()
    assert all(torch.equal(last_epoch[k], v) for k, v in final.items())
