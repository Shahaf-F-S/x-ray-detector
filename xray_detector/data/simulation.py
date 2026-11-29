"""End-to-end sample simulation: randomized scene -> portal scan -> stop cameras -> annotated sample."""

from dataclasses import dataclass, field
from typing import Final

import numpy as np
import torch

from xray_detector.cameras.camera import CameraRig, CameraRigSpec
from xray_detector.data.sample import (
    MIN_VISIBILITY,
    BoxAnnotation,
    ObjectAnnotation,
    SampleMetadata,
    ScanSample,
    ViewImage,
)
from xray_detector.scanner.portal import Portal, PortalScan, PortalSpec
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.objects import Scene
from xray_detector.scene.randomizer import RandomizationConfig, SceneRandomizer
from xray_detector.units import MPS_PER_KMH

SPLIT_SEED_CODES: Final = {AssetSplit.TRAIN: 0, AssetSplit.VALIDATION: 1, AssetSplit.TEST: 2}


@dataclass(frozen=True)
class SimulationConfig:
    split: AssetSplit = AssetSplit.TRAIN
    base_seed: int = 0
    portal: PortalSpec = field(default_factory=PortalSpec)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    cameras: CameraRigSpec | None = field(default_factory=CameraRigSpec)
    """None disables the stop-line cameras (faster when only scans are needed)."""
    lateral_sensor_sigma_m: float = 0.01
    """Accuracy of the portal's lateral position sensor (laser scanner)."""


class SampleSimulator:
    """Deterministic: sample `i` of a configuration is always the same sample."""

    def __init__(self, config: SimulationConfig | None = None, device: torch.device | None = None) -> None:
        self.config = config or SimulationConfig()
        self.randomizer = SceneRandomizer.for_split(self.config.split, self.config.randomization)
        self.portal = Portal(self.config.portal, device)
        self.rig = CameraRig(self.config.cameras, self.portal.device) if self.config.cameras else None

    def rng_for(self, sample_id: int) -> np.random.Generator:
        return np.random.default_rng(self.seed_of(sample_id))

    def seed_of(self, sample_id: int) -> tuple[int, int, int]:
        return self.config.base_seed, SPLIT_SEED_CODES[self.config.split], sample_id

    def simulate(self, sample_id: int) -> ScanSample:
        rng = self.rng_for(sample_id)
        return self.simulate_scene(self.randomizer.sample(rng), rng=rng, sample_id=sample_id)

    def simulate_scene(self, scene: Scene, rng: np.random.Generator, sample_id: int = 0) -> ScanSample:
        scan = self.portal.scan(scene, rng)
        cameras = self.rig.capture(scene, rng) if self.rig else None
        metadata = self._metadata(scene, scan=scan, rng=rng, sample_id=sample_id)
        views = {
            view: ViewImage(view=view, data=v.image, column_origin_m=v.grid.x_origin_m, column_pitch_m=v.grid.pitch_m)
            for view, v in scan.views.items()
        }
        return ScanSample(metadata=metadata, views=views, objects=self._annotations(scene, scan), cameras=cameras)

    def _metadata(self, scene: Scene, scan: PortalScan, rng: np.random.Generator, sample_id: int) -> SampleMetadata:
        model, options, motion = scene.vehicle.model, scene.vehicle.options, scan.state.motion
        return SampleMetadata(
            sample_id=sample_id,
            seed=self.seed_of(sample_id),
            split=self.config.split.value,
            vehicle_model_id=model.model_id,
            vehicle_type=model.vehicle_type.value,
            powertrain=model.powertrain.value,
            vehicle_length_m=model.length,
            fuel_level=options.fuel_level,
            false_floor=options.false_floor,
            spare_wheel=options.spare_wheel,
            speed_kmh=motion.mean_speed_mps / MPS_PER_KMH,
            speed_bias=motion.speed_bias,
            lateral_offset_m=motion.lateral_offset_m,
            measured_lateral_offset_m=motion.lateral_offset_m
            + float(rng.normal(0, self.config.lateral_sensor_sigma_m)),
            kv_offsets={view.value: state.kv_offset for view, state in scan.state.tubes.items()},
            license_plate=scene.license_plate,
        )

    @staticmethod
    def _annotations(scene: Scene, scan: PortalScan) -> list[ObjectAnnotation]:
        annotations = []

        for index, obj in scene.labeled():
            boxes = {}

            for view, view_scan in scan.views.items():
                footprint = view_scan.footprints.get(index)

                if footprint is not None:
                    difficult = footprint.visibility < MIN_VISIBILITY[view.modality]
                    boxes[view] = BoxAnnotation(
                        box=footprint.box,
                        visibility=footprint.visibility,
                        pixel_count=footprint.pixel_count,
                        difficult=difficult,
                    )

            bounds = obj.bounds
            # noinspection bad-argument-type
            annotations.append(
                ObjectAnnotation(
                    object_id=index,
                    label=obj.label,
                    kind=obj.kind,
                    zone=obj.zone,
                    asset_id=obj.asset_id,
                    center_m=tuple(float(v) for v in bounds.center),
                    size_m=tuple(float(v) for v in bounds.size),
                    boxes=boxes,
                )
            )

        return annotations
