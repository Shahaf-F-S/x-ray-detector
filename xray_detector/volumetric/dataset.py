"""Multi-view samples for the 3-D detector, with augmentation that keeps every view consistent.

Each item holds all views of a passage (encoded images), the projection of the canonical voxel grid into each
view, and the labelled objects as boxes in grid coordinates. Augmentation is drawn from (seed, epoch, index):
every epoch shows a new variant of every sample (one sample, many inputs), and an epoch is reproducible.

- Geometry (all views at once): the grid samples the vehicle slightly rotated, scaled and shifted
  (`GridTransform`); the labels move with it, so the views stay consistent with each other and the labels.
- Signal (per view): gain drift, a change of the low- to high-energy response, detector blur, noise and
  dead rows, all within what a real scanner shows.
- Model prior: withheld at random (vehicles the lane could not identify).
- Lane errors (off by default): the views projected with an erroneous lateral position or speed, the prior
  misregistered along the vehicle, and lost detector read-outs. They come from their own random stream, so
  turning them on leaves every other draw of an epoch unchanged.
"""

from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

from xray_detector.data.sample import LOW_ENERGY, ScanSample
from xray_detector.data.storage import SampleSource
from xray_detector.detection.encoding import EncodingSpec, encode_view
from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.labels import DetectionClass
from xray_detector.volumetric.geometry import GridTransform, ViewProjection, VolumeSpec

VIEWS: Final = (
    ScanView.TRANSMISSION_TOP,
    ScanView.TRANSMISSION_SIDE,
    ScanView.BACKSCATTER_LEFT,
    ScanView.BACKSCATTER_RIGHT,
    ScanView.BACKSCATTER_TOP,
)
"""Every view of the reference portal, in the order the model receives them."""
CLASSES: Final = tuple(DetectionClass)
"""Detected classes; heat-map channel k is CLASSES[k]."""
LANE_ERROR_STREAM: Final = 7
"""Random stream of the lane-error modes, apart from the others so turning them on changes no other draw."""
DROPPED_LINE_WIDTH_MAX: Final = 4
"""Widest lost read-out, in columns."""
TRANSMISSION_CHANNELS: Final = 5
"""High and low energy, material proxy, residual against the reference, normally empty volumes."""
BACKSCATTER_CHANNELS: Final = 1


@dataclass(frozen=True)
class VolumeAugmentation:
    rotation_deg: tuple[float, float, float] = (2.0, 1.0, 1.0)
    """Largest yaw, pitch and roll of the vehicle in the grid."""
    scale: float = 0.03
    shift_m: tuple[float, float, float] = (0.25, 0.06, 0.04)
    gain_sigma: float = 0.025
    """Relative gain drift per view."""
    spectral_sigma: float = 0.015
    """Relative change of the low-energy response against the high-energy one (material colour)."""
    blur_max_px: float = 0.7
    noise_max: float = 0.03
    """Largest added noise sigma (attenuation units; backscatter: relative to the signal range)."""
    dead_rows_max: int = 2
    prior_dropout: float = 0.1
    """Share of passages shown as unrecognized vehicles (model prior withheld), redrawn every epoch, so the
    detector also works when the lane cannot identify the vehicle."""
    lateral_error_sigma_m: float = 0.0
    """1-sigma error of the lateral position the views are projected with (the lane's lateral sensor; a laser
    scanner is accurate to about 0.01 m): every view is sampled slightly beside where the vehicle was."""
    speed_error_sigma: float = 0.0
    """Relative 1-sigma error of the speed the image columns were placed with (radar bias, about 0.005): the
    images are stretched along the vehicle against the geometry, about the front of the window."""
    prior_shift_max_px: int = 0
    """Largest misregistration of the model prior along the vehicle, in columns (registration residual; 2
    columns are 10 mm in a transmission view)."""
    dropped_lines_max: int = 0
    """Largest number of lost detector read-outs per view; each repeats the last good column over 1 to
    DROPPED_LINE_WIDTH_MAX columns."""

    @property
    def lane_errors(self) -> bool:
        """Whether any lane-error mode is on."""
        return bool(
            self.lateral_error_sigma_m or self.speed_error_sigma or self.prior_shift_max_px or self.dropped_lines_max
        )


@dataclass(frozen=True)
class LaneErrors:
    """The lane errors of one passage in one epoch."""

    lateral_m: float
    stretch: float
    """Relative error of the column pitch."""
    prior_shift_px: int
    rng: np.random.Generator
    """Draws the lost read-outs of every view."""


@dataclass
class VolumeItem:
    images: dict[ScanView, torch.Tensor]
    grids: torch.Tensor
    """(views, nx, ny, nz, 2) grid_sample coordinates of every voxel in every view."""
    centers: torch.Tensor
    """(objects, 3) box centres in voxel units of the canonical grid."""
    sizes: torch.Tensor
    """(objects, 3) box sizes in metres."""
    labels: torch.Tensor
    """(objects,) indices into CLASSES."""
    info: dict[str, Any]


class VolumeDataset(Dataset):
    def __init__(
        self,
        source: SampleSource,
        portal: PortalSpec = PortalSpec(),
        volume: VolumeSpec = VolumeSpec(),
        augmentation: VolumeAugmentation | None = None,
        encoding: EncodingSpec = EncodingSpec(model_prior=True),
        seed: int = 0,
    ) -> None:
        self.source, self.portal, self.volume = source, portal, volume
        self.augmentation, self.encoding, self.seed = augmentation, encoding, seed
        self.epoch = 0
        self.center = 0.5 * (np.asarray(volume.minimum_m) + np.asarray(volume.maximum_m))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> VolumeItem:
        sample = self.source[index]
        rng = np.random.default_rng([self.seed, self.epoch, index]) if self.augmentation else None
        transform = GridTransform() if rng is None else self._random_transform(rng)
        points = transform.sample_points(self.volume.centers, center=self.center)
        drop_prior = rng is not None and rng.random() < self.augmentation.prior_dropout
        errors = self._lane_errors(index) if rng is not None and self.augmentation.lane_errors else None
        images, grids = {}, []

        for view in VIEWS:
            images[view] = self._image(sample, view=view, rng=rng, drop_prior=drop_prior, errors=errors)
            projection = self._projection(sample, view=view, errors=errors)
            grids.append(projection.normalised(points).reshape(*self.volume.shape, 2))

        centers, sizes, labels = self._targets(sample, transform=transform)
        return VolumeItem(
            images=images,
            grids=torch.from_numpy(np.stack(grids)),
            centers=torch.from_numpy(centers),
            sizes=torch.from_numpy(sizes),
            labels=torch.from_numpy(labels),
            info=_info(sample),
        )

    def _random_transform(self, rng: np.random.Generator) -> GridTransform:
        a = self.augmentation
        return GridTransform.random(rng, rotation_deg=a.rotation_deg, scale=a.scale, shift_m=a.shift_m)

    def _lane_errors(self, index: int) -> LaneErrors:
        a = self.augmentation
        rng = np.random.default_rng([self.seed, self.epoch, index, LANE_ERROR_STREAM])
        lateral = float(rng.normal(0.0, a.lateral_error_sigma_m)) if a.lateral_error_sigma_m else 0.0
        stretch = float(rng.normal(0.0, a.speed_error_sigma)) if a.speed_error_sigma else 0.0
        shift = int(rng.integers(-a.prior_shift_max_px, a.prior_shift_max_px + 1)) if a.prior_shift_max_px else 0
        return LaneErrors(lateral_m=lateral, stretch=stretch, prior_shift_px=shift, rng=rng)

    def _projection(self, sample: ScanSample, view: ScanView, errors: LaneErrors | None = None) -> ViewProjection:
        image = sample.views[view]
        origin, pitch = image.column_origin_m, image.column_pitch_m
        lateral = sample.metadata.measured_lateral_offset_m

        if errors is not None:
            front = origin + pitch * (image.data.shape[-1] - 1)
            pitch = pitch * (1.0 + errors.stretch)
            origin, lateral = front - pitch * (image.data.shape[-1] - 1), lateral + errors.lateral_m

        return ViewProjection(
            fan=self.portal.views[view].fan,
            column_origin_m=origin,
            column_pitch_m=pitch,
            shape=image.data.shape[1:],
            lateral_offset_m=lateral,
        )

    def _image(
        self,
        sample: ScanSample,
        view: ScanView,
        rng: np.random.Generator | None,
        drop_prior: bool,
        errors: LaneErrors | None = None,
    ) -> torch.Tensor:
        data = sample.views[view].data

        if rng is not None:
            data = self._augmented_signal(data, view=view, rng=rng)

        if errors is not None and self.augmentation.dropped_lines_max:
            data = dropped_lines(data, rng=errors.rng, count_max=self.augmentation.dropped_lines_max)

        if view.modality != Modality.TRANSMISSION:
            return torch.from_numpy(np.clip(data[:1] / self.encoding.backscatter_max, 0.0, 1.0).astype(np.float32))

        prior = None if drop_prior or not sample.priors else sample.priors.get(view)

        if prior is not None and errors is not None and errors.prior_shift_px:
            prior = replace(
                prior,
                reference=shifted_columns(prior.reference, shift=errors.prior_shift_px),
                cavities=shifted_columns(prior.cavities, shift=errors.prior_shift_px),
            )

        return encode_view(data, view=view, spec=self.encoding, prior=prior)

    def _augmented_signal(self, data: NDArray, view: ScanView, rng: np.random.Generator) -> NDArray:
        a = self.augmentation
        data = data * (1.0 + rng.normal(0.0, a.gain_sigma))

        if view.modality == Modality.TRANSMISSION:
            data = data.copy()
            data[LOW_ENERGY] *= 1.0 + rng.normal(0.0, a.spectral_sigma)

        blur = rng.uniform(0.0, a.blur_max_px)
        data = gaussian_filter(data, sigma=(0.0, blur, blur)) if blur > 0.05 else data
        data = data + rng.normal(0.0, rng.uniform(0.0, a.noise_max), data.shape)

        for row in rng.integers(0, data.shape[1], rng.integers(0, a.dead_rows_max + 1)):
            data[:, row, :] = data.max() if view.modality == Modality.TRANSMISSION else 0.0

        return data.astype(np.float32)

    def _targets(self, sample: ScanSample, transform: GridTransform) -> tuple[NDArray, NDArray, NDArray]:
        centers, sizes, labels = [], [], []
        shape = np.asarray(self.volume.shape)

        for obj in sample.objects:
            voxel = self.volume.to_voxels(transform.canonical(np.asarray([obj.center_m]), center=self.center))[0]

            if np.all(voxel >= 0) and np.all(voxel < shape):
                centers.append(voxel)
                sizes.append(np.asarray(obj.size_m) / transform.scale)
                labels.append(int(obj.label))

        return (
            np.asarray(centers, np.float32).reshape(-1, 3),
            np.asarray(sizes, np.float32).reshape(-1, 3),
            np.asarray(labels, np.int64),
        )


def shifted_columns(array: NDArray, shift: int) -> NDArray:
    """`array` moved `shift` columns along its last axis (towards the front when positive), the edge column
    repeated into the gap."""

    if shift == 0:
        return array

    out = np.empty_like(array)

    if shift > 0:
        out[..., shift:], out[..., :shift] = array[..., :-shift], array[..., :1]

    else:
        out[..., :shift], out[..., shift:] = array[..., -shift:], array[..., -1:]

    return out


def dropped_lines(data: NDArray, rng: np.random.Generator, count_max: int) -> NDArray:
    """Up to `count_max` lost read-outs: each repeats the last good column over 1 to DROPPED_LINE_WIDTH_MAX
    columns, as a line-scan system does when a read-out is lost."""
    data = data.copy()
    columns = data.shape[-1]

    for _ in range(int(rng.integers(0, count_max + 1))):
        width = int(rng.integers(1, DROPPED_LINE_WIDTH_MAX + 1))
        start = int(rng.integers(1, columns - width))
        data[..., start : start + width] = data[..., start - 1 : start]

    return data


def _info(sample: ScanSample) -> dict[str, Any]:
    md = sample.metadata
    return {
        "sample_id": md.sample_id,
        "vehicle_type": md.vehicle_type,
        "model_id": md.vehicle_model_id,
        "classes": sorted({int(o.label) for o in sample.objects}),
    }


@dataclass
class VolumeBatch:
    images: dict[ScanView, torch.Tensor]
    grids: torch.Tensor
    centers: list[torch.Tensor]
    sizes: list[torch.Tensor]
    labels: list[torch.Tensor]
    info: list[dict[str, Any]]

    def to(self, device: torch.device) -> VolumeBatch:
        return VolumeBatch(
            images={v: t.to(device, non_blocking=True) for v, t in self.images.items()},
            grids=self.grids.to(device, non_blocking=True),
            centers=[c.to(device) for c in self.centers],
            sizes=[s.to(device) for s in self.sizes],
            labels=[label.to(device) for label in self.labels],
            info=self.info,
        )


def volume_collate(items: list[VolumeItem]) -> VolumeBatch:
    return VolumeBatch(
        images={v: torch.stack([i.images[v] for i in items]) for v in items[0].images},
        grids=torch.stack([i.grids for i in items]),
        centers=[i.centers for i in items],
        sizes=[i.sizes for i in items],
        labels=[i.labels for i in items],
        info=[i.info for i in items],
    )
