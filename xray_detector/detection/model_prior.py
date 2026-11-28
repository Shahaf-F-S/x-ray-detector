"""Model-aware network inputs: how the identified vehicle model looks empty, and where it is empty by design.

The detector receives, next to the scan, the empty-vehicle reference of the identified model and the projection of
the model's normally empty volumes (door cavities, roof liner, bumpers, dashboard, under the seats, engine bay).
It learns from data which differences matter (a filled door, a lead cover) and which do not (a tow bar, the
stance of a loaded vehicle, residual misregistration, occupants), instead of relying on hand-set thresholds.

Training data and the lane compute the prior the same way, with nothing a deployment would not have: the stored
reference nearest to the lateral-position sensor reading (1 cm library), registered along and across the vehicle.
"""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from xray_detector.data.sample import ModelPrior, ScanSample, ViewImage
from xray_detector.data.storage import SampleSource
from xray_detector.detection.empty_space import CavityGrid, EmptySpaceInspector
from xray_detector.detection.reference import ReferenceScans
from xray_detector.detection.registration import Registration
from xray_detector.scanner.geometry import ColumnGrid, FanGeometry, Modality, ScanView

LIBRARY_STEP_M = 0.01
"""Lateral spacing of the stored reference library."""
UNRECOGNIZED_STREAM = 0x554E52
"""Random stream that decides which passages count as unrecognized (independent of the scene's draws)."""
CAVITY_VOXEL_M = 0.01
CAVITY_CLOSING_PX = 2
"""Closing of the projected cavity mask (voxel projections leave pinholes between neighbouring rays)."""


def cavity_mask(model_id: str, image: ViewImage, fan: FanGeometry, lateral_offset_m: float) -> NDArray[np.bool_]:
    """Pixels of a view whose rays pass through one of the model's normally empty volumes."""
    mask = np.zeros(image.shape[1:], dtype=bool)
    columns = ColumnGrid(x_origin_m=image.column_origin_m, pitch_m=image.column_pitch_m, n_columns=image.shape[2])

    for zone in EmptySpaceInspector.cavities(model_id):
        grid = CavityGrid.of(zone, step_m=CAVITY_VOXEL_M)
        rows = fan.rows_through(grid.points_yz + np.array([lateral_offset_m, 0.0]))
        cols = np.rint(columns.column_of(grid.x_m)).astype(np.int64)
        rows, cols = rows[rows >= 0], cols[(cols >= 0) & (cols < image.shape[2])]
        mask[np.ix_(rows, cols)] = True

    return ndimage.binary_closing(mask, iterations=CAVITY_CLOSING_PX) | mask


def recognized(sample_id: int, unrecognized_share: float, seed: int = 0) -> bool:
    """Whether the lane recognises the vehicle model of a passage when `unrecognized_share` of the vehicles are
    not recognized (a model missing from the library, or not verified against the scan). Deterministic per
    passage and seed, and a larger share only adds passages to the unrecognized ones."""

    if unrecognized_share <= 0.0:
        return True

    if unrecognized_share >= 1.0:
        return False

    return bool(np.random.default_rng((seed, UNRECOGNIZED_STREAM, sample_id)).random() >= unrecognized_share)


class ModelPriorProvider:
    """Computes the model priors of a sample's transmission views."""

    def __init__(
        self,
        references: ReferenceScans,
        registration: Registration = Registration(),
        library_step_m: float = LIBRARY_STEP_M,
        unrecognized_share: float = 0.0,
        seed: int = 0,
    ) -> None:
        """`unrecognized_share` of the passages (chosen by `recognized` with `seed`) get no prior from `attach`,
        as for vehicles the lane does not recognise."""
        self.references, self.registration, self.library_step_m = references, registration, library_step_m
        self.unrecognized_share, self.seed = unrecognized_share, seed

    def attach(self, sample: ScanSample) -> ScanSample:
        """The sample with the priors of its true vehicle model (identification is verified against the scan,
        so the true model is what the lane uses), or without priors when the passage counts as unrecognized."""

        if not recognized(sample.metadata.sample_id, unrecognized_share=self.unrecognized_share, seed=self.seed):
            return replace(sample, priors=None)

        return replace(sample, priors=self.priors(sample, model_id=sample.metadata.vehicle_model_id))

    def priors(self, sample: ScanSample, model_id: str) -> dict[ScanView, ModelPrior]:
        offset = round(sample.metadata.measured_lateral_offset_m / self.library_step_m) * self.library_step_m
        return {
            view: self.prior(sample.views[view], model_id=model_id, lateral_offset_m=offset)
            for view in sample.views
            if view.modality == Modality.TRANSMISSION and view in self.references.portal_spec.views
        }

    def prior(self, image: ViewImage, model_id: str, lateral_offset_m: float) -> ModelPrior:
        reference = self.references.image(model_id, view=image.view, lateral_offset_m=lateral_offset_m)
        fan = self.references.portal_spec.views[image.view].fan
        return ModelPrior(
            model_id=model_id,
            reference=self.registration.registered(reference, image.data).astype(np.float32),
            cavities=cavity_mask(model_id, image=image, fan=fan, lateral_offset_m=lateral_offset_m),
        )


class UnrecognizedSamples:
    """A sample source in which a share of the vehicles is not recognized: those passages lose their model prior,
    as on a lane that cannot identify every vehicle (`recognized` picks them)."""

    def __init__(self, source: SampleSource, unrecognized_share: float, seed: int = 0) -> None:
        self.source, self.unrecognized_share, self.seed = source, unrecognized_share, seed

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> ScanSample:
        sample = self.source[index]

        if recognized(sample.metadata.sample_id, unrecognized_share=self.unrecognized_share, seed=self.seed):
            return sample

        return replace(sample, priors=None)
