"""Model-aware network inputs: how the identified vehicle model looks empty, and where it is empty by design.

The detector receives, next to the scan, the empty-vehicle reference of the identified model and the projection of
the model's normally empty volumes (door cavities, roof liner, bumpers, dashboard, under the seats, engine bay).
It learns from data which differences matter (a filled door, a lead cover) and which do not (a tow bar, the
stance of a loaded vehicle, residual misregistration, occupants), instead of relying on hand-set thresholds.

Training data and the lane compute the prior the same way, with nothing a deployment would not have: the stored
reference nearest to the lateral-position sensor reading (1 cm library), registered along and across the vehicle.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage

from xray_detector.data.sample import ModelPrior, ScanSample, ViewImage
from xray_detector.detection.empty_space import CavityGrid, EmptySpaceInspector
from xray_detector.detection.reference import ReferenceScans
from xray_detector.detection.registration import Registration
from xray_detector.scanner.geometry import ColumnGrid, FanGeometry, Modality, ScanView
from xray_detector.scanner.portal import PortalSpec

LIBRARY_STEP_M = 0.01
"""Lateral spacing of the stored reference library."""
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


class ModelPriorProvider:
    """Computes the model priors of a sample's transmission views."""

    def __init__(
        self,
        references: ReferenceScans,
        registration: Registration = Registration(),
        library_step_m: float = LIBRARY_STEP_M,
    ) -> None:
        self.references, self.registration, self.library_step_m = references, registration, library_step_m

    def attach(self, sample: ScanSample) -> ScanSample:
        """The sample with the priors of its true vehicle model (training data: identification is verified
        against the scan, so the true model is what the lane uses)."""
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


class ModelPriorSamples:
    """A sample source whose samples carry the priors of their true model (computed when indexed).

    Each process (e.g. every DataLoader worker) builds its own reference library lazily.
    """

    def __init__(self, source: Sequence[ScanSample], portal_spec: PortalSpec, device: str | None = None) -> None:
        self.source, self.portal_spec, self.device = source, portal_spec, device
        self._provider: ModelPriorProvider | None = None

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> ScanSample:
        if self._provider is None:
            references = ReferenceScans(self.portal_spec, torch.device(self.device) if self.device else None)
            self._provider = ModelPriorProvider(references)

        return self._provider.attach(self.source[index])

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_provider": None}
