"""Shared view-simulation types: the scene on a device, per-object footprints and view results."""

from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from xray_detector.physics.materials import Material
from xray_detector.scanner.geometry import ColumnGrid, ScanView
from xray_detector.scanner.tracing import SolidTensors
from xray_detector.scene.objects import Scene

MIN_FOOTPRINT_CHORD_M = 1e-3
"""An object occupies a pixel when its chord along the pixel's ray exceeds this length."""
MIN_FOOTPRINT_PIXELS = 4


@dataclass
class DeviceScene:
    """A scene's solids on the compute device plus the indices of labeled objects."""

    solids: SolidTensors
    labeled_objects: list[int]
    vehicle_length_m: float

    @classmethod
    def from_scene(cls, scene: Scene, device: torch.device) -> DeviceScene:
        solids, owners = scene.flattened()
        return cls(
            solids=SolidTensors.from_solids(solids, owners=owners, device=device),
            labeled_objects=[i for i, _ in scene.labeled()],
            vehicle_length_m=float(scene.vehicle.model.length),
        )

    def material_weights(self) -> torch.Tensor:
        """(S, M): +1 for a solid's material, -1 for the material it displaces (air column zeroed)."""
        n_materials = len(Material)
        eye = torch.eye(n_materials, device=self.solids.device)
        weights = eye[self.solids.material] - eye[self.solids.displaced]
        weights[:, Material.AIR] = 0.0
        return weights

    def object_weights(self, per_solid_value: torch.Tensor | None = None) -> torch.Tensor:
        """(S, n_labeled): per-solid value (default 1) in the column of its labeled owner."""
        owner = self.solids.owner
        columns = (
            torch.stack([owner == i for i in self.labeled_objects], dim=1).float()
            if self.labeled_objects
            else torch.zeros((len(self.solids), 0), device=owner.device)
        )
        return columns if per_solid_value is None else columns * per_solid_value[:, None]


@dataclass(frozen=True, slots=True)
class ObjectFootprint:
    """Where one labeled object appears in one view."""

    box: tuple[float, float, float, float]
    """(x_min, y_min, x_max, y_max) in pixel-edge coordinates; x = column, y = row."""
    pixel_count: int
    visibility: float
    """Transmission: object's share of the attenuation inside its footprint. Backscatter: fraction of the
    object's geometric footprint reachable by the beam (round-trip optical depth below the limit)."""


@dataclass
class ViewScan:
    """One simulated view: image, column geometry and footprints of labeled objects."""

    view: ScanView
    image: NDArray[np.float32]
    """(channels, rows, columns)."""
    grid: ColumnGrid
    footprints: dict[int, ObjectFootprint] = field(default_factory=dict)


def footprint_box(mask: NDArray[np.bool_]) -> tuple[float, float, float, float] | None:
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))

    if len(rows) == 0:
        return None

    return float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)


def extract_footprints(
    object_ids: list[int], masks: NDArray[np.bool_], visibility: NDArray[np.float64]
) -> dict[int, ObjectFootprint]:
    """Boxes from per-object pixel masks (n_obj, rows, cols); objects below MIN_FOOTPRINT_PIXELS are dropped."""
    footprints = {}

    for column, object_id in enumerate(object_ids):
        count = int(masks[column].sum())
        box = footprint_box(masks[column])

        if box is not None and count >= MIN_FOOTPRINT_PIXELS:
            footprints[object_id] = ObjectFootprint(box=box, pixel_count=count, visibility=float(visibility[column]))

    return footprints
