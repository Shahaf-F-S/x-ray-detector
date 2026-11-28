"""The dataset sample: multi-view scan images plus exact per-view boxes and labels.

Per view, the image is a float32 array of shape (channels, rows, columns):
  transmission views: 2 channels, attenuation A = -ln(I / I0) of the low- and high-energy layers;
  backscatter views:  1 channel, detected counts normalised to a thick water target at the reference line.
Boxes are (x_min, y_min, x_max, y_max) in pixel-edge coordinates of that view (x = column, y = row).
"""

from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.scene.labels import THREAT_CLASSES, DetectionClass, ObjectKind, ZoneKind

LOW_ENERGY, HIGH_ENERGY = 0, 1
"""Channel indices of transmission images."""
LIVE_SPLIT: Final = "live"
"""Split name of passages captured on a live lane (`realtime`): no ground truth, unknown vehicle options."""
MIN_VISIBILITY: Final = {Modality.TRANSMISSION: 0.03, Modality.BACKSCATTER: 0.15}
"""Below this visibility an object is 'difficult': excluded from training targets and from AP."""


ViewBoxes = tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32]]
"""Boxes in one view: (boxes (N, 4) in pixel-edge coordinates, labels (N,) as `DetectionClass` values, scores (N,)).
Labels and predictions are drawn with it, and the physics checks take the detected persons' boxes in it."""


@dataclass(frozen=True, slots=True)
class BoxAnnotation:
    box: tuple[float, float, float, float]
    visibility: float
    pixel_count: int
    difficult: bool


@dataclass(frozen=True)
class ObjectAnnotation:
    object_id: int
    label: DetectionClass
    kind: ObjectKind
    zone: ZoneKind | None
    asset_id: str
    center_m: tuple[float, float, float]
    """Bounding-box centre in the vehicle frame."""
    size_m: tuple[float, float, float]
    boxes: dict[ScanView, BoxAnnotation] = field(default_factory=dict)


@dataclass(frozen=True)
class ViewImage:
    view: ScanView
    data: NDArray[np.float32]
    column_origin_m: float
    """System-measured vehicle-frame x of column 0's centre."""
    column_pitch_m: float

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.data.shape)  # type: ignore[return-value]


@dataclass(frozen=True)
class ModelPrior:
    """What the identified vehicle model looks like in one view when empty, and where it is empty by design."""

    model_id: str
    reference: NDArray[np.float32]
    """(C, H, W) empty-vehicle reference attenuation, registered to the scan."""
    cavities: NDArray[np.bool_]
    """(H, W) projection of the model's normally empty volumes."""


@dataclass(frozen=True)
class SampleMetadata:
    sample_id: int
    seed: tuple[int, ...]
    split: str
    vehicle_model_id: str
    vehicle_type: str
    powertrain: str
    vehicle_length_m: float
    fuel_level: float
    false_floor: bool
    spare_wheel: bool
    speed_kmh: float
    speed_bias: float
    lateral_offset_m: float
    measured_lateral_offset_m: float
    """Lateral position as reported by the lane's position sensor (used for pixel -> vehicle mapping)."""
    kv_offsets: dict[str, float]
    license_plate: str = ""
    """Ground-truth registration number (simulation only; deployed systems read it with the plate reader)."""


@dataclass
class ScanSample:
    metadata: SampleMetadata
    views: dict[ScanView, ViewImage]
    objects: list[ObjectAnnotation]
    cameras: CameraCapture | None = None  # noqa: F821  (defined in xray_detector.cameras)
    priors: dict[ScanView, ModelPrior] | None = None
    """Model-aware network inputs per transmission view (when the identified model is known)."""

    def targets(self, view: ScanView, include_difficult: bool = False) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Boxes (N, 4) and class labels (N,) of one view, as used for training."""
        boxes, labels = [], []

        for obj in self.objects:
            annotation = obj.boxes.get(view)

            if annotation is None or (annotation.difficult and not include_difficult):
                continue

            boxes.append(annotation.box)
            labels.append(int(obj.label))

        return (np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(labels, dtype=np.int64))

    def count(self, label: DetectionClass) -> int:
        return sum(1 for o in self.objects if o.label == label)

    @property
    def threat_flags(self) -> dict[DetectionClass, bool]:
        """Image-level ground truth per threat class (any instance present, difficult or not)."""
        return {c: self.count(c) > 0 for c in sorted(THREAT_CLASSES)}

    @property
    def hidden_flag(self) -> bool:
        """Spec 1.3: 1 if a hidden person, weapon or explosive is present."""
        return any(self.threat_flags.values())
