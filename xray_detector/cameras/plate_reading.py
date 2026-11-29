"""License-plate reading (ALPR) from the plate camera at the stop line.

Two interchangeable readers implement the same protocol:
* FastAlprPlateReader      - an existing open-source ALPR (fast-alpr: YOLO plate detector + CCT OCR, ONNX);
* SimulatedPlateReader     - a sensor model for synthetic frames, driven by the plate's exact visibility.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from fast_alpr import ALPR

from xray_detector.cameras.camera import CameraCapture, CameraPosition
from xray_detector.scene.assets.plates import PLATE_LETTERS

Box = tuple[float, float, float, float]
DIGITS = "0123456789"


@dataclass(frozen=True, slots=True)
class PlateReading:
    text: str | None
    """Registration number, None if no plate could be read."""
    confidence: float
    box: Box | None
    camera: CameraPosition


class PlateReader(Protocol):
    camera: CameraPosition

    def read(self, capture: CameraCapture) -> PlateReading: ...


@dataclass(frozen=True, slots=True)
class SimulatedPlateReaderSpec:
    """Operating characteristics of a modern ALPR on a dedicated, NIR-illuminated plate camera."""

    min_plate_pixels: int = 1500
    """Visible plate area needed for OCR at the rendered resolution (about 130 px of plate width)."""
    read_probability: float = 0.98
    character_error_rate: float = 0.01
    confidence_range: tuple[float, float] = (0.85, 0.99)
    """Confidence of correct reads; reads with errors get lower confidence."""


class SimulatedPlateReader:
    def __init__(
        self,
        rng: np.random.Generator,
        spec: SimulatedPlateReaderSpec = SimulatedPlateReaderSpec(),
        camera: CameraPosition = CameraPosition.PLATE,
    ) -> None:
        self.rng, self.spec, self.camera = rng, spec, camera

    def read(self, capture: CameraCapture) -> PlateReading:
        frame = capture.frames.get(self.camera)
        plate = frame.plate if frame else None
        readable = plate is not None and plate.box is not None and plate.visible_pixels >= self.spec.min_plate_pixels

        if not readable or not capture.true_plate or self.rng.random() > self.spec.read_probability:
            return PlateReading(text=None, confidence=0.0, box=plate.box if plate else None, camera=self.camera)

        text = "".join(
            self._misread(c) if self.rng.random() < self.spec.character_error_rate else c for c in capture.true_plate
        )
        low, high = self.spec.confidence_range
        confidence = self.rng.uniform(low, high) if text == capture.true_plate else self.rng.uniform(0.4, low)
        return PlateReading(text=text, confidence=float(confidence), box=plate.box, camera=self.camera)

    def _misread(self, character: str) -> str:
        """Replace a character by another one of the same class (digit or letter)."""
        alphabet = DIGITS if character in DIGITS else PLATE_LETTERS if character in PLATE_LETTERS else character
        return alphabet[self.rng.integers(len(alphabet))]


class FastAlprPlateReader:
    """Existing ALPR model: `pip install "fast-alpr[onnx]"` (MIT). Its ONNX weights download on first use."""

    def __init__(
        self,
        detector_model: str = "yolo-v9-t-384-license-plate-end2end",
        ocr_model: str = "cct-xs-v2-global-model",
        camera: CameraPosition = CameraPosition.PLATE,
    ) -> None:
        from fast_alpr import ALPR

        # noinspection bad-argument-type
        self.alpr = ALPR(detector_model=detector_model, ocr_model=ocr_model)
        self.camera = camera

    def read(self, capture: CameraCapture) -> PlateReading:
        image = capture.frames[self.camera].image
        bgr = np.repeat(image[:, :, None], 3, axis=2) if image.ndim == 2 else image
        readings = [
            r for r in self.alpr.predict(np.ascontiguousarray(bgr))
            if r.ocr is not None and r.ocr.text
        ]

        if not readings:
            return PlateReading(text=None, confidence=0.0, box=None, camera=self.camera)

        best = max(readings, key=lambda r: float(np.mean(r.ocr.confidence)))
        b = best.detection.bounding_box
        return PlateReading(
            text=best.ocr.text,
            confidence=float(np.mean(best.ocr.confidence)),
            box=(float(b.x1), float(b.y1), float(b.x2), float(b.y2)),
            camera=self.camera,
        )
