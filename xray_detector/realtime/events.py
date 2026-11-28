"""What a lane controller reports during a passage: the events a live feed delivers, in time order.

    PassageStarted   the vehicle approaches and the beams arm: opens a passage
    CamerasCaptured  the stop cameras' frames and the measured stop pose (laser range finder)
    LateralMeasured  the vehicle's lateral position in the lane (laser scanner)
    BumperCrossed    a light curtain saw the front or the rear bumper cross it
    SpeedMeasured    the vehicle's speed (Doppler radar)
    LinesAcquired    a block of raw detector lines of one view, with the time of every line
    PassageEnded     the vehicle has left and the beams are off: closes the passage

Times are seconds on the lane controller's clock. Lane positions are metres along the lane from the first beam
plane (`PortalSpec.lane_positions` gives every view's plane). Raw lines are the detector's signal before
calibration, per channel and detector row: (channels, rows, lines), channels = (low, high energy) for transmission
views and one for backscatter views.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from xray_detector.cameras.camera import CameraCapture, CameraPosition
from xray_detector.scanner.geometry import ScanView


@dataclass(frozen=True)
class PassageStarted:
    time_s: float
    passage_id: int | None = None
    """The controller's passage number (the assembler numbers passages itself when None)."""


@dataclass(frozen=True)
class CamerasCaptured:
    time_s: float
    frames: Mapping[CameraPosition, NDArray[np.uint8]]
    """One frame per stop camera: (height, width) grey or (height, width, 3) colour images of any size."""
    stop_front_x_m: float
    """Front bumper relative to the stop line when the frames were taken (stop frame, `cameras.camera`)."""
    stop_lateral_m: float
    simulated: CameraCapture | None = None
    """Simulation only: the simulated capture with its ground truth, which the simulated plate reader, vehicle
    recognizer and person detector read. None on a real lane."""


@dataclass(frozen=True)
class LateralMeasured:
    time_s: float
    offset_m: float
    """Vehicle centre line relative to the lane centre line (positive to the vehicle's left)."""


@dataclass(frozen=True)
class BumperCrossed:
    time_s: float
    lane_x_m: float = 0.0
    """Lane position of the light curtain."""
    front: bool = True
    """Front bumper (True) or rear bumper (False)."""


@dataclass(frozen=True)
class SpeedMeasured:
    time_s: float
    speed_mps: float


@dataclass(frozen=True)
class LinesAcquired:
    view: ScanView
    raw: NDArray[np.float32]
    """(channels, rows, lines) raw detector signal."""
    times_s: NDArray[np.float64]
    """(lines,) read-out time of every line."""

    @property
    def time_s(self) -> float:
        return float(self.times_s[0])


@dataclass(frozen=True)
class PassageEnded:
    time_s: float


LaneEvent = (
    PassageStarted | CamerasCaptured | LateralMeasured | BumperCrossed | SpeedMeasured | LinesAcquired | PassageEnded
)
