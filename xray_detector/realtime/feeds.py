"""Live feeds: sources of lane events (`events.LaneEvent`), and the stop cameras.

A real lane connects its controller here: write a class with an `events()` method that yields the controller's
readings as lane events (the `LaneFeed` protocol), typically from the vendor's SDK or a network socket, and the
stop cameras with `OpenCvCameras`. Two feeds come with the package, for development and acceptance tests:
* `SimulatedLaneFeed`: passages simulated on the fly, delivered line by line as a lane controller would;
* `ReplayLaneFeed`: a stored dataset delivered the same way.
Both run the full live path (raw lines, calibration, speed integration, resampling), so what works on them works
on a real lane that delivers the same events.
"""

import importlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol

import numpy as np

from xray_detector.cameras.camera import CameraPosition
from xray_detector.data.sample import ObjectAnnotation, ScanSample
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.storage import SampleStore
from xray_detector.realtime.acquisition import LaneCalibration, resample_lines
from xray_detector.realtime.events import (
    BumperCrossed,
    CamerasCaptured,
    LaneEvent,
    LateralMeasured,
    LinesAcquired,
    PassageEnded,
    PassageStarted,
    SpeedMeasured,
)
from xray_detector.scanner.portal import PortalSpec
from xray_detector.units import MPS_PER_KMH

BLOCK_LINES: Final = 64
"""Lines per `LinesAcquired` block (a detector read-out frame)."""
RADAR_RATE_HZ: Final = 50.0
APPROACH_S: Final = 1.0
"""From the passage start (beams armed) to the front bumper at the first light curtain."""
CAMERA_DELAY_S: Final = 0.1
END_MARGIN_S: Final = 0.2
"""From the last line to the passage end (beams off)."""
PASSAGE_GAP_S: Final = 5.0
"""Between one passage's end and the next one's start."""


class LaneFeed(Protocol):
    """A source of lane events: everything the lane controller reports, in time order."""

    def events(self) -> Iterator[LaneEvent]: ...


def passage_events(
    sample: ScanSample,
    portal: PortalSpec,
    calibration: LaneCalibration | None = None,
    start_s: float = 0.0,
    block_lines: int = BLOCK_LINES,
) -> list[LaneEvent]:
    """The events a lane controller reports for a scanned passage: the vehicle drives through at the passage's
    speed, every view reads its image out line by line at its line rate as raw detector signal, a light curtain at
    the first beam plane sees both bumpers, the radar reports the speed, and the stop cameras deliver their frames."""
    calibration = calibration or LaneCalibration.ideal(portal)
    md = sample.metadata
    speed = md.speed_kmh * MPS_PER_KMH
    length = md.vehicle_length_m
    front_s = start_s + APPROACH_S
    events: list[LaneEvent] = [
        PassageStarted(start_s, passage_id=md.sample_id),
        LateralMeasured(start_s, offset_m=md.measured_lateral_offset_m),
        BumperCrossed(front_s, lane_x_m=0.0, front=True),
        BumperCrossed(front_s + length / speed, lane_x_m=0.0, front=False),
    ]

    if sample.cameras is not None:
        capture = sample.cameras
        events.append(
            CamerasCaptured(
                start_s + CAMERA_DELAY_S,
                frames={position: frame.image for position, frame in capture.frames.items()},
                stop_front_x_m=capture.measured_pose.front_x_m,
                stop_lateral_m=capture.measured_pose.lateral_offset_m,
                simulated=capture,
            )
        )

    last_s = front_s

    for view, image in sample.views.items():
        spec = portal.views[view]
        plane_s = front_s + portal.lane_positions.get(view, 0.0) / speed
        centers = image.column_origin_m + image.column_pitch_m * np.arange(image.data.shape[-1])
        first_s = plane_s + (length - centers[-1] - image.column_pitch_m) / speed
        stop_s = plane_s + (length - centers[0] + image.column_pitch_m) / speed
        times = np.arange(first_s, stop_s, 1.0 / spec.line_rate_hz)
        lines = resample_lines(image.data, x=centers, centers=length - speed * (times - plane_s))
        raw = calibration.views[view].raw(lines, modality=view.modality)
        last_s = max(last_s, float(times[-1]))

        for begin in range(0, len(times), block_lines):
            block = slice(begin, begin + block_lines)
            events.append(LinesAcquired(view, raw=raw[..., block], times_s=times[block]))

    radar = np.arange(start_s, last_s + END_MARGIN_S, 1.0 / RADAR_RATE_HZ)
    events += [SpeedMeasured(float(t), speed_mps=speed) for t in radar]
    events.append(PassageEnded(last_s + END_MARGIN_S))
    return sorted(events, key=lambda e: e.time_s)


@dataclass
class SimulatedLaneFeed:
    """Passages of a simulation configuration, simulated as the feed runs and delivered as lane events."""

    config: SimulationConfig
    count: int
    start: int = 0
    device: str | None = None
    calibration: LaneCalibration | None = None
    truth: dict[int, list[ObjectAnnotation]] = field(default_factory=dict)
    """The labelled objects of every passage delivered, by passage id (acceptance tests; a real lane has none)."""

    def events(self) -> Iterator[LaneEvent]:
        simulator = SampleSimulator(self.config, device=self.device)
        yield from _passages(
            (simulator.simulate(i) for i in range(self.start, self.start + self.count)),
            portal=self.config.portal,
            calibration=self.calibration,
            truth=self.truth,
        )


@dataclass
class ReplayLaneFeed:
    """A stored dataset's passages (all, or `ids`) delivered as lane events."""

    root: str | Path
    ids: Sequence[int] | None = None
    portal: PortalSpec | None = None
    calibration: LaneCalibration | None = None
    truth: dict[int, list[ObjectAnnotation]] = field(default_factory=dict)
    """The labelled objects of every passage delivered, by passage id."""

    def events(self) -> Iterator[LaneEvent]:
        store = SampleStore(self.root)
        ids = store.sample_ids() if self.ids is None else self.ids
        yield from _passages(
            (store.read(i) for i in ids),
            portal=self.portal or PortalSpec(),
            calibration=self.calibration,
            truth=self.truth,
        )


def _passages(
    samples: Iterator[ScanSample],
    portal: PortalSpec,
    calibration: LaneCalibration | None,
    truth: dict[int, list[ObjectAnnotation]],
) -> Iterator[LaneEvent]:
    """The events of passages one after another (their labelled objects go to `truth`)."""
    start_s = 0.0

    for sample in samples:
        truth[sample.metadata.sample_id] = sample.objects
        events = passage_events(sample, portal=portal, calibration=calibration, start_s=start_s)
        yield from events
        start_s = events[-1].time_s + PASSAGE_GAP_S


class OpenCvCameras:
    """The stop cameras read with OpenCV: USB device numbers, RTSP / HTTP stream URLs or video files
    (`pip install opencv-python`). `capture` grabs one frame from every camera when the vehicle stands at the stop
    line and gives the lane event."""

    def __init__(self, sources: Mapping[CameraPosition, int | str]) -> None:
        try:
            self._cv2 = importlib.import_module("cv2")

        except ImportError as error:
            raise ImportError("OpenCvCameras needs OpenCV: pip install opencv-python") from error

        self.captures = {position: self._cv2.VideoCapture(source) for position, source in sources.items()}
        closed = [p.value for p, c in self.captures.items() if not c.isOpened()]

        if closed:
            self.close()
            raise OSError(f"cannot open the cameras {closed}")

    def capture(self, time_s: float, stop_front_x_m: float, stop_lateral_m: float) -> CamerasCaptured:
        frames = {}

        for position, capture in self.captures.items():
            ok, frame = capture.read()

            if not ok:
                raise OSError(f"camera {position.value} returned no frame")

            frames[position] = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)

        return CamerasCaptured(time_s, frames=frames, stop_front_x_m=stop_front_x_m, stop_lateral_m=stop_lateral_m)

    def close(self) -> None:
        for capture in self.captures.values():
            capture.release()

    def __enter__(self) -> OpenCvCameras:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
