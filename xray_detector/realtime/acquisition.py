"""From a live feed's events to the passage sample the detectors take.

`PassageAssembler` collects one passage's events and, when it ends, makes the sample exactly as the simulator
does, so a model trained on simulated data sees live data in the same form:
* **Calibration:** raw lines become attenuation A = -ln((I - dark) / (flat - dark)) per energy layer
  (transmission) or counts relative to a thick water target (backscatter), with the lane's `LaneCalibration`.
* **Positions:** the radar speed, integrated from the front bumper's crossing of a light curtain, gives the
  vehicle-frame position of every line in every view (each view has its own beam plane along the lane).
* **Resampling:** lines are resampled onto the view's fixed output grid (`scanner.portal.output_grid`: 5 or 10 mm
  columns over a 6.4 m window ending 0.25 m in front of the front bumper); columns the scan did not reach are air.
* **Checks:** every view of the portal must be present, with the specification's channels and detector rows.
* **Cameras:** frames become grey images at the rig's resolution, with the measured stop pose.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.cameras.camera import CameraCapture, CameraFrame, CameraRigSpec, StopPose
from xray_detector.data.sample import LIVE_SPLIT, SampleMetadata, ScanSample, ViewImage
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
from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.scanner.portal import PortalSpec, output_grid
from xray_detector.units import MPS_PER_KMH

CHANNELS: Final = {Modality.TRANSMISSION: 2, Modality.BACKSCATTER: 1}
MIN_TRANSMISSION: Final = 1e-6
"""Smallest transmitted fraction kept (A at most 13.8): fully absorbed pixels stay finite."""
MIN_STEP_M: Final = 1e-6
"""Smallest distance between neighbouring lines in the resampling (a vehicle that stops in the beam)."""
OPEN_BEAM_SIGNAL: Final = 60000.0
"""Open-beam signal of `LaneCalibration.ideal` (a 16-bit detector near full scale)."""
LUMINANCE: Final = np.array([0.299, 0.587, 0.114])
"""ITU-R BT.601 weights of colour frames turned grey."""
GREY_MAX: Final = 255


class AssemblyError(ValueError):
    """A passage's events do not make a complete scan that matches the portal specification."""


@dataclass(frozen=True)
class ViewCalibration:
    """One view's detector calibration, per channel and row (C, H): the dark signal (beam off) and the flat-field
    signal (transmission: beam on, nothing in the lane; backscatter: a thick water target at the reference line)."""

    dark: NDArray[np.float32]
    flat: NDArray[np.float32]

    def signal(self, raw: NDArray, modality: Modality) -> NDArray[np.float32]:
        """Calibrated (C, H, N) image data of raw (C, H, N) lines."""
        net = np.asarray(raw, dtype=np.float64) - self.dark[..., None]
        scale = np.maximum(self.flat - self.dark, MIN_TRANSMISSION)[..., None]

        if modality == Modality.TRANSMISSION:
            return (-np.log(np.clip(net / scale, MIN_TRANSMISSION, None))).astype(np.float32)

        return (net / scale).astype(np.float32)

    def raw(self, data: NDArray, modality: Modality) -> NDArray[np.float32]:
        """Inverse of `signal`: the raw lines that calibrate to `data` (simulated feeds use it)."""
        scale = (self.flat - self.dark)[..., None]
        fraction = np.exp(-np.asarray(data, dtype=np.float64)) if modality == Modality.TRANSMISSION else data
        return (self.dark[..., None] + scale * fraction).astype(np.float32)


@dataclass(frozen=True)
class LaneCalibration:
    """Detector calibration of every view (taken daily at a real lane: beam off, open beam, water target)."""

    views: dict[ScanView, ViewCalibration]

    @classmethod
    def ideal(cls, portal: PortalSpec, flat_signal: float = OPEN_BEAM_SIGNAL) -> LaneCalibration:
        """No dark signal and a uniform flat-field signal (simulated feeds, or a detector that calibrates itself)."""
        views = {}

        for view, spec in portal.views.items():
            shape = (CHANNELS[view.modality], spec.fan.n_samples)
            views[view] = ViewCalibration(np.zeros(shape, np.float32), flat=np.full(shape, flat_signal, np.float32))

        return cls(views)

    @classmethod
    def load(cls, path: str | Path) -> LaneCalibration:
        """A calibration saved by `save` (an .npz file with dark/<view> and flat/<view> arrays)."""

        with np.load(path) as arrays:
            names = {key.split("/", 1)[1] for key in arrays.files}
            return cls(
                {ScanView(n): ViewCalibration(arrays[f"dark/{n}"], flat=arrays[f"flat/{n}"]) for n in sorted(names)}
            )

    def save(self, path: str | Path) -> None:
        arrays = {}

        for view, c in self.views.items():
            arrays[f"dark/{view.value}"], arrays[f"flat/{view.value}"] = c.dark, c.flat

        np.savez(path, **arrays)


@dataclass
class _Passage:
    """Events of the passage being acquired."""

    passage_id: int
    started_s: float
    crossings: list[BumperCrossed] = field(default_factory=list)
    speeds: list[SpeedMeasured] = field(default_factory=list)
    lateral_m: float | None = None
    cameras: CamerasCaptured | None = None
    lines: dict[ScanView, list[LinesAcquired]] = field(default_factory=dict)


class PassageAssembler:
    """Turns a live feed's events into passage samples (`handle` returns one when a passage ends)."""

    def __init__(
        self,
        portal: PortalSpec | None = None,
        calibration: LaneCalibration | None = None,
        rig: CameraRigSpec | None = None,
        first_id: int = 0,
    ) -> None:
        self.portal = portal or PortalSpec()
        self.calibration = calibration or LaneCalibration.ideal(self.portal)
        self.rig = rig or CameraRigSpec()
        self.next_id = first_id
        self._passage: _Passage | None = None
        missing = [v.value for v in self.portal.views if v not in self.calibration.views]

        if missing:
            raise AssemblyError(f"the calibration has no data for the views {missing}")

    def handle(self, event: LaneEvent) -> ScanSample | None:
        """Take one event; the finished sample when it ends a passage, otherwise None. Events outside a passage
        (beams off) are ignored."""

        if isinstance(event, PassageStarted):
            passage_id = self.next_id if event.passage_id is None else event.passage_id
            self.next_id = passage_id + 1
            self._passage = _Passage(passage_id, started_s=event.time_s)
            return None

        passage = self._passage

        if passage is None:
            return None

        match event:
            case LinesAcquired():
                passage.lines.setdefault(event.view, []).append(event)

            case SpeedMeasured():
                passage.speeds.append(event)

            case BumperCrossed():
                passage.crossings.append(event)

            case LateralMeasured():
                passage.lateral_m = event.offset_m

            case CamerasCaptured():
                passage.cameras = event

            case PassageEnded():
                self._passage = None
                return self._assemble(passage)

        return None

    def _assemble(self, passage: _Passage) -> ScanSample:
        distance = _Odometer(passage.speeds, passage_id=passage.passage_id)
        front = _crossing(passage, front=True)
        rear = _crossing(passage, front=False)
        length = distance(rear.time_s) - distance(front.time_s) - (rear.lane_x_m - front.lane_x_m)

        if length <= 0.0:
            raise AssemblyError(f"passage {passage.passage_id}: the rear bumper crossed before the front")

        lateral = passage.lateral_m if passage.lateral_m is not None else 0.0
        views = {
            view: self._view(passage, view=view, distance=distance, front=front, length_m=length)
            for view in self.portal.views
        }
        speeds = np.array([s.speed_mps for s in passage.speeds])
        metadata = SampleMetadata(
            sample_id=passage.passage_id,
            seed=(),
            split=LIVE_SPLIT,
            vehicle_model_id="",
            vehicle_type="",
            powertrain="",
            vehicle_length_m=float(length),
            fuel_level=float("nan"),
            false_floor=False,
            spare_wheel=False,
            speed_kmh=float(speeds.mean() / MPS_PER_KMH),
            speed_bias=0.0,
            lateral_offset_m=float(lateral),
            measured_lateral_offset_m=float(lateral),
            kv_offsets={},
        )
        cameras = self._cameras(passage.cameras, length_m=length) if passage.cameras else None
        return ScanSample(metadata=metadata, views=views, objects=[], cameras=cameras)

    def _view(
        self, passage: _Passage, view: ScanView, distance: _Odometer, front: BumperCrossed, length_m: float
    ) -> ViewImage:
        blocks = passage.lines.get(view)

        if not blocks:
            raise AssemblyError(f"passage {passage.passage_id}: no lines of {view.value}")

        raw = np.concatenate([b.raw for b in blocks], axis=-1)
        times = np.concatenate([b.times_s for b in blocks])
        expected = (CHANNELS[view.modality], self.portal.views[view].fan.n_samples)

        if raw.shape[:2] != expected:
            raise AssemblyError(
                f"passage {passage.passage_id}: {view.value} lines have {raw.shape[0]} channels x {raw.shape[1]} rows; "
                f"the portal specification has {expected[0]} x {expected[1]} (python -m xray_detector spec)"
            )

        # The plane of this view sees vehicle-frame x = length - (distance driven since the front bumper reached it).
        offset = self.portal.lane_positions.get(view, 0.0) - front.lane_x_m
        x = length_m - (distance(times) - distance(front.time_s) - offset)
        grid = output_grid(self.portal, view=view, vehicle_length_m=length_m)
        data = self.calibration.views[view].signal(raw, modality=view.modality)
        return ViewImage(
            view=view,
            data=resample_lines(data, x=x, centers=grid.centers),
            column_origin_m=grid.x_origin_m,
            column_pitch_m=grid.pitch_m,
        )

    def _cameras(self, event: CamerasCaptured, length_m: float) -> CameraCapture:
        pose = StopPose(front_x_m=event.stop_front_x_m, lateral_offset_m=event.stop_lateral_m)

        if event.simulated is not None:
            return event.simulated

        sizes = {c.position: c.resolution for c in self.rig.cameras}
        frames = {
            position: CameraFrame(position, image=_grey(image, size=sizes[position]))
            for position, image in event.frames.items()
            if position in sizes
        }
        return CameraCapture(true_pose=pose, measured_pose=pose, vehicle_length_m=length_m, frames=frames)


def _crossing(passage: _Passage, front: bool) -> BumperCrossed:
    crossings = [c for c in passage.crossings if c.front == front]

    if not crossings:
        bumper = "front" if front else "rear"
        raise AssemblyError(f"passage {passage.passage_id}: no {bumper} bumper crossing (light curtain)")

    return crossings[0] if front else crossings[-1]


class _Odometer:
    """Distance driven since the first speed reading, from the radar speeds (trapezoids; the first and last speed
    hold before and after the readings)."""

    def __init__(self, speeds: list[SpeedMeasured], passage_id: int) -> None:
        if not speeds:
            raise AssemblyError(f"passage {passage_id}: no speed readings")

        ordered = sorted(speeds, key=lambda s: s.time_s)
        self.times = np.array([s.time_s for s in ordered], dtype=np.float64)
        self.speeds = np.array([s.speed_mps for s in ordered], dtype=np.float64)
        steps = 0.5 * (self.speeds[1:] + self.speeds[:-1]) * np.diff(self.times)
        self.distances = np.concatenate([[0.0], np.cumsum(steps)])

    def __call__(self, t):
        t = np.asarray(t, dtype=np.float64)
        inside = np.interp(t, self.times, self.distances)
        before = (t - self.times[0]) * self.speeds[0]
        after = self.distances[-1] + (t - self.times[-1]) * self.speeds[-1]
        return np.where(t < self.times[0], before, np.where(t > self.times[-1], after, inside))


def resample_lines(data: NDArray, x: NDArray, centers: NDArray) -> NDArray[np.float32]:
    """Lines at vehicle-frame positions `x` (any order) linearly onto the column `centers`; columns outside the
    scanned range are 0 (air for transmission, no counts for backscatter)."""
    order = np.argsort(x, kind="stable")
    xs, lines = x[order], data[..., order]
    index = np.clip(np.searchsorted(xs, centers) - 1, 0, len(xs) - 2)
    step = np.maximum(xs[index + 1] - xs[index], MIN_STEP_M)
    weight = np.clip((centers - xs[index]) / step, 0.0, 1.0)
    out = lines[..., index] * (1.0 - weight) + lines[..., index + 1] * weight
    out[..., (centers < xs[0]) | (centers > xs[-1])] = 0.0
    return out.astype(np.float32)


def _grey(image: NDArray, size: tuple[int, int]) -> NDArray[np.uint8]:
    """A camera frame as a grey uint8 image of the rig's (width, height), by nearest-neighbour resampling."""
    image = np.asarray(image)

    if image.ndim == 3:
        image = image[..., :3] @ LUMINANCE

    if image.dtype != np.uint8:
        image = np.clip(image, 0, GREY_MAX)

    width, height = size
    rows = (np.arange(height) * image.shape[0] / height).astype(int)
    columns = (np.arange(width) * image.shape[1] / width).astype(int)
    return image[np.ix_(rows, columns)].astype(np.uint8)
