"""The real-time lane: calibration, passage assembly from live events, the 3-D detector on single passages, and the
live inspector's worker thread."""

import numpy as np
import pytest
import torch

from xray_detector.cameras.camera import CameraPosition
from xray_detector.data.sample import SampleMetadata, ScanSample, ViewImage
from xray_detector.data.storage import SampleStore
from xray_detector.realtime import (
    AssemblyError,
    BumperCrossed,
    CamerasCaptured,
    Lane,
    LaneCalibration,
    LinesAcquired,
    LiveInspector,
    PassageAssembler,
    PassageEnded,
    PassageStarted,
    SpeedMeasured,
    ViewCalibration,
    passage_events,
)
from xray_detector.realtime.live import CLEAR, REFER, SECONDARY
from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.scanner.portal import PortalSpec, output_grid
from xray_detector.scene.labels import DetectionClass
from xray_detector.system.alarms import AlarmReason
from xray_detector.system.pipeline import InspectionPipeline
from xray_detector.units import MPS_PER_KMH
from xray_detector.volumetric.dataset import CLASSES
from xray_detector.volumetric.geometry import ViewProjection, VolumeSpec
from xray_detector.volumetric.inference import (
    PassageDetections,
    VolumeScanDetector,
    thresholds_from_report,
)
from xray_detector.volumetric.model import VolumeDetector, VolumeModelConfig

TWO_VIEWS = PortalSpec().with_views(ScanView.TRANSMISSION_TOP, ScanView.BACKSCATTER_LEFT).scaled(4.0)
"""A small portal: one transmission and one backscatter view, coarse detectors."""
LENGTH_M = 4.5
SPEED_KMH = 8.0
COARSE = VolumeSpec(voxel_m=0.2)
SMALL = VolumeModelConfig(width=8, view_features=8, volume_width=8, groups=4)
SMOOTH_PERIOD_M = 1.5


def _sample(portal: PortalSpec, sample_id: int = 0, profile=None) -> ScanSample:
    """A passage whose images are `profile(x)` (vehicle-frame x of every column) plus a row ramp."""
    profile = profile or (lambda x: 1.0 + 0.5 * np.sin(2 * np.pi * x / SMOOTH_PERIOD_M))
    views = {}

    for view, spec in portal.views.items():
        grid = output_grid(portal, view=view, vehicle_length_m=LENGTH_M)
        channels = 2 if view.modality == Modality.TRANSMISSION else 1
        rows = np.linspace(0.0, 0.2, spec.fan.n_samples)[None, :, None]
        data = np.broadcast_to(
            profile(grid.centers)[None, None, :] + rows, (channels, spec.fan.n_samples, len(grid.centers))
        )
        scale = 1.0 if view.modality == Modality.TRANSMISSION else 0.1
        views[view] = ViewImage(
            view, data=(data * scale).astype(np.float32), column_origin_m=grid.x_origin_m, column_pitch_m=grid.pitch_m
        )

    metadata = SampleMetadata(
        sample_id=sample_id,
        seed=(),
        split="test",
        vehicle_model_id="vehicle_sedan/000",
        vehicle_type="sedan",
        powertrain="combustion",
        vehicle_length_m=LENGTH_M,
        fuel_level=0.5,
        false_floor=False,
        spare_wheel=True,
        speed_kmh=SPEED_KMH,
        speed_bias=0.0,
        lateral_offset_m=0.03,
        measured_lateral_offset_m=0.03,
        kv_offsets={},
    )
    return ScanSample(metadata=metadata, views=views, objects=[])


def _assemble(events, portal: PortalSpec, calibration: LaneCalibration | None = None) -> ScanSample:
    assembler = PassageAssembler(portal, calibration=calibration)
    samples = [s for s in (assembler.handle(e) for e in events) if s is not None]
    assert len(samples) == 1
    return samples[0]


@pytest.mark.parametrize("modality", list(Modality))
def test_calibration_inverts(modality):
    rng = np.random.default_rng(0)
    calibration = ViewCalibration(
        rng.uniform(50, 100, (2, 7)).astype(np.float32), flat=rng.uniform(4e4, 6e4, (2, 7)).astype(np.float32)
    )
    data = rng.uniform(0.0, 3.0, (2, 7, 11)).astype(np.float32)
    restored = calibration.signal(calibration.raw(data, modality=modality), modality=modality)
    np.testing.assert_allclose(restored, data, atol=1e-3)


def test_calibration_saves_and_loads(tmp_path):
    calibration = LaneCalibration.ideal(TWO_VIEWS, flat_signal=1234.0)
    calibration.save(tmp_path / "calibration.npz")
    loaded = LaneCalibration.load(tmp_path / "calibration.npz")
    assert set(loaded.views) == set(TWO_VIEWS.views)
    np.testing.assert_array_equal(
        loaded.views[ScanView.TRANSMISSION_TOP].flat, calibration.views[ScanView.TRANSMISSION_TOP].flat
    )


def test_replayed_passage_matches_the_stored_one():
    sample = _sample(TWO_VIEWS)
    calibration = LaneCalibration.ideal(TWO_VIEWS)
    live = _assemble(
        passage_events(sample, portal=TWO_VIEWS, calibration=calibration), portal=TWO_VIEWS, calibration=calibration
    )
    assert live.metadata.vehicle_length_m == pytest.approx(LENGTH_M)
    assert live.metadata.speed_kmh == pytest.approx(SPEED_KMH)
    assert live.metadata.measured_lateral_offset_m == pytest.approx(0.03)

    for view, image in sample.views.items():
        assert live.views[view].shape == image.shape
        assert live.views[view].column_origin_m == pytest.approx(image.column_origin_m)
        inner = slice(2, -2)  # The window's ends are only partly covered by lines.
        np.testing.assert_allclose(live.views[view].data[..., inner], image.data[..., inner], atol=0.01)


def test_lines_are_placed_by_the_measured_speed():
    """A vehicle that speeds up and slows down: positions come from the integrated radar speed, so an image that
    is linear in x comes back exactly where it was."""
    portal = TWO_VIEWS.with_views(ScanView.TRANSMISSION_TOP)
    view, spec = ScanView.TRANSMISSION_TOP, portal.views[ScanView.TRANSMISSION_TOP]
    mean = SPEED_KMH * MPS_PER_KMH
    speed = lambda t: mean * (1.0 + 0.2 * np.sin(2.0 * np.pi * t / 1.7))  # noqa: E731
    clock = np.arange(0.0, 6.0, 1e-3)
    driven = np.concatenate([[0.0], np.cumsum(0.5 * (speed(clock[1:]) + speed(clock[:-1])) * np.diff(clock))])
    front_s = 0.5
    times = np.arange(0.0, 5.5, 1.0 / spec.line_rate_hz)
    x = LENGTH_M - (np.interp(times, clock, driven) - np.interp(front_s, clock, driven))
    image = np.broadcast_to((0.1 + 0.2 * x)[None, None, :], (2, spec.fan.n_samples, len(times))).astype(np.float32)
    calibration = LaneCalibration.ideal(portal)
    rear_s = float(np.interp(np.interp(front_s, clock, driven) + LENGTH_M, driven, clock))
    events = [
        PassageStarted(0.0),
        BumperCrossed(front_s, front=True),
        BumperCrossed(rear_s, front=False),
        LinesAcquired(view, raw=calibration.views[view].raw(image, modality=Modality.TRANSMISSION), times_s=times),
        *[SpeedMeasured(float(t), speed_mps=float(speed(t))) for t in np.arange(0.0, 5.6, 0.02)],
        PassageEnded(5.6),
    ]
    live = _assemble(events, portal=portal, calibration=calibration)
    grid = output_grid(portal, view=view, vehicle_length_m=LENGTH_M)
    assert live.metadata.vehicle_length_m == pytest.approx(LENGTH_M, abs=2e-3)
    covered = (grid.centers > x.min()) & (grid.centers < x.max())
    np.testing.assert_allclose(live.views[view].data[0, 0, covered], 0.1 + 0.2 * grid.centers[covered], atol=2e-3)
    assert np.all(live.views[view].data[..., ~covered] == 0.0)


def test_incomplete_or_mismatched_passages_are_reported():
    sample = _sample(TWO_VIEWS)
    events = passage_events(sample, portal=TWO_VIEWS)

    with pytest.raises(AssemblyError, match="backscatter_left"):
        _assemble([e for e in events if getattr(e, "view", None) != ScanView.BACKSCATTER_LEFT], portal=TWO_VIEWS)

    with pytest.raises(AssemblyError, match="rear bumper"):
        _assemble([e for e in events if not (isinstance(e, BumperCrossed) and not e.front)], portal=TWO_VIEWS)

    wrong = [
        LinesAcquired(e.view, raw=e.raw[:, :-1], times_s=e.times_s) if isinstance(e, LinesAcquired) else e
        for e in events
    ]

    with pytest.raises(AssemblyError, match="rows"):
        _assemble(wrong, portal=TWO_VIEWS)


def test_events_outside_a_passage_are_ignored_and_passages_are_numbered():
    assembler = PassageAssembler(TWO_VIEWS, first_id=40)
    assert assembler.handle(SpeedMeasured(0.0, speed_mps=2.0)) is None
    events = [e for e in passage_events(_sample(TWO_VIEWS), portal=TWO_VIEWS) if not isinstance(e, PassageStarted)]
    samples = [s for s in (assembler.handle(e) for e in [PassageStarted(0.0), *events]) if s is not None]
    assert [s.metadata.sample_id for s in samples] == [40]
    assert samples[0].metadata.split == "live" and samples[0].objects == []


def test_camera_frames_become_grey_images_at_the_rig_resolution():
    events = passage_events(_sample(TWO_VIEWS), portal=TWO_VIEWS)
    colour = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    events.insert(
        1, CamerasCaptured(0.05, frames={CameraPosition.FRONT: colour}, stop_front_x_m=-0.3, stop_lateral_m=0.02)
    )
    live = _assemble(events, portal=TWO_VIEWS)
    frame = live.cameras.frames[CameraPosition.FRONT].image
    assert frame.shape == (300, 480) and frame.dtype == np.uint8
    assert live.cameras.measured_pose.front_x_m == pytest.approx(-0.3)
    assert live.cameras.true_plate == ""


def test_thresholds_come_from_the_report():
    report = {
        "detection": {"passage": {"weapon": {"threshold@pfa=0.05": 0.42, "threshold@pfa=0.01": 0.6}}},
        "occupancy": {"person_score": 0.3},
    }
    thresholds = thresholds_from_report(report)
    assert thresholds[DetectionClass.WEAPON] == 0.42 and thresholds[DetectionClass.OCCUPANT] == 0.3
    assert thresholds_from_report(report, false_alarm_rate=0.01)[DetectionClass.WEAPON] == 0.6

    with pytest.raises(ValueError, match="false_alarm_rate"):
        thresholds_from_report(report, false_alarm_rate=0.1)


def test_a_3d_box_projects_onto_its_columns():
    portal = PortalSpec().scaled(4.0)
    view = ScanView.TRANSMISSION_TOP
    grid = output_grid(portal, view=view, vehicle_length_m=LENGTH_M)
    projection = ViewProjection(
        fan=portal.views[view].fan,
        column_origin_m=grid.x_origin_m,
        column_pitch_m=grid.pitch_m,
        shape=(portal.views[view].fan.n_samples, grid.n_columns),
        lateral_offset_m=0.0,
    )
    corners = np.array([[x, y, z] for x in (2.0, 2.5) for y in (-0.2, 0.2) for z in (0.5, 0.9)])
    x_min, y_min, x_max, y_max = projection.pixel_box(corners)
    assert x_min == pytest.approx((2.0 - grid.x_origin_m) / grid.pitch_m + 0.5)
    assert x_max == pytest.approx((2.5 - grid.x_origin_m) / grid.pitch_m + 0.5)
    assert 0.0 <= y_min < y_max <= projection.shape[0]


def test_the_3d_detector_runs_on_one_passage(cpu):
    torch.manual_seed(0)
    portal = PortalSpec().scaled(4.0)
    model = VolumeDetector(SMALL).eval()

    with torch.no_grad():
        model.head.out.bias[: len(CLASSES)] = 0.0  # Centre probabilities near 0.5: an untrained network finds things.

    detector = VolumeScanDetector(
        model, thresholds=dict.fromkeys(CLASSES, 0.0), portal=portal, volume=COARSE, device=cpu
    )
    sample = _sample(portal)
    result = detector.detect(sample)
    assert result is detector.latest and set(result.class_scores) == set(CLASSES) and result.detections
    assert all(isinstance(d.label, DetectionClass) for d in result.detections)
    assert set(np.unique(result.decoded.labels)) <= {int(c) for c in CLASSES}
    boxes = detector.view_boxes(sample, result=result)
    assert set(boxes) == set(portal.views)

    for view_boxes, labels, scores in boxes.values():
        assert view_boxes.shape[1] == 4 and len(view_boxes) == len(labels) == len(scores)
        assert set(labels) <= {int(d.label) for d in result.detections}

    assert result.flagged == [c for c in sorted(DetectionClass) if c != DetectionClass.OCCUPANT]

    with pytest.raises(ValueError, match="all five views"):
        detector.detect(_sample(TWO_VIEWS))


def test_flagging_follows_the_reports_rule():
    """A class is flagged when its score is above the threshold, as the report's operating point counts it."""
    scores = dict.fromkeys(CLASSES, 0.4)
    at = PassageDetections([], class_scores=scores, thresholds=dict.fromkeys(CLASSES, 0.4))
    below = PassageDetections([], class_scores=scores, thresholds=dict.fromkeys(CLASSES, 0.39))
    assert at.flagged == [] and len(below.flagged) == len(CLASSES) - 1


class _StubDetector:
    """Flags a weapon in odd passages; fails on passage 99."""

    def __init__(self) -> None:
        self.latest = None

    def detect(self, sample: ScanSample) -> PassageDetections:
        if sample.metadata.sample_id == 99:
            raise RuntimeError("detector failure")

        weapon = 0.9 if sample.metadata.sample_id % 2 else 0.1
        scores = {c: weapon if c == DetectionClass.WEAPON else 0.0 for c in CLASSES}
        self.latest = PassageDetections([], class_scores=scores, thresholds=dict.fromkeys(CLASSES, 0.5))
        return self.latest


def test_the_live_inspector_analyses_in_order_and_captures(tmp_path):
    seen = []
    pipeline = InspectionPipeline(_StubDetector(), portal=TWO_VIEWS)
    inspector = LiveInspector(pipeline, capture=tmp_path / "live", on_result=seen.append)

    for sample_id in (1, 2, 99):
        inspector.submit(_sample(TWO_VIEWS, sample_id=sample_id))

    results = inspector.close()
    assert [r.sample.metadata.sample_id for r in results] == [1, 2, 99] == [r.sample.metadata.sample_id for r in seen]
    assert results[0].alarm == AlarmReason.THREAT and results[0].decision == SECONDARY
    assert results[1].alarm == AlarmReason.NONE and results[1].decision == CLEAR
    assert results[0].inspection.plate is None and results[0].inspection.identification is None  # No add-ons.
    assert "detector failure" in results[2].error and results[2].decision == REFER and results[2].detections is None
    assert SampleStore(tmp_path / "live").sample_ids() == [1, 2, 99]


class _Feed:
    def __init__(self, samples: list[ScanSample]) -> None:
        self.samples = samples

    def events(self):
        start = 0.0

        for sample in self.samples:
            events = passage_events(sample, portal=TWO_VIEWS, start_s=start)
            yield from events
            start = events[-1].time_s + 1.0


def test_a_lane_turns_a_feed_into_results():
    feed = _Feed([_sample(TWO_VIEWS, sample_id=i) for i in (3, 4)])
    inspector = LiveInspector(InspectionPipeline(_StubDetector(), portal=TWO_VIEWS))
    lane = Lane(feed, inspector=inspector, assembler=PassageAssembler(TWO_VIEWS))
    results = list(lane.run())
    assert [r.sample.metadata.sample_id for r in results] == [3, 4]
    assert [r.decision for r in results] == [SECONDARY, CLEAR]
    assert all(r.latency_s >= 0.0 for r in results)
