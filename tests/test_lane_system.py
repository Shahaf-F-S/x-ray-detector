"""Record codec, inspection database and the end-to-end lane pipeline."""

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch

from xray_detector.cameras.camera import CameraRig, CameraRigSpec
from xray_detector.cameras.person_detection import SimulatedPersonDetector
from xray_detector.cameras.plate_reading import SimulatedPlateReader
from xray_detector.cameras.vehicle_identification import ZeroShotVehicleIdentifier
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.scanner.geometry import ScanView
from xray_detector.scene.labels import DetectionClass
from xray_detector.system.alarms import SECURITY_ALARMS, AlarmReason
from xray_detector.system.codec import ArrayCodec, Compressor, Filter
from xray_detector.system.database import InspectionDatabase, PassageRecord, edit_distance, plate_key
from xray_detector.system.pipeline import InspectionPipeline
from xray_detector.volumetric.inference import GroundTruthDetector

VIEWS = (ScanView.TRANSMISSION_TOP, ScanView.TRANSMISSION_SIDE)
SMALL_CAMERAS = CameraRigSpec(cameras=tuple(replace(c, resolution=(96, 60)) for c in CameraRigSpec().cameras))
VEHICLE = "2012 Toyota Camry"
MIN_ROOF_M, MAX_ROOF_M = 1.0, 2.6
"""Roof heights of passenger vehicles and vans."""
OTHER_VEHICLE = "Honda Civic"


class _SeesTheCamry:
    """A vision-language stub: texts naming VEHICLE and the front frame share one direction, others another."""

    input_size, mean, std = 32, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)

    def encode_texts(self, texts):
        return torch.tensor([[1.0, 0.0] if VEHICLE in text else [0.0, 1.0] for text in texts])

    def encode_images(self, images):
        return torch.tensor([[1.0, 0.0]])


@pytest.fixture(scope="module")
def portal_spec(preview_portal_spec):
    return preview_portal_spec.with_views(*VIEWS)


@pytest.fixture(scope="module")
def simulator(portal_spec, cpu) -> SampleSimulator:
    return SampleSimulator(SimulationConfig(portal=portal_spec, cameras=SMALL_CAMERAS, lateral_sensor_sigma_m=0.0), cpu)


@pytest.fixture(scope="module")
def sample(simulator):
    return simulator.simulate(5)


@pytest.mark.parametrize(
    "codec",
    [
        ArrayCodec(),
        ArrayCodec(Filter.SHUFFLE),
        ArrayCodec(Filter.NONE),
        ArrayCodec(compressor=Compressor.LZMA, level=1),
    ],
)
def test_codec_round_trips_exactly(codec, rng):
    smooth = np.cumsum(rng.integers(0, 40, size=(2, 30, 50)), axis=-1).astype(np.uint16)

    for array in (
        smooth,
        rng.integers(0, 255, size=(20, 33), dtype=np.uint8),
        rng.normal(size=(4, 5)).astype(np.float32),
    ):
        decoded = ArrayCodec.decode(codec.encode(array))
        assert decoded.dtype == array.dtype and decoded.shape == array.shape
        assert np.array_equal(decoded, array)


def test_codec_filters_help_on_smooth_images(rng):
    smooth = np.cumsum(rng.integers(0, 3, size=(200, 300)), axis=-1).astype(np.uint16)
    assert len(ArrayCodec().encode(smooth)) < 0.5 * len(ArrayCodec(Filter.NONE).encode(smooth))


def test_codec_quantum_bounds_the_error(rng):
    array = rng.integers(0, 60000, size=(30, 40)).astype(np.uint16)
    decoded = ArrayCodec(quantum=5).decode(ArrayCodec(quantum=5).encode(array))
    assert np.abs(decoded.astype(int) - array.astype(int)).max() <= 3


def test_codec_json_and_bad_input():
    codec = ArrayCodec()
    value = {"plate": "12-345-67", "findings": [1.5, None]}
    assert codec.decode_json(codec.encode_json(value)) == value

    with pytest.raises(ValueError):
        ArrayCodec.decode(b"not a blob")


def test_plate_search_helpers():
    assert plate_key("12-ab 3") == "12AB3"
    assert plate_key(None) is None
    assert edit_distance("1234567", "1234567") == 0
    assert edit_distance("1234567", "1284567") == 1
    assert edit_distance("1234567", "123456") == 1


def _record(sample, recorded_at: datetime, plate: str, alarm: AlarmReason) -> PassageRecord:
    return PassageRecord(
        sample=sample,
        recorded_at=recorded_at,
        lane="lane-1",
        plate=plate,
        plate_confidence=0.9,
        vehicle=VEHICLE,
        vehicle_confidence=0.8,
        alarm=alarm,
        summary={"note": "test", "nan": float("nan")},
    )


def test_database_stores_queries_and_purges(sample, tmp_path):
    now = datetime.now(UTC)

    with InspectionDatabase(tmp_path / "records.sqlite") as database:
        old = database.store(
            _record(sample, recorded_at=now - timedelta(days=40), plate="11-111-11", alarm=AlarmReason.NONE)
        )
        alarm = database.store(
            _record(sample, recorded_at=now, plate="22-222-22", alarm=AlarmReason.HEAVY_METAL | AlarmReason.OCCUPANCY)
        )
        assert [p.passage_id for p in database.find_by_plate("22-222-22")] == [alarm]
        assert [p.passage_id for p in database.find_by_plate("22-222-28", max_edits=1)] == [alarm]
        assert database.find_by_plate("22-222-28") == []
        assert [p.passage_id for p in database.passages(alarm=SECURITY_ALARMS)] == [alarm]
        assert [p.passage_id for p in database.passages(since=now - timedelta(days=1))] == [alarm]
        stored = database.passage(alarm)
        assert stored.alarm == AlarmReason.HEAVY_METAL | AlarmReason.OCCUPANCY
        assert (stored.vehicle, stored.vehicle_confidence) == (VEHICLE, 0.8)
        assert stored.summary == {"note": "test", "nan": None}
        assert database.storage().compression_ratio > 1.2
        assert database.purge_older_than(now - timedelta(days=30)) == 1

        with pytest.raises(KeyError):
            database.passage(old)

        assert database.storage().passages == 1


def test_database_returns_the_recorded_inputs(sample, tmp_path):
    with InspectionDatabase(tmp_path / "records.sqlite") as database:
        passage = database.store(
            _record(sample, recorded_at=datetime.now(UTC), plate="33-333-33", alarm=AlarmReason.NONE)
        )
        loaded = database.load_sample(passage)

    assert loaded.metadata == sample.metadata
    assert [o.boxes for o in loaded.objects] == [o.boxes for o in sample.objects]

    for view, image in sample.views.items():
        assert np.abs(loaded.views[view].data - image.data).max() < 2e-4

    for position, frame in sample.cameras.frames.items():
        assert np.array_equal(loaded.cameras.frames[position].image, frame.image)


def test_pipeline_with_every_add_on_inspects_and_records_a_passage(sample, portal_spec, cpu, tmp_path):
    with InspectionDatabase(tmp_path / "records.sqlite") as database:
        pipeline = InspectionPipeline(
            GroundTruthDetector(),
            plate_reader=SimulatedPlateReader(np.random.default_rng(0)),
            identifier=ZeroShotVehicleIdentifier(
                [VEHICLE, OTHER_VEHICLE], encoder=_SeesTheCamry(), device=torch.device("cpu")
            ),
            person_detector=SimulatedPersonDetector(np.random.default_rng(2)),
            rig=CameraRig(SMALL_CAMERAS, cpu),
            portal=portal_spec,
            database=database,
        )
        result = pipeline.inspect(sample)
        stored = database.passage(result.passage_id)
        again = pipeline.inspect(database.load_sample(result.passage_id), record=False)

    assert result.plate is not None and result.identification is not None
    assert result.vehicle == VEHICLE and result.identification.candidates[0][0] == result.vehicle
    assert MIN_ROOF_M < result.roof_height_m < MAX_ROOF_M
    assert len(result.detections.detections) == len(sample.objects)
    assert set(result.view_boxes) == set(VIEWS)
    persons = sum(o.label in (DetectionClass.OCCUPANT, DetectionClass.HIDDEN_PERSON) for o in sample.objects)
    assert result.occupancy is not None and len(result.occupancy.persons) == persons
    assert [d.label.name for d in result.detections.detections] == [
        o["label"] for o in stored.summary["detections"]["objects"]
    ]
    assert stored.alarm == result.alarm
    assert (stored.plate, stored.vehicle) == (result.plate.text, result.vehicle)
    assert stored.summary["identification"]["label"] == result.vehicle
    assert set(result.timings_s) >= {"detection", "occupancy", "plate", "identification", "record"}
    assert again.passage_id is None
    assert (again.alarm & SECURITY_ALARMS) == (result.alarm & SECURITY_ALARMS)


def test_pipeline_without_add_ons_runs_the_detector_alone(sample, portal_spec):
    result = InspectionPipeline(GroundTruthDetector(), portal=portal_spec).inspect(sample)
    assert result.plate is None and result.identification is None and result.occupancy is None
    assert result.vehicle is None
    assert len(result.detections.detections) == len(sample.objects)
    assert not result.alarm & AlarmReason.UNREAD_PLATE  # No plate reader: nothing to refer.
    assert result.summary()["plate"] is None


def test_database_refuses_files_written_with_model_verification(tmp_path):
    path = tmp_path / "older.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE passages (id INTEGER PRIMARY KEY AUTOINCREMENT, recorded_at TEXT NOT NULL, lane TEXT NOT NULL, "
        "plate TEXT, plate_key TEXT, plate_confidence REAL NOT NULL, model_id TEXT, model_confidence REAL NOT NULL, "
        "model_verified INTEGER NOT NULL, alarm INTEGER NOT NULL, summary TEXT NOT NULL)"
    )
    connection.close()

    with pytest.raises(ValueError, match="model verification"):
        InspectionDatabase(path)
