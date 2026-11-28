"""Record codec, inspection database and the end-to-end lane pipeline."""

import sqlite3
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from xray_detector.cameras.camera import CameraRig, CameraRigSpec
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.detection.heavy_metal import HeavyMetalInspector, OffsetSearch
from xray_detector.detection.reference import VerificationSettings
from xray_detector.scanner.geometry import ScanView
from xray_detector.scene.labels import DetectionClass
from xray_detector.system.alarms import SECURITY_ALARMS, AlarmReason, Evidence
from xray_detector.system.codec import ArrayCodec, Compressor, Filter
from xray_detector.system.database import InspectionDatabase, PassageRecord, edit_distance, plate_key
from xray_detector.system.pipeline import InspectionPipeline
from xray_detector.volumetric.inference import GroundTruthDetector

VIEWS = (ScanView.TRANSMISSION_TOP, ScanView.TRANSMISSION_SIDE)
SMALL_CAMERAS = CameraRigSpec(cameras=tuple(replace(c, resolution=(96, 60)) for c in CameraRigSpec().cameras))
PREVIEW_VERIFICATION = VerificationSettings(max_mismatch=0.3)
"""Preview scans are 4x coarser: the full-resolution calibration of the verification limit does not apply."""
FAST_SEARCH = OffsetSearch(max_error_m=0.0, steps_m=(0.01,))
"""No lateral search (the test sensor is exact): fewer reference simulations on the CPU."""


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


def _record(
    sample, recorded_at: datetime, plate: str, alarm: AlarmReason, evidence: Evidence = Evidence.NONE
) -> PassageRecord:
    return PassageRecord(
        sample=sample,
        recorded_at=recorded_at,
        lane="lane-1",
        plate=plate,
        plate_confidence=0.9,
        model_id=sample.metadata.vehicle_model_id,
        model_confidence=0.8,
        model_verified=True,
        alarm=alarm,
        summary={"note": "test", "nan": float("nan")},
        evidence=evidence,
    )


def test_database_stores_queries_and_purges(sample, tmp_path):
    now = datetime.now(UTC)

    with InspectionDatabase(tmp_path / "records.sqlite") as database:
        old = database.store(
            _record(sample, recorded_at=now - timedelta(days=40), plate="11-111-11", alarm=AlarmReason.NONE)
        )
        alarm = database.store(
            _record(
                sample,
                recorded_at=now,
                plate="22-222-22",
                alarm=AlarmReason.HEAVY_METAL | AlarmReason.NOT_INSPECTABLE,
                evidence=Evidence.FILLED_CAVITY | Evidence.LEAD_COVER,
            )
        )
        assert [p.passage_id for p in database.find_by_plate("22-222-22")] == [alarm]
        assert [p.passage_id for p in database.find_by_plate("22-222-28", max_edits=1)] == [alarm]
        assert database.find_by_plate("22-222-28") == []
        assert [p.passage_id for p in database.passages(alarm=SECURITY_ALARMS)] == [alarm]
        assert [p.passage_id for p in database.passages(since=now - timedelta(days=1))] == [alarm]
        stored = database.passage(alarm)
        assert stored.alarm == AlarmReason.HEAVY_METAL | AlarmReason.NOT_INSPECTABLE
        assert stored.evidence == Evidence.FILLED_CAVITY | Evidence.LEAD_COVER
        assert [p.passage_id for p in database.passages(evidence=Evidence.LEAD_COVER)] == [alarm]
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


def test_pipeline_inspects_and_records_a_passage(sample, portal_spec, cpu, tmp_path):
    heavy_metal = HeavyMetalInspector(portal_spec, cpu, offset_search=FAST_SEARCH)

    with InspectionDatabase(tmp_path / "records.sqlite") as database:
        pipeline = InspectionPipeline.simulated(
            portal_spec,
            rig=CameraRig(SMALL_CAMERAS, cpu),
            rng=np.random.default_rng(0),
            detector=GroundTruthDetector(),
            database=database,
            device=cpu,
            heavy_metal=heavy_metal,
            verification=PREVIEW_VERIFICATION,
        )
        result = pipeline.inspect(sample)
        stored = database.passage(result.passage_id)
        again = pipeline.inspect(database.load_sample(result.passage_id), record=False)

    assert result.identification.candidates
    assert result.verification.model_id == sample.metadata.vehicle_model_id
    assert result.verification.verified
    assert result.lateral_offset_m == pytest.approx(sample.metadata.lateral_offset_m, abs=0.01)
    assert len(result.detections.detections) == len(sample.objects)
    assert set(result.view_boxes) == set(VIEWS)
    persons = sum(o.label in (DetectionClass.OCCUPANT, DetectionClass.HIDDEN_PERSON) for o in sample.objects)
    assert result.occupancy is not None and len(result.occupancy.persons) == persons
    assert [d.label.name for d in result.detections.detections] == [
        o["label"] for o in stored.summary["detections"]["objects"]
    ]
    assert stored.alarm == result.alarm
    assert stored.summary["verification"]["model_id"] == sample.metadata.vehicle_model_id
    assert set(result.timings_s) >= {
        "identification",
        "verification",
        "detection",
        "model_checks",
        "occupancy",
        "record",
    }
    assert again.passage_id is None
    assert (again.alarm & SECURITY_ALARMS) == (result.alarm & SECURITY_ALARMS)


def test_database_adds_new_columns_to_older_files(tmp_path):
    path = tmp_path / "older.sqlite"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE passages (id INTEGER PRIMARY KEY AUTOINCREMENT, recorded_at TEXT NOT NULL, lane TEXT NOT NULL, "
        "plate TEXT, plate_key TEXT, plate_confidence REAL NOT NULL, model_id TEXT, model_confidence REAL NOT NULL, "
        "model_verified INTEGER NOT NULL, alarm INTEGER NOT NULL, summary TEXT NOT NULL)"
    )
    connection.close()

    with InspectionDatabase(path) as database:
        columns = {row["name"] for row in database.connection.execute("PRAGMA table_info(passages)")}

    assert "evidence" in columns
