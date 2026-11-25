"""License plates, plate reading, make / model recognition and the fan-geometry helpers they rely on."""

import re

import numpy as np
import pytest

from xray_detector.cameras.camera import CameraCapture, CameraFrame, CameraPosition, ObjectVisibility, StopPose
from xray_detector.cameras.plate_reading import SimulatedPlateReader, SimulatedPlateReaderSpec
from xray_detector.cameras.vehicle_identification import SimulatedIdentifierSpec, SimulatedVehicleIdentifier
from xray_detector.physics.materials import Material
from xray_detector.scanner.geometry import FanGeometry
from xray_detector.scene.assets.plates import PLATE_LETTERS, front_plate, random_plate_text
from xray_detector.scene.labels import ObjectKind

TOP_FAN = FanGeometry(source_yz=(0.0, 5.0), path_yz=((2.0, -0.1), (-2.0, -0.1)), pitch_m=0.008)
PLATE_PIXELS = 8000


def _capture(plate: str, visible_pixels: int = PLATE_PIXELS, model_id: str = "vehicle_sedan/004") -> CameraCapture:
    visibility = ObjectVisibility(box=(100.0, 140.0, 300.0, 190.0), visible_fraction=1.0, visible_pixels=visible_pixels)
    frame = CameraFrame(CameraPosition.PLATE, np.zeros((300, 480), dtype=np.uint8), plate=visibility)
    pose = StopPose(front_x_m=0.0, lateral_offset_m=0.0)
    return CameraCapture(
        true_pose=pose,
        measured_pose=pose,
        vehicle_length_m=4.5,
        frames={CameraPosition.PLATE: frame},
        true_plate=plate,
        true_model_id=model_id,
    )


def test_plate_text_follows_the_pattern(rng):
    texts = [random_plate_text("DD-LLL-D", rng) for _ in range(50)]
    assert all(re.fullmatch(r"\d\d-[A-Z]{3}-\d", t) for t in texts)
    assert set("".join(t[3:6] for t in texts)) <= set(PLATE_LETTERS)
    assert not set("IOQ") & set(PLATE_LETTERS)


def test_front_plate_sits_on_the_front_of_the_vehicle():
    plate = front_plate(4.5, ground_clearance_m=0.15, text="12-345-67")
    assert plate.kind == ObjectKind.LICENSE_PLATE
    assert plate.bounds.minimum[0] >= 4.5
    assert {s.material for s in plate.solids} == {Material.ALUMINIUM}


def test_simulated_reader_reads_a_visible_plate(rng):
    reader = SimulatedPlateReader(rng, SimulatedPlateReaderSpec(read_probability=1.0, character_error_rate=0.0))
    reading = reader.read(_capture("12-345-67"))
    assert reading.text == "12-345-67"
    assert reading.confidence > 0.8
    assert reading.camera == CameraPosition.PLATE


def test_simulated_reader_cannot_read_a_tiny_plate(rng):
    reader = SimulatedPlateReader(rng, SimulatedPlateReaderSpec(read_probability=1.0))
    assert reader.read(_capture("12-345-67", visible_pixels=100)).text is None


def test_identifier_ranks_the_true_model_first_within_its_family(rng):
    identifier = SimulatedVehicleIdentifier(rng, SimulatedIdentifierSpec(accuracy=1.0, top_k=3))
    identification = identifier.identify(_capture("", model_id="vehicle_suv/012"))
    assert identification.model_id == "vehicle_suv/012"
    assert len(identification.candidates) == 3
    assert all(model.startswith("vehicle_suv/") for model, _ in identification.candidates)
    scores = [score for _, score in identification.candidates]
    assert scores == sorted(scores, reverse=True)


def test_identifier_without_ground_truth_returns_nothing(rng):
    assert SimulatedVehicleIdentifier(rng).identify(_capture("", model_id="")).model_id is None


def test_rows_through_agrees_with_row_through_and_rejects_points_outside_the_fan():
    points = np.array([[0.3, 1.0], [-0.7, 0.4], [1.2, 1.5], [8.0, 0.5]])
    rows = TOP_FAN.rows_through(points)
    assert list(rows[:3]) == [TOP_FAN.row_through(tuple(p)) for p in points[:3]]
    assert rows[3] == -1


def test_chords_through_a_rectangle():
    chords = TOP_FAN.chords_through(
        np.array([[0.0, 1.5], [1.5, 1.5]]), minimum_yz=np.array([-0.1, 1.0]), maximum_yz=np.array([0.1, 2.0])
    )
    assert chords[0] == pytest.approx(1.0)
    assert chords[1] == pytest.approx(0.0)
