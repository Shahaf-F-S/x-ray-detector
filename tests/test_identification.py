"""License plates, plate reading, make / model recognition and the fan-geometry helpers they rely on."""

import re

import numpy as np
import pytest
import torch

from xray_detector.cameras.camera import CameraCapture, CameraFrame, CameraPosition, ObjectVisibility, StopPose
from xray_detector.cameras.identifier_evaluation import evaluate_identifier
from xray_detector.cameras.identifier_training import FrameDataset, classifier_network
from xray_detector.cameras.plate_reading import SimulatedPlateReader, SimulatedPlateReaderSpec
from xray_detector.cameras.vehicle_identification import (
    CLASSIFIER_MODEL_IDS,
    CLASSIFIER_WEIGHTS,
    IdentifierKind,
    ImageVehicleIdentifier,
    SimulatedIdentifierSpec,
    SimulatedVehicleIdentifier,
    ZeroShotVehicleIdentifier,
    classifier_input,
    letterboxed_input,
    make_identifier,
    zero_shot_names,
)
from xray_detector.cameras.vehicle_labels import library_labels, open_vocabulary, read_vocabulary, vehicle_label
from xray_detector.importers.fe_vehicle import REAL_VEHICLE_SOURCES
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
    assert identification.label == vehicle_label("vehicle_suv/012") == identification.candidates[0][0]
    assert len(identification.candidates) == 3
    assert all(label.startswith("suv (procedural model") for label, _ in identification.candidates)
    scores = [score for _, score in identification.candidates]
    assert scores == sorted(scores, reverse=True)


def test_identifier_without_ground_truth_returns_nothing(rng):
    result = SimulatedVehicleIdentifier(rng).identify(_capture("", model_id=""))
    assert result.label == "" and result.confidence == 0.0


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


def test_the_classifier_sees_the_frame_at_its_input_size():
    grey = np.full((300, 480), 128, dtype=np.uint8)
    colour = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert classifier_input(grey).shape == classifier_input(colour).shape == (1, 3, 224, 224)
    assert torch.allclose(classifier_input(grey)[0, 0], classifier_input(grey)[0, 0, 0, 0])


CAMRY, VENZA, VENZA_LOTUS = (
    "real_sedan/toyota_camry_2012",
    "real_suv/toyota_venza_2009",
    "real_suv/toyota_venza_lotus_lo",
)


def _front_capture(truth: str = "") -> CameraCapture:
    frame = CameraFrame(CameraPosition.FRONT, image=np.full((30, 48), 90, dtype=np.uint8))
    pose = StopPose(front_x_m=-0.3, lateral_offset_m=0.0)
    return CameraCapture(
        true_pose=pose,
        measured_pose=pose,
        vehicle_length_m=4.5,
        frames={CameraPosition.FRONT: frame},
        true_model_id=truth,
    )


class _Encoder:
    """One embedding axis per vehicle name: texts point at their name's axis, the image at `target`'s."""

    input_size, mean, std = 32, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)

    def __init__(self, names: list[str], target: str) -> None:
        self.names, self.target = names, target

    def _axis(self, name: str) -> torch.Tensor:
        return torch.nn.functional.one_hot(torch.tensor(self.names.index(name)), len(self.names)).float()

    def encode_texts(self, texts):
        return torch.stack(
            [self._axis(next(n for n in sorted(self.names, key=len, reverse=True) if n in t)) for t in texts]
        )

    def encode_images(self, images):
        assert images.shape == (1, 3, self.input_size, self.input_size)
        return self._axis(self.target)[None]


def test_every_library_model_has_one_label_shared_by_lookalikes():
    assert vehicle_label(CAMRY) == "2012 Toyota Camry"
    assert vehicle_label(VENZA) == vehicle_label(VENZA_LOTUS) == "2009 Toyota Venza"
    labels = library_labels()
    assert len(labels) == len(set(labels))  # Look-alikes are named once.
    assert all(source.recognition_label for source in REAL_VEHICLE_SOURCES)
    assert open_vocabulary(["2012 Toyota Camry"], names=["Toyota Camry", "Honda Civic", "Honda Civic"]) == [
        "Honda Civic"
    ]
    assert "Tesla Model 3" in read_vocabulary()


@pytest.mark.parametrize("target", ["2009 Toyota Venza", "Honda Civic"])
def test_the_zero_shot_identifier_names_any_vehicle_of_its_vocabulary(target):
    names = ["2012 Toyota Camry", "2009 Toyota Venza", "Honda Civic"]
    identifier = ZeroShotVehicleIdentifier(
        names + ["Honda Civic"], encoder=_Encoder(names, target=target), device=torch.device("cpu")
    )
    result = identifier.identify(_front_capture())
    assert result.label == target and result.candidates[0] == (target, result.confidence)
    assert [c[0] for c in result.candidates] != [] and {c[0] for c in result.candidates} <= set(names)
    assert len(result.candidates) == 3  # Each name once, best first.


def test_the_zero_shot_vocabulary_holds_the_library_and_the_open_names():
    names = zero_shot_names()
    assert set(library_labels()) <= set(names) and "Tesla Model 3" in names
    assert zero_shot_names(library=False) == read_vocabulary()


def test_letterboxing_keeps_the_whole_frame():
    frame = np.zeros((30, 60), dtype=np.uint8)
    frame[:, :] = 255
    image = letterboxed_input(frame, size=60, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    assert image.shape == (1, 3, 60, 60)
    assert float(image[0, 0, 30, 1]) > 0.9 and float(image[0, 0, 2, 30]) < 0.1  # Image in the middle, black bands.


def test_the_classifier_reloads_from_its_run_and_names_with_the_labels(tmp_path):
    torch.manual_seed(0)
    torch.save(classifier_network(2, pretrained=False).state_dict(), tmp_path / CLASSIFIER_WEIGHTS)
    (tmp_path / CLASSIFIER_MODEL_IDS).write_text(f"{CAMRY}\n{VENZA}\n", encoding="utf-8")
    result = ImageVehicleIdentifier.from_run(tmp_path, device=torch.device("cpu")).identify(_front_capture())
    assert result.label in (vehicle_label(CAMRY), vehicle_label(VENZA))
    assert {c[0] for c in result.candidates} == {vehicle_label(CAMRY), vehicle_label(VENZA)}
    dataset = FrameDataset(np.full((2, 30, 48), 100, dtype=np.uint8), classes=np.array([0, 1]), augment=True)
    image, cls = dataset[1]
    assert image.shape == (3, 224, 224) and cls == 1


def test_identifiers_are_compared_on_the_same_terms(rng):
    sedan, suv = "vehicle_sedan/004", "vehicle_suv/007"  # The tests have no converted vehicles.
    report = evaluate_identifier(
        "simulated",
        build=lambda: SimulatedVehicleIdentifier(rng),
        captures=[_front_capture(sedan), _front_capture(suv)],
        library={vehicle_label(sedan)},
    )
    assert report.passages == 2 and 0.0 <= report.top1 <= report.topk <= 1.0
    assert report.parameters_m == 0.0 and report.ms_per_frame >= 0.0
    assert set(report.per_label_top1) == {vehicle_label(sedan), vehicle_label(suv)}
    assert report.outside_library >= 0.5 * (report.top1 < 1.0)  # The SUV is not in this library.

    with pytest.raises(ValueError, match="train-identifier"):
        make_identifier(IdentifierKind.CLASSIFIER, rng=rng)
