"""On-disk dataset format: one compressed .npz (images) and one .json (annotations) per sample.

    <root>/manifest.json             dataset-level description (views, encodings, count)
    <root>/samples/000123.npz        view/<view name>: uint16 (C, H, W); camera/<position>: uint8 (H, W)
    <root>/samples/000123.json       metadata, per-object annotations, view geometry, camera ground truth

Images are stored as uint16: value = round((x - offset) / scale), x = value * scale + offset.
"""

import json
import math
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from xray_detector.cameras.camera import CameraCapture, CameraFrame, CameraPosition, ObjectVisibility, StopPose
from xray_detector.data.sample import BoxAnnotation, ModelPrior, ObjectAnnotation, SampleMetadata, ScanSample, ViewImage
from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.scene.labels import DetectionClass, ObjectKind, ZoneKind

UINT16_MAX: Final = 65535
IMAGE_ENCODING: Final = {
    Modality.TRANSMISSION: (-0.5, 12.5 / UINT16_MAX),
    Modality.BACKSCATTER: (0.0, 4.0 / UINT16_MAX),
}
"""(offset, scale) per modality: attenuation -0.5..12 and normalised backscatter 0..4."""
FORMAT_VERSION: Final = 1
MANIFEST_NAME: Final = "manifest.json"


def encode_image(view: ScanView, data: np.ndarray) -> np.ndarray:
    offset, scale = IMAGE_ENCODING[view.modality]
    return np.clip(np.rint((data - offset) / scale), 0, UINT16_MAX).astype(np.uint16)


def decode_image(view: ScanView, data: np.ndarray) -> np.ndarray:
    offset, scale = IMAGE_ENCODING[view.modality]
    return (data.astype(np.float32) * scale + offset).astype(np.float32)


# --------------------------------------------------------------------------- JSON conversion


def to_jsonable(value: Any) -> Any:
    """Recursively convert enums (also as dict keys), tuples, numpy values and non-finite floats (None) for JSON."""

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, dict):
        return {str(to_jsonable(k)): to_jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]

    if isinstance(value, (set, frozenset)):
        return sorted(to_jsonable(v) for v in value)

    if isinstance(value, np.generic):
        return to_jsonable(value.item())

    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def _object_to_json(obj: ObjectAnnotation) -> dict[str, Any]:
    return {
        "object_id": obj.object_id,
        "label": obj.label.name,
        "kind": obj.kind.value,
        "zone": obj.zone.value if obj.zone else None,
        "asset_id": obj.asset_id,
        "center_m": obj.center_m,
        "size_m": obj.size_m,
        "boxes": {v.value: asdict(b) for v, b in obj.boxes.items()},
    }


def _object_from_json(d: dict[str, Any]) -> ObjectAnnotation:
    boxes = {
        ScanView(v): BoxAnnotation(
            box=tuple(b["box"]), visibility=b["visibility"], pixel_count=b["pixel_count"], difficult=b["difficult"]
        )
        for v, b in d["boxes"].items()
    }
    return ObjectAnnotation(
        object_id=d["object_id"],
        label=DetectionClass[d["label"]],
        kind=ObjectKind(d["kind"]),
        zone=ZoneKind(d["zone"]) if d["zone"] else None,
        asset_id=d["asset_id"],
        center_m=tuple(d["center_m"]),
        size_m=tuple(d["size_m"]),
        boxes=boxes,
    )


def _cameras_to_json(capture: CameraCapture) -> dict[str, Any]:
    return {
        "true_pose": asdict(capture.true_pose),
        "measured_pose": asdict(capture.measured_pose),
        "vehicle_length_m": capture.vehicle_length_m,
        "true_plate": capture.true_plate,
        "true_model_id": capture.true_model_id,
        "persons": {p.value: {str(k): asdict(v) for k, v in f.persons.items()} for p, f in capture.frames.items()},
        "plates": {p.value: asdict(f.plate) if f.plate else None for p, f in capture.frames.items()},
    }


def _visibility_from_json(d: dict[str, Any]) -> ObjectVisibility:
    return ObjectVisibility(
        box=tuple(d["box"]) if d["box"] else None,
        visible_fraction=d["visible_fraction"],
        visible_pixels=d.get("visible_pixels", 0),
    )


def _cameras_from_json(d: dict[str, Any], images: dict[CameraPosition, np.ndarray]) -> CameraCapture:
    frames = {}
    plates = d.get("plates", {})

    for name, persons in d["persons"].items():
        position = CameraPosition(name)
        plate = plates.get(name)
        frames[position] = CameraFrame(
            camera=position,
            image=images[position],
            persons={int(k): _visibility_from_json(v) for k, v in persons.items()},
            plate=_visibility_from_json(plate) if plate else None,
        )

    return CameraCapture(
        true_pose=StopPose(**d["true_pose"]),
        measured_pose=StopPose(**d["measured_pose"]),
        vehicle_length_m=d["vehicle_length_m"],
        frames=frames,
        true_plate=d.get("true_plate", ""),
        true_model_id=d.get("true_model_id", ""),
    )


def sample_record(sample: ScanSample) -> dict[str, Any]:
    """JSON-able description of a sample: everything except the image arrays."""
    return {
        "metadata": asdict(sample.metadata),
        "views": {
            v.value: {
                "shape": list(image.shape),
                "column_origin_m": image.column_origin_m,
                "column_pitch_m": image.column_pitch_m,
            }
            for v, image in sample.views.items()
        },
        "objects": [_object_to_json(o) for o in sample.objects],
        "cameras": _cameras_to_json(sample.cameras) if sample.cameras else None,
        "priors": {v.value: prior.model_id for v, prior in sample.priors.items()} if sample.priors else None,
    }


def sample_arrays(sample: ScanSample) -> dict[str, np.ndarray]:
    """Image arrays of a sample: 'view/<name>' uint16 (C, H, W), 'camera/<position>' uint8 (H, W), and with model
    priors 'reference/<name>' uint16 (C, H, W) and 'cavities/<name>' uint8 (H, W)."""
    arrays = {f"view/{v.value}": encode_image(v, image.data) for v, image in sample.views.items()}

    if sample.cameras:
        arrays.update({f"camera/{p.value}": f.image for p, f in sample.cameras.frames.items()})

    for view, prior in (sample.priors or {}).items():
        arrays[f"reference/{view.value}"] = encode_image(view, prior.reference)
        arrays[f"cavities/{view.value}"] = prior.cavities.astype(np.uint8)

    return arrays


def _priors_from_arrays(
    models: dict[str, str] | None, arrays: dict[str, np.ndarray]
) -> dict[ScanView, ModelPrior] | None:
    if not models:
        return None

    return {
        ScanView(name): ModelPrior(
            model_id=model_id,
            reference=decode_image(ScanView(name), arrays[f"reference/{name}"]),
            cavities=arrays[f"cavities/{name}"].astype(bool),
        )
        for name, model_id in models.items()
    }


def sample_from_record(record: dict[str, Any], arrays: dict[str, np.ndarray]) -> ScanSample:
    """Inverse of `sample_record` and `sample_arrays`."""
    views = {}

    for name, info in record["views"].items():
        view = ScanView(name)
        views[view] = ViewImage(
            view=view,
            data=decode_image(view, arrays[f"view/{name}"]),
            column_origin_m=info["column_origin_m"],
            column_pitch_m=info["column_pitch_m"],
        )

    camera_images = {CameraPosition(k.split("/", 1)[1]): v for k, v in arrays.items() if k.startswith("camera/")}
    metadata = dict(record["metadata"], seed=tuple(record["metadata"]["seed"]))
    cameras = _cameras_from_json(record["cameras"], camera_images) if record["cameras"] else None
    return ScanSample(
        metadata=SampleMetadata(**metadata),
        views=views,
        objects=[_object_from_json(o) for o in record["objects"]],
        cameras=cameras,
        priors=_priors_from_arrays(record.get("priors"), arrays),
    )


class SampleStore:
    """Reads and writes samples of one dataset directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.samples_dir = self.root / "samples"

    def write_manifest(self, description: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "format_version": FORMAT_VERSION,
            "encoding": {m.value: {"offset": o, "scale": s} for m, (o, s) in IMAGE_ENCODING.items()},
            **to_jsonable(description),
        }
        (self.root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def read_manifest(self) -> dict[str, Any] | None:
        path = self.root / MANIFEST_NAME
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def sample_ids(self) -> list[int]:
        return sorted(int(p.stem) for p in self.samples_dir.glob("*.json"))

    def write(self, sample: ScanSample) -> None:
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        stem = self.samples_dir / f"{sample.metadata.sample_id:06d}"
        np.savez_compressed(stem.with_suffix(".npz"), **sample_arrays(sample))
        stem.with_suffix(".json").write_text(json.dumps(sample_record(sample)), encoding="utf-8")

    def read_record(self, sample_id: int) -> dict[str, Any]:
        """A sample's annotations and metadata without its images (fast: for summaries and searches)."""
        return json.loads((self.samples_dir / f"{sample_id:06d}.json").read_text(encoding="utf-8"))

    def read_cameras(self, sample_id: int) -> CameraCapture | None:
        """A sample's stop-camera capture without its scan (fast: for the vehicle identifiers)."""
        stem = self.samples_dir / f"{sample_id:06d}"
        record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))

        if not record.get("cameras"):
            return None

        with np.load(stem.with_suffix(".npz")) as arrays:
            images = {CameraPosition(k.split("/", 1)[1]): arrays[k] for k in arrays.files if k.startswith("camera/")}

        return _cameras_from_json(record["cameras"], images=images)

    def read(self, sample_id: int) -> ScanSample:
        stem = self.samples_dir / f"{sample_id:06d}"
        record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))

        with np.load(stem.with_suffix(".npz")) as arrays:
            return sample_from_record(record, {k: arrays[k] for k in arrays.files})


class SampleSource(Protocol):
    """Indexed passages: a stored dataset (`StoredSamples`), a simulation (`data.generation.SimulatedSamples`) or
    any sequence of `ScanSample`."""

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> ScanSample: ...


class StoredSamples:
    """The samples of a generated dataset folder, by position in id order."""

    def __init__(self, root: str | Path, limit: int | None = None) -> None:
        """`limit` keeps the first samples by id, e.g. to train on a growing share of one dataset."""
        self.store = SampleStore(root)
        ids = self.store.sample_ids()

        if limit is not None and limit > len(ids):
            raise ValueError(f"{root} holds {len(ids)} samples, fewer than the {limit} asked for")

        self.ids = ids[:limit]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> ScanSample:
        return self.store.read(self.ids[index])
