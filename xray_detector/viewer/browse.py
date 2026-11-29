"""Browsing of stored datasets: split discovery, a background index for filtering, records, rendered images and the
3-D input volume.

A data directory is either one split (it holds `manifest.json`) or a parent of splits (`train/`, `validation/`,
`test/`, ...). Only the small JSON records are read to index a split; image arrays are decoded on request, one
array at a time, and a passage's input volume (`volumetric.input_volume`) is computed when it is first asked for.
"""

import io
import json
import threading
from base64 import b64encode
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from xray_detector.data.sample import HIGH_ENERGY, LOW_ENERGY
from xray_detector.data.storage import SampleStore, decode_image
from xray_detector.data.visualization import (
    DISPLAY_ATTENUATION,
    RATIO_METAL,
    RATIO_ORGANIC,
    backscatter_gray,
    dual_energy_rgb,
)
from xray_detector.detection.encoding import EncodingSpec
from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.labels import DetectionClass
from xray_detector.volumetric.input_volume import InputVolume, VolumeLayer, input_volume

MANIFEST: Final = "manifest.json"
SPLIT_ORDER: Final = ("train", "validation", "test")
"""Known split names, listed first and in this order; other dataset directories follow alphabetically."""
INDEX_WORKERS: Final = 8
DEFAULT_PAGE: Final = 200
THREATS: Final = frozenset(c for c in DetectionClass if c.is_threat)
VOLUME_CACHE: Final = 4
"""Input volumes kept per split, for stepping back and forth through passages (about 7 MB each)."""
VOLUME_SCALE_PERCENTILE: Final = 99.5
"""A layer is sent relative to this percentile of its non-zero voxels, so the threshold spans the layer's own range."""
EMPTY_LAYER_SCALE: Final = 1.0
"""Scale of a layer without signal (the encoded inputs' full range)."""


class ImageMode(Enum):
    """How a view is drawn."""

    MATERIAL = "material"
    """Dual-energy pseudo-colour: orange organic, green mixed, blue metal (backscatter: grey)."""
    HIGH = "high"
    """High-energy transmission in grey (bright = transparent)."""
    LOW = "low"


class LabelFilter(Enum):
    """Sample filters by content."""

    ALL = "all"
    CLEAN = "clean"
    """No hidden person, weapon, explosive or lead."""
    ANY_THREAT = "threat"
    HIDDEN_PERSON = DetectionClass.HIDDEN_PERSON.name
    WEAPON = DetectionClass.WEAPON.name
    EXPLOSIVE = DetectionClass.EXPLOSIVE.name
    HEAVY_METAL = DetectionClass.HEAVY_METAL.name


@dataclass(frozen=True)
class SampleSummary:
    """What the sample list shows and filters on."""

    sample_id: int
    vehicle_type: str
    model_id: str
    labels: dict[str, int]
    """Object count per detection class name."""

    def matches(self, label: LabelFilter, vehicle_type: str | None) -> bool:
        if vehicle_type and self.vehicle_type != vehicle_type:
            return False

        threats = {c.name for c in THREATS} & set(self.labels)

        match label:
            case LabelFilter.ALL:
                return True
            case LabelFilter.CLEAN:
                return not threats
            case LabelFilter.ANY_THREAT:
                return bool(threats)
            case _:
                return label.value in self.labels


def summarize(record: dict[str, Any]) -> SampleSummary:
    labels: dict[str, int] = {}

    for obj in record["objects"]:
        labels[obj["label"]] = labels.get(obj["label"], 0) + 1

    metadata = record["metadata"]
    return SampleSummary(
        sample_id=int(metadata["sample_id"]),
        vehicle_type=metadata["vehicle_type"],
        model_id=metadata["vehicle_model_id"],
        labels=labels,
    )


@dataclass
class SplitIndex:
    """One stored split; its summaries are read in a background thread so browsing can start at once."""

    name: str
    root: Path
    summaries: list[SampleSummary] = field(default_factory=list)
    portal: PortalSpec = field(default_factory=PortalSpec)
    """The portal the split was scanned with (for the input volume's projection)."""

    def __post_init__(self) -> None:
        self.samples_dir = self.root / "samples"
        self.ids = sorted(int(p.stem) for p in self.samples_dir.glob("*.json"))
        self._known = frozenset(self.ids)
        self.manifest = json.loads((self.root / MANIFEST).read_text(encoding="utf-8"))
        self.store = SampleStore(self.root)
        self._volumes = lru_cache(maxsize=VOLUME_CACHE)(self._input_volume)
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._index, name=f"index-{self.name}", daemon=True)
        self._thread.start()

    def _index(self) -> None:
        with ThreadPoolExecutor(max_workers=INDEX_WORKERS) as pool:
            for summary in pool.map(self._summary, self.ids):
                with self._lock:
                    self.summaries.append(summary)

    def _summary(self, sample_id: int) -> SampleSummary:
        return summarize(self.record(sample_id))

    def wait(self, timeout_s: float | None = None) -> bool:
        self._thread.join(timeout_s)
        return not self._thread.is_alive()

    @property
    def ready(self) -> bool:
        return not self._thread.is_alive()

    def status(self) -> dict[str, Any]:
        manifest = self.manifest
        return {
            "name": self.name,
            "path": str(self.root),
            "count": len(self.ids),
            "indexed": len(self.summaries),
            "ready": self.ready,
            "views": manifest.get("views") or [],
            "cameras": bool(manifest.get("cameras")),
            "base_seed": manifest.get("base_seed"),
        }

    def query(
        self, label: LabelFilter = LabelFilter.ALL, vehicle_type: str | None = None, offset: int = 0, limit: int = 0
    ) -> dict[str, Any]:
        """A page of matching summaries (in id order) and the number of matches among the indexed samples."""

        with self._lock:
            indexed = list(self.summaries)

        matching = sorted((s for s in indexed if s.matches(label, vehicle_type)), key=lambda s: s.sample_id)
        page = matching[offset : offset + (limit or DEFAULT_PAGE)]
        return {
            **self.status(),
            "total": len(matching),
            "items": [asdict(s) for s in page],
            "vehicle_types": sorted({s.vehicle_type for s in indexed}),
        }

    def record(self, sample_id: int) -> dict[str, Any]:
        return json.loads(self._stem(sample_id).with_suffix(".json").read_text(encoding="utf-8"))

    def array(self, sample_id: int, key: str) -> NDArray | None:
        """One stored array ('view/<name>', 'camera/<position>')."""

        with np.load(self._stem(sample_id).with_suffix(".npz")) as arrays:
            return arrays[key] if key in arrays.files else None

    def image_png(self, sample_id: int, view: ScanView, mode: ImageMode) -> bytes:
        stored = self.array(sample_id, key=f"view/{view.value}")

        if stored is None:
            raise KeyError(f"sample {sample_id} has no {view.value} view")

        return png(render(decode_image(view, stored), view=view, mode=mode))

    def camera_png(self, sample_id: int, position: str) -> bytes:
        frame = self.array(sample_id, key=f"camera/{position}")

        if frame is None:
            raise KeyError(f"sample {sample_id} has no {position} camera frame")

        return png(frame.astype(np.float32) / np.iinfo(np.uint8).max)

    def volume_payload(self, sample_id: int, layer: VolumeLayer) -> dict[str, Any]:
        """One layer of the passage's input volume, what the 3-D detector receives, as base64 bytes (one per voxel,
        x slowest and z fastest): `values` in units of `scale` and, for transmission layers, `material` on the scale
        of the 2-D material colours (0 organic, 1 metal)."""
        volume = self._volumes(sample_id)
        values = volume.layers[layer]
        scale = robust_scale(values)
        payload = {
            "layer": layer.value,
            "shape": list(values.shape),
            "voxel_m": volume.spec.voxel_m,
            "minimum_m": list(volume.spec.minimum_m),
            "scale": scale,
            "values": voxel_bytes(values / scale),
        }

        if layer.is_transmission:
            payload["material"] = voxel_bytes(material_share(volume.material[layer]))

        return payload

    def _input_volume(self, sample_id: int) -> InputVolume:
        self._stem(sample_id)
        return input_volume(self.store.read(sample_id), portal=self.portal)

    def _stem(self, sample_id: int) -> Path:
        if sample_id not in self._known:
            raise KeyError(f"{self.name} has no sample {sample_id}")

        return self.samples_dir / f"{sample_id:06d}"


def render(scan: NDArray, view: ScanView, mode: ImageMode) -> NDArray:
    """(H, W, 3) or (H, W) image in 0..1 for one display mode."""

    if view.modality != Modality.TRANSMISSION:
        return backscatter_gray(scan)

    renderers: dict[ImageMode, Callable[[], NDArray]] = {
        ImageMode.MATERIAL: lambda: dual_energy_rgb(scan),
        ImageMode.HIGH: lambda: _transmission_gray(scan[HIGH_ENERGY]),
        ImageMode.LOW: lambda: _transmission_gray(scan[LOW_ENERGY]),
    }
    return renderers[mode]()


def _transmission_gray(attenuation: NDArray) -> NDArray:
    return np.exp(-np.clip(attenuation, 0.0, None) / DISPLAY_ATTENUATION)


def png(image: NDArray) -> bytes:
    """Encode a 0..1 grey (H, W) or colour (H, W, 3) image."""
    buffer = io.BytesIO()
    Image.fromarray(_bytes(image)).save(buffer, format="PNG")
    return buffer.getvalue()


def voxel_bytes(values: NDArray) -> str:
    """0..1 voxel values as base64 bytes, in the array's order."""
    return b64encode(_bytes(values).tobytes()).decode("ascii")


def _bytes(values: NDArray) -> NDArray[np.uint8]:
    return np.round(np.clip(values, 0.0, 1.0) * np.iinfo(np.uint8).max).astype(np.uint8)


def robust_scale(values: NDArray) -> float:
    """The VOLUME_SCALE_PERCENTILE of a layer's non-zero voxels."""
    signal = values[values > 0]
    return float(np.percentile(signal, VOLUME_SCALE_PERCENTILE)) if signal.size else EMPTY_LAYER_SCALE


def material_share(proxy: NDArray, encoding: EncodingSpec = EncodingSpec()) -> NDArray:
    """An encoded material proxy on the scale of the 2-D material colours: 0 organic, 1 metal."""
    ratio = encoding.ratio_low + proxy * (encoding.ratio_high - encoding.ratio_low)
    return np.clip((ratio - RATIO_ORGANIC) / (RATIO_METAL - RATIO_ORGANIC), 0.0, 1.0)


class DataRoot:
    """The splits under a data directory, scanned with `portal` (default: the reference portal)."""

    def __init__(self, path: str | Path, portal: PortalSpec | None = None) -> None:
        self.path = Path(path).resolve()

        if not self.path.is_dir():
            raise FileNotFoundError(f"no data directory at {self.path}")

        portal = portal or PortalSpec()
        self.splits = {
            s.name: s for s in (SplitIndex(name, root, portal=portal) for name, root in _split_dirs(self.path))
        }

        if not self.splits:
            raise FileNotFoundError(f"{self.path} holds no dataset (no {MANIFEST} in it or its sub-directories)")

    def split(self, name: str) -> SplitIndex:
        if name not in self.splits:
            raise KeyError(f"no split '{name}' (have: {', '.join(self.splits)})")

        return self.splits[name]


def _split_dirs(path: Path) -> list[tuple[str, Path]]:
    if (path / MANIFEST).exists():
        manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
        return [(manifest.get("split") or path.name, path)]

    found = {d.name: d for d in path.iterdir() if d.is_dir() and (d / MANIFEST).exists()}
    order = [n for n in SPLIT_ORDER if n in found] + sorted(n for n in found if n not in SPLIT_ORDER)
    return [(n, found[n]) for n in order]
