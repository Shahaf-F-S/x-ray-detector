"""Browsing of stored datasets: split discovery, a background index for filtering, records and rendered images.

A data directory is either one split (it holds `manifest.json`) or a parent of splits (`train/`, `validation/`,
`test/`, ...). Only the small JSON records are read to index a split; image arrays are decoded on request, one
array at a time.
"""

import io
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Final

import matplotlib
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from xray_detector.data.sample import HIGH_ENERGY, LOW_ENERGY
from xray_detector.data.storage import decode_image
from xray_detector.data.visualization import DISPLAY_ATTENUATION, backscatter_gray, dual_energy_rgb
from xray_detector.scanner.geometry import Modality, ScanView
from xray_detector.scene.labels import DetectionClass

MANIFEST: Final = "manifest.json"
SPLIT_ORDER: Final = ("train", "validation", "test")
"""Known split names, listed first and in this order; other dataset directories follow alphabetically."""
INDEX_WORKERS: Final = 8
RESIDUAL_RANGE: Final = 1.0
"""High-energy attenuation difference shown at full colour in residual images."""
CAVITY_TINT: Final = np.array([0.13, 0.83, 0.93])
CAVITY_OPACITY: Final = 0.45
DEFAULT_PAGE: Final = 200
THREATS: Final = frozenset(c for c in DetectionClass if c.is_threat)


class ImageMode(Enum):
    """How a view is drawn."""

    MATERIAL = "material"
    """Dual-energy pseudo-colour: orange organic, green mixed, blue metal (backscatter: grey)."""
    HIGH = "high"
    """High-energy transmission in grey (bright = transparent)."""
    LOW = "low"
    REFERENCE = "reference"
    """The identified model's empty reference, registered to the scan (needs model priors)."""
    RESIDUAL = "residual"
    """Scan minus reference at high energy: red is added material, blue is missing material."""
    CAVITIES = "cavities"
    """The model's normally empty volumes projected onto the scan."""


PRIOR_MODES: Final = frozenset({ImageMode.REFERENCE, ImageMode.RESIDUAL, ImageMode.CAVITIES})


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

    def __post_init__(self) -> None:
        self.samples_dir = self.root / "samples"
        self.ids = sorted(int(p.stem) for p in self.samples_dir.glob("*.json"))
        self._known = frozenset(self.ids)
        self.manifest = json.loads((self.root / MANIFEST).read_text(encoding="utf-8"))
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
            "model_prior": bool(manifest.get("prepared")),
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
        """One stored array ('view/<name>', 'reference/<name>', 'cavities/<name>', 'camera/<position>')."""

        with np.load(self._stem(sample_id).with_suffix(".npz")) as arrays:
            return arrays[key] if key in arrays.files else None

    def image_png(self, sample_id: int, view: ScanView, mode: ImageMode) -> bytes:
        stored = self.array(sample_id, key=f"view/{view.value}")

        if stored is None:
            raise KeyError(f"sample {sample_id} has no {view.value} view")

        scan = decode_image(view, stored)
        reference = self.array(sample_id, key=f"reference/{view.value}") if mode in PRIOR_MODES else None
        cavities = self.array(sample_id, key=f"cavities/{view.value}") if mode == ImageMode.CAVITIES else None

        if mode in PRIOR_MODES and reference is None:
            raise KeyError(f"sample {sample_id} has no model prior for {view.value}")

        prior = decode_image(view, reference) if reference is not None else None
        return png(render(scan, view=view, mode=mode, reference=prior, cavities=cavities))

    def camera_png(self, sample_id: int, position: str) -> bytes:
        frame = self.array(sample_id, key=f"camera/{position}")

        if frame is None:
            raise KeyError(f"sample {sample_id} has no {position} camera frame")

        return png(frame.astype(np.float32) / np.iinfo(np.uint8).max)

    def _stem(self, sample_id: int) -> Path:
        if sample_id not in self._known:
            raise KeyError(f"{self.name} has no sample {sample_id}")

        return self.samples_dir / f"{sample_id:06d}"


def render(
    scan: NDArray, view: ScanView, mode: ImageMode, reference: NDArray | None = None, cavities: NDArray | None = None
) -> NDArray:
    """(H, W, 3) or (H, W) image in 0..1 for one display mode."""

    if view.modality != Modality.TRANSMISSION:
        return backscatter_gray(scan)

    renderers: dict[ImageMode, Callable[[], NDArray]] = {
        ImageMode.MATERIAL: lambda: dual_energy_rgb(scan),
        ImageMode.HIGH: lambda: _transmission_gray(scan[HIGH_ENERGY]),
        ImageMode.LOW: lambda: _transmission_gray(scan[LOW_ENERGY]),
        ImageMode.REFERENCE: lambda: dual_energy_rgb(reference),
        ImageMode.RESIDUAL: lambda: _residual_rgb(scan[HIGH_ENERGY] - reference[HIGH_ENERGY]),
        ImageMode.CAVITIES: lambda: _tinted(_transmission_gray(scan[HIGH_ENERGY]), mask=cavities.astype(bool)),
    }
    return renderers[mode]()


def _transmission_gray(attenuation: NDArray) -> NDArray:
    return np.exp(-np.clip(attenuation, 0.0, None) / DISPLAY_ATTENUATION)


def _residual_rgb(difference: NDArray) -> NDArray:
    colormap = matplotlib.colormaps["RdBu_r"]
    return colormap(0.5 + 0.5 * np.clip(difference / RESIDUAL_RANGE, -1.0, 1.0))[..., :3]


def _tinted(gray: NDArray, mask: NDArray) -> NDArray:
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    rgb[mask] = (1 - CAVITY_OPACITY) * rgb[mask] + CAVITY_OPACITY * CAVITY_TINT
    return rgb


def png(image: NDArray) -> bytes:
    """Encode a 0..1 grey (H, W) or colour (H, W, 3) image."""
    pixels = np.round(np.clip(image, 0.0, 1.0) * np.iinfo(np.uint8).max).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


class DataRoot:
    """The splits under a data directory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()

        if not self.path.is_dir():
            raise FileNotFoundError(f"no data directory at {self.path}")

        self.splits = {s.name: s for s in (SplitIndex(name, root) for name, root in _split_dirs(self.path))}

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
