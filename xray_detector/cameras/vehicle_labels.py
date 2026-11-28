"""One naming of vehicle models for every identifier: the make, model and year a camera recognises.

Each converted vehicle model carries a recognition label (`VehicleSource.recognition_label`, e.g. "2012 Toyota
Camry"); models with the same exterior share one ("2009 Toyota Venza" for the baseline Venza and its two Lotus
low-mass variants), since a camera cannot tell them apart. All identifiers report their result with these labels,
so a closed-set classifier, the simulated recognizer and the open-vocabulary zero-shot identifier name a library
vehicle identically, and the evaluation compares them on the same terms. An open vocabulary file
(`configs/vehicle_names.txt`) adds vehicles the library has no model of.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Final

from xray_detector.importers.fe_vehicle import REAL_VEHICLE_SOURCES
from xray_detector.scene.assets.real_vehicles import is_real, real_models_by_type

VOCABULARY_FILE: Final = Path(__file__).resolve().parents[2] / "configs" / "vehicle_names.txt"
"""The project's open vocabulary: makes and models seen on the road, one per line."""
COMMENT: Final = "#"
SOURCES_BY_KEY: Final = {source.key: source for source in REAL_VEHICLE_SOURCES}


def vehicle_label(model_id: str) -> str:
    """The recognition label of a vehicle model id (procedural models: their type and catalogue number)."""
    family, _, key = model_id.partition("/")

    if is_real(model_id) and key in SOURCES_BY_KEY:
        return SOURCES_BY_KEY[key].recognition_label

    return f"{family.removeprefix('vehicle_')} (procedural model {key})"


def library_labels() -> list[str]:
    """The labels of the converted library's vehicles, once each (look-alikes share one)."""
    return list(dict.fromkeys(vehicle_label(model) for models in real_models_by_type().values() for model in models))


def read_vocabulary(path: str | Path = VOCABULARY_FILE) -> list[str]:
    """The names of an open vocabulary file (blank lines and # comments skipped)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.split(COMMENT, 1)[0].strip() for line in lines if line.split(COMMENT, 1)[0].strip()]


def open_vocabulary(library_labels: Sequence[str], names: Sequence[str]) -> list[str]:
    """`names` without those the library already covers: a generic name ("Toyota Camry") contained in a library
    label ("2012 Toyota Camry") would compete with it for the same vehicle."""
    library = [label.casefold() for label in library_labels]
    return [name for name in dict.fromkeys(names) if not any(name.casefold() in label for label in library)]
