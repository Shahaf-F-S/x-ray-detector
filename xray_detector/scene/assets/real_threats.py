"""Converted 3-D models of weapons and explosives (`importers.threat_models`) as threat assets.

The models are listed per object kind. A kind with HELD_OUT_MIN or more models keeps one for the validation split
and one for the test split, so the detector is scored on weapon models it has never seen; a kind with fewer shares
its models with every split.
"""

import json
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.geometry.mesh import MeshSolid, SurfaceKind, TriangleMesh
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.real_vehicles import REAL_FAMILY_PREFIX, converted_root
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import AssetTemplate

THREATS_FOLDER: Final = "threats"
HELD_OUT_MIN: Final = 4
LOADED_THREATS: Final = 32


def threats_root() -> Path:
    return converted_root() / THREATS_FOLDER


@cache
def threat_records() -> dict[str, dict]:
    """Records (source, credits, parts) of the converted threat models, by key."""
    folder = threats_root()

    if not folder.exists():
        return {}

    return {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(folder.glob("*.json"))
        if (folder / f"{p.stem}.npz").exists()
    }


def threat_keys(kind: ObjectKind, split: AssetSplit) -> list[str]:
    """Converted models of a kind that a split may use."""
    keys = sorted(key for key, record in threat_records().items() if record["kind"] == kind.value)

    if len(keys) < HELD_OUT_MIN:
        return keys

    held_out = {AssetSplit.TEST: keys[-1:], AssetSplit.VALIDATION: keys[-2:-1]}
    return held_out.get(split, keys[:-2])


@dataclass(eq=False)
class ThreatAsset:
    key: str
    kind: ObjectKind
    meshes: list[TriangleMesh]
    weights: NDArray[np.float32]
    """(parts, materials) path-length weights."""
    names: list[str]


@lru_cache(maxsize=LOADED_THREATS)
def load_threat(key: str) -> ThreatAsset:
    record = threat_records()[key]

    with np.load(threats_root() / f"{key}.npz") as arrays:
        vertex_starts, face_starts = arrays["vertex_starts"], arrays["face_starts"]
        vertices, faces, weights = arrays["vertices"], arrays["faces"], arrays["weights"]

    meshes = [
        TriangleMesh(vertices[vertex_starts[i] : vertex_starts[i + 1]], faces[face_starts[i] : face_starts[i + 1]])
        for i in range(len(vertex_starts) - 1)
    ]
    return ThreatAsset(
        key=key,
        kind=ObjectKind(record["kind"]),
        meshes=meshes,
        weights=weights,
        names=[p["name"] for p in record["parts"]],
    )


def threat_template(key: str) -> AssetTemplate:
    """A converted model as an asset in its own frame (x along its length, z up)."""
    asset = load_threat(key)
    solids = tuple(_solid(mesh, weights=asset.weights[i], name=asset.names[i]) for i, mesh in enumerate(asset.meshes))
    return AssetTemplate(kind=asset.kind, asset_id=f"{REAL_FAMILY_PREFIX}{asset.kind.value}/{key}", solids=solids)


def _solid(mesh: TriangleMesh, weights: NDArray[np.float32], name: str) -> MeshSolid:
    material = Material(int(np.argmax(weights)))
    admixture = tuple((Material(m), float(weights[m])) for m in np.flatnonzero(weights) if m != material)
    return MeshSolid(
        mesh=mesh,
        kind=SurfaceKind.CLOSED,
        material=material,
        thickness_m=0.0,
        density_scale=float(weights[material]),
        admixture=admixture,
        name=name,
    )
