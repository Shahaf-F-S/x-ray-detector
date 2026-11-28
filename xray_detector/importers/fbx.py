"""Binary FBX files (the 3-D exchange format of game asset packs, versions 7.x).

A file is a tree of records, each with a name, a list of values (numbers, strings, numeric arrays, often
zlib-compressed) and child records. The meshes are read from it:
* `Objects` holds the models (scene nodes with a local transform), their geometries (control points and polygons,
  with UV coordinates and material indices per polygon) and their materials;
* `Connections` links a geometry and its materials to a model, and a model to its parent.
Every model's polygons are triangulated, placed by its world transform (its parents' transforms, then its own),
turned to y up (the file's GlobalSettings name its up axis) and split by material.
"""

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

MAGIC: Final = b"Kaydara FBX Binary  \x00"
HEADER_BYTES: Final = 27
VERSION_OFFSET: Final = 23
WIDE_RECORDS_VERSION: Final = 7500
"""From this version on, record headers hold 64-bit offsets."""
SCALARS: Final = {
    b"Y": struct.Struct("<h"),
    b"C": struct.Struct("<?"),
    b"I": struct.Struct("<i"),
    b"F": struct.Struct("<f"),
    b"D": struct.Struct("<d"),
    b"L": struct.Struct("<q"),
}
ARRAYS: Final = {b"f": np.float32, b"d": np.float64, b"l": np.int64, b"i": np.int32, b"b": np.bool_}
ARRAY_HEADER: Final = struct.Struct("<III")
"""Element count, encoding (1: zlib) and stored byte length of an array value."""
BYTES_LENGTH: Final = struct.Struct("<I")
NAME_SEPARATOR: Final = "\x00\x01"
"""Object names are stored as 'name' + this + 'class'."""
ROTATION_ORDERS: Final = ("xyz", "xzy", "yzx", "yxz", "zxy", "zyx")
"""FBX rotation orders 0-5 (eEulerXYZ, ...) as extrinsic Euler sequences: XYZ rotates about x first."""
ROOT_ID: Final = 0
AXIS_DEFAULTS: Final = (("Coord", 0), ("Up", 1), ("Front", 2))
"""GlobalSettings axes (right, up, front) and their defaults (x, y, z)."""


@dataclass
class FbxRecord:
    name: str
    values: list
    children: list[FbxRecord]

    def child(self, name: str) -> FbxRecord | None:
        return next((c for c in self.children if c.name == name), None)

    def all(self, name: str) -> list[FbxRecord]:
        return [c for c in self.children if c.name == name]

    def array(self, name: str) -> NDArray | None:
        record = self.child(name)
        return None if record is None else np.asarray(record.values[0])

    def text(self, name: str, default: str = "") -> str:
        record = self.child(name)
        return default if record is None else str(record.values[0])


class _Parser:
    """Reads the records of a file's bytes."""

    def __init__(self, data: bytes, wide: bool) -> None:
        self.data = data
        self.header = struct.Struct("<QQQ" if wide else "<III")

    def records(self, offset: int, end: int) -> list[FbxRecord]:
        """The records from `offset` to `end` or to the null record that closes a list."""
        records = []

        while offset < end:
            record, offset = self.record(offset)

            if record is None:
                break

            records.append(record)

        return records

    def record(self, offset: int) -> tuple[FbxRecord | None, int]:
        end, count, _ = self.header.unpack_from(self.data, offset)
        offset += self.header.size
        name_length = self.data[offset]

        if end == 0:
            return None, offset + 1

        name = self.data[offset + 1 : offset + 1 + name_length].decode("ascii")
        offset += 1 + name_length
        values = []

        for _ in range(count):
            value, offset = self.value(offset)
            values.append(value)

        return FbxRecord(name, values=values, children=self.records(offset, end=end)), end

    def value(self, offset: int) -> tuple[object, int]:
        code = self.data[offset : offset + 1]
        offset += 1

        if code in SCALARS:
            scalar = SCALARS[code]
            return scalar.unpack_from(self.data, offset)[0], offset + scalar.size

        if code in ARRAYS:
            count, encoding, size = ARRAY_HEADER.unpack_from(self.data, offset)
            offset += ARRAY_HEADER.size
            raw = self.data[offset : offset + size]
            raw = zlib.decompress(raw) if encoding else raw
            return np.frombuffer(raw, dtype=ARRAYS[code], count=count), offset + size

        size = BYTES_LENGTH.unpack_from(self.data, offset)[0]
        offset += BYTES_LENGTH.size
        raw = self.data[offset : offset + size]
        return (raw.decode("utf-8", errors="replace") if code == b"S" else raw), offset + size


def read_records(path: Path) -> list[FbxRecord]:
    """The top-level records of a binary FBX file."""
    data = path.read_bytes()

    if not data.startswith(MAGIC):
        raise ValueError(f"{path} is not a binary FBX file")

    version = struct.unpack_from("<I", data, VERSION_OFFSET)[0]
    return _Parser(data, wide=version >= WIDE_RECORDS_VERSION).records(HEADER_BYTES, end=len(data))


@dataclass
class FbxMesh:
    """The triangles of one model with one material, in the file's world frame."""

    model: str
    material: str
    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]
    uv: NDArray[np.float64] | None
    """(triangles, 3 corners, u v) texture coordinates, or None for a mesh without them."""


@dataclass
class _Object:
    id: int
    name: str
    record: FbxRecord


def _objects(records: list[FbxRecord], kind: str) -> dict[int, _Object]:
    root = next(r for r in records if r.name == "Objects")
    return {
        int(r.values[0]): _Object(int(r.values[0]), name=str(r.values[1]).split(NAME_SEPARATOR)[0], record=r)
        for r in root.all(kind)
    }


def _properties(record: FbxRecord) -> dict[str, list]:
    """A model's Properties70: name -> values."""
    table = record.child("Properties70")
    return {} if table is None else {str(p.values[0]): p.values[4:] for p in table.all("P")}


def _translation(offset: list | tuple) -> NDArray[np.float64]:
    matrix = np.eye(4)
    matrix[:3, 3] = offset
    return matrix


def _rotation(degrees: list | tuple, order: str = ROTATION_ORDERS[0]) -> NDArray[np.float64]:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler(order, degrees, degrees=True).as_matrix()
    return matrix


def _scaling(factors: list | tuple) -> NDArray[np.float64]:
    return np.diag([*factors, 1.0])


def local_transform(record: FbxRecord) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A model's transform relative to its parent (T Roff Rp Rpre R Rpost^-1 Rp^-1 Soff Sp S Sp^-1), and the
    geometric transform that places its own geometry only (not its children)."""
    props = _properties(record)
    zero, one = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    order = ROTATION_ORDERS[int(props.get("RotationOrder", [0])[0]) % len(ROTATION_ORDERS)]
    pivot = props.get("RotationPivot", zero)
    scaling_pivot = props.get("ScalingPivot", zero)
    local = (
        _translation(props.get("Lcl Translation", zero))
        @ _translation(props.get("RotationOffset", zero))
        @ _translation(pivot)
        @ _rotation(props.get("PreRotation", zero))
        @ _rotation(props.get("Lcl Rotation", zero), order=order)
        @ np.linalg.inv(_rotation(props.get("PostRotation", zero)))
        @ _translation(np.negative(pivot))
        @ _translation(props.get("ScalingOffset", zero))
        @ _translation(scaling_pivot)
        @ _scaling(props.get("Lcl Scaling", one))
        @ _translation(np.negative(scaling_pivot))
    )
    geometric = (
        _translation(props.get("GeometricTranslation", zero))
        @ _rotation(props.get("GeometricRotation", zero))
        @ _scaling(props.get("GeometricScaling", one))
    )
    return local, geometric


def _polygon_corners(polygon_vertex_index: NDArray[np.int32]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Fan triangulation of the polygons: (triangles, 3) positions in the polygon-vertex list, and the polygon of
    each triangle. A polygon's last index is stored negated minus one."""
    ends = polygon_vertex_index < 0
    polygon = np.concatenate([[0], np.cumsum(ends)[:-1]])
    starts = np.flatnonzero(np.concatenate([[True], ends[:-1]]))
    first = starts[polygon]
    position = np.arange(len(polygon_vertex_index))
    fan = (position > first) & ~ends
    corners = np.stack([first[fan], position[fan], position[fan] + 1], axis=1)
    return corners, polygon[position[fan]]


def _layer_values(
    layer: FbxRecord, values: str, index: str, corners: NDArray[np.int64], points: NDArray[np.int64], width: int
) -> NDArray:
    """A layer element's values at the triangle corners (by polygon vertex or by control point, direct or
    indexed)."""
    data = layer.array(values).reshape(-1, width)
    at = corners if layer.text("MappingInformationType") == "ByPolygonVertex" else points

    if layer.text("ReferenceInformationType") == "IndexToDirect":
        at = layer.array(index)[at]

    return data[at]


def _geometry_meshes(model: _Object, geometry: FbxRecord, materials: list[str], world: NDArray) -> list[FbxMesh]:
    vertices = geometry.array("Vertices").reshape(-1, 3)
    index = geometry.array("PolygonVertexIndex")
    points = np.where(index < 0, ~index, index).astype(np.int64)
    corners, polygon = _polygon_corners(index)
    faces = points[corners]
    placed = vertices @ world[:3, :3].T + world[:3, 3]
    uv_layer = geometry.child("LayerElementUV")
    uv = (
        None
        if uv_layer is None
        else _layer_values(uv_layer, values="UV", index="UVIndex", corners=corners, points=faces, width=2)
    )
    material_layer = geometry.child("LayerElementMaterial")
    slots = np.zeros(len(faces), dtype=np.int64)

    if material_layer is not None and material_layer.text("MappingInformationType") != "AllSame":
        slots = material_layer.array("Materials").astype(np.int64)[polygon]

    elif material_layer is not None:
        slots[:] = material_layer.array("Materials")[0]

    meshes = []

    for slot in np.unique(slots):
        chosen = slots == slot
        used, local = np.unique(faces[chosen], return_inverse=True)
        meshes.append(
            FbxMesh(
                model=model.name,
                material=materials[slot] if 0 <= slot < len(materials) else "",
                vertices=placed[used],
                faces=local.reshape(-1, 3),
                uv=None if uv is None else uv[chosen],
            )
        )

    return meshes


def _y_up(records: list[FbxRecord]) -> NDArray[np.float64]:
    """Rotation from the file's axes (GlobalSettings: its right, up and front axes) to x right, y up, z front."""
    settings = next((r for r in records if r.name == "GlobalSettings"), None)
    props = {} if settings is None else _properties(settings)
    rows = []

    for axis, default in AXIS_DEFAULTS:
        index = int(props.get(f"{axis}Axis", [default])[0])
        sign = int(props.get(f"{axis}AxisSign", [1])[0])
        rows.append(sign * np.eye(3)[index])

    return np.array(rows)


def read_meshes(path: Path) -> list[FbxMesh]:
    """Every model's triangles in the file's world frame turned y up, one mesh per model and material."""
    records = read_records(path)
    models = _objects(records, kind="Model")
    geometries = _objects(records, kind="Geometry")
    materials = _objects(records, kind="Material")
    links = [c.values for c in next(r for r in records if r.name == "Connections").all("C")]
    parent = {int(child): int(owner) for kind, child, owner, *_ in links if kind == "OO" and child in models}
    geometry_of = {int(owner): int(child) for kind, child, owner, *_ in links if kind == "OO" and child in geometries}
    materials_of: dict[int, list[str]] = {}

    for kind, child, owner, *_ in links:
        if kind == "OO" and child in materials:
            materials_of.setdefault(int(owner), []).append(materials[child].name)

    transforms = {key: local_transform(m.record) for key, m in models.items()}
    frame = np.eye(4)
    frame[:3, :3] = _y_up(records)
    meshes = []

    for key, model in models.items():
        if key not in geometry_of:
            continue

        world = transforms[key][1]
        node = key

        while node in models:
            world = transforms[node][0] @ world
            node = parent.get(node, ROOT_ID)

        world = frame @ world
        meshes += _geometry_meshes(
            model, geometry=geometries[geometry_of[key]].record, materials=materials_of.get(key, []), world=world
        )

    return meshes
