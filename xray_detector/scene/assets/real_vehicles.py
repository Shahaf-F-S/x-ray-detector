"""Real vehicles: finite-element models of production vehicles converted by `importers.fe_vehicle`.

A converted model is loaded once per process (its part meshes are shared by every scene) and assembled per
scene: each front seat slides on its track and its back turns about the recliner hinge by the scene's amounts,
the fuel fills the tank to the scene's level, and an optional false floor is laid into the cargo space. The
seats, free volumes (zones), structure grid and cabin ceiling come from the conversion.

Model ids are `real_<type>/<key>`, e.g. `real_sedan/toyota_camry_2012`. Validation and test scenes use models of
their own (HELD_OUT_VEHICLES), so the detector is scored on vehicles it has never seen.
"""

import json
import os
from dataclasses import dataclass
from enum import Enum
from functools import cache, lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.geometry import AABB, Pose, box
from xray_detector.geometry.mesh import MeshSolid, SurfaceKind, TriangleMesh, voxel_surface
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.vehicles import (
    Powertrain,
    Seat,
    SeatPosition,
    Vehicle,
    VehicleModel,
    VehicleOptions,
    VehicleType,
)
from xray_detector.scene.labels import ZoneKind
from xray_detector.scene.objects import CeilingMap, StructureGrid, Zone

REAL_FAMILY_PREFIX: Final = "real_"
EXTERNAL_ENV: Final = "XRAY_DETECTOR_EXTERNAL"
LOADED_MODELS: Final = 3
"""Converted vehicles kept loaded at once: a model's meshes, and the hierarchies the GPU builds for them
(up to 0.75 GB for the largest), are freed when it leaves the cache; its geometry record stays."""
"""Folder of the downloaded models (default: `external/` at the project root)."""
CONVERTED_FOLDER: Final = "converted"
SEAT_BASE, SEAT_BACK = "seat_base", "seat_back"
FALSE_FLOOR_HEIGHT_M: Final = 0.22
FALSE_FLOOR_THICKNESS_M: Final = 0.012
FALSE_FLOOR_HALF_WIDTH_M: Final = 0.45
"""A false floor spans the cargo floor between the wheel arches."""


class VehicleSplit(Enum):
    """Whether the dataset splits share the converted vehicle models."""

    HELD_OUT = "held_out"
    """Validation and test scenes use models of their own (HELD_OUT_VEHICLES) that no training scene uses."""
    SHARED = "shared"
    """Every split uses every model."""


HELD_OUT_VEHICLES: Final = MappingProxyType(
    {
        AssetSplit.VALIDATION: ("dodge_neon_1996", "ford_f250_2006", "toyota_rav4_1997"),
        AssetSplit.TEST: ("ford_econoline_1999", "honda_accord_2014", "nissan_rogue_2020", "ram_1500_2018"),
    }
)
"""Converted models kept out of training, by split; every other model (also one converted later) is a training
model. Each held-out split has a sedan, an SUV and a pickup, the test split also a van. Models that look alike from
outside stay in one split: both Camrys, both Silverados with the C-1500, and the Venza with its Lotus redesigns are
training models."""


def external_root() -> Path:
    configured = os.environ.get(EXTERNAL_ENV)
    return Path(configured) if configured else Path(__file__).resolve().parents[3] / "external"


def converted_root() -> Path:
    return external_root() / CONVERTED_FOLDER


@dataclass(eq=False)
class RealVehicleAsset:
    """A converted model: part meshes and attributes, and its geometry record."""

    key: str
    meshes: list[TriangleMesh]
    kind: NDArray[np.int8]
    thickness: NDArray[np.float32]
    material: NDArray[np.int16]
    weights: NDArray[np.float32]
    roles: list[str]
    seats_of_parts: list[str]
    names: list[str]
    geometry: dict
    structure: StructureGrid
    tank: StructureGrid | None

    def part_solid(self, index: int, pose: Pose | None = None) -> MeshSolid:
        weights = self.weights[index]
        material = Material(int(self.material[index]))
        admixture = tuple((Material(m), float(weights[m])) for m in np.flatnonzero(weights) if m != material)
        solid = MeshSolid(
            mesh=self.meshes[index],
            kind=SurfaceKind(int(self.kind[index])),
            material=material,
            thickness_m=float(self.thickness[index]),
            density_scale=float(weights[material]),
            admixture=admixture,
            name=self.names[index],
        )
        return solid if pose is None else solid.transformed(pose)


def available_keys() -> list[str]:
    """Keys of the converted models present on this machine."""
    folder = converted_root()
    return (
        sorted(p.stem for p in folder.glob("*.json") if (folder / f"{p.stem}.npz").exists()) if folder.exists() else []
    )


@cache
def load_geometry(key: str) -> dict:
    """A converted model's geometry record (dimensions, seats, zones) without its meshes."""
    return json.loads((converted_root() / f"{key}.json").read_text(encoding="utf-8"))["geometry"]


@lru_cache(maxsize=LOADED_MODELS)
def load_asset(key: str) -> RealVehicleAsset:
    folder = converted_root()
    record = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
    arrays = np.load(folder / f"{key}.npz")
    vertex_starts, face_starts = arrays["vertex_starts"], arrays["face_starts"]
    vertices, faces = arrays["vertices"], arrays["faces"]
    meshes = [
        TriangleMesh(vertices[vertex_starts[i] : vertex_starts[i + 1]], faces[face_starts[i] : face_starts[i + 1]])
        for i in range(len(vertex_starts) - 1)
    ]
    geometry = record["geometry"]
    structure = StructureGrid(
        origin=np.asarray(arrays["structure_origin"], dtype=float),
        cell_m=float(arrays["structure_cell"]),
        solid=np.unpackbits(arrays["structure_bits"])[: int(np.prod(arrays["structure_shape"]))]
        .reshape(arrays["structure_shape"])
        .astype(bool),
    )
    tank = None

    if "tank_shape" in arrays.files:
        tank = StructureGrid(
            origin=np.asarray(arrays["tank_origin"], dtype=float),
            cell_m=float(arrays["tank_cell"]),
            solid=np.unpackbits(arrays["tank_bits"])[: int(np.prod(arrays["tank_shape"]))]
            .reshape(arrays["tank_shape"])
            .astype(bool),
        )

    return RealVehicleAsset(
        key=key,
        meshes=meshes,
        kind=arrays["kind"],
        thickness=arrays["thickness"],
        material=arrays["material"],
        weights=arrays["weights"],
        roles=[p["role"] for p in record["parts"]],
        seats_of_parts=[p["seat"] for p in record["parts"]],
        names=[p["name"] for p in record["parts"]],
        geometry=geometry,
        structure=structure,
        tank=tank,
    )


def model_id_of(key: str, vehicle_type: str) -> str:
    return f"{REAL_FAMILY_PREFIX}{vehicle_type}/{key}"


def is_real(model_id: str) -> bool:
    return model_id.startswith(REAL_FAMILY_PREFIX)


def key_of(model_id: str) -> str:
    return model_id.split("/", 1)[1]


@cache
def real_model(model_id: str) -> VehicleModel:
    g = load_geometry(key_of(model_id))
    front = [s for s in g["seats"] if s["row"] == 1] or g["seats"]
    rear = [s for s in g["seats"] if s["row"] == 2]
    driver = next((s for s in front if s["is_driver"]), front[0]) if front else None
    return VehicleModel(
        model_id=model_id,
        vehicle_type=VehicleType(g["vehicle_type"]),
        powertrain=Powertrain.COMBUSTION,
        width=g["width"],
        height=g["height"],
        wheelbase=g["wheelbase"],
        rear_overhang=g["rear_axle_x"],
        front_overhang=g["length"] - g["rear_axle_x"] - g["wheelbase"],
        ground_clearance=g["ground_clearance"],
        wheel_radius=g["wheel_radius"],
        tire_width=g["tire_width"],
        belt_height=g["belt_height"],
        hood_height=g["hood_height"],
        h_point_rise=(driver["h_point"][2] - driver["floor_z"]) if driver else 0.3,
        seat_rows=max((s["row"] for s in g["seats"]), default=1),
        rear_bench_seats=len(rear),
        backrest_angle_rad=driver["backrest_rad"] if driver else float(np.deg2rad(24.0)),
        body_gauge=g["body_gauge"],
        engine_block=Material.ALUMINIUM,
    )


def vehicle_split_of(key: str) -> AssetSplit:
    """The split a converted model belongs to (HELD_OUT_VEHICLES)."""
    return next((split for split, keys in HELD_OUT_VEHICLES.items() if key in keys), AssetSplit.TRAIN)


def real_models_by_type(split: AssetSplit | None = None) -> dict[VehicleType, list[str]]:
    """Model ids of the converted models of `split` (every model when None), by vehicle type."""
    models: dict[VehicleType, list[str]] = {}

    for key in available_keys():
        if split is not None and vehicle_split_of(key) != split:
            continue

        vehicle_type = load_geometry(key)["vehicle_type"]
        models.setdefault(VehicleType(vehicle_type), []).append(model_id_of(key, vehicle_type))

    return models


def build_real_vehicle(model: VehicleModel, options: VehicleOptions = VehicleOptions()) -> Vehicle:
    asset = load_asset(key_of(model.model_id))
    g = asset.geometry
    poses = _seat_poses(g["seats"], options=options)
    solids = []

    for index, role in enumerate(asset.roles):
        seat = asset.seats_of_parts[index]
        track, recline = poses.get(seat, (None, None))
        pose = (
            recline if role == SEAT_BACK and recline is not None else track if role in (SEAT_BASE, SEAT_BACK) else None
        )
        solids.append(asset.part_solid(index, pose=pose))

    solids += _fuel(asset, level=options.fuel_level)
    zones = [
        Zone(name=z["name"], kind=ZoneKind(z["kind"]), region=AABB(np.array(z["minimum"]), np.array(z["maximum"])))
        for z in g["zones"]
    ]

    if options.false_floor:
        panel, compartment = _false_floor(zones)

        if panel is not None:
            solids.append(panel)
            zones.append(compartment)

    return Vehicle(
        model=model,
        options=options,
        solids=solids,
        seats=_seats(g["seats"], options=options),
        zones=zones,
        structure=asset.structure,
        ceiling=CeilingMap(
            origin=np.asarray(g["grid_origin"][:2], dtype=float),
            cell_m=float(g["grid_m"]),
            height=np.asarray(g["ceiling"], dtype=float),
        ),
    )


def _front_adjustment(position: str, options: VehicleOptions) -> tuple[float, float]:
    """(track [m], extra recline [rad]) of a front seat in this scene."""
    side = 0 if position.endswith("left") else 1
    return options.front_seat_track_m[side], options.front_seat_recline_rad[side]


def _seat_poses(seats: list[dict], options: VehicleOptions) -> dict[str, tuple[Pose, Pose | None]]:
    """Per front seat: the track pose of its base and the pose of its back (track, then recline about the
    hinge)."""
    poses = {}

    for seat in seats:
        if seat["row"] != 1 or not seat["hinge"]:
            continue

        track, recline = _front_adjustment(seat["position"], options)
        slide = Pose(translation=np.array([track, 0.0, 0.0]))
        hinge = np.asarray(seat["hinge"]) + np.array([track, 0.0, 0.0])
        turn = Pose.from_euler(pitch=-recline)  # A positive recline turns the back rearwards about +y.
        about_hinge = Pose(translation=hinge).compose(turn).compose(Pose(translation=-hinge))
        poses[seat["position"]] = (slide, about_hinge.compose(slide))

    return poses


def _seats(seats: list[dict], options: VehicleOptions) -> list[Seat]:
    result = []

    for seat in seats:
        h_point = np.asarray(seat["h_point"], dtype=float)
        backrest = seat["backrest_rad"]

        if seat["row"] == 1 and seat["hinge"]:
            track, recline = _front_adjustment(seat["position"], options)
            hinge = np.asarray(seat["hinge"]) + np.array([track, 0.0, 0.0])
            turn = Pose.from_euler(pitch=-recline)
            h_point = hinge + turn.apply(h_point + np.array([track, 0.0, 0.0]) - hinge)
            backrest += recline

        result.append(
            Seat(
                position=SeatPosition(seat["position"]),
                row=seat["row"],
                h_point=h_point,
                floor_z=seat["floor_z"],
                knee_room_x=seat["knee_room_x"],
                is_driver=seat["is_driver"],
                backrest_rad=backrest,
            )
        )

    return result


def _fuel(asset: RealVehicleAsset, level: float) -> list[MeshSolid]:
    """Gasoline filling the tank's interior up to `level` of its volume (a closed voxel surface)."""
    tank = asset.tank

    if tank is None or level <= 0:
        return []

    filled = tank.solid.copy()
    per_layer = filled.sum(axis=(0, 1))
    cumulative = np.cumsum(per_layer)
    top = int(np.searchsorted(cumulative, level * cumulative[-1])) + 1
    filled[:, :, top:] = False

    if not filled.any():
        return []

    vertices, faces = voxel_surface(filled, origin=tank.origin, cell_m=tank.cell_m)
    return [MeshSolid(TriangleMesh(vertices, faces), kind=SurfaceKind.CLOSED, material=Material.GASOLINE, name="fuel")]


def _false_floor(zones: list[Zone]) -> tuple[object | None, Zone | None]:
    """A plywood panel raised over the cargo floor and the compartment it hides."""
    cargo = next((z for z in zones if z.kind == ZoneKind.CARGO_AREA), None)

    if cargo is None:
        return None, None

    lower, upper = cargo.region.minimum, cargo.region.maximum
    y_low, y_high = max(lower[1], -FALSE_FLOOR_HALF_WIDTH_M), min(upper[1], FALSE_FLOOR_HALF_WIDTH_M)
    z_panel = lower[2] + FALSE_FLOOR_HEIGHT_M
    center = np.array([0.5 * (lower[0] + upper[0]), 0.5 * (y_low + y_high), z_panel + 0.5 * FALSE_FLOOR_THICKNESS_M])
    size = np.array([upper[0] - lower[0] - 0.04, y_high - y_low, FALSE_FLOOR_THICKNESS_M])
    panel = box(center, size, Material.WOOD)
    compartment = Zone(
        name="false_floor",
        kind=ZoneKind.FALSE_FLOOR,
        region=AABB(np.array([lower[0] + 0.02, y_low, lower[2]]), np.array([upper[0] - 0.02, y_high, z_panel])),
    )
    return panel, compartment
