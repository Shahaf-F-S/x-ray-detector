"""3-D descriptions of the catalogue's vehicle and human models for the viewer (JSON-able).

A solid is sent as its primitive (box, ellipsoid or cylinder), centre, half extents, rotation (rows of the 3x3
matrix whose columns are the local axes) and material. Air solids (hollows) are left out.
"""

from dataclasses import asdict
from enum import Enum
from typing import Any, Final

import numpy as np

from xray_detector.geometry import Solid
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import AssetCatalog
from xray_detector.scene.assets.fleet import build_vehicle, model_from_id
from xray_detector.scene.assets.humans import (
    HUMAN_FAMILY,
    HumanPose,
    PoseAngles,
    SeatFit,
    build_human,
    sample_body_shape,
    sample_pose_angles,
)
from xray_detector.scene.assets.vehicles import VehicleOptions, VehicleType
from xray_detector.scene.labels import DetectionClass

MATERIAL_COLORS: Final = {
    Material.STEEL: "#8b95a5",
    Material.ALUMINIUM: "#c7ced8",
    Material.CAST_IRON: "#5b6270",
    Material.COPPER: "#c87533",
    Material.LEAD: "#7c6fb0",
    Material.BRASS: "#c9a227",
    Material.GLASS: "#9fd3e6",
    Material.RUBBER: "#2b2d31",
    Material.POLYPROPYLENE: "#4b5563",
    Material.POLYAMIDE: "#6b7280",
    Material.POLYURETHANE_FOAM: "#a08a6c",
    Material.FABRIC: "#8a7a6a",
    Material.WOOD: "#a0703c",
    Material.PAPER: "#e8e2d0",
    Material.WATER: "#4f9fe0",
    Material.GASOLINE: "#e0b84f",
    Material.BATTERY_ACID: "#b4d455",
    Material.LI_ION_CELL: "#3f7d5a",
    Material.ELECTRONICS: "#2f855a",
    Material.SOFT_TISSUE: "#e0a989",
    Material.LUNG: "#f2c4c4",
    Material.CORTICAL_BONE: "#f4f1e6",
    Material.SPONGY_BONE: "#e6dcc4",
    Material.FOOD: "#d9a55b",
    Material.PROPANE: "#cfd8dc",
    Material.PLASTIC_EXPLOSIVE: "#f97316",
    Material.TNT: "#ea580c",
    Material.ANFO: "#fb923c",
}
CLASS_COLORS: Final = {
    DetectionClass.OCCUPANT: "#38bdf8",
    DetectionClass.HIDDEN_PERSON: "#ef4444",
    DetectionClass.WEAPON: "#facc15",
    DetectionClass.EXPLOSIVE: "#d946ef",
    DetectionClass.HEAVY_METAL: "#84cc16",
}
DISPLAY_SEAT_HIP_HEIGHT_M: Final = 0.32
"""Hip height above the floor assumed when a seated body is shown on its own."""


def solid_payload(solid: Solid) -> dict[str, Any]:
    return {
        "shape": solid.shape.name.lower(),
        "center": np.round(solid.center, 5).tolist(),
        "half": np.round(solid.half_extents, 5).tolist(),
        "rotation": np.round(solid.rotation, 6).tolist(),
        "material": solid.material.name,
        "inner": solid.displaced != Material.AIR,
    }


def solids_payload(solids: list[Solid]) -> list[dict[str, Any]]:
    return [solid_payload(s) for s in solids if s.material != Material.AIR]


def _plain(value: Any) -> Any:
    """Dataclass field values as JSON: enums by value, floats rounded."""

    if isinstance(value, Enum):
        return value.value if isinstance(value.value, str) else value.name

    if isinstance(value, float):
        return round(value, 4)

    return value


def vehicle_payload(model_id: str, options: VehicleOptions = VehicleOptions()) -> dict[str, Any]:
    """A catalogue vehicle with its seats and zones, built with `options` (as in a sample)."""
    model = model_from_id(model_id)
    vehicle = build_vehicle(model, options)
    family, variant = model_id.split("/")
    return {
        "model_id": model_id,
        "split": AssetCatalog().split_of(family, int(variant)).value,
        "model": {k: _plain(v) for k, v in asdict(model).items()} | {"length": round(model.length, 4)},
        "options": {k: _plain(v) for k, v in asdict(options).items()},
        "bounds": [vehicle.bounds.minimum.round(4).tolist(), vehicle.bounds.maximum.round(4).tolist()],
        "solids": solids_payload(vehicle.solids),
        "seats": [
            {
                "position": s.position.value,
                "row": s.row,
                "h_point": np.round(s.h_point, 4).tolist(),
                "floor_z": round(s.floor_z, 4),
                "is_driver": s.is_driver,
            }
            for s in vehicle.seats
        ],
        "zones": [
            {
                "name": z.name,
                "kind": z.kind.value,
                "min": z.region.minimum.round(4).tolist(),
                "max": z.region.maximum.round(4).tolist(),
            }
            for z in vehicle.zones
        ],
    }


def human_payload(variant: int, pose: HumanPose, seed: int = 0) -> dict[str, Any]:
    """A catalogue body in `pose`; `seed` draws the pose's natural variation (joint angles)."""
    rng = np.random.default_rng(seed)
    shape = sample_body_shape(variant)
    seat = SeatFit(hip_above_floor=DISPLAY_SEAT_HIP_HEIGHT_M, is_driver=False) if pose == HumanPose.SEATED else None
    angles = sample_pose_angles(pose, rng=rng, seat=seat, shape=shape)
    template = build_human(shape, angles=angles, pose=pose, rng=rng)
    return {
        "asset_id": shape.asset_id,
        "variant": variant,
        "split": AssetCatalog().split_of(HUMAN_FAMILY, variant).value,
        "shape": {k: _plain(v) for k, v in asdict(shape).items()},
        "pose": pose.value,
        "seed": seed,
        "angles": _angles_table(angles),
        "solids": solids_payload(list(template.solids)),
    }


def _angles_table(angles: PoseAngles) -> list[list]:
    """[label, value, unit] rows of a pose: angles in degrees, knee spread in cm."""
    rows = [
        ["trunk pitch", np.rad2deg(angles.trunk_pitch), "°"],
        ["trunk lean", np.rad2deg(angles.trunk_roll), "°"],
        ["head turn", np.rad2deg(angles.head_yaw), "°"],
        ["head tilt", np.rad2deg(angles.head_pitch), "°"],
    ]

    for side in ("left", "right"):
        arm, leg = getattr(angles, f"{side}_arm"), getattr(angles, f"{side}_leg")
        rows += [
            [f"{side} upper arm", np.rad2deg(arm.upper), "°"],
            [f"{side} forearm", np.rad2deg(arm.fore), "°"],
            [f"{side} thigh", np.rad2deg(leg.thigh), "°"],
            [f"{side} shank", np.rad2deg(leg.shank), "°"],
            [f"{side} knee spread", 100 * leg.spread, "cm"],
        ]

    return [[label, round(float(value), 1), unit] for label, value, unit in rows]


def catalog_payload() -> dict[str, Any]:
    """Every vehicle model and body of the catalogue with its split, and the colour tables."""
    catalog = AssetCatalog()
    vehicles = []

    for vehicle_type in VehicleType:
        for variant in range(catalog.variants_per_family):
            model = model_from_id(f"vehicle_{vehicle_type.value}/{variant:03d}")
            vehicles.append(
                {
                    "model_id": model.model_id,
                    "type": vehicle_type.value,
                    "variant": variant,
                    "split": catalog.split_of(f"vehicle_{vehicle_type.value}", variant).value,
                    "powertrain": model.powertrain.value,
                    "length": round(model.length, 3),
                    "width": round(model.width, 3),
                    "height": round(model.height, 3),
                    "seat_rows": model.seat_rows,
                }
            )

    humans = []

    for variant in range(catalog.count(HUMAN_FAMILY)):
        shape = sample_body_shape(variant)
        humans.append(
            {
                "variant": variant,
                "asset_id": shape.asset_id,
                "split": catalog.split_of(HUMAN_FAMILY, variant).value,
                "stature": round(shape.stature, 3),
                "girth": round(shape.girth, 3),
                "is_child": shape.is_child,
                "sex": shape.sex.value,
                "sitting_ratio": round(shape.sitting_ratio, 3),
                "abdomen": round(shape.abdomen, 2),
            }
        )

    return {
        "vehicles": vehicles,
        "humans": humans,
        "poses": [p.value for p in HumanPose],
        "material_colors": {m.name: c for m, c in MATERIAL_COLORS.items()},
        "class_colors": {c.name: v for c, v in CLASS_COLORS.items()},
    }
