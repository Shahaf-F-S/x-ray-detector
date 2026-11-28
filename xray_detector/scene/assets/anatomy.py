"""Anatomical people: Anny bodies (any age, sex and build, posable) carrying the ICRP reference anatomy.

A person is a closed skin surface filled with a muscle-and-fat mixture (its fat share from the body-fat estimate
of the person's BMI, age and sex), and inside it the phantom's skeleton (cortical bone, spongiosa, marrow
cavities), lungs, airways, brain, heart, liver, kidneys, spleen, stomach and bowel contents and bladder, carried
by Anny's skeleton (`importers.anatomy_rig`) and kept inside the skin.

Bodies come from Anny's population model (calibrated on WHO height-for-age data); the catalogue keeps people
of at least `MIN_AGE_YEARS` (younger children travel in child seats). Poses are built from joint angles:
seated in a given seat (trunk on the backrest, thighs on the cushion, feet on the floor when they reach it,
hands on the wheel, lap, armrest or a phone), or hidden (lying, curled up, crouched).

Frames: Anny's body frame has x to the body's left, -y forward and z up; a template is returned in the vehicle's
axes (x forward, y left, z up) with its origin at the hip joints' midpoint (the H-point).
"""

import json
import zlib
from dataclasses import dataclass, field
from enum import Enum
from functools import cache
from pathlib import Path
from typing import Final

import anny
import anny.shape_distribution
import numpy as np
import torch
from numpy.typing import NDArray
from scipy import sparse

from xray_detector.geometry import MeshSolid, Pose, SurfaceKind, TriangleMesh, rotation_from_euler
from xray_detector.geometry.mesh_queries import pushed_inside
from xray_detector.importers.anatomy_rig import bone_lengths
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import asset_id
from xray_detector.scene.assets.humans import DRIVER_BOTH_HANDS_ON_WHEEL, PASSENGER_HAND_WEIGHTS, ArmRest, HumanPose
from xray_detector.scene.assets.real_vehicles import converted_root
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import AssetTemplate

ANATOMY_FAMILY: Final = "anatomy"
MIN_AGE_YEARS: Final = 4.0
ADULT_AGE_YEARS: Final = 18.0
SKINNING_DEVICE: Final = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INSIDE_MARGIN_M: Final = 0.004
"""Organ and bone surfaces are kept at least this far inside the skin."""
TISSUE_DENSITY_G_CM3: Final = 0.985
"""Mean body density used for mass and BMI from the body volume."""
ANNY_REST_ARM_ABDUCTION_DEG: Final = 42.0
"""Anny's rest pose holds the upper arms this far out from the trunk."""
ANKLE_HEIGHT_FRACTION: Final = 0.045
"""Ankle joint height above the sole as a fraction of stature."""
KNEE_CLEARANCE_M: Final = 0.07
"""The kneecap's reach beyond the knee joint, kept clear of the dashboard or seat ahead."""
DEG: Final = np.pi / 180.0
HIP = {1: "upperleg01.L", -1: "upperleg01.R"}
KNEE = {1: "lowerleg01.L", -1: "lowerleg01.R"}
ANKLE = {1: "foot.L", -1: "foot.R"}
SHOULDER = {1: "upperarm01.L", -1: "upperarm01.R"}
ELBOW = {1: "lowerarm01.L", -1: "lowerarm01.R"}
SPINE: Final = ("spine05", "spine04", "spine03", "spine02", "spine01")
NECK, HEAD = "neck01", "head"
SIDES: Final = (1, -1)
"""+1: the body's left (+x in Anny's frame), -1: its right."""


class AnatomySex(Enum):
    MALE = "male"
    FEMALE = "female"


@dataclass(frozen=True)
class AnatomicalBody:
    """One catalogue body: Anny's parameters and its measurements."""

    asset_id: str
    phenotype: tuple[tuple[str, float], ...]
    sex: AnatomySex
    age_years: float
    stature: float
    mass_kg: float
    fat_fraction: float
    """Fat share of the tissue around the organs."""

    @property
    def is_child(self) -> bool:
        return self.age_years < ADULT_AGE_YEARS


@dataclass(frozen=True)
class ArmPose:
    flexion: float
    """Upper arm raised forward from hanging [rad]."""
    abduction: float
    """Upper arm out from the trunk [rad]."""
    elbow: float
    """Elbow bend from straight [rad]."""


ARM_POSES: Final = {
    ArmRest.WHEEL: ArmPose(flexion=36 * DEG, abduction=14 * DEG, elbow=42 * DEG),
    ArmRest.LAP: ArmPose(flexion=2 * DEG, abduction=8 * DEG, elbow=30 * DEG),
    ArmRest.ARMREST: ArmPose(flexion=-4 * DEG, abduction=22 * DEG, elbow=52 * DEG),
    ArmRest.PHONE: ArmPose(flexion=14 * DEG, abduction=12 * DEG, elbow=112 * DEG),
}
"""Upper arm forward raise and spread, and elbow bend, relative to the reclined trunk (Anny's rest forearm is
already bent forward): hands on the wheel a little below the shoulders, on the thighs, on the door armrest, at
the ear."""
ARM_JITTER: Final = 6 * DEG


@dataclass(frozen=True)
class SeatGeometry:
    """What a seat imposes on a seated pose."""

    backrest: float
    """Trunk angle behind vertical [rad]."""
    hip_above_floor: float
    knee_room: float
    """Horizontal room from the H-point to the dashboard or seat ahead [m]."""


@dataclass(frozen=True)
class BodyPose:
    """Joint rotations (Anny's local reference frames) and the body's turn in the vehicle."""

    rotations: tuple[tuple[str, tuple[float, float, float]], ...]
    """(bone, (rx, ry, rz)) rotation angles about the bone's reference x, y and z axes [rad]."""
    recline: float = 0.0
    """Whole-body turn backwards about the hip axis [rad] (the trunk's angle behind vertical)."""
    lie: float = 0.0
    """Whole-body turn onto the back (pi/2 lies supine) [rad]."""
    side: float = 0.0
    """Whole-body roll onto a side [rad]."""


# --------------------------------------------------------------------------- the model


class _Anny:
    """The Anny model and the two rigged anatomies (loaded once per process)."""

    def __init__(self, folder: Path) -> None:
        self.model = anny.Anny()
        self.labels = list(self.model.bone_labels)
        self.distribution = anny.shape_distribution.SimpleShapeDistribution(self.model)
        self.rigs = {sex: _load_rig(folder / f"anatomy_{sex.value}.npz") for sex in AnatomySex}
        faces = np.asarray(self.model.faces)
        self.skin_faces = _largest_component(faces)

    def bone(self, name: str) -> int:
        return self.labels.index(name)


@dataclass
class _Organ:
    name: str
    faces: NDArray[np.int32]
    bones: NDArray[np.int16]
    weights: NDArray[np.float32]
    local: NDArray[np.float32]
    composition: tuple[tuple[Material, float], ...]
    container: str


@dataclass
class _Rig:
    organs: list[_Organ]
    bone_lengths: NDArray[np.float32]
    bones: torch.Tensor
    """(V, K) bone indices of all organ vertices, organ after organ, on the compute device."""
    weights: torch.Tensor
    local: torch.Tensor
    starts: NDArray[np.int64]
    """First vertex row of each organ (and the total at the end)."""


def _load_rig(path: Path) -> _Rig:
    arrays = np.load(path)
    table = json.loads(arrays["table"].tobytes().decode())
    organs = [
        _Organ(
            name=entry["name"],
            faces=arrays[f"{index}_faces"],
            bones=arrays[f"{index}_bones"].astype(np.int64),
            weights=arrays[f"{index}_weights"],
            local=arrays[f"{index}_local"],
            composition=tuple((Material[m], float(w)) for m, w in entry["composition"]),
            container=entry["container"],
        )
        for index, entry in enumerate(table["organs"])
    ]
    as_tensor = lambda name, dtype: torch.as_tensor(
        np.concatenate([getattr(o, name) for o in organs]), dtype=dtype, device=SKINNING_DEVICE
    )  # noqa: E731
    return _Rig(
        organs=organs,
        bone_lengths=arrays["bone_lengths"],
        bones=as_tensor("bones", torch.int64),
        weights=as_tensor("weights", torch.float32),
        local=as_tensor("local", torch.float32),
        starts=np.cumsum([0] + [len(o.local) for o in organs]),
    )


def _largest_component(faces: NDArray[np.int64]) -> NDArray[np.int32]:
    """The faces of the body surface (Anny's eyes and teeth are separate closed pieces)."""
    n = int(faces.max()) + 1
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    labels = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)))[1]
    body = np.argmax(np.bincount(labels))
    return faces[labels[faces[:, 0]] == body].astype(np.int32)


@cache
def _anny() -> _Anny:
    return _Anny(converted_root())


def anatomy_available() -> bool:
    folder = converted_root()
    return all((folder / f"anatomy_{sex.value}.npz").exists() for sex in AnatomySex)


# --------------------------------------------------------------------------- catalogue


@cache
def anatomical_body(variant: int) -> AnatomicalBody:
    """Catalogue body `variant`: a person of at least MIN_AGE_YEARS from Anny's population model."""
    model = _anny()
    generator_state = torch.get_rng_state()
    torch.manual_seed(zlib.crc32(f"{ANATOMY_FAMILY}/{variant}".encode()))

    try:
        while True:
            _, phenotype = model.distribution.sample(1)
            age = float(model.distribution.morphological_age_mapping.anny_to_morphological_age(phenotype["age"])[0])

            if age >= MIN_AGE_YEARS:
                break

    finally:
        torch.set_rng_state(generator_state)

    values = {k: float(v[0]) for k, v in phenotype.items()}

    with torch.no_grad():
        output = model.model(phenotype_kwargs={k: torch.tensor([v]) for k, v in values.items()})

    vertices = output["vertices"][0].numpy()
    skin = TriangleMesh(vertices, model.skin_faces)
    stature = float(np.ptp(vertices[:, 2]))
    mass = skin.enclosed_volume * TISSUE_DENSITY_G_CM3 * 1000.0
    sex = AnatomySex.FEMALE if values["gender"] >= 0.5 else AnatomySex.MALE
    return AnatomicalBody(
        asset_id=asset_id(ANATOMY_FAMILY, variant),
        phenotype=tuple(sorted(values.items())),
        sex=sex,
        age_years=age,
        stature=stature,
        mass_kg=mass,
        fat_fraction=_fat_fraction(mass / stature**2, age=age, male=sex == AnatomySex.MALE),
    )


def _fat_fraction(bmi: float, age: float, male: bool) -> float:
    """Fat share of the tissue around the organs from body-fat estimates (Deurenberg 1991 for adults, 1991
    children's equation below 16), with the organs and skeleton taking about a fifth of the body mass."""
    sex = 1.0 if male else 0.0

    if age < 16.0:
        body_fat = 1.51 * bmi - 0.70 * age - 3.6 * sex + 1.4

    else:
        body_fat = 1.2 * bmi + 0.23 * age - 10.8 * sex - 5.4

    return float(np.clip(body_fat / 100.0 / 0.8, 0.05, 0.7))


# --------------------------------------------------------------------------- poses


def seated_pose(
    body: AnatomicalBody, seat: SeatGeometry, hands: tuple[ArmRest, ArmRest], rng: np.random.Generator
) -> BodyPose:
    """A seated pose for `seat`: trunk on the backrest, thighs on the cushion, feet on the floor if they reach
    it (children's legs hang), each arm in its posture, head and trunk with natural variation."""
    lengths = _segment_lengths(body)
    rotations: dict[str, tuple[float, float, float]] = {}

    for side in SIDES:
        thigh = (12.0 + rng.normal(0.0, 3.0)) * DEG  # Thigh rise above horizontal.
        reach = seat.knee_room - KNEE_CLEARANCE_M

        if lengths["thigh"] * np.cos(thigh) > reach > 0:  # Cramped: knees go up.
            thigh = float(np.arccos(np.clip(reach / lengths["thigh"], 0.0, 1.0)))

        drop = seat.hip_above_floor + lengths["thigh"] * np.sin(thigh) - ANKLE_HEIGHT_FRACTION * body.stature
        shin = float(np.arccos(np.clip(drop / lengths["shin"], -1.0, 1.0))) if drop < lengths["shin"] else 0.0
        hip_flexion = np.pi / 2 - seat.backrest + thigh
        knee = float(np.arccos(np.clip(np.sin(shin - thigh), -1.0, 1.0)))
        spread = rng.uniform(0.0, 6.0) * DEG
        rotations[HIP[side]] = (-hip_flexion, -side * spread, 0.0)
        rotations[KNEE[side]] = (knee, 0.0, 0.0)
        rotations[ANKLE[side]] = (-shin + rng.normal(0.0, 4.0) * DEG, 0.0, 0.0)

    for side, hand in zip(SIDES, hands):
        rotations.update(_arm(ARM_POSES[hand], side=side, rng=rng))

    slouch = rng.uniform(0.0, 8.0) * DEG
    lean = rng.normal(0.0, 3.0) * DEG

    for bone in SPINE:
        rotations[bone] = (slouch / len(SPINE), lean / len(SPINE), 0.0)

    rotations[NECK] = (rng.normal(4.0, 7.0) * DEG * 0.5, 0.0, rng.normal(0.0, 15.0) * DEG * 0.5)
    rotations[HEAD] = rotations[NECK]
    return BodyPose(rotations=tuple(rotations.items()), recline=seat.backrest)


def _arm(pose: ArmPose, side: int, rng: np.random.Generator) -> dict[str, tuple[float, float, float]]:
    jitter = lambda: rng.normal(0.0, ARM_JITTER)  # noqa: E731
    adduction = ANNY_REST_ARM_ABDUCTION_DEG * DEG - max(pose.abduction + 0.5 * jitter(), 0.0)
    return {
        SHOULDER[side]: (-(pose.flexion + jitter()), side * adduction, 0.0),
        ELBOW[side]: (-(pose.elbow + jitter()), 0.0, 0.0),
    }


def hidden_pose(kind: HumanPose, rng: np.random.Generator) -> BodyPose:
    """Lying on the back, curled up on a side, or crouched (kneeling, folded over the thighs)."""
    jitter = lambda degrees: rng.normal(0.0, degrees) * DEG  # noqa: E731
    rotations: dict[str, tuple[float, float, float]] = {}

    match kind:
        case HumanPose.LYING:
            for side in SIDES:
                rotations[SHOULDER[side]] = (jitter(5), side * (ANNY_REST_ARM_ABDUCTION_DEG - 8) * DEG, 0.0)
                rotations[ELBOW[side]] = (-abs(jitter(10)), 0.0, 0.0)

            return BodyPose(rotations=tuple(rotations.items()), lie=np.pi / 2 + jitter(2))
        case HumanPose.CURLED:
            for side in SIDES:
                rotations[HIP[side]] = (-(100 + jitter(10)) * DEG, 0.0, 0.0)
                rotations[KNEE[side]] = ((115 + jitter(10)) * DEG, 0.0, 0.0)
                rotations[SHOULDER[side]] = (-(70 + jitter(8)) * DEG, side * 30 * DEG, 0.0)
                rotations[ELBOW[side]] = (-(120 + jitter(10)) * DEG, 0.0, 0.0)

            for bone in SPINE:
                rotations[bone] = ((35 + jitter(6)) * DEG / len(SPINE), 0.0, 0.0)

            rotations[NECK] = ((20 + jitter(8)) * DEG, 0.0, 0.0)
            return BodyPose(rotations=tuple(rotations.items()), lie=np.pi / 2, side=np.pi / 2)
        case _:
            for side in SIDES:
                rotations[HIP[side]] = (-(120 + jitter(6)) * DEG, 0.0, 0.0)
                rotations[KNEE[side]] = ((140 + jitter(5)) * DEG, 0.0, 0.0)
                rotations[ANKLE[side]] = (40 * DEG, 0.0, 0.0)
                rotations[SHOULDER[side]] = (-(40 + jitter(6)) * DEG, side * 30 * DEG, 0.0)
                rotations[ELBOW[side]] = (-(80 + jitter(10)) * DEG, 0.0, 0.0)

            for bone in SPINE:
                rotations[bone] = ((60 + jitter(6)) * DEG / len(SPINE), 0.0, 0.0)

            return BodyPose(rotations=tuple(rotations.items()))


@cache
def _segment_lengths(body: AnatomicalBody) -> dict[str, float]:
    """Thigh (hip to knee) and shin (knee to ankle) lengths of a body."""
    model = _anny()

    with torch.no_grad():
        output = model.model(phenotype_kwargs={k: torch.tensor([v]) for k, v in body.phenotype})

    heads = output["rest_bone_heads"][0].numpy()
    hip, knee, ankle = (heads[model.bone(names[1])] for names in (HIP, KNEE, ANKLE))
    return {"thigh": float(np.linalg.norm(knee - hip)), "shin": float(np.linalg.norm(ankle - knee))}


# --------------------------------------------------------------------------- building


@dataclass
class PosedBody:
    """A posed body in the vehicle's axes, origin at the H-point."""

    skin: NDArray[np.float64]
    organs: dict[str, NDArray[np.float64]]
    head_top: NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))


def head_top(body: AnatomicalBody, pose: BodyPose) -> NDArray[np.float64]:
    """Highest skin point of a posed body (vehicle axes, from the H-point): checks head room before building."""
    return pose_body(body, pose, organs=False).head_top


def seated_hands(
    is_driver: bool, outboard_side: float, crowded: bool, rng: np.random.Generator
) -> tuple[ArmRest, ArmRest]:
    """(left, right) hand postures: drivers hold the wheel (usually with both hands), passengers rest their hands
    on the lap, the door armrest (outboard side, not on a crowded bench) or hold a phone."""
    postures = list(PASSENGER_HAND_WEIGHTS)
    weights = np.array([PASSENGER_HAND_WEIGHTS[p] for p in postures])
    hands = [postures[i] for i in rng.choice(len(postures), size=2, p=weights / weights.sum())]

    for index, side in enumerate(SIDES):
        if hands[index] == ArmRest.ARMREST and (outboard_side != side or crowded):
            hands[index] = ArmRest.LAP

    if is_driver:
        hands = [ArmRest.WHEEL, ArmRest.WHEEL]

        if rng.random() > DRIVER_BOTH_HANDS_ON_WHEEL:
            hands[int(rng.integers(2))] = ArmRest.LAP if rng.random() < 0.5 else ArmRest.ARMREST

    return hands[0], hands[1]


def pose_body(body: AnatomicalBody, pose: BodyPose, organs: bool = True) -> PosedBody:
    model = _anny()
    parameters = torch.eye(4)[None, None].repeat(1, model.model.bone_count, 1, 1)

    for bone, angles in pose.rotations:
        parameters[0, model.bone(bone)] = torch.as_tensor(_euler_matrix(angles), dtype=torch.float32)

    with torch.no_grad():
        output = model.model(
            pose_parameters=parameters, phenotype_kwargs={k: torch.tensor([v]) for k, v in body.phenotype}
        )

    skin = output["vertices"][0].numpy().astype(np.float64)
    bone_poses = output["bone_poses"][0].numpy().astype(np.float64)
    heads = output["rest_bone_heads"][0].numpy()
    hips = 0.5 * (bone_poses[model.bone(HIP[1]), :3, 3] + bone_poses[model.bone(HIP[-1]), :3, 3])
    to_vehicle = _body_to_vehicle(pose, hips=hips)
    skin = to_vehicle.apply(skin)
    placed: dict[str, NDArray[np.float64]] = {}

    if organs:
        rig = model.rigs[body.sex]
        scale = _bone_scales(model, heads=heads, reference=rig.bone_lengths)
        points = to_vehicle.apply(_posed_organs(rig, bone_poses=bone_poses, scale=scale))
        placed = {o.name: points[a:b] for o, a, b in zip(rig.organs, rig.starts[:-1], rig.starts[1:])}

    return PosedBody(skin=skin, organs=placed, head_top=skin[np.argmax(skin[:, 2])])


def _euler_matrix(angles: tuple[float, float, float]) -> NDArray[np.float64]:
    rx, ry, rz = angles
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    matrix = np.eye(4)
    matrix[:3, :3] = z @ x @ y
    return matrix


def _bone_scales(model: _Anny, heads: NDArray[np.float32], reference: NDArray[np.float32]) -> NDArray[np.float64]:
    lengths = bone_lengths(model.model, rest_bone_heads=torch.as_tensor(heads)[None])
    return np.divide(lengths, reference, out=np.ones_like(lengths, dtype=np.float64), where=reference > 1e-6)


@torch.no_grad()
def _posed_organs(rig: _Rig, bone_poses: NDArray[np.float64], scale: NDArray[np.float64]) -> NDArray[np.float64]:
    """Every organ vertex: its bones' posed frames applied to its bone-frame coordinates, each scaled by its bone's
    length, blended by its weights (one batched operation for all organs)."""
    poses = torch.as_tensor(bone_poses, dtype=torch.float32, device=SKINNING_DEVICE)
    scales = torch.as_tensor(scale, dtype=torch.float32, device=SKINNING_DEVICE)
    frames = poses[rig.bones]  # (V, K, 4, 4)
    local = rig.local * scales[rig.bones][..., None]
    placed = torch.einsum("vkij,vkj->vki", frames[..., :3, :3], local) + frames[..., :3, 3]
    return torch.einsum("vk,vki->vi", rig.weights, placed).double().cpu().numpy()


def _body_to_vehicle(pose: BodyPose, hips: NDArray[np.float64]) -> Pose:
    """Anny's frame (x left, -y forward, z up) to the vehicle's axes with the H-point at the origin, reclined,
    laid on the back or rolled onto a side."""
    face_forward = Pose(rotation=rotation_from_euler(yaw=np.pi / 2))
    turn = Pose(rotation=rotation_from_euler(pitch=-pose.recline - pose.lie, roll=pose.side))
    return turn.compose(face_forward).compose(Pose(translation=-hips))


def build_anatomical_human(body: AnatomicalBody, pose: BodyPose, organs: bool = True) -> AssetTemplate:
    """The template of a posed body: its skin (muscle and fat) and organs (each displacing what holds it); without
    `organs`, the skin alone (the same outline, cheap to build while searching for a place)."""
    model = _anny()
    posed = pose_body(body, pose, organs=organs)
    skin_mesh = TriangleMesh(posed.skin, model.skin_faces)

    if not organs:
        skin = _solid(skin_mesh, composition=_surrounding_tissue(body.fat_fraction), name="skin")
        return AssetTemplate(kind=ObjectKind.HUMAN, asset_id=body.asset_id, solids=(skin,))

    rig = model.rigs[body.sex]
    surrounding = _surrounding_tissue(body.fat_fraction)
    compositions = {organ.name: organ.composition for organ in rig.organs}
    solids = [_solid(skin_mesh, composition=surrounding, name="skin")]

    meshes: dict[str, TriangleMesh] = {}

    for holder_name, members in _by_holder(rig.organs):  # Holders before what they hold; one query per holder.
        holder_mesh = meshes.get(holder_name, skin_mesh)
        points = np.concatenate([posed.organs[o.name] for o in members])
        kept = pushed_inside(holder_mesh, points=points, margin=INSIDE_MARGIN_M)
        starts = np.cumsum([0] + [len(posed.organs[o.name]) for o in members])

        for organ, start, stop in zip(members, starts[:-1], starts[1:]):
            meshes[organ.name] = TriangleMesh(kept[start:stop], organ.faces)
            holder = compositions.get(organ.container, surrounding) if organ.container else surrounding
            net = _difference(organ.composition, holder)
            solids.append(_solid(meshes[organ.name], composition=net, name=organ.name))

    return AssetTemplate(kind=ObjectKind.HUMAN, asset_id=body.asset_id, solids=tuple(solids))


def _by_holder(organs: list[_Organ]) -> list[tuple[str, list[_Organ]]]:
    """Organs grouped by the organ holding them ('' for the skin), holders' groups first."""
    groups: dict[str, list[_Organ]] = {}

    for organ in _containers_first(organs):
        groups.setdefault(organ.container, []).append(organ)

    return list(groups.items())


def _containers_first(organs: list[_Organ]) -> list[_Organ]:
    """Organs ordered so that each comes after the organ that holds it."""
    names = {organ.name for organ in organs}
    depth = {}

    for organ in organs:
        level, holder = 0, organ.container
        by_name = {o.name: o for o in organs}

        while holder in names:
            level += 1
            holder = by_name[holder].container

        depth[organ.name] = level

    return sorted(organs, key=lambda organ: depth[organ.name])


def _surrounding_tissue(fat: float) -> tuple[tuple[Material, float], ...]:
    """Path-length weights of muscle and fat mixed with fat mass share `fat`."""
    muscle_density, fat_density = 1.05, 0.95
    density = 1.0 / ((1.0 - fat) / muscle_density + fat / fat_density)
    return (
        (Material.MUSCLE, density * (1.0 - fat) / muscle_density),
        (Material.ADIPOSE_TISSUE, density * fat / fat_density),
    )


def _difference(
    part: tuple[tuple[Material, float], ...], holder: tuple[tuple[Material, float], ...]
) -> tuple[tuple[Material, float], ...]:
    """A part's weights minus those of the tissue it takes the place of."""
    weights: dict[Material, float] = {}

    for material, weight in part:
        weights[material] = weights.get(material, 0.0) + weight

    for material, weight in holder:
        weights[material] = weights.get(material, 0.0) - weight

    return tuple((m, w) for m, w in weights.items() if abs(w) > 1e-6)


def _solid(mesh: TriangleMesh, composition: tuple[tuple[Material, float], ...], name: str) -> MeshSolid:
    positive = [(m, w) for m, w in composition if w > 0]
    material, weight = max(positive, key=lambda mw: mw[1]) if positive else (Material.AIR, 0.0)
    admixture = tuple((m, w) for m, w in composition if m != material)
    return MeshSolid(
        mesh, kind=SurfaceKind.CLOSED, material=material, density_scale=weight, admixture=admixture, name=name
    )
