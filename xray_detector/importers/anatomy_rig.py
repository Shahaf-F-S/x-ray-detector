"""The ICRP reference anatomy rigged to the Anny body model, so that every Anny body carries organs and bones.

Conversion (once per sex, `python -m xray_detector import-anatomy`):
1. The phantom is turned into Anny's frame (x to the body's left, -y forward, z up): the teeth are in front of
   the brain, the liver on the body's right.
2. Anny is fitted to the phantom's skin: its body parameters (height, weight, muscle, proportions), its arms and
   legs (the phantom stands with its arms at its sides) and its placement, minimising the mean distance between
   the two surfaces both ways.
3. Every organ vertex is bound to Anny's skeleton: a bone (each connected piece of a skeletal organ: a rib, a
   vertebra, a femur) moves rigidly with the bone nearest to it; soft organs take the skinning weights of the
   skin around them. A vertex keeps its coordinates in the frame of each of its bones, in the fitted pose.

At runtime (`scene.assets.anatomy`) an organ vertex of any body in any pose is the weighted sum of its bones'
posed frames applied to those coordinates, each scaled by the bone's length relative to the fitted body: the
fitted body in the fitted pose gives back the phantom exactly, and a taller, shorter or reposed body carries its
skeleton and organs along.
"""

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import sparse
from scipy.spatial import cKDTree

from xray_detector.geometry.mesh import TriangleMesh
from xray_detector.geometry.mesh_queries import points_inside
from xray_detector.importers.icrp import Organ, Tissue, is_internal, read_organs, read_tissues
from xray_detector.physics.materials import Material

BONES_PER_VERTEX: Final = 4
SKIN_NEIGHBOURS: Final = 8
FIT_STEPS: Final = 400
FIT_LEARNING_RATE: Final = 0.02
FIT_SAMPLES: Final = 30_000
SKIN_GROUP: Final = "12200_Skin_surface"
TEETH_ORGAN: Final = 12800
BRAIN_ORGAN: Final = 6100
FITTED_JOINTS: Final = ("upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R", "upperleg01.L", "upperleg01.R")
"""Joints whose rotation is fitted (the phantom's arms hang at its sides, Anny's rest pose is an A-pose)."""
ADULT_AGE: Final = 0.5


class Sex(Enum):
    MALE = "male"
    FEMALE = "female"


PHANTOMS: Final = {Sex.MALE: "MRCP_AM", Sex.FEMALE: "MRCP_AF"}
ANNY_GENDER: Final = {Sex.MALE: 0.0, Sex.FEMALE: 1.0}
"""Anny's gender parameter (0 is male: higher values give the shorter, female population)."""


@dataclass
class RiggedOrgan:
    """One organ bound to Anny's skeleton."""

    name: str
    faces: NDArray[np.int32]
    bones: NDArray[np.int16]
    """(V, BONES_PER_VERTEX) bone indices."""
    weights: NDArray[np.float32]
    """(V, BONES_PER_VERTEX) skinning weights (rows sum to one)."""
    local: NDArray[np.float32]
    """(V, BONES_PER_VERTEX, 3) the vertex in each bone's frame, in the fitted pose."""
    composition: tuple[tuple[Material, float], ...]
    container: str
    """Organ this one lies in ('' for the body's soft tissue)."""
    is_bone: bool


@dataclass
class AnatomyRig:
    sex: Sex
    organs: list[RiggedOrgan]
    phenotype: dict[str, float]
    """Anny body parameters of the fitted reference body."""
    bone_lengths: NDArray[np.float32]
    """(J,) rest bone lengths of the fitted body."""
    fit_error_m: float


# --------------------------------------------------------------------------- fitting


def _phantom_frame(organs: list[Organ]) -> NDArray[np.float64]:
    """Rotation turning the phantom into Anny's frame (a half turn about z when its front is +y)."""
    centroid = {o.organ: o.vertices.mean(axis=0) for o in organs}
    front_is_plus_y = centroid[TEETH_ORGAN][1] > centroid[BRAIN_ORGAN][1]
    return np.diag([-1.0, -1.0, 1.0]) if front_is_plus_y else np.eye(3)


def _rotations(angles: torch.Tensor) -> torch.Tensor:
    """(N, 3) axis-angle vectors -> (N, 4, 4) homogeneous rotations (Rodrigues)."""
    theta = angles.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = angles / theta
    zero = torch.zeros_like(k[:, 0])
    skew = torch.stack([zero, -k[:, 2], k[:, 1], k[:, 2], zero, -k[:, 0], -k[:, 1], k[:, 0], zero], dim=-1).reshape(
        -1, 3, 3
    )
    eye = torch.eye(3, dtype=angles.dtype)[None]
    rotation = eye + torch.sin(theta)[..., None] * skew + (1 - torch.cos(theta))[..., None] * skew @ skew
    homogeneous = torch.eye(4, dtype=angles.dtype).repeat(len(angles), 1, 1)
    homogeneous[:, :3, :3] = rotation
    return homogeneous


@dataclass
class _Fit:
    phenotype: dict[str, torch.Tensor]
    pose: torch.Tensor
    offset: torch.Tensor
    output: dict[str, torch.Tensor]
    error_m: float


def fit_anny(model, skin: NDArray[np.float64], sex: Sex) -> _Fit:
    """Anny's body parameters, fitted joints and placement that bring its skin onto `skin` (N, 3)."""
    torch.manual_seed(0)
    labels = model.phenotype_labels
    free = [k for k in labels if k not in ("gender", "age")]
    logits = torch.zeros(len(free), requires_grad=True)
    joint_angles = torch.zeros(len(FITTED_JOINTS), 3, requires_grad=True)
    offset = torch.zeros(3, requires_grad=True)
    target = torch.as_tensor(skin, dtype=torch.float32)
    target_tree = cKDTree(skin)
    joints = [model.bone_labels.index(j) for j in FITTED_JOINTS]
    optimizer = torch.optim.Adam([logits, joint_angles, offset], lr=FIT_LEARNING_RATE)
    error = float("nan")

    for _ in range(FIT_STEPS):
        phenotype, pose = _fit_parameters(
            model, logits=logits, free=free, joint_angles=joint_angles, joints=joints, sex=sex
        )
        vertices = model(pose_parameters=pose, phenotype_kwargs=phenotype)["vertices"][0] + offset
        nearest_target = target[target_tree.query(vertices.detach().numpy())[1]]
        nearest_body = vertices[cKDTree(vertices.detach().numpy()).query(skin)[1]]
        loss = (vertices - nearest_target).norm(dim=-1).mean() + (target - nearest_body).norm(dim=-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        error = float(loss) / 2

    with torch.no_grad():
        phenotype, pose = _fit_parameters(
            model, logits=logits, free=free, joint_angles=joint_angles, joints=joints, sex=sex
        )
        output = model(pose_parameters=pose, phenotype_kwargs=phenotype)

    return _Fit(phenotype=phenotype, pose=pose, offset=offset.detach(), output=output, error_m=error)


def _fit_parameters(
    model, logits, free, joint_angles, joints, sex: Sex
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    phenotype = {k: torch.sigmoid(logits[i])[None] for i, k in enumerate(free)}
    phenotype["gender"] = torch.tensor([ANNY_GENDER[sex]])
    phenotype["age"] = torch.tensor([ADULT_AGE])
    pose = torch.eye(4)[None, None].repeat(1, model.bone_count, 1, 1)
    pose[0, joints] = _rotations(joint_angles)
    return phenotype, pose


# --------------------------------------------------------------------------- binding


def bone_lengths(model, rest_bone_heads: torch.Tensor) -> NDArray[np.float32]:
    """Rest length of every bone: distance to its children's heads (leaf bones inherit their parent's)."""
    heads = rest_bone_heads[0].detach().numpy()
    parents = [int(p) for p in model.bone_parents]
    lengths = np.zeros(len(heads))
    counts = np.zeros(len(heads))

    for bone, parent in enumerate(parents):
        if parent >= 0:
            lengths[parent] += np.linalg.norm(heads[bone] - heads[parent])
            counts[parent] += 1

    lengths = np.divide(lengths, counts, out=np.zeros_like(lengths), where=counts > 0)

    for bone, parent in enumerate(parents):
        if counts[bone] == 0 and parent >= 0:
            lengths[bone] = lengths[parent]

    return lengths.astype(np.float32)


def _components(faces: NDArray[np.int32], n_vertices: int) -> NDArray[np.int64]:
    """Connected-component label of every vertex."""
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    graph = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_vertices, n_vertices))
    return sparse.csgraph.connected_components(graph, directed=False)[1]


def _skin_weights(model, fit: _Fit, points: NDArray[np.float64]) -> NDArray[np.float64]:
    """(P, J) skinning weights of points from the skin vertices around them (inverse-distance mean)."""
    skin = (fit.output["vertices"][0] + fit.offset).numpy()
    distances, neighbours = cKDTree(skin).query(points, k=SKIN_NEIGHBOURS)
    inverse = 1.0 / np.maximum(distances, 1e-4)
    inverse /= inverse.sum(axis=1, keepdims=True)
    indices = model.vertex_bone_indices.numpy()
    weights = model.vertex_bone_weights.numpy()
    dense = np.zeros((len(points), model.bone_count))

    for k in range(SKIN_NEIGHBOURS):
        rows = neighbours[:, k]
        np.add.at(dense, (np.arange(len(points))[:, None], indices[rows]), inverse[:, k, None] * weights[rows])

    return dense


def _bind(
    model, fit: _Fit, vertices: NDArray[np.float64], faces: NDArray[np.int32], rigid: bool
) -> tuple[NDArray, NDArray, NDArray]:
    """Bones, weights and bone-frame coordinates of an organ's vertices (rigid: one bone per piece)."""
    dense = _skin_weights(model, fit, points=vertices)

    if rigid:
        pieces = _components(faces, n_vertices=len(vertices))

        for piece in np.unique(pieces):
            members = pieces == piece
            dense[members] = np.eye(model.bone_count)[np.argmax(dense[members].sum(axis=0))]

    bones = np.argsort(-dense, axis=1)[:, :BONES_PER_VERTEX]
    weights = np.take_along_axis(dense, bones, axis=1)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
    poses = fit.output["bone_poses"][0].numpy().astype(np.float64)
    poses[:, :3, 3] += fit.offset.numpy()
    inverse = np.linalg.inv(poses)[bones]  # (V, K, 4, 4)
    homogeneous = np.concatenate([vertices, np.ones((len(vertices), 1))], axis=1)
    local = np.einsum("vkij,vj->vki", inverse, homogeneous)[..., :3]
    return bones.astype(np.int16), weights.astype(np.float32), local.astype(np.float32)


def _containers(organs: list[Organ]) -> dict[str, str]:
    """Organ -> the smallest kept organ whose surface holds it (bone marrow in its bone, air in the lungs)."""
    meshes = {o.name: TriangleMesh(o.vertices, o.faces) for o in organs}
    volumes = {name: mesh.enclosed_volume for name, mesh in meshes.items()}
    holders: dict[str, str] = {}

    for organ in organs:
        probe = organ.vertices[:: max(len(organ.vertices) // 50, 1)].astype(np.float64)
        candidates = [
            other.name
            for other in organs
            if other.name != organ.name
            and volumes[other.name] > volumes[organ.name]
            and np.all(probe.min(axis=0) >= other.vertices.min(axis=0))
            and np.all(probe.max(axis=0) <= other.vertices.max(axis=0))
            and points_inside(meshes[other.name], points=probe).mean() > 0.9
        ]
        holders[organ.name] = min(candidates, key=volumes.__getitem__, default="")

    return holders


def rig_anatomy(model, external: Path, sex: Sex) -> AnatomyRig:
    phantom = PHANTOMS[sex]
    tissues: dict[int, Tissue] = read_tissues(external / "icrp-145/MC_examples/phantoms" / f"{phantom}.material")
    organs = read_organs(external / "icrp-145/Phantom_data" / phantom / f"{phantom}.obj")
    turn = _phantom_frame(organs)

    for organ in organs:
        organ.vertices = (organ.vertices.astype(np.float64) @ turn.T).astype(np.float32)

    skin = next(o for o in organs if o.name == SKIN_GROUP).vertices.astype(np.float64)
    rng = np.random.default_rng(0)
    fit = fit_anny(model, skin=skin[rng.choice(len(skin), size=min(FIT_SAMPLES, len(skin)), replace=False)], sex=sex)
    kept = [o for o in organs if is_internal(o, tissues.get(o.organ))]
    holders = _containers(kept)
    rigged = []

    for organ in kept:
        tissue = tissues[organ.organ]
        bones, weights, local = _bind(
            model, fit, vertices=organ.vertices.astype(np.float64), faces=organ.faces, rigid=tissue.is_bone
        )
        rigged.append(
            RiggedOrgan(
                name=organ.name,
                faces=organ.faces,
                bones=bones,
                weights=weights,
                local=local,
                composition=tissue.path_weights(),
                container=holders[organ.name],
                is_bone=tissue.is_bone,
            )
        )

    return AnatomyRig(
        sex=sex,
        organs=rigged,
        phenotype={k: float(v) for k, v in fit.phenotype.items()},
        bone_lengths=bone_lengths(model, rest_bone_heads=fit.output["rest_bone_heads"]),
        fit_error_m=fit.error_m,
    )


def write_rig(rig: AnatomyRig, folder: Path) -> Path:
    """`anatomy_<sex>.npz`: every organ's arrays and a small table of names, compositions and containers."""
    folder.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, NDArray] = {"bone_lengths": rig.bone_lengths}
    table = []

    for index, organ in enumerate(rig.organs):
        for key in ("faces", "bones", "weights", "local"):
            arrays[f"{index}_{key}"] = getattr(organ, key)

        table.append(
            {
                "name": organ.name,
                "container": organ.container,
                "is_bone": organ.is_bone,
                "composition": [[m.name, w] for m, w in organ.composition],
            }
        )

    path = folder / f"anatomy_{rig.sex.value}.npz"
    record = {"organs": table, "phenotype": rig.phenotype, "fit_error_m": rig.fit_error_m}
    arrays["table"] = np.frombuffer(json.dumps(record).encode(), dtype=np.uint8)
    np.savez_compressed(path, **arrays)
    return path
