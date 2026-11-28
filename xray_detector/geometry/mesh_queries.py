"""GPU queries on triangle meshes (NVIDIA Warp): every ray crossing of placed mesh parts, and point-in-mesh tests.

Two-level structure: each part's mesh has its own bounding-volume hierarchy, built once and reused by every
placement (vehicle parts in every scene, a person's organs in every view). A scene adds only a small top-level
hierarchy over the placed parts' bounds; a ray visits the parts whose bounds it crosses and, in each part's own
frame, collects all its crossings. Keeping parts apart also keeps two coincident surfaces of different parts
(a seat cover on its foam, organs that touch) as two crossings instead of one.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np
import torch
import warp as wp
from numpy.typing import NDArray
from torch import Tensor

if TYPE_CHECKING:
    from xray_detector.geometry.mesh import TriangleMesh

wp.config.quiet = True

STEP_M: Final = wp.constant(1e-6)
"""Advance past a crossing before searching the next one (a few float32 steps at portal distances)."""
MAX_DISTANCE_M: Final = wp.constant(1e3)
MAX_CROSSINGS_PER_PART: Final = wp.constant(512)
"""Safety bound on crossings of one ray with one part."""
INITIAL_CROSSINGS_PER_RAY: Final = 48
"""First guess of the crossing buffer size per ray; the buffer grows when a scene needs more."""
INSIDE_THRESHOLD: Final = wp.constant(0.5)
"""Generalised winding number above which a point is inside a closed surface."""
WINDING_ACCURACY: Final = wp.constant(2.0)


def warp_device(device: torch.device) -> str:
    return "cpu" if device.type == "cpu" else f"cuda:{device.index or 0}"


def device_mesh(mesh: TriangleMesh, device: str, winding: bool = False) -> wp.Mesh:
    """The part's mesh and hierarchy on `device` (built on first use, then cached on the mesh). Ray tracing needs
    the hierarchy only; containment queries (`winding`) also need the winding-number data, which triples the
    memory of a mesh."""
    key = (device, winding)
    cached = mesh.device_cache.get(key)

    if cached is None:
        wp.init()
        points = wp.array(mesh.vertices, dtype=wp.vec3, device=device)
        indices = wp.array(mesh.faces.reshape(-1), dtype=wp.int32, device=device)
        cached = wp.Mesh(points=points, indices=indices, support_winding_number=winding)
        mesh.device_cache[key] = cached

    return cached


@wp.kernel
def _inside_kernel(
    mesh: wp.uint64, points: wp.array(dtype=wp.vec3), max_distance: float, inside: wp.array(dtype=wp.int32)
):
    tid = wp.tid()
    query = wp.mesh_query_point_sign_winding_number(mesh, points[tid], max_distance, WINDING_ACCURACY, INSIDE_THRESHOLD)

    if query.result and query.sign < 0.0:
        inside[tid] = 1


def points_inside(mesh: TriangleMesh, points: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Points (N, 3) in the mesh's frame that lie inside its closed surface."""
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    structure = device_mesh(mesh, device=device, winding=True)
    query = wp.array(np.ascontiguousarray(points, dtype=np.float32), dtype=wp.vec3, device=device)
    inside = wp.zeros(len(points), dtype=wp.int32, device=device)
    reach = float(np.linalg.norm(mesh.bounds.size)) + 1.0
    wp.launch(_inside_kernel, dim=len(points), inputs=[structure.id, query, reach, inside], device=device)
    return inside.numpy().astype(bool)


@wp.kernel
def _crossings_kernel(
    top: wp.uint64,
    meshes: wp.array(dtype=wp.uint64),
    to_local: wp.array(dtype=wp.mat33),
    origins_local: wp.array(dtype=wp.vec3),
    ray_origins: wp.array(dtype=wp.vec3),
    ray_directions: wp.array(dtype=wp.vec3),
    first_ray: int,
    capacity: int,
    counter: wp.array(dtype=wp.int32),
    out_ray: wp.array(dtype=wp.int32),
    out_part: wp.array(dtype=wp.int32),
    out_t: wp.array(dtype=wp.float32),
    out_cos: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    origin = ray_origins[tid]
    direction = ray_directions[tid]
    query = wp.bvh_query_ray(top, origin, direction)
    part = wp.int32(0)

    while wp.bvh_query_next(query, part):
        rotation = to_local[part]
        local_origin = rotation * (origin - origins_local[part])
        local_direction = rotation * direction
        travelled = wp.float32(0.0)
        found = wp.int32(0)

        while found < MAX_CROSSINGS_PER_PART:
            hit = wp.mesh_query_ray(
                meshes[part], local_origin + local_direction * travelled, local_direction, MAX_DISTANCE_M - travelled
            )

            if not hit.result:
                break

            distance = travelled + hit.t
            slot = wp.atomic_add(counter, 0, 1)

            if slot < capacity:
                out_ray[slot] = tid + first_ray
                out_part[slot] = part
                out_t[slot] = distance
                out_cos[slot] = wp.dot(wp.normalize(hit.normal), local_direction)

            travelled = distance + STEP_M
            found += 1


@dataclass
class Crossings:
    """Every crossing of a ray with a placed part: (ray, part, distance, cosine of incidence)."""

    ray: Tensor
    part: Tensor
    distance: Tensor
    cosine: Tensor


class PlacedMeshes:
    """Placed mesh parts of one scene on one device, ready for ray queries."""

    def __init__(
        self,
        meshes: list[TriangleMesh],
        rotations: NDArray[np.float64],
        translations: NDArray[np.float64],
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        device: torch.device,
    ) -> None:
        """`rotations` / `translations` (P, 3, 3) / (P, 3) map part frames to the scene; `lower` / `upper` are the
        placed parts' scene bounds."""
        wp.init()
        self.device = device
        self.wp_device = warp_device(device)
        self.structures = [device_mesh(m, device=self.wp_device) for m in meshes]  # Kept alive with the ids.
        self.mesh_ids = wp.array(
            np.array([s.id for s in self.structures], dtype=np.uint64), dtype=wp.uint64, device=self.wp_device
        )
        to_local = np.ascontiguousarray(np.transpose(rotations, (0, 2, 1)), dtype=np.float32)
        self.to_local = wp.array(to_local, dtype=wp.mat33, device=self.wp_device)
        self.origins_local = wp.array(np.asarray(translations, dtype=np.float32), dtype=wp.vec3, device=self.wp_device)
        self.top = wp.Bvh(
            wp.array(np.asarray(lower, dtype=np.float32), dtype=wp.vec3, device=self.wp_device),
            wp.array(np.asarray(upper, dtype=np.float32), dtype=wp.vec3, device=self.wp_device),
        )
        self.crossings_per_ray = INITIAL_CROSSINGS_PER_RAY

    def __len__(self) -> int:
        return len(self.structures)

    def crossings(self, origins: Tensor, directions: Tensor, first_ray: int) -> Crossings:
        """All crossings of the rays (R, 3) with the placed parts; ray indices start at `first_ray`."""
        n_rays = int(origins.shape[0])
        ray_origins = wp.from_torch(origins.contiguous().float(), dtype=wp.vec3)
        ray_directions = wp.from_torch(directions.contiguous().float(), dtype=wp.vec3)

        while True:
            capacity = n_rays * self.crossings_per_ray
            counter = wp.zeros(1, dtype=wp.int32, device=self.wp_device)
            outputs = [
                wp.empty(capacity, dtype=dtype, device=self.wp_device)
                for dtype in (wp.int32, wp.int32, wp.float32, wp.float32)
            ]
            wp.launch(
                _crossings_kernel,
                dim=n_rays,
                inputs=[
                    self.top.id,
                    self.mesh_ids,
                    self.to_local,
                    self.origins_local,
                    ray_origins,
                    ray_directions,
                    first_ray,
                    capacity,
                    counter,
                    *outputs,
                ],
                device=self.wp_device,
            )
            count = int(counter.numpy()[0])

            if count <= capacity:
                break

            self.crossings_per_ray = int(np.ceil(count / max(n_rays, 1) * 1.25))

        ray, part, distance, cosine = (wp.to_torch(o)[:count] for o in outputs)
        return Crossings(ray=ray.long(), part=part.long(), distance=distance, cosine=cosine)


@wp.kernel
def _push_inside_kernel(
    mesh: wp.uint64, points: wp.array(dtype=wp.vec3), margin: float, reach: float, out: wp.array(dtype=wp.vec3)
):
    tid = wp.tid()
    point = points[tid]
    out[tid] = point
    query = wp.mesh_query_point_sign_winding_number(mesh, point, reach, WINDING_ACCURACY, INSIDE_THRESHOLD)

    if query.result:
        closest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        offset = point - closest
        distance = wp.length(offset)

        if query.sign > 0.0 and distance > 0.0:  # Outside: back through the surface, then inwards.
            out[tid] = closest - offset / distance * margin

        elif distance < margin and distance > 0.0:  # Inside but closer to the surface than the margin.
            out[tid] = closest + offset / distance * margin


def pushed_inside(mesh: TriangleMesh, points: NDArray[np.float64], margin: float) -> NDArray[np.float64]:
    """`points` (N, 3) with those outside the closed `mesh`, or closer than `margin` to its surface, moved to
    `margin` inside it (organs and bones kept within a body's skin)."""
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    structure = device_mesh(mesh, device=device, winding=True)
    query = wp.array(np.ascontiguousarray(points, dtype=np.float32), dtype=wp.vec3, device=device)
    out = wp.empty(len(points), dtype=wp.vec3, device=device)
    reach = float(np.linalg.norm(mesh.bounds.size)) + 1.0
    wp.launch(_push_inside_kernel, dim=len(points), inputs=[structure.id, query, margin, reach, out], device=device)
    return out.numpy().astype(np.float64)
