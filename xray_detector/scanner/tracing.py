"""Exact ray tracing of analytic solids and triangle-mesh parts on a torch device (GPU when available).

Algorithm
---------
1. Rays are grouped in small consecutive chunks; one batched AABB test gives, for every chunk, the
   analytic solids whose bounding boxes overlap the volume swept by the chunk (culling).
2. The (ray, candidate solid) pairs are generated without Python loops and intersected in a few
   large batches (GPU-efficient); only pairs that actually hit are kept.
3. Mesh parts are traced for the same rays (`geometry.mesh_queries`): a shell crossing becomes a slab of
   thickness / |cos(incidence)| around the crossing, the crossings of a closed part pair up into chords.
4. Reducers turn the hit list (ray, solid, t_in, t_out) into sensor quantities with scatter-adds:
   material path lengths, first hits, or the depth-ordered backscatter integral (segmented sort).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
import torch
from torch import Tensor

from xray_detector.geometry import ShapeKind, Solid
from xray_detector.geometry.mesh import GRAZING_PATH_LIMIT, MeshSolid, SurfaceKind
from xray_detector.geometry.mesh_queries import Crossings, PlacedMeshes
from xray_detector.physics.materials import Material

_DIRECTION_EPSILON = 1e-12
CULLING_CHUNK = 64
"""Rays per culling chunk (consecutive rays share one candidate list)."""
MAX_PAIRS_PER_BATCH = 4_000_000
"""Upper bound of (ray, solid) pairs intersected at once (bounds device memory)."""
MAX_MESH_RAYS_PER_BATCH: Final = 65_536
"""Rays traced through mesh parts at once (bounds the crossing buffers)."""
_EVENT_KEY_SCALE = 1e4
"""Sort key = ray index x scale + distance; distances in a portal are far below this many metres."""
_DUPLICATE_CROSSING_M: Final = 1e-6
"""Crossings of one part closer than this along a ray are one crossing (a ray through a shared edge)."""
NO_HIT = -2
"""First-hit owner index for rays that hit nothing."""

AnySolid = Solid | MeshSolid


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class AnalyticTensors:
    """Geometry of the analytic solids of a scene (struct of arrays); `index` is each one's scene solid index."""

    index: Tensor
    shape: Tensor
    center: Tensor
    rotation: Tensor
    half: Tensor
    lower: Tensor
    upper: Tensor

    def __len__(self) -> int:
        return int(self.index.shape[0])


@dataclass
class MeshTensors:
    """The mesh parts of a scene: their ray-query structure and, per part, scene index, kind and thickness."""

    placed: PlacedMeshes
    index: Tensor
    closed: Tensor
    thickness: Tensor


@dataclass
class SolidTensors:
    """Per-solid attributes of a scene on a device (analytic solids and mesh parts share one index space)."""

    material: Tensor
    displaced: Tensor
    owner: Tensor
    composition: Tensor
    """(S, n_materials) path-length weight of each material column, minus one in the displaced column."""
    analytic: AnalyticTensors
    meshes: MeshTensors | None

    @classmethod
    def from_solids(cls, solids: Sequence[AnySolid], owners: np.ndarray, device: torch.device) -> SolidTensors:
        as_tensor = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)  # noqa: E731
        analytic = [i for i, s in enumerate(solids) if isinstance(s, Solid)]
        meshes = [i for i, s in enumerate(solids) if isinstance(s, MeshSolid)]
        return cls(
            material=as_tensor([int(s.material) for s in solids], torch.int64).reshape(-1),
            displaced=as_tensor([int(s.displaced) for s in solids], torch.int64).reshape(-1),
            owner=as_tensor(owners, torch.int64).reshape(-1),
            composition=as_tensor(_composition(solids)),
            analytic=_analytic_tensors([solids[i] for i in analytic], index=analytic, device=device),
            meshes=_mesh_tensors([solids[i] for i in meshes], index=meshes, device=device) if meshes else None,
        )

    def __len__(self) -> int:
        return int(self.material.shape[0])

    @property
    def device(self) -> torch.device:
        return self.material.device


def _composition(solids: Sequence[AnySolid]) -> np.ndarray:
    weights = np.zeros((len(solids), len(Material)), dtype=np.float32)

    for row, solid in enumerate(solids):
        parts = solid.composition() if isinstance(solid, MeshSolid) else ((solid.material, 1.0),)

        for material, weight in parts:
            weights[row, material] += weight

        weights[row, solid.displaced] -= 1.0

    return weights


def _analytic_tensors(solids: list[Solid], index: list[int], device: torch.device) -> AnalyticTensors:
    bounds = [s.aabb() for s in solids]
    as_tensor = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)  # noqa: E731
    return AnalyticTensors(
        index=as_tensor(index, torch.int64).reshape(-1),
        shape=as_tensor([int(s.shape) for s in solids], torch.int64).reshape(-1),
        center=as_tensor([s.center for s in solids]).reshape(-1, 3),
        rotation=as_tensor([s.rotation for s in solids]).reshape(-1, 3, 3),
        half=as_tensor([s.half_extents for s in solids]).reshape(-1, 3),
        lower=as_tensor([b.minimum for b in bounds]).reshape(-1, 3),
        upper=as_tensor([b.maximum for b in bounds]).reshape(-1, 3),
    )


def _mesh_tensors(parts: list[MeshSolid], index: list[int], device: torch.device) -> MeshTensors:
    bounds = [p.aabb() for p in parts]
    placed = PlacedMeshes(
        [p.mesh for p in parts],
        rotations=np.stack([p.pose.rotation for p in parts]),
        translations=np.stack([p.pose.translation for p in parts]),
        lower=np.stack([b.minimum for b in bounds]),
        upper=np.stack([b.maximum for b in bounds]),
        device=device,
    )
    return MeshTensors(
        placed=placed,
        index=torch.as_tensor(index, dtype=torch.int64, device=device),
        closed=torch.as_tensor([p.kind == SurfaceKind.CLOSED for p in parts], device=device),
        thickness=torch.as_tensor([p.thickness_m for p in parts], dtype=torch.float32, device=device),
    )


@dataclass
class RayBundle:
    origins: Tensor
    """(R, 3) ray start points."""
    directions: Tensor
    """(R, 3) unit directions; t is therefore distance in metres."""

    def __len__(self) -> int:
        return int(self.origins.shape[0])

    @classmethod
    def from_numpy(cls, origins: np.ndarray, directions: np.ndarray, device: torch.device) -> RayBundle:
        d = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
        return cls(
            torch.as_tensor(origins, dtype=torch.float32, device=device),
            torch.as_tensor(d, dtype=torch.float32, device=device),
        )


@dataclass
class Hits:
    """Ray-solid intersections that hit: one entry per (ray, solid) pair."""

    ray: Tensor
    solid: Tensor
    t_in: Tensor
    t_out: Tensor

    @property
    def chord(self) -> Tensor:
        return self.t_out - self.t_in


class Reducer(Protocol):
    def accumulate(self, hits: Hits) -> None: ...


# --------------------------------------------------------------------------- intersection kernels


def _slab(o: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
    """Entry / exit parameters of rays o + t d through the slabs |x_i| <= 1 (per component)."""
    t1 = (-1.0 - o) / d
    t2 = (1.0 - o) / d
    return torch.minimum(t1, t2), torch.maximum(t1, t2)


def _unit_quadric(o: Tensor, d: Tensor) -> tuple[Tensor, Tensor]:
    """Intersection with |p| <= 1 over the last axis (unit sphere, or unit circle for cylinders).

    Solved relative to the ray's point of closest approach to the centre, which avoids the float32
    cancellation of the textbook quadratic for distant ray origins.
    """
    a = (d * d).sum(-1)
    safe_a = a.clamp_min(_DIRECTION_EPSILON)
    t_closest = -(o * d).sum(-1) / safe_a
    closest = o + t_closest[..., None] * d
    c = (closest * closest).sum(-1) - 1.0
    disc = -c / safe_a
    root = torch.sqrt(disc.clamp_min(0.0))
    t0, t1 = t_closest - root, t_closest + root
    inf = torch.full_like(t0, float("inf"))
    parallel = a < _DIRECTION_EPSILON  # Ray parallel to a cylinder axis: inside iff c <= 0.
    t0 = torch.where(parallel, torch.where(c <= 0, -inf, inf), torch.where(disc < 0, inf, t0))
    t1 = torch.where(parallel, torch.where(c <= 0, inf, -inf), torch.where(disc < 0, -inf, t1))
    return t0, t1


def intersect_pairs(
    origins: Tensor, directions: Tensor, solids: AnalyticTensors, solid: Tensor
) -> tuple[Tensor, Tensor]:
    """Entry / exit distances for paired rays and analytic solids (P,); misses give t_out <= t_in."""
    rotation, half = solids.rotation[solid], solids.half[solid]
    # Row-vector times 3x3 per pair; explicit multiply-sum is far faster than batched einsum here.
    o = ((origins - solids.center[solid])[:, :, None] * rotation).sum(1) / half
    d = (directions[:, :, None] * rotation).sum(1) / half
    d = torch.where(d.abs() < _DIRECTION_EPSILON, torch.full_like(d, _DIRECTION_EPSILON), d)
    lo, hi = _slab(o, d)
    box_in, box_out = lo.amax(-1), hi.amin(-1)
    ell_in, ell_out = _unit_quadric(o, d)
    cyl_in, cyl_out = _unit_quadric(o[:, :2], d[:, :2])
    cyl_in, cyl_out = torch.maximum(cyl_in, lo[:, 2]), torch.minimum(cyl_out, hi[:, 2])
    kind = solids.shape[solid]
    is_box, is_ellipsoid = kind == ShapeKind.BOX, kind == ShapeKind.ELLIPSOID
    t_in = torch.where(is_box, box_in, torch.where(is_ellipsoid, ell_in, cyl_in)).clamp_min(0.0)
    t_out = torch.where(is_box, box_out, torch.where(is_ellipsoid, ell_out, cyl_out))
    return t_in, t_out


def _chunk_overlaps(origins: Tensor, directions: Tensor, solids: AnalyticTensors, chunk_size: int) -> Tensor:
    """(n_chunks, S) bool: solid AABB overlaps the volume swept by the chunk's rays inside the scene box."""
    scene_lo, scene_hi = solids.lower.amin(0) - 1e-3, solids.upper.amax(0) + 1e-3
    center, half = (scene_lo + scene_hi) / 2, (scene_hi - scene_lo) / 2
    safe_d = torch.where(directions.abs() < _DIRECTION_EPSILON, _DIRECTION_EPSILON, directions)
    lo, hi = _slab((origins - center) / half, safe_d / half)
    t0, t1 = lo.amax(-1).clamp_min(0.0), hi.amin(-1)
    inside = (t1 > t0)[:, None]
    p0, p1 = origins + directions * t0[:, None], origins + directions * t1.clamp_min(0.0)[:, None]
    inf = torch.full_like(p0, float("inf"))
    ray_lo = torch.where(inside, torch.minimum(p0, p1), inf)
    ray_hi = torch.where(inside, torch.maximum(p0, p1), -inf)
    n_chunks = -(-len(origins) // chunk_size)
    pad = n_chunks * chunk_size - len(origins)
    padding = torch.full((pad, 3), float("inf"), device=origins.device)
    ray_lo = torch.cat([ray_lo, padding]).reshape(n_chunks, chunk_size, 3).amin(1)
    ray_hi = torch.cat([ray_hi, -padding]).reshape(n_chunks, chunk_size, 3).amax(1)
    return torch.all((solids.lower[None] <= ray_hi[:, None]) & (solids.upper[None] >= ray_lo[:, None]), dim=-1)


def _batches(pairs_per_chunk: np.ndarray, max_pairs: int, max_chunks: int) -> list[tuple[int, int]]:
    """Split consecutive chunks into [start, stop) groups of at most `max_pairs` pairs and `max_chunks` chunks
    (whole chunks)."""
    groups, start, total = [], 0, 0

    for chunk, pairs in enumerate(pairs_per_chunk):
        if (total + pairs > max_pairs or chunk - start >= max_chunks) and chunk > start:
            groups.append((start, chunk))
            start, total = chunk, 0

        total += pairs

    groups.append((start, len(pairs_per_chunk)))
    return groups


def _no_hits(device: torch.device) -> Hits:
    empty = torch.zeros(0, device=device)
    return Hits(ray=empty.long(), solid=empty.long(), t_in=empty, t_out=empty)


def _concatenated(first: Hits, second: Hits) -> Hits:
    return Hits(
        ray=torch.cat([first.ray, second.ray]),
        solid=torch.cat([first.solid, second.solid]),
        t_in=torch.cat([first.t_in, second.t_in]),
        t_out=torch.cat([first.t_out, second.t_out]),
    )


def _analytic_hits(rays: RayBundle, solids: AnalyticTensors, rows: Tensor, chunk_size: int) -> Hits:
    """Hits of the (chunk, analytic solid) candidate rows, with scene solid indices."""
    offsets = torch.arange(chunk_size, device=rays.origins.device)
    ray = (rows[:, 0:1] * chunk_size + offsets[None]).reshape(-1)
    solid = rows[:, 1:2].expand(-1, chunk_size).reshape(-1)
    valid = ray < len(rays)
    ray, solid = ray[valid], solid[valid]
    t_in, t_out = intersect_pairs(rays.origins[ray], directions=rays.directions[ray], solids=solids, solid=solid)
    hit = t_out > t_in
    return Hits(ray=ray[hit], solid=solids.index[solid[hit]], t_in=t_in[hit], t_out=t_out[hit])


def mesh_hits(rays: RayBundle, meshes: MeshTensors, start: int, stop: int) -> Hits:
    """Hits of rays [start, stop) with the mesh parts: shell slabs and paired chords of closed parts."""
    crossings = meshes.placed.crossings(
        rays.origins[start:stop], directions=rays.directions[start:stop], first_ray=start
    )
    closed = meshes.closed[crossings.part]
    return _concatenated(
        _shell_hits(crossings, meshes=meshes, keep=~closed), _closed_hits(crossings, meshes=meshes, keep=closed)
    )


def _shell_hits(crossings: Crossings, meshes: MeshTensors, keep: Tensor) -> Hits:
    part, distance = crossings.part[keep], crossings.distance[keep]
    thickness = meshes.thickness[part]
    half_path = 0.5 * torch.minimum(
        thickness / crossings.cosine[keep].abs().clamp_min(_DIRECTION_EPSILON), GRAZING_PATH_LIMIT * thickness
    )
    return Hits(
        ray=crossings.ray[keep],
        solid=meshes.index[part],
        t_in=(distance - half_path).clamp_min(0.0),
        t_out=distance + half_path,
    )


def _closed_hits(crossings: Crossings, meshes: MeshTensors, keep: Tensor) -> Hits:
    """Crossings of each (ray, closed part) sorted along the ray and paired in order (even-odd rule)."""
    ray, part, distance = crossings.ray[keep], crossings.part[keep], crossings.distance[keep]

    if ray.numel() == 0:
        return _no_hits(distance.device)

    order = torch.argsort(distance, stable=True)
    ray, part, distance = ray[order], part[order], distance[order]
    order = torch.argsort(ray * len(meshes.index) + part, stable=True)
    ray, part, distance = ray[order], part[order], distance[order]
    group = torch.ones_like(ray, dtype=torch.bool)
    group[1:] = (ray[1:] != ray[:-1]) | (part[1:] != part[:-1])
    distinct = group.clone()
    distinct[1:] |= (distance[1:] - distance[:-1]) > _DUPLICATE_CROSSING_M
    ray, part, distance, group = ray[distinct], part[distinct], distance[distinct], group[distinct]
    index = torch.arange(len(ray), device=ray.device)
    rank = index - torch.cummax(torch.where(group, index, torch.zeros_like(index)), dim=0).values
    entry = (rank % 2 == 0) & (index + 1 < len(ray))
    entry &= ~torch.roll(group, -1)
    exits = index[entry] + 1
    return Hits(ray=ray[entry], solid=meshes.index[part[entry]], t_in=distance[entry], t_out=distance[exits])


@torch.no_grad()
def trace(
    rays: RayBundle,
    solids: SolidTensors,
    reducers: Sequence[Reducer],
    chunk_size: int = CULLING_CHUNK,
    max_pairs: int = MAX_PAIRS_PER_BATCH,
) -> None:
    """Intersect every ray with the scene and feed all hits, batch by batch, to the reducers.

    Batches always contain whole culling chunks, so every hit of a given ray is in the same batch.
    """

    if len(solids) == 0 or len(rays) == 0:
        return

    analytic, meshes = solids.analytic, solids.meshes
    n_chunks = -(-len(rays) // chunk_size)

    if len(analytic):
        overlap = _chunk_overlaps(rays.origins, directions=rays.directions, solids=analytic, chunk_size=chunk_size)

    else:
        overlap = torch.zeros((n_chunks, 0), dtype=torch.bool, device=rays.origins.device)

    chunk_solid = torch.nonzero(overlap)  # (Q, 2), sorted by chunk
    candidates_per_chunk = overlap.sum(1).cpu().numpy()
    pair_starts = np.concatenate([[0], np.cumsum(candidates_per_chunk)])
    max_chunks = max(MAX_MESH_RAYS_PER_BATCH // chunk_size, 1) if meshes is not None else n_chunks

    for first, stop in _batches(candidates_per_chunk * chunk_size, max_pairs=max_pairs, max_chunks=max_chunks):
        rows = chunk_solid[pair_starts[first] : pair_starts[stop]]
        hits = (
            _analytic_hits(rays, analytic, rows=rows, chunk_size=chunk_size)
            if rows.numel()
            else _no_hits(rays.origins.device)
        )

        if meshes is not None:
            hits = _concatenated(
                hits, mesh_hits(rays, meshes=meshes, start=first * chunk_size, stop=min(stop * chunk_size, len(rays)))
            )

        if hits.ray.numel() == 0:
            continue

        for reducer in reducers:
            reducer.accumulate(hits)


# --------------------------------------------------------------------------- reducers


class PathLengthReducer:
    """Accumulates sum_s chord(ray, s) * weights[s, k] -> (R, K).

    With weights = onehot(material) - onehot(displaced) this gives per-material path lengths. The
    dense (S, K) weights are stored sparsely (a solid has only a few non-zero columns).
    """

    def __init__(self, n_rays: int, weights: Tensor) -> None:
        self.n_columns = weights.shape[1]
        self.result = torch.zeros((n_rays, self.n_columns), dtype=torch.float32, device=weights.device)
        nonzero = weights != 0
        width = max(int(nonzero.sum(1).max()) if weights.numel() else 0, 1)
        order = torch.argsort(nonzero.to(torch.int8), dim=1, descending=True, stable=True)[:, :width]
        self.columns = order
        self.values = torch.gather(weights, 1, order)

    def accumulate(self, hits: Hits) -> None:
        if hits.ray.numel() == 0 or self.n_columns == 0:
            return

        flat = (hits.ray[:, None] * self.n_columns + self.columns[hits.solid]).reshape(-1)
        values = (hits.chord[:, None] * self.values[hits.solid]).reshape(-1)
        self.result.view(-1).index_add_(0, flat, values)


class FirstHitReducer:
    """Nearest entry of an `opaque` solid per ray: distance and owner index (NO_HIT if none)."""

    def __init__(self, n_rays: int, opaque: Tensor, owner: Tensor) -> None:
        self.opaque, self.owner = opaque, owner
        device = opaque.device
        self.distance = torch.full((n_rays,), float("inf"), device=device)
        self.hit_owner = torch.full((n_rays,), NO_HIT, dtype=torch.int64, device=device)
        self.hit_solid = torch.full((n_rays,), -1, dtype=torch.int64, device=device)

    def accumulate(self, hits: Hits) -> None:
        keep = self.opaque[hits.solid]
        ray, solid, t = hits.ray[keep], hits.solid[keep], hits.t_in[keep]

        if ray.numel() == 0:
            return

        self.distance.scatter_reduce_(0, ray, t, reduce="amin")
        nearest = t <= self.distance[ray]
        self.hit_solid[ray[nearest]] = solid[nearest]
        self.hit_owner[ray[nearest]] = self.owner[solid[nearest]]


def _segment_cumsum(values: Tensor, segment_start: Tensor) -> Tensor:
    """Inclusive cumulative sum along dim 0 restarting at every index where `segment_start` is True."""
    # A scan over the contiguous (last) axis is much faster than over dim 0 for 2-D inputs.
    total = torch.cumsum(values.T.contiguous(), dim=-1).T if values.dim() == 2 else torch.cumsum(values, dim=0)
    index = torch.arange(len(values), device=values.device)
    start = torch.cummax(torch.where(segment_start, index, torch.zeros_like(index)), dim=0).values
    before = torch.where(
        (start > 0)[(...,) + (None,) * (values.dim() - 1)], total[(start - 1).clamp_min(0)], torch.zeros_like(total)
    )
    return total - before


class BackscatterReducer:
    """Single-scatter Compton backscatter along pencil-beam rays (see scanner.backscatter).

    The material profile of a ray is piecewise constant between its sorted entry / exit events, so
    each interval is integrated analytically:
        S = sum_E N0(E) sum_i kappa_i(E) exp(-tau_i(E)) (1 - exp(-alpha_i(E) L_i)) / alpha_i(E) * A / t_i^2
    with alpha = mu(E) + mu(E') (in and out attenuation), kappa the differential Compton coefficient
    times detector efficiency, tau the round-trip optical depth before the interval and A / t^2 the
    solid angle of the detector panels seen from the scatter point (panels next to the source).
    For every labeled object it also records the round-trip optical depth (at a reference energy) at
    which the beam first reaches the object.
    """

    def __init__(
        self,
        n_rays: int,
        delta_alpha: Tensor,
        delta_kappa: Tensor,
        photons: Tensor,
        detector_area_m2: float,
        delta_alpha_reference: Tensor,
        object_ids: Sequence[int],
        owner: Tensor,
    ) -> None:
        self.delta_alpha, self.delta_kappa, self.photons = delta_alpha, delta_kappa, photons
        self.area, self.delta_alpha_reference, self.owner = detector_area_m2, delta_alpha_reference, owner
        self.object_ids = list(object_ids)
        device = photons.device
        # Owner index -> column in entry_depth (-1 for unlabeled owners; index -1 is the vehicle).
        self.object_column = torch.full((int(owner.max()) + 2,), -1, dtype=torch.int64, device=device)

        for column, object_id in enumerate(self.object_ids):
            self.object_column[object_id] = column

        self.signal = torch.zeros(n_rays, device=device)
        self.entry_depth = torch.full((n_rays, len(self.object_ids)), float("inf"), device=device)

    def accumulate(self, hits: Hits) -> None:
        if hits.ray.numel() == 0:
            return

        ray = torch.cat([hits.ray, hits.ray])
        solid = torch.cat([hits.solid, hits.solid])
        time = torch.cat([hits.t_in, hits.t_out])
        sign = torch.cat([torch.ones_like(hits.t_in), -torch.ones_like(hits.t_in)])
        key = ray.double() * _EVENT_KEY_SCALE + time.double()
        key, order = torch.sort(key)
        ray, solid, time, sign = ray[order], solid[order], time[order], sign[order]
        start = torch.ones_like(ray, dtype=torch.bool)
        start[1:] = ray[1:] != ray[:-1]
        last = torch.roll(start, -1)
        length = torch.where(last, torch.zeros_like(time), torch.roll(time, -1) - time)
        alpha = _segment_cumsum(sign[:, None] * self.delta_alpha[solid], start).clamp_min(0.0)
        kappa = _segment_cumsum(sign[:, None] * self.delta_kappa[solid], start).clamp_min(0.0)
        optical = alpha * length[:, None]
        tau_start = _segment_cumsum(optical, start) - optical
        integral = torch.where(alpha > 1e-6, -torch.expm1(-optical) / alpha.clamp_min(1e-6), length[:, None])
        solid_angle = self.area / (time + 0.5 * length).clamp_min(1e-3) ** 2
        contribution = (kappa * torch.exp(-tau_start) * integral * self.photons).sum(1) * solid_angle
        self.signal.index_add_(0, ray, contribution)

        if self.object_ids:
            alpha_ref = _segment_cumsum(sign * self.delta_alpha_reference[solid], start).clamp_min(0.0)
            tau_ref = _segment_cumsum(alpha_ref * length, start) - alpha_ref * length
            self._entry_depths(hits, key=key, time=time, alpha_ref=alpha_ref, tau_ref=tau_ref)

    def _entry_depths(self, hits: Hits, key: Tensor, time: Tensor, alpha_ref: Tensor, tau_ref: Tensor) -> None:
        """Optical depth at the first entry point of every (ray, labeled object) pair, all objects at once."""
        n_obj = len(self.object_ids)
        column = self.object_column[self.owner[hits.solid]]
        labeled = column >= 0
        ray, column, entry = hits.ray[labeled], column[labeled], hits.t_in[labeled]

        if ray.numel() == 0:
            return

        flat = ray * n_obj + column
        first_entry = torch.full((len(self.signal) * n_obj,), float("inf"), device=entry.device)
        first_entry.scatter_reduce_(0, flat, entry, reduce="amin")
        pairs = torch.unique(flat)
        rays, columns, t = pairs // n_obj, pairs % n_obj, first_entry[pairs]
        event = (torch.searchsorted(key, rays.double() * _EVENT_KEY_SCALE + t.double(), right=True) - 1).clamp_min(0)
        tau = tau_ref[event] + alpha_ref[event] * (t - time[event]).clamp_min(0.0)
        self.entry_depth[rays, columns] = torch.minimum(self.entry_depth[rays, columns], tau)
