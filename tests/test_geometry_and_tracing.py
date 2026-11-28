import numpy as np
import pytest
import torch
import trimesh

from xray_detector.geometry import (
    Pose,
    box,
    cylinder_along,
    cylinder_between,
    ellipsoid,
    hollow_box,
    rotation_from_euler,
)
from xray_detector.geometry.mesh import MeshSolid, SurfaceKind, TriangleMesh
from xray_detector.physics.materials import Material
from xray_detector.scanner.tracing import (
    BackscatterReducer,
    FirstHitReducer,
    PathLengthReducer,
    RayBundle,
    SolidTensors,
    _segment_cumsum,
    default_device,
    trace,
)


def _trace_lengths(solids, origins, directions, device):
    tensors = SolidTensors.from_solids(solids, owners=np.arange(len(solids)), device=device)
    rays = RayBundle.from_numpy(np.asarray(origins, float), np.asarray(directions, float), device=device)
    reducer = PathLengthReducer(len(rays), torch.eye(len(solids), device=device))
    trace(rays, tensors, reducers=[reducer])
    return reducer.result.cpu().numpy()


def test_aabb_bounds_every_point_of_rotated_solids(rng):
    rotation = rotation_from_euler(0.4, -0.3, 0.9)

    for solid in (
        box((1, 2, 3), (0.4, 0.2, 0.6), Material.STEEL, rotation),
        ellipsoid((0, 0, 0), (0.3, 0.1, 0.2), Material.WATER, rotation),
        cylinder_between((0, 0, 0), (0.5, 0.3, -0.2), 0.05, Material.ALUMINIUM),
    ):
        bounds = solid.aabb()
        points = rng.uniform(bounds.minimum - 0.2, bounds.maximum + 0.2, (20000, 3))
        inside = points[solid.contains(points)]
        assert len(inside) > 0
        assert np.all(inside >= bounds.minimum - 1e-9) and np.all(inside <= bounds.maximum + 1e-9)


def test_pose_inverse_and_compose():
    pose = Pose.from_euler((1, 2, 3), yaw=0.3, pitch=0.2, roll=-0.1)
    points = np.random.default_rng(0).normal(size=(5, 3))
    assert np.allclose(pose.inverse().apply(pose.apply(points)), points)
    assert np.allclose(pose.compose(pose.inverse()).apply(points), points)


def test_chords_match_analytic_values(cpu):
    solids = [
        box((0, 0, 0), (0.2, 0.4, 0.6), Material.STEEL),
        ellipsoid((1, 0, 0), (0.1, 0.1, 0.1), Material.WATER),
        cylinder_along((2, 0, 0), (0, 0, 1), 0.05, 0.3, Material.ALUMINIUM),
    ]
    origins = [[0, -5, 0], [1, -5, 0], [1, -5, 0.06], [2, -5, 0], [2, 0, -5]]
    directions = [[0, 1, 0]] * 4 + [[0, 0, 1]]
    lengths = _trace_lengths(solids, origins=origins, directions=directions, device=cpu)
    assert lengths[0, 0] == pytest.approx(0.4, abs=1e-5)
    assert lengths[1, 1] == pytest.approx(0.2, abs=1e-5)
    assert lengths[2, 1] == pytest.approx(2 * np.sqrt(0.1**2 - 0.06**2), abs=1e-5)
    assert lengths[3, 2] == pytest.approx(0.1, abs=1e-5)
    assert lengths[4, 2] == pytest.approx(0.3, abs=1e-5)


def test_rotated_box_chord_matches_point_sampling(cpu):
    solid = box((0, 0, 0), (0.2, 0.4, 0.6), Material.STEEL, rotation_from_euler(0.3, 0.2, 0.1))
    length = _trace_lengths([solid], origins=[[0.02, -5, 0.01]], directions=[[0, 1, 0]], device=cpu)[0, 0]
    t = np.linspace(4.0, 6.0, 400001)
    sampled = solid.contains(np.array([0.02, -5, 0.01]) + t[:, None] * np.array([0, 1, 0])).sum() * (t[1] - t[0])
    assert length == pytest.approx(sampled, abs=1e-4)


def test_hollow_box_net_material_is_two_walls(cpu):
    shell = hollow_box((0, 0, 0), (0.3, 0.3, 0.3), 0.002, Material.STEEL)
    tensors = SolidTensors.from_solids(shell, owners=np.zeros(2, dtype=int), device=cpu)
    eye = torch.eye(len(Material))
    weights = eye[tensors.material] - eye[tensors.displaced]
    rays = RayBundle.from_numpy(np.array([[0.0, -1.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]), device=cpu)
    reducer = PathLengthReducer(1, weights)
    trace(rays, tensors, reducers=[reducer])
    assert reducer.result[0, Material.STEEL].item() == pytest.approx(0.004, abs=1e-6)


def test_first_hit_skips_transparent_solids(cpu):
    solids = [box((0, 0, 0), (0.1, 0.01, 0.1), Material.GLASS), box((0, 1, 0), (0.1, 0.1, 0.1), Material.STEEL)]
    tensors = SolidTensors.from_solids(solids, owners=np.array([7, 9]), device=cpu)
    rays = RayBundle.from_numpy(np.array([[0.0, -1.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]), device=cpu)
    reducer = FirstHitReducer(1, opaque=torch.tensor([False, True]), owner=tensors.owner)
    trace(rays, tensors, reducers=[reducer])
    assert reducer.hit_owner.item() == 9
    assert reducer.distance.item() == pytest.approx(1.95, abs=1e-5)


def test_segment_cumsum_restarts_at_segment_starts():
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    starts = torch.tensor([True, False, True, False, False])
    assert _segment_cumsum(values, starts).tolist() == [1.0, 3.0, 3.0, 7.0, 12.0]


def test_backscatter_of_thin_slab_matches_analytic_integral(cpu):
    """Single homogeneous slab: S = N0 * kappa * (1 - exp(-alpha L)) / alpha * A / t^2 (t ~ constant)."""
    thickness, distance, area = 0.01, 2.0, 1.0
    slab = [box((0, distance + thickness / 2, 0), (1.0, thickness, 1.0), Material.WATER)]
    tensors = SolidTensors.from_solids(slab, owners=np.zeros(1, dtype=int), device=cpu)
    alpha, kappa, photons = 20.0, 0.5, 1000.0
    reducer = BackscatterReducer(
        1,
        delta_alpha=torch.tensor([[alpha]]),
        delta_kappa=torch.tensor([[kappa]]),
        photons=torch.tensor([photons]),
        detector_area_m2=area,
        delta_alpha_reference=torch.tensor([alpha]),
        object_ids=[0],
        owner=tensors.owner,
    )
    trace(RayBundle.from_numpy(np.zeros((1, 3)), np.array([[0.0, 1.0, 0.0]]), device=cpu), tensors, reducers=[reducer])
    expected = photons * kappa * -np.expm1(-alpha * thickness) / alpha * area / (distance + thickness / 2) ** 2
    assert reducer.signal.item() == pytest.approx(expected, rel=1e-3)
    assert reducer.entry_depth[0, 0].item() == pytest.approx(0.0, abs=1e-6)


def _water_backscatter(with_steel_plate: bool, device) -> float:
    """Backscatter signal of a water block, optionally behind a 1 mm steel plate."""
    solids = [box((0, 2.1, 0), (1, 0.2, 1), Material.WATER)]

    if with_steel_plate:
        solids.append(box((0, 1.99, 0), (1, 0.001, 1), Material.STEEL))

    tensors = SolidTensors.from_solids(solids, owners=np.zeros(len(solids), dtype=int), device=device)
    alpha = torch.tensor([[40.0], [900.0]])[: len(solids)]
    kappa = torch.tensor([[1.0], [0.0]])[: len(solids)]
    reducer = BackscatterReducer(
        1,
        delta_alpha=alpha,
        delta_kappa=kappa,
        photons=torch.tensor([1.0]),
        detector_area_m2=1.0,
        delta_alpha_reference=alpha[:, 0],
        object_ids=[],
        owner=tensors.owner,
    )
    trace(
        RayBundle.from_numpy(np.zeros((1, 3)), np.array([[0.0, 1.0, 0.0]]), device=device), tensors, reducers=[reducer]
    )
    return reducer.signal.item()


def test_backscatter_is_attenuated_by_a_steel_plate_in_front(cpu):
    expected = _water_backscatter(False, cpu) * np.exp(-900.0 * 0.001)
    assert _water_backscatter(True, cpu) == pytest.approx(expected, rel=1e-3)


def _mesh_box(size, kind, material, **kwargs) -> MeshSolid:
    cube = trimesh.creation.box(extents=size)
    return MeshSolid(TriangleMesh(cube.vertices, cube.faces), kind=kind, material=material, **kwargs)


def test_mesh_parts_trace_like_the_solids_they_represent(rng):
    device = default_device()
    pose = Pose.from_euler((0.3, 0.1, -0.2), yaw=0.4, pitch=0.2, roll=-0.3)
    size = (0.3, 0.5, 0.2)
    analytic = box((0, 0, 0), size, Material.STEEL, rotation=np.eye(3)).transformed(pose)
    closed = _mesh_box(size, kind=SurfaceKind.CLOSED, material=Material.STEEL).transformed(pose)
    origins = np.column_stack([np.full(400, -2.0), rng.uniform(-0.4, 0.4, (400, 2))])
    directions = np.tile([1.0, 0.0, 0.0], (400, 1)) + rng.normal(0.0, 0.05, (400, 3))
    expected = _trace_lengths([analytic], origins, directions=directions, device=device)
    traced = _trace_lengths([closed], origins, directions=directions, device=device)
    assert (expected > 0).sum() > 50
    assert np.allclose(traced, expected, atol=1e-5)
    # A sheet crossed at incidence theta adds thickness / cos(theta) (two faces of a thin box: twice).
    sheet = _mesh_box((0.4, 0.4, 0.001), kind=SurfaceKind.SHELL, material=Material.STEEL, thickness_m=0.002)
    theta = 0.5
    origin = np.array([[0.0, -1.0, -np.tan(theta)]])
    direction = np.array([[0.0, np.cos(theta), np.sin(theta)]])
    rotated = sheet.transformed(Pose.from_euler(pitch=0.0, roll=-np.pi / 2))
    traced = _trace_lengths([rotated], origin, directions=direction, device=device)
    assert traced[0, 0] == pytest.approx(2 * 0.002 / np.cos(theta), rel=1e-4)


def test_mesh_parts_contain_their_interior_and_report_their_bounds(rng):
    pose = Pose.from_euler((1.0, 2.0, 0.5), yaw=0.7)
    part = _mesh_box((0.4, 0.2, 0.3), kind=SurfaceKind.CLOSED, material=Material.WATER).transformed(pose)
    reference = box((0, 0, 0), (0.4, 0.2, 0.3), Material.WATER).transformed(pose)
    points = rng.uniform(reference.aabb().minimum - 0.1, reference.aabb().maximum + 0.1, (5000, 3))
    assert np.array_equal(part.contains(points), reference.contains(points))
    assert np.allclose(part.aabb().minimum, reference.aabb().minimum, atol=1e-6)
    assert part.volume() == pytest.approx(0.4 * 0.2 * 0.3, rel=1e-6)
