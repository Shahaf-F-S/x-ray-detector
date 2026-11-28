"""Downloaded weapon and explosive models: the FBX reader, conversion (shape, materials by name, texture and
casing, mass), loading, and the parametric explosive kinds."""

import struct

import numpy as np
import pytest
import trimesh
from matplotlib import image

from xray_detector.geometry import SurfaceKind
from xray_detector.importers.fbx import MAGIC, read_meshes
from xray_detector.importers.threat_models import (
    LOADED_MAGAZINE,
    POLYMER,
    STEEL,
    TNT,
    WOOD,
    PartRule,
    ThreatSource,
    import_threat,
    natural_density,
    write_threat,
)
from xray_detector.physics.materials import MATERIAL_SPECS, Material
from xray_detector.scene.assets import real_threats, threats
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.real_vehicles import CONVERTED_FOLDER, EXTERNAL_ENV
from xray_detector.scene.labels import ObjectKind

MASS_KG = 1.0
LENGTH_M = 0.2
CASED_MASS_KG = 3.0
"""A cased test item: its TNT fill (2.4 kg) and a lighter steel casing than a solid one."""
FBX_VERSION = 7400
"""32-bit record headers."""
NULL_RECORD = bytes(13)
CORNER_UV = {True: (0.25, 0.5), False: (0.75, 0.5)}
"""Texture coordinates of a metal and a non-metal texel in the test's metallic map (white left half)."""
BOX_QUADS = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
"""Outward quads of a box whose corner i is at (i & 1, i >> 1 & 1, i >> 2 & 1)."""


def _pistol(path) -> None:
    """A three-part 'pistol' in glTF's y-up frame (length x, height y): slide, polymer grip, magazine."""
    scene = trimesh.Scene()
    parts = {
        "Slide": ((0.20, 0.03, 0.025), (0.0, 0.0, 0.0)),
        "Grip_rubber": ((0.05, 0.10, 0.03), (-0.06, -0.065, 0.0)),
        "Magazine": ((0.03, 0.08, 0.02), (-0.02, -0.06, 0.0)),
    }

    for name, (extents, center) in parts.items():
        box = trimesh.creation.box(extents=extents)
        box.apply_translation(center)
        scene.add_geometry(box, node_name=name, geom_name=name)

    scene.export(path)


def _source() -> ThreatSource:
    return ThreatSource(
        key="test_pistol",
        kind=ObjectKind.HANDGUN,
        title="Test pistol",
        file="pistol.glb",
        url="https://example.org/pistol",
        author="test",
        license="CC0",
        length_m=LENGTH_M,
        mass_kg=MASS_KG,
        default=PartRule((), STEEL),
    )


def test_a_downloaded_model_gets_its_materials_size_and_mass(tmp_path):
    _pistol(tmp_path / "pistol.glb")
    threat = import_threat(_source(), external=tmp_path)
    mixtures = {p.name.split()[0]: (p.mixture, p.solid) for p in threat.parts}
    assert mixtures == {"Slide": (STEEL, False), "Grip_rubber": (POLYMER, True), "Magazine": (LOADED_MAGAZINE, False)}
    assert max(threat.size_m) == pytest.approx(LENGTH_M, rel=0.03)
    assert threat.mass_kg == pytest.approx(MASS_KG, rel=0.01)
    grip = next(p for p in threat.parts if p.solid)
    assert grip.density_g_cm3 == pytest.approx(natural_density(POLYMER))
    assert all(p.density_g_cm3 < natural_density(p.mixture) for p in threat.parts if not p.solid)


def test_a_converted_model_is_a_threat_asset_of_its_kind(tmp_path, monkeypatch):
    _pistol(tmp_path / "pistol.glb")
    write_threat(import_threat(_source(), external=tmp_path), folder=tmp_path / CONVERTED_FOLDER / "threats")
    monkeypatch.setenv(EXTERNAL_ENV, str(tmp_path))
    real_threats.threat_records.cache_clear()
    real_threats.load_threat.cache_clear()

    try:
        assert real_threats.threat_keys(ObjectKind.HANDGUN, split=AssetSplit.TEST) == ["test_pistol"]
        template = real_threats.threat_template("test_pistol")
        assert template.kind == ObjectKind.HANDGUN and len(template.solids) == 3
        assert all(s.kind == SurfaceKind.CLOSED for s in template.solids)
        mass = sum(
            s.volume() * sum(w * MATERIAL_SPECS[m].density_g_cm3 for m, w in s.composition()) for s in template.solids
        )
        assert mass * 1000.0 == pytest.approx(MASS_KG, rel=0.02)

    finally:
        real_threats.threat_records.cache_clear()
        real_threats.load_threat.cache_clear()


def test_tnt_blocks_and_dynamite_bundles_are_built_of_their_explosives():
    for variant in range(5):
        block = threats.build_tnt_block(variant, np.random.default_rng(variant))
        tnt = [s for s in block.solids if s.material == Material.TNT]
        mass = sum(np.prod(s.aabb().size) for s in tnt) * MATERIAL_SPECS[Material.TNT].density_g_cm3 * 1000.0
        assert min(threats.TNT_BLOCK_MASSES_KG) * 0.9 < mass < max(threats.TNT_BLOCK_MASSES_KG) * 1.1
        bundle = threats.build_dynamite(variant, np.random.default_rng(variant))
        sticks = [s for s in bundle.solids if s.material == Material.DYNAMITE]
        assert 3 <= len(sticks) <= 8
        assert all(s.aabb().size[0] == pytest.approx(threats.DYNAMITE_STICK[1], rel=0.02) for s in sticks)


def _fbx_value(value) -> bytes:
    if isinstance(value, str):
        return b"S" + struct.pack("<I", len(value)) + value.encode()

    if isinstance(value, int):
        return b"L" + struct.pack("<q", value)

    if isinstance(value, float):
        return b"D" + struct.pack("<d", value)

    code = b"d" if value.dtype == np.float64 else b"i"
    return code + struct.pack("<III", len(value), 0, value.nbytes) + value.tobytes()


def _fbx_record(record: tuple, offset: int) -> bytes:
    """A record (name, values, children) written at `offset` (headers hold absolute end offsets)."""
    name, values, children = record
    properties = b"".join(_fbx_value(v) for v in values)
    start = offset + struct.calcsize("<III") + 1 + len(name) + len(properties)
    nested = b""

    for child in children:
        nested += _fbx_record(child, offset=start + len(nested))

    nested += NULL_RECORD if children else b""
    header = struct.pack("<III", start + len(nested), len(values), len(properties))
    return header + bytes([len(name)]) + name.encode() + properties + nested


def _vector_property(name: str, vector: tuple[float, float, float]) -> tuple:
    return "P", (name, name, "", "A", *map(float, vector)), ()


def _write_fbx(path, boxes: list[tuple], rotation_deg=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0)) -> None:
    """One model of boxes (lower corner, size, metal): metal boxes in material slot 0, the others in slot 1, with
    corner texture coordinates on the metal or the non-metal half of a texture."""
    vertices, polygons, uv, slots = [], [], [], []

    for lower, size, metal in boxes:
        base = len(vertices)
        vertices += [np.asarray(lower) + np.asarray(size) * ((i & 1), (i >> 1) & 1, (i >> 2) & 1) for i in range(8)]

        for quad in BOX_QUADS:
            polygons += [base + q for q in quad[:-1]] + [~(base + quad[-1])]
            uv += list(CORNER_UV[metal]) * len(quad)
            slots.append(0 if metal else 1)

    layer_uv = (
        ("MappingInformationType", ("ByPolygonVertex",), ()),
        ("ReferenceInformationType", ("Direct",), ()),
        ("UV", (np.asarray(uv, dtype=np.float64),), ()),
    )
    layer_material = (
        ("MappingInformationType", ("ByPolygon",), ()),
        ("Materials", (np.asarray(slots, dtype=np.int32),), ()),
    )
    geometry = (
        "Geometry",
        (20, "Boxes\x00\x01Geometry", "Mesh"),
        (
            ("Vertices", (np.asarray(vertices, dtype=np.float64).ravel(),), ()),
            ("PolygonVertexIndex", (np.asarray(polygons, dtype=np.int32),), ()),
            ("LayerElementUV", (0,), layer_uv),
            ("LayerElementMaterial", (0,), layer_material),
        ),
    )
    transform = (_vector_property("Lcl Rotation", rotation_deg), _vector_property("Lcl Translation", translation))
    model = ("Model", (10, "Boxes\x00\x01Model", "Mesh"), (("Properties70", (), transform),))
    materials = tuple(
        ("Material", (30 + i, f"{name}\x00\x01Material", ""), ()) for i, name in enumerate(("Metal", "Other"))
    )
    links = tuple(("C", ("OO", child, parent), ()) for child, parent in ((10, 0), (20, 10), (30, 10), (31, 10)))
    data = MAGIC + b"\x1a\x00" + struct.pack("<I", FBX_VERSION)

    for record in (("Objects", (), (model, geometry, *materials)), ("Connections", (), links)):
        data += _fbx_record(record, offset=len(data))

    path.write_bytes(data + NULL_RECORD)


def _metallic_texture(path) -> None:
    """A metallic map: metal (white) on its left half, non-metal (black) on its right."""
    texels = np.zeros((4, 4, 3))
    texels[:, :2] = 1.0
    image.imsave(path, texels)


def test_fbx_meshes_are_placed_triangulated_and_split_by_material(tmp_path):
    path = tmp_path / "boxes.fbx"
    _write_fbx(
        path,
        boxes=[((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), True), ((5.0, 0.0, 0.0), (1.0, 1.0, 1.0), False)],
        rotation_deg=(0.0, 0.0, 90.0),
        translation=(10.0, 0.0, 0.0),
    )
    meshes = {m.material: m for m in read_meshes(path)}
    assert set(meshes) == {"Metal", "Other"}
    metal = meshes["Metal"]
    assert metal.model == "Boxes" and len(metal.faces) == 12 and len(metal.vertices) == 8
    # Turned 90 degrees about z (x to y), then moved 10 along x.
    np.testing.assert_allclose(metal.vertices.min(axis=0), (8.0, 0.0, 0.0), atol=1e-9)
    np.testing.assert_allclose(metal.vertices.max(axis=0), (10.0, 1.0, 3.0), atol=1e-9)
    assert trimesh.Trimesh(metal.vertices, metal.faces).volume == pytest.approx(6.0)
    np.testing.assert_allclose(metal.uv, np.broadcast_to(CORNER_UV[True], metal.uv.shape))


def _fbx_source(
    rule: PartRule, metallic: str = "", nonmetal: PartRule | None = None, mass_kg: float = MASS_KG
) -> ThreatSource:
    return ThreatSource(
        key="test_item",
        kind=ObjectKind.GRENADE,
        title="Test item",
        file="item.fbx",
        url="https://example.org/item",
        author="test",
        license="CC0",
        length_m=LENGTH_M,
        mass_kg=mass_kg,
        default=rule,
        metallic=metallic,
        nonmetal=nonmetal,
    )


def test_the_metallic_texture_splits_a_part_into_metal_and_furniture(tmp_path):
    half = (0.1, 0.04, 0.05)
    _write_fbx(tmp_path / "item.fbx", boxes=[((0.0, 0.0, 0.0), half, True), ((0.1, 0.0, 0.0), half, False)])
    _metallic_texture(tmp_path / "metallic.png")
    wood = PartRule((), WOOD, solid=True)
    source = _fbx_source(PartRule((), STEEL, split=True), metallic="metallic.png", nonmetal=wood)
    threat = import_threat(source, external=tmp_path)
    metal_parts = [p for p in threat.parts if p.mixture == STEEL]
    wood_parts = [p for p in threat.parts if p.mixture == WOOD]
    assert len(metal_parts) == 1 and len(wood_parts) == 1
    assert metal_parts[0].volume_m3 == pytest.approx(wood_parts[0].volume_m3, rel=0.1)
    assert wood_parts[0].density_g_cm3 == pytest.approx(natural_density(WOOD))
    assert threat.mass_kg == pytest.approx(MASS_KG, rel=0.01)


def test_a_casing_rule_makes_a_shell_around_its_fill(tmp_path):
    size, casing = np.array([LENGTH_M, 0.08, 0.12]), 0.005
    _write_fbx(tmp_path / "item.fbx", boxes=[((0.0, 0.0, 0.0), tuple(size), True)])
    source = _fbx_source(PartRule((), STEEL, casing_m=casing, fill=TNT), mass_kg=CASED_MASS_KG)
    threat = import_threat(source, external=tmp_path)
    parts = {p.name.split("[")[-1].rstrip("]"): p for p in threat.parts}
    assert set(parts) == {"casing", "fill"}
    fill = parts["fill"]
    assert fill.mixture == TNT and fill.solid and fill.density_g_cm3 == pytest.approx(natural_density(TNT))
    assert fill.volume_m3 == pytest.approx(np.prod(size - 2 * casing), rel=0.1)
    assert threat.mass_kg == pytest.approx(CASED_MASS_KG, rel=0.01)


def _volume(solid) -> float:
    return float(np.prod(solid.aabb().size)) if solid.shape.name == "BOX" else 0.0


def test_cartridges_are_brass_cases_around_smokeless_powder():
    for spec, builder in ((threats.RIFLE_CARTRIDGE, 0), (threats.PISTOL_CARTRIDGE, 1)):
        solids = threats._cartridge_column(np.zeros(3), size=(0.06, 0.01, 0.1), rotation=np.eye(3), cartridge=spec)
        brass, powder, lead = (
            next(s for s in solids if s.material == m)
            for m in (Material.BRASS, Material.SMOKELESS_POWDER, Material.LEAD)
        )
        assert powder.displaced == Material.BRASS
        assert (_volume(brass) - _volume(powder)) / _volume(powder) == pytest.approx(
            spec.brass_share / spec.powder_share
        )
        assert _volume(lead) > 0.0


def test_gunpowder_comes_in_retail_containers_of_smokeless_or_black_powder():
    powders = set()

    for variant in range(20):
        template = threats.build_gunpowder(variant, np.random.default_rng(variant))
        fills = [s for s in template.solids if s.material in (Material.SMOKELESS_POWDER, Material.BLACK_POWDER)]
        assert 1 <= len(fills) <= threats.MAX_CONTAINERS
        mass = sum(_volume(s) * MATERIAL_SPECS[s.material].density_g_cm3 * 1000.0 for s in fills)
        assert 0.1 < mass / len(fills) < 4.0
        powders |= {s.material for s in fills}

    assert powders == {Material.SMOKELESS_POWDER, Material.BLACK_POWDER}


def test_pipe_bombs_are_filled_with_low_explosives():
    fills = {threats.build_pipe_bomb(v, np.random.default_rng(v)).solids[1].material for v in range(30)}
    assert fills == set(threats.PIPE_BOMB_FILLS)
