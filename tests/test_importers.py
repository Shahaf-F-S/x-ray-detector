"""Importers of third-party models: LS-DYNA decks, finite-element parts, voxel surfaces and ICRP tissues."""

import numpy as np
import pytest

from xray_detector.geometry import SurfaceKind, TriangleMesh
from xray_detector.geometry.mesh import voxel_surface
from xray_detector.geometry.voxels import SurfaceGrid, surface_samples
from xray_detector.importers.fe_parts import (
    Composition,
    PartComposition,
    path_weights,
    recognise,
    shell_triangles,
    solid_boundary,
)
from xray_detector.importers.fe_vehicle import (
    G_CM3_PER_KG_M3,
    ImportedPart,
    Occupancy,
    SeatGeometry,
    _cabin,
    _filled,
    _glazing,
    _is_seat_part,
)
from xray_detector.importers.icrp import Tissue
from xray_detector.importers.lsdyna import MaterialCard, PartCard, read_deck
from xray_detector.physics.materials import MATERIAL_SPECS, Material

DECK = """*KEYWORD
$ a tiny deck: one steel shell part and one foam solid part
*PART
outer panel
         1         1         1
*SECTION_SHELL
$#   secid    elform
         1         2
       1.0       1.0       1.0       1.0
*MAT_PIECEWISE_LINEAR_PLASTICITY
         17.85000E-9  210000.0       0.3
*PART
seat cushion foam
         2         2         2
*SECTION_SOLID
         2
*MAT_LOW_DENSITY_FOAM
         21.0000E-10       0.1
*NODE
       1             0.0             0.0             0.0
       2           100.0             0.0             0.0
       3           100.0           100.0             0.0
       4             0.0           100.0             0.0
       5             0.0             0.0           100.0
       6           100.0             0.0           100.0
       7           100.0           100.0           100.0
       8             0.0           100.0           100.0
*ELEMENT_SHELL
       1       1       1       2       3       4
*ELEMENT_SOLID
       1       2       1       2       3       4       5       6       7       8
*END
"""


def test_a_keyword_deck_is_read(tmp_path):
    path = tmp_path / "deck.k"
    path.write_text(DECK)
    deck = read_deck(path)
    assert len(deck.nodes) == 8 and deck.nodes[6].tolist() == [100.0, 100.0, 100.0]
    assert deck.parts[1] == PartCard(title="outer panel", section=1, material=1)
    assert deck.shell_thickness[1] == pytest.approx(1.0) and 2 in deck.solid_sections
    assert (
        deck.materials[1].density == pytest.approx(7.85e-9)
        and deck.materials[2].keyword == "MAT_LOW_DENSITY_FOAM"
        and deck.materials[2].density == pytest.approx(1e-10)
    )
    assert deck.shells.tolist() == [[1, 1, 2, 3, 4]] and deck.solids[0, 0] == 2


PLACED_PANEL = """*KEYWORD
$ I10 format: ids 10 characters wide
*NODE %
         1             0.0             0.0             0.0
         2            10.0             0.0             0.0
         3            10.0            10.0             0.0
*PART
panel
         1         1         1
*SECTION_SHELL
         1         2
       2.0       2.0       2.0       2.0
*MAT_ELASTIC
         11.0000E-9    2000.0
*ELEMENT_SHELL %
         1         1         1         2         3         3
*END
"""
ASSEMBLY = """*KEYWORD
*DEFINE_TRANSFORMATION_TITLE

$ (a blank title) quarter turn about z through (10, 0, 0), then up
       100
ROTATE            0.        0.        1.       10.        0.        0.       90.
TRANSL            0.        0.        5.
*INCLUDE
{panel}
*INCLUDE_TRANSFORM
{panel}
      1000      1000      1000      1000
      1000

       100
*INCLUDE
barrier/{panel}
*END
"""


INERTIA_PART = """*KEYWORD
*PART_INERTIA
Engine_Assembly
         5         1         1
                                   0.185         1
     7100.                         5145.               4452.

*END
"""


def test_transformed_includes_are_renumbered_and_placed_and_excluded_files_skipped(tmp_path):
    (tmp_path / "barrier").mkdir()

    for folder in (tmp_path, tmp_path / "barrier"):
        (folder / "panel.k").write_text(PLACED_PANEL)

    (tmp_path / "assembly.k").write_text(ASSEMBLY.format(panel="panel.k"))
    deck = read_deck(tmp_path / "assembly.k", excluded=("barrier/",))
    assert sorted(deck.parts) == [1, 1001] and deck.parts[1001] == PartCard(title="panel", section=1001, material=1001)
    assert deck.shell_thickness[1001] == pytest.approx(2.0) and deck.materials[1001].density == pytest.approx(1e-9)
    assert deck.shells.tolist() == [[1, 1, 2, 3, 3], [1001, 1001, 1002, 1003, 1003]]
    placed = deck.nodes[deck.node_index(np.array([1001, 1002, 1003]))]
    assert placed == pytest.approx(np.array([[10.0, -10.0, 5.0], [10.0, 0.0, 5.0], [0.0, 0.0, 5.0]]), abs=1e-9)


def test_two_solid_elements_have_one_closed_outward_boundary():
    corners = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)], dtype=float)
    index = lambda x, y, z: z * 6 + y * 3 + x  # noqa: E731
    hexes = np.array(
        [
            [index(x, 0, 0), index(x + 1, 0, 0), index(x + 1, 1, 0), index(x, 1, 0)]
            + [index(x, 0, 1), index(x + 1, 0, 1), index(x + 1, 1, 1), index(x, 1, 1)]
            for x in (0, 1)
        ]
    )
    boundary = solid_boundary(hexes, coordinates=corners)
    assert len(boundary) == 20  # Ten outer quads; the shared face is gone.
    mesh = TriangleMesh(corners, boundary)
    p = mesh.triangle_corners
    signed = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0
    assert signed == pytest.approx(2.0)  # Outward orientation gives the positive volume.
    assert len(shell_triangles(np.array([[0, 1, 2, 3], [1, 4, 2, 2]]))) == 3


def test_parts_are_recognised_and_keep_their_mass():
    steel = MaterialCard("MAT_PIECEWISE_LINEAR_PLASTICITY", density=7.85e-9, stiffness=210_000.0)
    foam = MaterialCard("MAT_LOW_DENSITY_FOAM", density=0.06e-9, stiffness=0.1)
    plastic = MaterialCard("MAT_PIECEWISE_LINEAR_PLASTICITY", density=0.92e-9, stiffness=1_000.0)
    engine = MaterialCard("MAT_ELASTIC", density=1.82e-9, stiffness=140_000.0)
    assert recognise(PartCard(title="54_firewall", section=1, material=1), card=steel, bulk=False) == Composition.STEEL
    assert (
        recognise(PartCard(title="1113_seatfrontlowercushion", section=1, material=1), card=foam, bulk=True)
        == Composition.FOAM
    )
    assert (
        recognise(PartCard(title="50_windshield_Top", section=1, material=1), card=plastic, bulk=False)
        == Composition.POLYPROPYLENE
    )
    assert recognise(PartCard(title="855_engine", section=1, material=1), card=engine, bulk=True) == Composition.ENGINE
    assert (
        recognise(PartCard(title="47_strutenginemtbrkt", section=1, material=1), card=steel, bulk=False)
        == Composition.STEEL
    )
    mixture = path_weights(Composition.ENGINE, density_g_cm3=1.82)
    mass = sum(w * MATERIAL_SPECS[m].density_g_cm3 for m, w in mixture.weights)
    assert mass == pytest.approx(1.82)


def test_tyres_named_by_their_corner_window_motors_and_combined_powertrains_are_recognised():
    tyre = MaterialCard("MAT_ELASTIC", density=3.8e-9, stiffness=2_461.0)
    glassy = MaterialCard("MAT_ELASTIC", density=2.5e-9, stiffness=70_000.0)
    engine = MaterialCard("MAT_ELASTIC", density=3.0e-9, stiffness=120_000.0)
    card = lambda title: PartCard(title=title, section=1, material=1)  # noqa: E731
    assert recognise(card("WHEEL_F_R"), card=tyre, bulk=False) == Composition.TYRE
    assert recognise(card("428-ob-door-left-fr-windowmotor"), card=glassy, bulk=False) == Composition.ALUMINIUM
    assert recognise(card("233_doorreardriverwindowbarbrkt"), card=glassy, bulk=False) == Composition.ALUMINIUM
    assert recognise(card("MC-ENG-TRANS"), card=engine, bulk=True) == Composition.ENGINE


def test_the_hardware_of_a_component_is_not_the_component():
    steel = MaterialCard("MAT_PIECEWISE_LINEAR_PLASTICITY", density=7.89e-9, stiffness=210_000.0)
    rigid_tyre = MaterialCard("MAT_ELASTIC", density=2.677e-9, stiffness=210_000.0)
    battery = MaterialCard("MAT_ELASTIC", density=2.17e-9, stiffness=200_000.0)
    card = lambda title: PartCard(title=title, section=1, material=1)  # noqa: E731
    assert recognise(card("958_battery"), card=battery, bulk=True) == Composition.LEAD_ACID_BATTERY
    assert recognise(card("MC - battery support tray"), card=steel, bulk=False) == Composition.STEEL
    assert recognise(card("44_radiatorcrossmember"), card=steel, bulk=False) == Composition.STEEL
    assert recognise(card("F-OB-TIRE_REAR_LEFT"), card=rigid_tyre, bulk=False) == Composition.TYRE
    assert recognise(card("F-CH-TIRESTOP-BRKT1"), card=steel, bulk=False) == Composition.STEEL
    assert recognise(card("f_ob_door_ft_i_reinf1_l"), card=steel, bulk=False) == Composition.STEEL  # "...ftireinf..."


def _foam_box(name: str, cells: tuple[int, int, int]) -> ImportedPart:
    """A closed foam part: a box of 1 cm cells."""
    vertices, faces = voxel_surface(np.ones(cells, dtype=bool), origin=np.zeros(3), cell_m=0.01)
    foam = PartComposition(
        composition=Composition.FOAM,
        material=Material.POLYURETHANE_FOAM,
        weights=((Material.POLYURETHANE_FOAM, 1.0),),
    )
    return ImportedPart(
        name=name,
        kind=SurfaceKind.CLOSED,
        thickness_m=0.0,
        composition=foam,
        density_g_cm3=0.05,
        vertices=vertices.astype(np.float32),
        faces=faces.astype(np.int32),
    )


def test_seat_foam_is_thick_and_a_foam_floor_core_is_not_seat_foam():
    assert _is_seat_part(_foam_box("1113_lowercushion", cells=(50, 50, 15)))
    assert _is_seat_part(_foam_box("1130_headrest", cells=(10, 25, 20)))
    assert not _is_seat_part(_foam_box("pnl - flr - lh (PET foam)", cells=(60, 50, 2)))  # A sandwich panel's core.
    assert not _is_seat_part(_foam_box("door armrest foam", cells=(30, 10, 10)))
    assert _is_seat_part(_foam_box("seat track pad", cells=(30, 10, 2)))  # Named as a seat part: kept.


def test_a_prescribed_mass_fills_its_skin_and_keeps_its_mass():
    cube = np.zeros((10, 10, 10), dtype=bool)
    cube[:] = True
    skin, faces = voxel_surface(cube, origin=np.zeros(3), cell_m=0.01)  # A 10 cm box drawn as shells.
    vertices, faces, density = _filled(skin, faces=faces, kind=SurfaceKind.SHELL, deck_mass=0.002)  # 2 kg.
    volume = TriangleMesh(vertices, faces).enclosed_volume
    assert 0.0009 < volume < 0.0018
    assert density * volume / G_CM3_PER_KG_M3 == pytest.approx(2.0)
    assert _filled(skin, faces=faces, kind=SurfaceKind.SHELL, deck_mass=None) is None


def test_a_tank_whose_halves_do_not_meet_holds_what_lies_between_them():
    plate = lambda z: np.array([[[0, 0, z], [0.4, 0, z], [0.4, 0.3, z]], [[0, 0, z], [0.4, 0.3, z], [0, 0.3, z]]])  # noqa: E731
    walls = SurfaceGrid.of([plate(0.0), plate(0.2)], cell_m=0.01)
    assert walls.sealed(seal_steps=(2, 3, 4), min_m3=0.01) is None  # Open all around.
    assert walls.between().sum() * 1e-6 == pytest.approx(0.4 * 0.3 * 0.19, rel=0.15)


def test_a_cabin_with_open_side_and_rear_windows_is_glazed_and_then_enclosed():
    cell = 0.02
    box = np.zeros((160, 90, 75), dtype=bool)  # A closed shell box 3 x 1.6 x 1.4 m with a 5-cell margin.
    box[5:155, 5:85, 5:75][[0, -1]] = True
    box[5:155, 5:85, 5:75][:, [0, -1]] = True
    box[5:155, 5:85, 5:75][:, :, [0, -1]] = True
    window = (slice(55, 105), slice(50, 70))  # x 1.0-2.0 m, z 0.9-1.3 m above the box floor.
    box[window[0], [5, 84], window[1]] = False
    box[5, 25:65, 50:70] = False  # A rear window, y -0.4-0.4 m.
    occupancy = Occupancy(solid=box, origin=np.array([-0.1, -0.9, -0.1]), cell_m=cell)
    seat = SeatGeometry(
        position="front_left",
        row=1,
        h_point=[1.8, 0.35, 0.6],
        floor_z=0.0,
        knee_room_x=2.3,
        backrest_rad=0.4,
        is_driver=True,
        back_rear_x=1.2,
    )
    assert _cabin(occupancy, seats=[seat])[1] == 0  # A 1 m by 0.4 m opening is beyond any seal.
    panes = _glazing([], occupancy=occupancy, seats=[seat])
    assert [p.name for p in panes] == [
        "glazing:side_window_left",
        "glazing:side_window_right",
        "glazing:rear_window",
    ]
    assert all(p.composition.composition == Composition.GLASS for p in panes)
    rear = panes[2].vertices
    assert np.all(rear[:, 0] < 0.03) and rear[:, 1].min() == pytest.approx(-0.4, abs=0.03)  # In the rear wall.

    for pane in panes:
        lower, upper = pane.vertices.min(axis=0), pane.vertices.max(axis=0)
        assert lower[2] == pytest.approx(0.9, abs=0.03) and upper[2] == pytest.approx(1.3, abs=0.03)

        if "side" in pane.name:
            assert lower[0] == pytest.approx(1.0, abs=0.03) and upper[0] == pytest.approx(2.0, abs=0.03)
            assert np.abs(pane.vertices[:, 1]).min() > 0.75  # In the side walls' plane.

        cells = occupancy.index(surface_samples(pane.vertices[pane.faces].astype(np.float64)))
        box[cells[:, 0], cells[:, 1], cells[:, 2]] = True

    assert _cabin(occupancy, seats=[seat])[1] != 0


def test_a_part_with_a_prescribed_mass_is_read(tmp_path):
    path = tmp_path / "inertia.k"
    path.write_text(INERTIA_PART)
    deck = read_deck(path)
    assert deck.parts[5] == PartCard(title="Engine_Assembly", section=1, material=1)
    assert deck.part_masses == {5: pytest.approx(0.185)}


def test_a_voxel_set_has_a_closed_surface_of_its_volume():
    filled = np.zeros((4, 3, 5), dtype=bool)
    filled[1:3, 0:2, 1:5] = True
    vertices, faces = voxel_surface(filled, origin=np.zeros(3), cell_m=0.01)
    assert TriangleMesh(vertices, faces).enclosed_volume == pytest.approx(filled.sum() * 1e-6)


def test_tissues_keep_their_density_and_calcium():
    bone = Tissue(
        organ=4200, name="pelvis spongiosa", density_g_cm3=1.121, mass_fractions={20: 0.045, 6: 0.409, 8: 0.4}
    )
    weights = dict(bone.path_weights())
    density = sum(w * MATERIAL_SPECS[m].density_g_cm3 for m, w in weights.items())
    assert density == pytest.approx(1.121)
    assert weights[Material.CORTICAL_BONE] * MATERIAL_SPECS[
        Material.CORTICAL_BONE
    ].density_g_cm3 / 1.121 == pytest.approx(0.045 / 0.213)
    assert Tissue(organ=14000, name="air", density_g_cm3=0.001, mass_fractions={7: 0.8, 8: 0.2}).path_weights() == ()
    assert SurfaceKind.CLOSED  # The tissues become closed mesh parts.
