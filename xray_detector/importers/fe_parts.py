"""Finite-element parts as radiographic parts: triangle surfaces and X-ray compositions.

Surfaces: shell elements become triangles (quads split along a canonical diagonal) with the section thickness;
solid elements become the closed boundary of their part (faces that only one element of the part has).

Compositions: a crash model gives every part a mass density, a stiffness and a name, not a chemistry. The
part's chemistry is recognised from its name (glass, tyre, engine, battery, ...) and otherwise from its stiffness
and density (steel above ~150 GPa, aluminium or glass around 70 GPa, polymers, rubber and foams below), and its
mass is kept: a crash model often lumps a component's mass into a simplified shape (an engine as a solid block
of 1.8 g/cm^3), so the path-length weights carry the model's density. A mixture's mass fractions follow from
typical constructions (tyres with steel belts, aluminium-and-iron engines, lead-acid batteries).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.geometry.mesh import SurfaceKind
from xray_detector.importers.lsdyna import KeywordDeck, MaterialCard, PartCard
from xray_detector.physics.materials import MATERIAL_SPECS, Material

DECK_DENSITY_TO_G_CM3: Final = 1e9
"""t/mm^3 -> g/cm^3."""
DECK_LENGTH_TO_M: Final = 1e-3
DECK_MASS_TO_KG: Final = 1e3
"""t -> kg."""
STEEL_STIFFNESS_MPA: Final = 150_000.0
LIGHT_METAL_STIFFNESS_MPA: Final = 40_000.0
FOAM_DENSITY_G_CM3: Final = 0.35
MAX_FOAM_DENSITY_G_CM3: Final = 0.5
"""Crushable foams and honeycombs are lighter than this: a denser one is a mass-scaled crash element (its excess
mass is not matter at that place)."""
POLYPROPYLENE_DENSITY_LIMIT_G_CM3: Final = 1.0
STEEL_DENSITY_G_CM3: Final = 6.5
"""Above this a part is ferrous whatever its card says."""
HEAVY_FILLER_FACTOR: Final = 1.5
"""A rubber or polymer part this much denser than its base material carries metal inserts (steel)."""
NON_STRUCTURAL_KEYWORDS: Final = ("MAT_NULL", "MAT_SPOTWELD", "MAT_SPRING", "MAT_DAMPER", "MAT_SEATBELT")
HEX_FACES: Final = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
TETRAHEDRON_NODES: Final = 4


class Composition(Enum):
    """Chemical make-up recognised for a part."""

    STEEL = "steel"
    CAST_IRON = "cast_iron"
    ALUMINIUM = "aluminium"
    GLASS = "glass"
    POLYPROPYLENE = "polypropylene"
    ENGINEERING_POLYMER = "engineering_polymer"
    FOAM = "foam"
    RUBBER = "rubber"
    FABRIC = "fabric"
    TYRE = "tyre"
    ENGINE = "engine"
    TRANSMISSION = "transmission"
    ELECTRIC_MACHINE = "electric_machine"
    LEAD_ACID_BATTERY = "lead_acid_battery"
    RADIATOR = "radiator"
    MACHINERY = "machinery"


MASS_FRACTIONS: Final = {
    Composition.STEEL: ((Material.STEEL, 1.0),),
    Composition.CAST_IRON: ((Material.CAST_IRON, 1.0),),
    Composition.ALUMINIUM: ((Material.ALUMINIUM, 1.0),),
    Composition.GLASS: ((Material.GLASS, 1.0),),
    Composition.POLYPROPYLENE: ((Material.POLYPROPYLENE, 1.0),),
    Composition.ENGINEERING_POLYMER: ((Material.POLYAMIDE, 1.0),),
    Composition.FOAM: ((Material.POLYURETHANE_FOAM, 1.0),),
    Composition.RUBBER: ((Material.RUBBER, 1.0),),
    Composition.FABRIC: ((Material.FABRIC, 1.0),),
    # Passenger tyre: ~85 % rubber compound, ~15 % steel belts and bead wire.
    Composition.TYRE: ((Material.RUBBER, 0.85), (Material.STEEL, 0.15)),
    # Aluminium block and head, steel or iron crank, rods, liners and valvetrain.
    Composition.ENGINE: ((Material.ALUMINIUM, 0.55), (Material.CAST_IRON, 0.45)),
    # Aluminium case, steel gears and shafts, oil.
    Composition.TRANSMISSION: ((Material.ALUMINIUM, 0.40), (Material.STEEL, 0.50), (Material.GASOLINE, 0.10)),
    # Alternators, starters, motors, compressors: steel laminations, copper windings, aluminium housing.
    Composition.ELECTRIC_MACHINE: ((Material.STEEL, 0.45), (Material.COPPER, 0.25), (Material.ALUMINIUM, 0.30)),
    # 12 V starter battery: lead grids and paste, electrolyte, polypropylene case.
    Composition.LEAD_ACID_BATTERY: (
        (Material.LEAD, 0.62),
        (Material.BATTERY_ACID, 0.26),
        (Material.POLYPROPYLENE, 0.12),
    ),
    # Aluminium core with coolant.
    Composition.RADIATOR: ((Material.ALUMINIUM, 0.55), (Material.WATER, 0.45)),
    Composition.MACHINERY: ((Material.STEEL, 0.5), (Material.ALUMINIUM, 0.5)),
}

TYRE_NAMES: Final = ("tire", "tyre", "tread", "sidewall", "wheelfl", "wheelfr", "wheelrl", "wheelrr")
"""Tyres, their treads and sidewalls, also a road wheel's tyre named by its corner ("WHEEL_F_R")."""
NAME_RULES: Final = (
    (("brkt", "bracket", "windowmot", "winmotor", "windowreg"), None),
    (("windshield", "windscreen", "glass", "window", "backlite", "backlight", "sunroof", "wsglas"), Composition.GLASS),
    (("tirerim", "tire_rim", "wheelrim", "rim"), None),
    (TYRE_NAMES, Composition.TYRE),
    (("battery",), Composition.LEAD_ACID_BATTERY),
    (("radiator", "condenser"), Composition.RADIATOR),
    (("alternator", "starter", "compressor", "motor"), Composition.ELECTRIC_MACHINE),
    (("transmission", "transaxle", "gearbox", "trans_case", "differential", "transfercase"), Composition.TRANSMISSION),
    (("engine", "enginblock", "cylinderhead", "eng_block", "engtrans", "powertrain"), Composition.ENGINE),
    (("rotor", "brakedisc", "brake_disc", "drum", "knuckle", "exhaustmanifold"), Composition.CAST_IRON),
    (("carpet", "headliner", "seatbelt", "belt", "airbag", "fabric"), Composition.FABRIC),
)
"""Name fragments (lower case, separators removed) and their compositions, in priority order. A None
composition stops the name rules: brackets are not the component they hold, window mechanisms are not glass, and
wheel rims are judged by stiffness (steel or aluminium). A combined engine and transmission is an engine."""
BULK_NAME_RULES: Final = (
    Composition.ENGINE,
    Composition.TRANSMISSION,
    Composition.ELECTRIC_MACHINE,
    Composition.LEAD_ACID_BATTERY,
    Composition.RADIATOR,
)
"""Compositions of whole components: only applied to bulk parts (solid elements or thick shells), so an
'engine mount', a battery tray or a radiator support stays the sheet it is."""
BULK_SHELL_THICKNESS_MM: Final = 6.0
GLASS_DENSITY_RANGE_G_CM3: Final = (2.0, 3.2)
CAST_IRON_MIN_DENSITY_G_CM3: Final = 5.0


@dataclass(frozen=True)
class PartComposition:
    composition: Composition
    material: Material
    """Dominant material (largest path-length weight)."""
    weights: tuple[tuple[Material, float], ...]
    """(material, path-length weight) for the part's density."""


def recognise(part: PartCard, card: MaterialCard, bulk: bool) -> Composition:
    """The chemistry of a part from its name, material model, stiffness and density."""
    name = "".join(c for c in part.title.lower() if c.isalnum())
    density = card.density * DECK_DENSITY_TO_G_CM3

    for fragments, composition in NAME_RULES:
        if any(f in name for f in fragments):
            if composition is None:
                break

            if _plausible(composition, card=card, bulk=bulk):
                return composition

    keyword = card.keyword

    if "FOAM" in keyword or "HONEYCOMB" in keyword or density < FOAM_DENSITY_G_CM3:
        return Composition.FOAM

    if "RUBBER" in keyword or "BLATZ" in keyword or "MOONEY" in keyword or "OGDEN" in keyword:
        return Composition.RUBBER

    if "FABRIC" in keyword:
        return Composition.FABRIC

    if density >= STEEL_DENSITY_G_CM3 or card.stiffness >= STEEL_STIFFNESS_MPA:
        return Composition.STEEL

    if card.stiffness >= LIGHT_METAL_STIFFNESS_MPA:
        return Composition.ALUMINIUM

    if density <= POLYPROPYLENE_DENSITY_LIMIT_G_CM3:
        return Composition.POLYPROPYLENE

    return Composition.ENGINEERING_POLYMER


def _plausible(composition: Composition, card: MaterialCard, bulk: bool) -> bool:
    """A name only decides when the card agrees: glass has glass density, fabric is soft, cast iron is heavy, a
    tyre is not both as dense and as stiff as steel (lumped tyres are one or the other), whole components (engine,
    transmission, machines, battery, radiator core) are bulk parts."""
    density = card.density * DECK_DENSITY_TO_G_CM3

    match composition:
        case Composition.GLASS:
            return GLASS_DENSITY_RANGE_G_CM3[0] <= density <= GLASS_DENSITY_RANGE_G_CM3[1]
        case Composition.FABRIC:
            return card.stiffness < LIGHT_METAL_STIFFNESS_MPA and density < STEEL_DENSITY_G_CM3
        case Composition.CAST_IRON:
            return density >= CAST_IRON_MIN_DENSITY_G_CM3
        case Composition.TYRE:
            return density < STEEL_DENSITY_G_CM3 or card.stiffness < LIGHT_METAL_STIFFNESS_MPA
        case _ if composition in BULK_NAME_RULES:
            return bulk
        case _:
            return True


def path_weights(composition: Composition, density_g_cm3: float) -> PartComposition:
    """Path-length weight per material: the part's partial density of each material over its nominal density.

    A light material much denser than its nominal value (a rubber mount at 2.7 g/cm^3, a plastic part loaded
    with inserts) is split into the base and steel with the mass fraction that gives the part's density.
    """
    fractions = MASS_FRACTIONS[composition]

    if len(fractions) == 1 and composition in (
        Composition.RUBBER,
        Composition.ENGINEERING_POLYMER,
        Composition.POLYPROPYLENE,
    ):
        base = fractions[0][0]
        base_density = MATERIAL_SPECS[base].density_g_cm3

        if density_g_cm3 > HEAVY_FILLER_FACTOR * base_density:
            steel_density = MATERIAL_SPECS[Material.STEEL].density_g_cm3
            steel = (1 / base_density - 1 / density_g_cm3) / (1 / base_density - 1 / steel_density)
            fractions = ((base, 1.0 - steel), (Material.STEEL, steel))

    weights = tuple(
        (material, density_g_cm3 * fraction / MATERIAL_SPECS[material].density_g_cm3)
        for material, fraction in fractions
    )
    dominant = max(weights, key=lambda w: w[1] * MATERIAL_SPECS[w[0]].density_g_cm3)[0]
    return PartComposition(composition=composition, material=dominant, weights=weights)


@dataclass
class PartSurface:
    """One part's triangles over the deck's node table."""

    kind: SurfaceKind
    triangles: NDArray[np.int64]
    """(T, 3) rows of the deck's node table."""
    thickness_m: float = 0.0


def _canonical_quads(polygons: NDArray[np.int64]) -> NDArray[np.int64]:
    """Triangles of quads (Q, 4) split from their smallest node, so two elements sharing a face split it alike."""
    start = np.argmin(polygons, axis=1)
    rolled = np.take_along_axis(polygons, (start[:, None] + np.arange(4)[None]) % 4, axis=1)
    return np.concatenate([rolled[:, [0, 1, 2]], rolled[:, [0, 2, 3]]])


def shell_triangles(nodes: NDArray[np.int64]) -> NDArray[np.int64]:
    """Triangles of shell elements (E, 4) given as node rows (triangles repeat their third node)."""
    triangle = nodes[:, 2] == nodes[:, 3]
    triangles = np.concatenate([nodes[triangle, :3], _canonical_quads(nodes[~triangle])])
    return _unique_triangles(triangles, keep_duplicates=True)


def solid_boundary(nodes: NDArray[np.int64], coordinates: NDArray[np.float64]) -> NDArray[np.int64]:
    """Boundary triangles of a part's solid elements (E, 8) given as node rows, oriented outwards (each
    triangle's normal points away from its element's centre)."""
    sorted_nodes = np.sort(nodes, axis=1)
    distinct = 1 + (np.diff(sorted_nodes, axis=1) != 0).sum(axis=1)
    tetrahedra = np.flatnonzero(distinct == TETRAHEDRON_NODES)
    others = np.flatnonzero(distinct != TETRAHEDRON_NODES)
    faces, owners = [_tetrahedron_faces(nodes[tetrahedra])], [np.tile(tetrahedra, 4)]

    for face in HEX_FACES:
        triangles, triangle_rows, quads, quad_rows = _collapse(nodes[others][:, face])
        faces += [triangles, _canonical_quads(quads)]
        owners += [others[triangle_rows], np.tile(others[quad_rows], 2)]

    triangles, owners = np.concatenate(faces), np.concatenate(owners)
    keep = _unique_rows(triangles, keep_duplicates=False)
    triangles, owners = triangles[keep], owners[keep]
    corners = coordinates[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outward = corners.mean(axis=1) - coordinates[nodes[owners]].mean(axis=1)
    inward = np.einsum("ij,ij->i", normal, outward) < 0
    triangles[inward] = triangles[inward][:, [0, 2, 1]]
    return triangles


def _tetrahedron_faces(nodes: NDArray[np.int64]) -> NDArray[np.int64]:
    corners = np.sort(nodes, axis=1)
    distinct = np.concatenate([np.ones((len(nodes), 1), dtype=bool), np.diff(corners, axis=1) != 0], axis=1)
    corners = corners[distinct].reshape(-1, TETRAHEDRON_NODES)
    return np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 1, 3]], corners[:, [0, 2, 3]], corners[:, [1, 2, 3]]])


def _collapse(
    polygons: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Faces of degenerate hexahedra with repeated nodes removed: (triangles, their rows, quads, their rows);
    slivers (fewer than three distinct nodes) are dropped."""
    repeated = polygons == np.roll(polygons, -1, axis=1)
    unique = 4 - repeated.sum(axis=1)
    quad_rows, triangle_rows = np.flatnonzero(unique == 4), np.flatnonzero(unique == 3)
    triangles = polygons[triangle_rows][~repeated[triangle_rows]].reshape(-1, 3)
    return triangles, triangle_rows, polygons[quad_rows], quad_rows


def _unique_triangles(triangles: NDArray[np.int64], keep_duplicates: bool) -> NDArray[np.int64]:
    return triangles[_unique_rows(triangles, keep_duplicates=keep_duplicates)]


def _unique_rows(triangles: NDArray[np.int64], keep_duplicates: bool) -> NDArray[np.int64]:
    """Rows of distinct, non-degenerate triangles (by node set); with `keep_duplicates` False, triangles that
    occur twice (faces shared by two elements) are dropped entirely."""
    proper = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 0] != triangles[:, 2])
    )
    rows = np.flatnonzero(proper)

    if len(rows) == 0:
        return rows

    _, first, counts = np.unique(np.sort(triangles[rows], axis=1), axis=0, return_index=True, return_counts=True)
    keep = first if keep_duplicates else first[counts == 1]
    return rows[np.sort(keep)]


def part_surfaces(deck: KeywordDeck) -> dict[int, PartSurface]:
    """Per part id: its triangles (node rows), as a shell with its thickness or as a closed surface."""
    shell_nodes = deck.node_index(deck.shells[:, 1:])
    solid_nodes = deck.node_index(deck.solids[:, 1:])
    shell_order, solid_order = (
        np.argsort(deck.shells[:, 0], kind="stable"),
        np.argsort(deck.solids[:, 0], kind="stable"),
    )
    surfaces = {}

    for pid, rows in _groups(deck.shells[:, 0], order=shell_order).items():
        part = deck.parts.get(pid)
        thickness = deck.shell_thickness.get(part.section, 0.0) if part else 0.0

        if thickness > 0:
            surfaces[pid] = PartSurface(
                kind=SurfaceKind.SHELL,
                triangles=shell_triangles(shell_nodes[rows]),
                thickness_m=thickness * DECK_LENGTH_TO_M,
            )

    for pid, rows in _groups(deck.solids[:, 0], order=solid_order).items():
        surfaces[pid] = PartSurface(
            kind=SurfaceKind.CLOSED, triangles=solid_boundary(solid_nodes[rows], coordinates=deck.nodes)
        )

    return surfaces


def _groups(pids: NDArray[np.int64], order: NDArray[np.int64]) -> dict[int, NDArray[np.int64]]:
    sorted_pids = pids[order]
    starts = np.flatnonzero(np.r_[True, sorted_pids[1:] != sorted_pids[:-1]])
    stops = np.r_[starts[1:], len(order)]
    return {int(sorted_pids[a]): order[a:b] for a, b in zip(starts, stops)}


def structural(card: MaterialCard | None) -> bool:
    """Parts that represent matter (not contact surfaces, springs or connectors)."""
    return card is not None and card.density > 0 and not card.keyword.startswith(NON_STRUCTURAL_KEYWORDS)
