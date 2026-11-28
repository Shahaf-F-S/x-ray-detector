"""Downloaded 3-D models of weapons and explosives as radiographic threat assets.

The models come from a public-domain (CC0) pack of game assets: firearms, grenades, an explosive charge, a pipe
bomb and mines, each a binary FBX file of named parts (body, barrel, stock, magazine, pin) with PBR textures. A
model has the item's accurate outer shape, part by part, but neither its interior nor its materials. Conversion
(once per model, `python -m xray_detector import-models`):
1. Read the scene (FBX or glTF): every mesh is a part, named by its node, mesh and material names.
2. Frame: z up (the files are y up); the item's longest axis is local x and its second-longest z, as in the
   parametric threat builders; scaled to the real item's length.
3. Each part becomes a closed solid: its surface is drawn on a fine grid (about 1/400 of the item's length, at
   least 1 mm), gaps of a few cells are sealed and the enclosed cells filled; a part thinner than that (a blade, a
   sight) keeps its surface cells.
4. Composition: a mixture of materials by mass from the part's names (magazine, pin, wire, ...), the model's own
   rules first and the item's default last; a loaded magazine is steel, brass and lead.
   * Metal and non-metal: where one mesh holds both (a receiver with its wooden stock), the model's metallic
     texture splits it. Each surface triangle is metal or not by the texel at its centre; the cells its surface
     crosses take its class, the cells inside the class of the nearest surface. The non-metal cells are the
     model's furniture (wood, polymer) or, in an explosive charge, the explosive.
   * Casings: a grenade, a pipe bomb or a mine is a casing (steel, polymer) of a given thickness around its fill
     (an explosive, a smoke mix): the cells within that depth of the part's outside are the casing.
5. Mass: solid parts (wood, polymer, fills) keep their natural density; hollow metal parts (a slide, a receiver,
   a barrel with its bore, a casing drawn thicker than it is) share one density scale so that the item weighs
   what the real one does.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import trimesh
from matplotlib import image
from numpy.typing import NDArray
from scipy import ndimage

from xray_detector.geometry.mesh import TriangleMesh, voxel_surface
from xray_detector.geometry.voxels import SurfaceGrid, surface_samples
from xray_detector.importers.fbx import read_meshes
from xray_detector.physics.materials import MATERIAL_SPECS, Material
from xray_detector.scene.labels import ObjectKind

ASSET_FORMAT_VERSION: Final = 1
CELLS_PER_LENGTH: Final = 400
MIN_CELL_M: Final = 0.001
SEAL_STEPS: Final = (1, 2, 3)
"""Gaps of up to twice this many cells in a part's surface are closed."""
MIN_PART_M3: Final = 1e-8
MIN_DENSITY_SCALE: Final = 0.05
"""A hollow part keeps at least this share of its material's density."""
METAL_LEVEL: Final = 0.5
"""Texels of a metallic texture at or above this are metal."""
METAL_LABEL: Final = 1
NONMETAL_LABEL: Final = 2
SAMPLES_PER_CELL: Final = 2
"""Points per cell edge that draw a part's triangles when its cells are classed."""
FBX_SUFFIX: Final = ".fbx"
Y_UP_TO_Z_UP: Final = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
TOKEN: Final = re.compile(r"[a-z]+")

Mixture = tuple[tuple[Material, float], ...]
"""Materials with their mass fractions (summing to 1)."""

STEEL: Final[Mixture] = ((Material.STEEL, 1.0),)
ALUMINIUM: Final[Mixture] = ((Material.ALUMINIUM, 1.0),)
POLYMER: Final[Mixture] = ((Material.POLYAMIDE, 1.0),)
CASE_POLYMER: Final[Mixture] = ((Material.POLYPROPYLENE, 1.0),)
"""A moulded polystyrene or polypropylene case."""
WOOD: Final[Mixture] = ((Material.WOOD, 1.0),)
LOADED_MAGAZINE: Final[Mixture] = (
    (Material.STEEL, 0.30),
    (Material.BRASS, 0.35),
    (Material.LEAD, 0.30),
    (Material.SMOKELESS_POWDER, 0.05),
)
"""A sheet-steel magazine full of cartridges (brass cases, lead bullets, smokeless powder)."""
CARTRIDGES: Final[Mixture] = ((Material.BRASS, 0.50), (Material.LEAD, 0.42), (Material.SMOKELESS_POWDER, 0.08))
INSULATED_WIRE: Final[Mixture] = ((Material.COPPER, 0.6), (Material.POLYAMIDE, 0.4))
TNT: Final[Mixture] = ((Material.TNT, 1.0),)
COMPOSITION_B: Final[Mixture] = ((Material.PLASTIC_EXPLOSIVE, 0.60), (Material.TNT, 0.40))
"""Grenade filling: RDX (as RDX-based plastic explosive) and TNT."""
C4_IN_FILM: Final[Mixture] = ((Material.PLASTIC_EXPLOSIVE, 0.98), (Material.POLYPROPYLENE, 0.02))
BLACK_POWDER: Final[Mixture] = ((Material.BLACK_POWDER, 1.0),)
SMOKELESS_POWDER: Final[Mixture] = ((Material.SMOKELESS_POWDER, 1.0),)
FLASH_POWDER: Final[Mixture] = ((Material.FLASH_POWDER, 1.0),)
PIPE_BOMB_FILLS: Final = {
    "black_powder": BLACK_POWDER,
    "smokeless_powder": SMOKELESS_POWDER,
    "flash_powder": FLASH_POWDER,
}
"""The low explosives a pipe bomb is filled with: one converted model each."""
AMMONIUM_NITRATE_FILL: Final[Mixture] = ((Material.ANFO, 1.0),)
"""An ammonium-nitrate explosive filling (ANFO stands in): about 0.2 kg loosely filling a stick grenade's head,
where cast TNT would weigh twice that."""
SMOKE_MIX: Final[Mixture] = ((Material.SMOKE_COMPOSITION, 1.0),)
FRAGMENTING_CHARGE: Final[Mixture] = (
    (Material.PLASTIC_EXPLOSIVE, 0.51),
    (Material.STEEL, 0.36),
    (Material.POLYAMIDE, 0.13),
)
"""A directional mine's load: C-4 behind steel balls set in epoxy (0.68, 0.48 and 0.17 kg in an M18A1)."""


@dataclass(frozen=True)
class PartRule:
    """The composition of the parts whose names contain one of `fragments` (whole words, or the start of a
    word for fragments of five letters or more)."""

    fragments: tuple[str, ...]
    mixture: Mixture
    solid: bool = False
    """Filled with its mixture at natural density (wood, polymer, explosives); otherwise a hollow metal part
    whose density is scaled to the item's mass."""
    split: bool = False
    """The model's metallic texture splits the part: its non-metal regions are the model's `nonmetal`."""
    casing_m: float = 0.0
    """A casing of this thickness (of `mixture`) around a `fill`."""
    fill: Mixture = ()
    """What a casing holds, at natural density."""

    def matches(self, words: set[str]) -> bool:
        return any(f in words or (len(f) >= 5 and any(w.startswith(f) for w in words)) for f in self.fragments)


COMMON_RULES: Final = (
    PartRule(("wood", "wooden"), WOOD, solid=True),
    PartRule(("magazine", "mag", "mags", "clip"), LOADED_MAGAZINE),
    PartRule(("bullet", "bullets", "round", "rounds", "cartridge", "ammo", "shells"), CARTRIDGES, solid=True),
    PartRule(("grip", "grips", "handle", "rubber", "polymer", "plastic"), POLYMER, solid=True),
    PartRule(("tape",), ((Material.POLYPROPYLENE, 1.0),), solid=True),
    PartRule(("paper", "wrapper", "label", "cardboard"), ((Material.PAPER, 1.0),), solid=True),
    PartRule(("wire", "wires", "cable", "cables"), INSULATED_WIRE, solid=True),
    PartRule(
        ("timer", "clock", "watch", "phone", "circuit", "board", "battery"), ((Material.ELECTRONICS, 1.0),), solid=True
    ),
)
"""Rules every model shares, after its own."""


@dataclass(frozen=True)
class ThreatSource:
    """A downloaded model and what is known about the real item it represents."""

    key: str
    kind: ObjectKind
    title: str
    file: str
    """FBX or glTF scene, relative to the external models folder."""
    url: str
    author: str
    license: str
    length_m: float
    """The real item's overall length (its longest extent)."""
    mass_kg: float
    """The real item's mass as modelled (a loaded firearm with its magazine)."""
    default: PartRule
    """Composition of the parts no rule names."""
    rules: tuple[PartRule, ...] = ()
    keep: tuple[str, ...] = ()
    """Only the parts named with one of these words (a model of several items)."""
    drop: tuple[str, ...] = ()
    """Parts named with one of these words are left out (stands, decals, a magazine lying beside the gun)."""
    metallic: str = ""
    """Metallic texture (relative to the external models folder) that splits the parts of `split` rules."""
    nonmetal: PartRule | None = None
    """Composition of the non-metal regions of split parts."""


PACK_FOLDER: Final = "cc0-guns-explosives/Guns&Explosives"
PACK_URL: Final = "https://3dmodelscc0.itch.io/free-cc0-guns-explosives-pack"
PACK_AUTHOR: Final = "3DModelsCC0"
CC0: Final = "CC0 1.0 (public domain)"
FIREARM: Final = PartRule((), STEEL, split=True)
"""Receivers, slides, barrels, bolts and small parts: steel, hollow; wood or polymer where the texture is not
metal."""
WOOD_FURNITURE: Final = PartRule((), WOOD, solid=True)
POLYMER_FURNITURE: Final = PartRule((), POLYMER, solid=True)
FUZE: Final = PartRule(("fuze", "fuse", "lever", "spoon", "pin", "ring", "striker", "cap"), STEEL)


def _pack(
    key: str,
    kind: ObjectKind,
    title: str,
    model: str,
    length_m: float,
    mass_kg: float,
    default: PartRule,
    rules: tuple[PartRule, ...] = (),
    drop: tuple[str, ...] = (),
    metallic: str = "",
    nonmetal: PartRule | None = None,
) -> ThreatSource:
    """A model of the CC0 pack (paths inside the pack's folder)."""
    return ThreatSource(
        key=key,
        kind=kind,
        title=title,
        file=f"{PACK_FOLDER}/{model}",
        url=PACK_URL,
        author=PACK_AUTHOR,
        license=CC0,
        length_m=length_m,
        mass_kg=mass_kg,
        default=default,
        rules=rules,
        drop=drop,
        metallic=f"{PACK_FOLDER}/{metallic}" if metallic else "",
        nonmetal=nonmetal,
    )


THREAT_SOURCES: Final = (
    # Long guns: lengths with the stock extended, masses with a loaded magazine.
    _pack(
        "ak47",
        kind=ObjectKind.RIFLE,
        title="AK-47 assault rifle",
        model="AK-47/AK47.fbx",
        length_m=0.880,
        mass_kg=4.3,
        default=FIREARM,
        metallic="AK-47/AK47_Metallic.png",
        nonmetal=WOOD_FURNITURE,
    ),
    _pack(
        "m4a1",
        kind=ObjectKind.RIFLE,
        title="M4A1 carbine",
        model="M4A1/M4A1.fbx",
        length_m=0.838,
        mass_kg=3.4,
        default=FIREARM,
        rules=(PartRule(("base", "charging"), ALUMINIUM, split=True),),
        metallic="M4A1/M4A1_Metallic.png",
        nonmetal=POLYMER_FURNITURE,
    ),
    _pack(
        "scoped_bolt_rifle",
        kind=ObjectKind.RIFLE,
        title="Bolt-action rifle with telescopic sight (synthetic stock)",
        model="Sniper/Sniper.fbx",
        length_m=1.10,
        mass_kg=5.0,
        default=FIREARM,
        rules=(PartRule(("scope",), ALUMINIUM, split=True),),
        metallic="Sniper/Sniper_Metallic.png",
        nonmetal=POLYMER_FURNITURE,
    ),
    _pack(
        "pump_shotgun",
        kind=ObjectKind.RIFLE,
        title="Pump-action shotgun (wooden stock)",
        model="Shotgun/Shotgun.fbx",
        length_m=1.22,
        mass_kg=3.6,
        default=FIREARM,
        metallic="Shotgun/Shotgun_Metallic.png",
        nonmetal=WOOD_FURNITURE,
    ),
    _pack(
        "suomi_kp31",
        kind=ObjectKind.RIFLE,
        title="Suomi KP/-31 submachine gun with a 71-round drum",
        model="Suomi_KP/Suomi_KP.fbx",
        length_m=0.870,
        mass_kg=7.0,
        default=FIREARM,
        rules=(PartRule(("magazinerelease",), STEEL),),
        metallic="Suomi_KP/Suomi_KP_Metallic.png",
        nonmetal=WOOD_FURNITURE,
    ),
    _pack(
        "m3_grease_gun",
        kind=ObjectKind.RIFLE,
        title="M3 submachine gun (as modelled, wire stock part-extended)",
        model="GreaseGun/Grease_Gun.fbx",
        length_m=0.627,
        mass_kg=4.6,
        default=FIREARM,  # All steel: its painted finish reads as non-metal in the texture, which is not used.
    ),
    # Pistols: their magazines lie beside the guns in the files and are left out (masses without them).
    _pack(
        "luger_p08",
        kind=ObjectKind.HANDGUN,
        title="Luger P08 pistol (magazine out)",
        model="Luger/Luger.fbx",
        length_m=0.222,
        mass_kg=0.80,
        default=FIREARM,
        drop=("clip",),
        metallic="Luger/Luger_Metallic.png",
        nonmetal=WOOD_FURNITURE,
    ),
    _pack(
        "makarov_pm",
        kind=ObjectKind.HANDGUN,
        title="Makarov PM pistol (magazine out)",
        model="Pistol_MK/Makarov.fbx",
        length_m=0.161,
        mass_kg=0.66,
        default=FIREARM,
        drop=("magazine",),
        metallic="Pistol_MK/Makarov_Metallic.png",
        nonmetal=POLYMER_FURNITURE,
    ),
    # Grenades: painted, so their textures read as non-metal; bodies are casings around their fills.
    _pack(
        "frag_grenade",
        kind=ObjectKind.GRENADE,
        title="Fragmentation hand grenade (M26 pattern)",
        model="FragGrenade/FragGrenadeModel.fbx",
        length_m=0.099,
        mass_kg=0.454,
        default=PartRule((), STEEL, casing_m=0.003, fill=COMPOSITION_B),
        rules=(FUZE,),
    ),
    _pack(
        "stun_grenade",
        kind=ObjectKind.GRENADE,
        title="Stun grenade (M84 pattern)",
        model="Flashbang/Flashbang.fbx",
        length_m=0.133,
        mass_kg=0.236,
        default=PartRule((), STEEL),
        rules=(FUZE,),
    ),
    _pack(
        "smoke_grenade",
        kind=ObjectKind.GRENADE,
        title="Smoke hand grenade (M18 pattern)",
        model="Smoke_Grenade/Smoke_Grenade.fbx",
        length_m=0.146,
        mass_kg=0.54,
        default=PartRule((), STEEL, casing_m=0.001, fill=SMOKE_MIX),
        rules=(FUZE,),
    ),
    _pack(
        "m24_stick_grenade",
        kind=ObjectKind.GRENADE,
        title="Model 24 stick grenade",
        model="M24_Grenade/M24Grenade.fbx",
        length_m=0.365,
        mass_kg=0.595,
        default=PartRule((), STEEL, split=True, casing_m=0.001, fill=AMMONIUM_NITRATE_FILL),
        metallic="M24_Grenade/M24_Grenade_Metallic.png",
        nonmetal=WOOD_FURNITURE,
    ),
    # Explosives.
    *(
        _pack(
            f"pipe_bomb_{name}",
            kind=ObjectKind.PIPE_BOMB,
            title=f"Pipe bomb of {name.replace('_', ' ')} (capped 1.5-inch schedule-80 steel pipe with a fuse)",
            model="Pipe_Bomb/Pipe_Bomb.fbx",
            length_m=0.255,
            mass_kg=1.35,
            default=PartRule((), STEEL, casing_m=0.0051, fill=fill),
        )
        for name, fill in PIPE_BOMB_FILLS.items()
    ),
    _pack(
        "c4_charge",
        kind=ObjectKind.PLASTIC_EXPLOSIVE,
        title="C-4 charge (about two M112 blocks) with detonator and timer",
        model="C4/C4.fbx",
        length_m=0.20,
        mass_kg=1.2,
        default=PartRule((), ALUMINIUM, split=True),
        metallic="C4/C4_Metallic.png",
        nonmetal=PartRule((), C4_IN_FILM, solid=True),
    ),
    _pack(
        "at_blast_mine",
        kind=ObjectKind.LANDMINE,
        title="Anti-tank blast mine (TM-62M pattern)",
        model="AT_MINE/AT_MINE.fbx",
        length_m=0.320,
        mass_kg=9.5,
        default=PartRule((), STEEL, casing_m=0.0015, fill=TNT),
    ),
    _pack(
        "claymore",
        kind=ObjectKind.LANDMINE,
        title="Directional fragmentation mine (M18A1 Claymore pattern, legs out)",
        model="Claymore/Claymore.fbx",
        length_m=0.216,  # The case's width (its principal axis); the legs reach further down.
        mass_kg=1.58,
        default=PartRule((), CASE_POLYMER, casing_m=0.002, fill=FRAGMENTING_CHARGE),
    ),
)
"""The downloaded models (3DModelsCC0's free guns and explosives pack, CC0: no attribution required; the source
is recorded with every converted model). The pack's nuclear bomb, Molotov cocktail and flare gun are not used."""


@dataclass
class ModelPart:
    """A mesh of a downloaded model in its file's frame (y up)."""

    name: str
    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]
    uv: NDArray[np.float64] | None
    """(triangles, 3 corners, u v) texture coordinates, or None."""


@dataclass
class ThreatPart:
    name: str
    mixture: Mixture
    solid: bool
    vertices: NDArray[np.float32]
    faces: NDArray[np.int32]
    density_g_cm3: float = 0.0

    @property
    def volume_m3(self) -> float:
        return TriangleMesh(self.vertices, self.faces).enclosed_volume

    @property
    def mass_kg(self) -> float:
        return self.volume_m3 * self.density_g_cm3 * 1000.0

    def path_weights(self) -> NDArray[np.float32]:
        """Path-length weight of every material: its partial density over its nominal density."""
        weights = np.zeros(len(Material), dtype=np.float32)

        for material, fraction in self.mixture:
            weights[material] += self.density_g_cm3 * fraction / MATERIAL_SPECS[material].density_g_cm3

        return weights


@dataclass
class ImportedThreat:
    source: ThreatSource
    parts: list[ThreatPart]
    size_m: list[float] = field(default_factory=list)

    @property
    def mass_kg(self) -> float:
        return sum(p.mass_kg for p in self.parts)


@dataclass
class _Cells:
    """A part's filled grid cells; `origin` is the lower corner of cell (0, 0, 0)."""

    filled: NDArray[np.bool_]
    origin: NDArray[np.float64]
    cell_m: float

    def index(self, points: NDArray[np.float64]) -> NDArray[np.int64]:
        cell = np.floor((points - self.origin) / self.cell_m).astype(np.int64)
        return np.clip(cell, 0, np.array(self.filled.shape) - 1)


@dataclass
class _Region:
    """Cells of a part made of one mixture."""

    suffix: str
    cells: NDArray[np.bool_]
    mixture: Mixture
    solid: bool


def natural_density(mixture: Mixture) -> float:
    """Density of a mixture of materials at their own densities (g/cm^3)."""
    return 1.0 / sum(fraction / MATERIAL_SPECS[material].density_g_cm3 for material, fraction in mixture)


def import_threat(source: ThreatSource, external: Path) -> ImportedThreat:
    """Convert one downloaded model (see the module description)."""
    named = _scene_parts(external / source.file, keep=source.keep, drop=source.drop)
    rotation, center, scale = _frame(np.concatenate([p.vertices for p in named]), length_m=source.length_m)
    cell = max(MIN_CELL_M, source.length_m / CELLS_PER_LENGTH)
    metallic = _metallic_map(external / source.metallic) if source.metallic else None
    parts = []

    for part in named:
        vertices = (part.vertices - center) @ rotation.T * scale
        cells = _filled_cells(vertices, faces=part.faces, cell_m=cell)

        if cells is None:
            continue

        rule = _rule_for(part.name, source=source)
        metal = None

        if rule.split and source.nonmetal is not None and metallic is not None and part.uv is not None:
            metal = _metal_triangles(part.uv, metallic=metallic)

        for region in _regions(cells, triangles=vertices[part.faces], rule=rule, nonmetal=source.nonmetal, metal=metal):
            if region.cells.sum() * cell**3 < MIN_PART_M3:
                continue

            surface, faces = voxel_surface(region.cells, origin=cells.origin, cell_m=cell)
            name = f"{part.name} [{region.suffix}]" if region.suffix else part.name
            parts.append(
                ThreatPart(name=name, mixture=region.mixture, solid=region.solid, vertices=surface, faces=faces)
            )

    _calibrate(parts, mass_kg=source.mass_kg)
    lower = np.min([p.vertices.min(axis=0) for p in parts], axis=0)
    upper = np.max([p.vertices.max(axis=0) for p in parts], axis=0)
    return ImportedThreat(source=source, parts=parts, size_m=(upper - lower).round(4).tolist())


def _scene_parts(path: Path, keep: tuple[str, ...], drop: tuple[str, ...]) -> list[ModelPart]:
    """The named meshes of an FBX or glTF scene in its frame (y up), without the parts `keep` and `drop` rule
    out."""
    parts = _fbx_parts(path) if path.suffix.lower() == FBX_SUFFIX else _gltf_parts(path)
    return [p for p in parts if _kept(p.name, keep=keep, drop=drop)]


def _kept(name: str, keep: tuple[str, ...], drop: tuple[str, ...]) -> bool:
    words = set(TOKEN.findall(name.lower()))
    return not ((keep and not words & set(keep)) or words & set(drop))


def _fbx_parts(path: Path) -> list[ModelPart]:
    return [
        ModelPart(f"{m.model} {m.material}".strip(), vertices=m.vertices, faces=m.faces, uv=m.uv)
        for m in read_meshes(path)
        if len(m.faces)
    ]


def _gltf_parts(path: Path) -> list[ModelPart]:
    """Every mesh instance of a glTF scene, named by its node, mesh and material."""
    scene = trimesh.load(path, force="scene")
    parts = []

    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        mesh = scene.geometry[geometry_name]

        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            continue

        material = getattr(getattr(mesh.visual, "material", None), "name", None) or ""
        uv = getattr(mesh.visual, "uv", None)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        parts.append(
            ModelPart(
                f"{node} {geometry_name} {material}".strip(),
                vertices=trimesh.transform_points(mesh.vertices, transform),
                faces=faces,
                uv=None if uv is None else np.asarray(uv, dtype=np.float64)[faces],
            )
        )

    return parts


def _frame(points: NDArray[np.float64], length_m: float) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Rotation, centre and scale that put the item's longest axis on x and its second-longest on z (its height),
    sized to `length_m`."""
    z_up = points @ Y_UP_TO_Z_UP.T
    center = 0.5 * (z_up.min(axis=0) + z_up.max(axis=0))
    _, _, axes = np.linalg.svd(z_up - z_up.mean(axis=0), full_matrices=False)
    x, z = axes[0], axes[1]

    if np.dot(z, (0.0, 0.0, 1.0)) < 0.0:  # Keep the model's own up where it is.
        z = -z

    rotation = np.stack([x, np.cross(z, x), z]) @ Y_UP_TO_Z_UP
    local = (points - Y_UP_TO_Z_UP.T @ center) @ rotation.T
    scale = length_m / float(np.ptp(local[:, 0]))
    return rotation, Y_UP_TO_Z_UP.T @ center, scale


def _filled_cells(vertices: NDArray[np.float64], faces: NDArray[np.int64], cell_m: float) -> _Cells | None:
    """A part's cells: its surface with what it encloses; None for a part too small to keep."""
    voxels = trimesh.Trimesh(vertices, faces, process=False).voxelized(pitch=cell_m)
    wall = np.asarray(voxels.matrix, dtype=bool)

    if not wall.any():
        return None

    grid = SurfaceGrid.padded(wall, origin=voxels.transform[:3, 3] - 0.5 * cell_m, cell_m=cell_m)
    interior = grid.sealed(seal_steps=SEAL_STEPS, min_m3=MIN_PART_M3)
    filled = grid.wall if interior is None else grid.wall | interior
    return _Cells(filled=filled, origin=grid.origin, cell_m=cell_m)


def _metallic_map(path: Path) -> NDArray[np.float32]:
    """A metallic texture as values from 0 (dielectric) to 1 (metal), row 0 at the top."""
    texels = np.asarray(image.imread(path), dtype=np.float32)
    return texels[..., 0] if texels.ndim == 3 else texels


def _metal_triangles(uv: NDArray[np.float64], metallic: NDArray[np.float32]) -> NDArray[np.bool_]:
    """Whether the texel at each triangle's centre (texture coordinates from the bottom left, repeating) is
    metal."""
    height, width = metallic.shape
    u, v = np.mod(uv.mean(axis=1), 1.0).T
    rows = np.minimum(((1.0 - v) * height).astype(np.int64), height - 1)
    columns = np.minimum((u * width).astype(np.int64), width - 1)
    return metallic[rows, columns] >= METAL_LEVEL


def _metal_cells(cells: _Cells, triangles: NDArray[np.float64], metal: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The cells whose nearest drawn surface is a metal triangle's (a cell both cross is non-metal)."""
    drawn = np.zeros(cells.filled.shape, dtype=np.int8)

    for label, chosen in ((METAL_LABEL, metal), (NONMETAL_LABEL, ~metal)):
        if chosen.any():
            points = surface_samples(triangles[chosen], spacing_m=cells.cell_m / SAMPLES_PER_CELL)
            index = cells.index(points)
            drawn[index[:, 0], index[:, 1], index[:, 2]] = label

    nearest = ndimage.distance_transform_edt(drawn == 0, return_distances=False, return_indices=True)
    return drawn[tuple(nearest)] == METAL_LABEL


def _regions(
    cells: _Cells,
    triangles: NDArray[np.float64],
    rule: PartRule,
    nonmetal: PartRule | None,
    metal: NDArray[np.bool_] | None,
) -> list[_Region]:
    """A part's regions: its non-metal cells (by the texture, `metal` per triangle), and the rest as one mixture
    or as a casing around a fill."""
    regions = []
    main = cells.filled

    if metal is not None and nonmetal is not None and not metal.all():
        metal_cells = _metal_cells(cells, triangles=triangles, metal=metal)
        regions.append(
            _Region("non-metal", cells=cells.filled & ~metal_cells, mixture=nonmetal.mixture, solid=nonmetal.solid)
        )
        main = cells.filled & metal_cells

    if rule.casing_m <= 0.0:
        return [_Region("", cells=main, mixture=rule.mixture, solid=rule.solid), *regions]

    depth = ndimage.distance_transform_edt(np.pad(cells.filled, 1))[1:-1, 1:-1, 1:-1]
    casing = depth <= max(1, round(rule.casing_m / cells.cell_m))
    return [
        _Region("casing", cells=main & casing, mixture=rule.mixture, solid=rule.solid),
        _Region("fill", cells=main & ~casing, mixture=rule.fill, solid=True),
        *regions,
    ]


def _rule_for(name: str, source: ThreatSource) -> PartRule:
    words = set(TOKEN.findall(name.lower()))
    return next((r for r in (*source.rules, *COMMON_RULES) if r.matches(words)), source.default)


def _calibrate(parts: list[ThreatPart], mass_kg: float) -> None:
    """Densities: solid parts at their mixture's natural density, hollow parts scaled together to the item's
    mass (between MIN_DENSITY_SCALE and 1 of their natural density)."""

    for part in parts:
        part.density_g_cm3 = natural_density(part.mixture)

    solid = sum(p.mass_kg for p in parts if p.solid)
    hollow = sum(p.mass_kg for p in parts if not p.solid)

    if hollow <= 0.0:
        return

    scale = float(np.clip((mass_kg - solid) / hollow, MIN_DENSITY_SCALE, 1.0))

    for part in parts:
        if not part.solid:
            part.density_g_cm3 *= scale


def write_threat(threat: ImportedThreat, folder: Path) -> None:
    """`<key>.npz` (surfaces, materials, path weights) and `<key>.json` (source, credits, parts)."""
    folder.mkdir(parents=True, exist_ok=True)
    source = threat.source
    vertex_starts = np.cumsum([0] + [len(p.vertices) for p in threat.parts])
    face_starts = np.cumsum([0] + [len(p.faces) for p in threat.parts])
    np.savez_compressed(
        folder / f"{source.key}.npz",
        vertices=np.concatenate([p.vertices for p in threat.parts]),
        faces=np.concatenate([p.faces for p in threat.parts]),
        vertex_starts=vertex_starts,
        face_starts=face_starts,
        weights=np.stack([p.path_weights() for p in threat.parts]),
    )
    record = {
        "format_version": ASSET_FORMAT_VERSION,
        "key": source.key,
        "kind": source.kind.value,
        "title": source.title,
        "url": source.url,
        "author": source.author,
        "license": source.license,
        "length_m": source.length_m,
        "reference_mass_kg": source.mass_kg,
        "mass_kg": round(threat.mass_kg, 4),
        "size_m": threat.size_m,
        "parts": [
            {
                "name": p.name,
                "mixture": [[m.name.lower(), f] for m, f in p.mixture],
                "solid": p.solid,
                "density_g_cm3": round(p.density_g_cm3, 4),
                "mass_kg": round(p.mass_kg, 5),
            }
            for p in threat.parts
        ],
    }
    (folder / f"{source.key}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
