"""The ICRP adult mesh-type reference computational phantoms (ICRP Publication 145) as radiographic tissues.

The polygon-mesh version holds one closed surface per organ or tissue (group `<organ id>_<name>` of the OBJ, in
cm); the Geant4 example's material file gives every organ's density and elemental mass fractions. For X-rays an
organ is described by the project's materials with path-length weights that keep its density and its mineral
content:
* air in the airways displaces the surrounding tissue;
* bone (calcium) is cortical bone mixed with marrow-like soft tissue in the proportion of its calcium;
* lung is lung tissue at the organ's density;
* fat-rich tissue (yellow marrow, breast adipose) is adipose tissue;
* every other organ is soft tissue at its density.

Dosimetry layers (micrometre-thick target layers, surface sheets) are left out, and so are the tissues that fill
the body around the organs (skin, muscle, residual soft tissue): the body's outer surface comes from the body
model (`scene.assets.anatomy`), which fills it with a muscle-and-fat mixture.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.physics.materials import MATERIAL_SPECS, Material

CM_TO_M: Final = 0.01
AIR_DENSITY_LIMIT: Final = 0.01
CORTICAL_CALCIUM: Final = 0.213
"""Calcium mass fraction of ICRP cortical bone."""
BONE_CALCIUM_LIMIT: Final = 0.003
"""Tissues with more calcium than this are bone (spongiosa, cortical bone, teeth)."""
LUNG_DENSITY_RANGE: Final = (0.2, 0.7)
FAT_CARBON_LIMIT: Final = 0.5
"""Tissues with more carbon than this are fat-rich (adipose, yellow marrow)."""
CALCIUM: Final = 20
CARBON: Final = 6
SURROUNDING_TISSUES: Final = ("skin", "muscle", "rst", "residual", "adipose", "breast")
"""Name fragments of the tissues that fill the body around the organs (replaced by the body model's)."""
DOSIMETRY_LAYER: Final = re.compile(r"(-?\d+um\b|_surface)", re.IGNORECASE)
"""Micrometre-thick target layers and surface sheets of the dosimetry phantom."""
LOW_CONTRAST_TISSUES: Final = (
    "blood_in_large",
    "lymphatic",
    "cartilage",
    "mucosa",
    "salivary",
    "eye",
    "cornea",
    "aqueous",
    "vitreous",
    "thyroid",
    "thymus",
    "tonsil",
    "ureter",
    "pituitary",
    "oesophagus",
    "tongue",
    "testis",
    "prostate",
    "spinal",
    "wall",
    "retention",
    "trachea_",
)
"""Small soft-tissue structures within 5 % of the surrounding tissue's density: invisible to the scanner, left to
the body's soft tissue (except the air inside them)."""


@dataclass(frozen=True)
class Tissue:
    organ: int
    name: str
    density_g_cm3: float
    mass_fractions: dict[int, float]
    """Atomic number -> mass fraction."""

    def path_weights(self) -> tuple[tuple[Material, float], ...]:
        """(material, path-length weight) reproducing the tissue's density and calcium content."""
        rho = self.density_g_cm3
        calcium = self.mass_fractions.get(CALCIUM, 0.0)
        nominal = lambda m: MATERIAL_SPECS[m].density_g_cm3  # noqa: E731

        if rho < AIR_DENSITY_LIMIT:
            return ()

        if calcium > BONE_CALCIUM_LIMIT:
            cortical = min(calcium / CORTICAL_CALCIUM, 1.0)
            weights = [(Material.CORTICAL_BONE, rho * cortical / nominal(Material.CORTICAL_BONE))]

            if cortical < 1.0:
                weights.append((Material.SOFT_TISSUE, rho * (1.0 - cortical) / nominal(Material.SOFT_TISSUE)))

            return tuple(weights)

        if LUNG_DENSITY_RANGE[0] <= rho <= LUNG_DENSITY_RANGE[1]:
            return ((Material.LUNG, rho / nominal(Material.LUNG)),)

        if self.mass_fractions.get(CARBON, 0.0) > FAT_CARBON_LIMIT:
            return ((Material.ADIPOSE_TISSUE, rho / nominal(Material.ADIPOSE_TISSUE)),)

        return ((Material.SOFT_TISSUE, rho / nominal(Material.SOFT_TISSUE)),)

    @property
    def is_air(self) -> bool:
        return self.density_g_cm3 < AIR_DENSITY_LIMIT

    @property
    def is_bone(self) -> bool:
        return self.mass_fractions.get(CALCIUM, 0.0) > BONE_CALCIUM_LIMIT


def read_tissues(path: Path) -> dict[int, Tissue]:
    """Organ id -> tissue from a phantom's Geant4 `.material` file (`C <name> <density> g/cm3`, then
    `m<organ id> <Z*1000> -<mass fraction>` and further `<Z*1000> -<fraction>` lines)."""
    tissues: dict[int, Tissue] = {}
    name, density, organ, fractions = "", 0.0, None, {}

    for raw in path.read_text(encoding="latin-1").splitlines():
        fields = raw.split()

        if not fields:
            continue

        if fields[0] == "C":
            if organ is not None:
                tissues[organ] = Tissue(organ=organ, name=name, density_g_cm3=density, mass_fractions=fractions)
                organ = None

            if len(fields) >= 3:
                name, density, fractions = fields[1], float(fields[2]), {}

            continue

        if fields[0].startswith("m"):
            organ = int(fields[0][1:])
            fields = fields[1:]

        if len(fields) >= 2:
            fractions[int(float(fields[0])) // 1000] = abs(float(fields[1]))

    if organ is not None:
        tissues[organ] = Tissue(organ=organ, name=name, density_g_cm3=density, mass_fractions=fractions)

    return tissues


@dataclass
class Organ:
    organ: int
    name: str
    vertices: NDArray[np.float32]
    """(V, 3) [m]."""
    faces: NDArray[np.int32]


def read_organs(path: Path) -> list[Organ]:
    """Organ surfaces of a phantom's polygon-mesh OBJ (one group per organ, coordinates in cm)."""
    vertices, groups, current = [], {}, None

    with path.open(encoding="latin-1") as lines:
        for line in lines:
            if line.startswith("v "):
                vertices.append(line[2:])

            elif line.startswith("f "):
                groups.setdefault(current, []).append(line[2:])

            elif line.startswith("g "):
                current = line[2:].strip()

    table = np.loadtxt(vertices, dtype=np.float64) * CM_TO_M
    organs = []

    for group, face_lines in groups.items():
        if group is None:
            continue

        corners = np.array([[int(token.split("/")[0]) for token in row.split()[:3]] for row in face_lines]) - 1
        used, local = np.unique(corners, return_inverse=True)
        organ_id = int(group.split("_", 1)[0])
        organs.append(
            Organ(
                organ=organ_id,
                name=group,
                vertices=table[used].astype(np.float32),
                faces=local.reshape(-1, 3).astype(np.int32),
            )
        )

    return organs


def is_internal(organ: Organ, tissue: Tissue | None) -> bool:
    """Organs and bones kept inside the body model: not the surrounding tissues, not dosimetry layers, and not
    soft tissue too close to its surroundings to show (air-filled structures are always kept)."""
    name = organ.name.lower()

    if DOSIMETRY_LAYER.search(organ.name) or any(f in name for f in SURROUNDING_TISSUES):
        return False

    if tissue is not None and (tissue.is_air or tissue.is_bone):
        return True

    return not any(f in name for f in LOW_CONTRAST_TISSUES)
