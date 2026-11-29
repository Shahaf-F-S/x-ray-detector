"""Reader for LS-DYNA keyword decks: what a radiographic simulation needs from a finite-element vehicle.

Kept: nodes, shell and solid elements, parts (title, section, material; the prescribed mass of a
`*PART_INERTIA` part), shell thicknesses and material densities. Skipped: connections, contacts, curves,
control and output cards. Both fixed-width and comma-separated cards are read (and the I10 format); `*INCLUDE`
files are followed, and `*INCLUDE_TRANSFORM` files are placed with their id offsets, unit factors and
`*DEFINE_TRANSFORMATION` (translations, rotations, scaling).

Units are those of the deck (the vehicle models use mm, t, s: a density of 7.85e-9 t/mm^3 is 7.85 g/cm^3).
"""

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

CARD_FIELD_WIDTH: Final = 10
NODE_ID_WIDTH: Final = 8
COORDINATE_WIDTH: Final = 16
I10_FLAG: Final = "%"
"""Keyword flag of the I10 format: node and element ids 10 characters wide (coordinates stay 16 wide)."""
I10_ID_WIDTH: Final = 10
SHELL_NODES: Final = 4
SOLID_NODES: Final = 8
SHELL_THICKNESS_FIELDS: Final = 4
COMMENT: Final = "$"
KEYWORD_MARK: Final = "*"
TITLE_SUFFIX: Final = "_TITLE"
FREE_FORMAT_SEPARATOR: Final = ","
TRANSFORM_PARAMETERS: Final = 7
"""A1..A7 of a *DEFINE_TRANSFORMATION line."""
INCLUDE_TRANSFORM_CARDS: Final = 5
"""File name, two offset cards, the unit factors and the transformation id."""
INERTIA_MASS_FIELD: Final = 3
"""Total mass TM: fourth field of the *PART_INERTIA card after the part card (XC, YC, ZC, TM, ...)."""
EXPONENT_WITHOUT_E: Final = re.compile(r"(?<=[\d.])([+-]\d+)$")
"""The signed exponent of a fixed-format real written without its E, as old decks do (7.89000-9 is 7.89e-9)."""


class Block(Enum):
    """What the data lines under the current keyword describe."""

    OTHER = auto()
    NODE = auto()
    SHELL = auto()
    SOLID = auto()
    PART = auto()
    PART_INERTIA = auto()
    SHELL_SECTION = auto()
    SOLID_SECTION = auto()
    MATERIAL = auto()
    INCLUDE = auto()
    INCLUDE_TRANSFORM = auto()
    TRANSFORMATION = auto()


class TransformOption(Enum):
    """Supported *DEFINE_TRANSFORMATION operations."""

    TRANSL = "TRANSL"
    """Translate by (A1, A2, A3)."""
    ROTATE = "ROTATE"
    """Rotate by A7 degrees about the axis (A1, A2, A3) through the point (A4, A5, A6)."""
    SCALE = "SCALE"
    """Scale by (A1, A2, A3) about the origin; a zero factor keeps its default of 1."""


@dataclass(frozen=True, slots=True)
class TransformStep:
    """One line of a *DEFINE_TRANSFORMATION; the lines apply in order."""

    option: str
    values: tuple[float, ...]

    @classmethod
    def of(cls, line: str) -> TransformStep:
        fields = _split(line, width=CARD_FIELD_WIDTH, count=1 + TRANSFORM_PARAMETERS)
        return cls(option=fields[0].strip().upper(), values=tuple(_float(v) for v in fields[1:]))

    def apply(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        try:
            option = TransformOption(self.option)

        except ValueError:
            raise ValueError(f"unsupported *DEFINE_TRANSFORMATION option {self.option}") from None

        a = np.asarray(self.values)

        match option:
            case TransformOption.TRANSL:
                return points + a[:3]
            case TransformOption.SCALE:
                return points * np.where(a[:3] == 0.0, 1.0, a[:3])
            case TransformOption.ROTATE:
                if not np.any(a[3:]):
                    raise ValueError("ROTATE about an axis between two nodes is not supported")

                return (points - a[3:6]) @ _rotation(axis=a[:3], angle_deg=a[6]).T + a[3:6]


@dataclass(frozen=True, slots=True)
class IncludeTransform:
    """A *INCLUDE_TRANSFORM card: the file and how its entities are renumbered, rescaled and placed."""

    file: str
    node_offset: int
    part_offset: int
    """Also renumbers the parts' sections: the reader only needs their ids to stay unique."""
    material_offset: int
    mass_factor: float
    time_factor: float
    length_factor: float
    transformation: int
    """*DEFINE_TRANSFORMATION id; 0 for none."""

    @classmethod
    def of(cls, cards: list[str]) -> IncludeTransform:
        """Cards: the file name, the offsets (two cards), the unit factors, the transformation id."""
        cards = cards + [""] * (INCLUDE_TRANSFORM_CARDS - len(cards))
        node, _, part, material = _ints(cards[1], width=CARD_FIELD_WIDTH, count=4)
        mass, time, length = (f or 1.0 for f in _floats(cards[3], width=CARD_FIELD_WIDTH, count=3))
        return cls(
            file=cards[0].strip(),
            node_offset=node,
            part_offset=part,
            material_offset=material,
            mass_factor=mass,
            time_factor=time,
            length_factor=length,
            transformation=_ints(cards[4], width=CARD_FIELD_WIDTH, count=1)[0],
        )


@dataclass(frozen=True, slots=True)
class PartCard:
    title: str
    section: int
    material: int


@dataclass(frozen=True, slots=True)
class MaterialCard:
    keyword: str
    """Material model, e.g. MAT_PIECEWISE_LINEAR_PLASTICITY, MAT_RIGID, MAT_LOW_DENSITY_FOAM."""
    density: float
    """Mass density in deck units (t/mm^3 for the vehicle models)."""
    stiffness: float
    """Young's (or shear) modulus, the third field of the card (MPa in the vehicle models); separates metals,
    glass, polymers and foams of similar density."""


@dataclass
class KeywordDeck:
    node_ids: NDArray[np.int64]
    nodes: NDArray[np.float64]
    """(N, 3) node coordinates."""
    shells: NDArray[np.int64]
    """(S, 5): part id and four node ids (n3 == n4 for triangles)."""
    solids: NDArray[np.int64]
    """(Q, 9): part id and eight node ids (repeated nodes for tetrahedra, pentahedra)."""
    parts: dict[int, PartCard]
    shell_thickness: dict[int, float]
    """Section id -> mean thickness of the four nodal thicknesses."""
    solid_sections: set[int]
    materials: dict[int, MaterialCard]
    part_masses: dict[int, float] = field(default_factory=dict)
    """Part id -> total mass (deck units) of a *PART_INERTIA part: a rigid component whose mass is given rather
    than carried by its elements (an engine or transmission drawn as its outer skin)."""

    def node_index(self, ids: NDArray[np.int64]) -> NDArray[np.int64]:
        """Row in `nodes` of each node id."""
        order = np.argsort(self.node_ids)
        position = np.searchsorted(self.node_ids, ids, sorter=order)
        return order[np.clip(position, 0, len(order) - 1)]


@dataclass
class _Reader:
    """Accumulates the cards of one deck and its includes."""

    node_ids: list[int] = field(default_factory=list)
    nodes: list[tuple[float, float, float]] = field(default_factory=list)
    shells: list[list[int]] = field(default_factory=list)
    solids: list[list[int]] = field(default_factory=list)
    parts: dict[int, PartCard] = field(default_factory=dict)
    shell_thickness: dict[int, float] = field(default_factory=dict)
    solid_sections: set[int] = field(default_factory=set)
    materials: dict[int, MaterialCard] = field(default_factory=dict)
    part_masses: dict[int, float] = field(default_factory=dict)
    transforms: dict[int, tuple[TransformStep, ...]] = field(default_factory=dict)
    excluded: tuple[str, ...] = ()
    """Included files whose path contains one of these fragments are skipped."""
    block: Block = Block.OTHER
    id_width: int = NODE_ID_WIDTH
    """Width of the node and element id fields under the current keyword."""
    keyword: str = ""
    card: list[str] = field(default_factory=list)
    """Data lines of the current multi-line card."""

    def read(self, path: Path) -> None:
        with path.open(encoding="latin-1") as lines:
            for line in lines:
                if line.startswith(COMMENT):
                    continue

                if not line.strip():
                    if self._keeps_blank():
                        self.card.append("")

                    continue

                if line.startswith(KEYWORD_MARK):
                    self._start(line, folder=path.parent)
                    continue

                if self.block == Block.INCLUDE:
                    self._include(path.parent / line.strip())
                    self.block = Block.OTHER
                    continue

                self._data(line)

        self._finish(path.parent)

    def _keeps_blank(self) -> bool:
        """Blank lines that are cards: an empty title, and the defaulted cards after an include's file name."""

        if self.block == Block.INCLUDE_TRANSFORM:
            return bool(self.card)

        titled = self.block in (Block.PART, Block.PART_INERTIA) or self.keyword.endswith(TITLE_SUFFIX)
        return titled and self.block != Block.OTHER and not self.card

    def _skipped(self, path: Path) -> bool:
        return any(fragment in path.as_posix() for fragment in self.excluded)

    def _include(self, path: Path) -> None:
        if not self._skipped(path):
            self.read(path)

    def _finish(self, folder: Path) -> None:
        """Read a pending *INCLUDE_TRANSFORM once all its cards have arrived."""

        if self.block == Block.INCLUDE_TRANSFORM and self.card:
            self._include_transformed(IncludeTransform.of(self.card), folder=folder)
            self.card = []

    def _include_transformed(self, include: IncludeTransform, folder: Path) -> None:
        path = folder / include.file

        if self._skipped(path):
            return

        included = _Reader(transforms=dict(self.transforms), excluded=self.excluded)
        included.read(path)
        nodes = np.asarray(included.nodes, dtype=np.float64).reshape(-1, 3) * include.length_factor

        for step in self.transforms[include.transformation] if include.transformation else ():
            nodes = step.apply(nodes)

        self.node_ids.extend(n + include.node_offset for n in included.node_ids)
        self.nodes.extend(map(tuple, nodes.tolist()))
        self.shells.extend(_renumbered(e, include) for e in included.shells)
        self.solids.extend(_renumbered(e, include) for e in included.solids)
        part, material = include.part_offset, include.material_offset

        for pid, card in included.parts.items():
            self.parts[pid + part] = PartCard(
                title=card.title,
                section=card.section + part,
                material=card.material + material,
            )

        for section, thickness in included.shell_thickness.items():
            self.shell_thickness[section + part] = thickness * include.length_factor

        self.solid_sections |= {section + part for section in included.solid_sections}
        self.part_masses |= {pid + part: mass * include.mass_factor for pid, mass in included.part_masses.items()}
        stress = include.mass_factor / (include.length_factor * include.time_factor**2)

        for mid, card in included.materials.items():
            self.materials[mid + material] = MaterialCard(
                keyword=card.keyword,
                density=card.density * include.mass_factor / include.length_factor**3,
                stiffness=card.stiffness * stress,
            )

    def _start(self, line: str, folder: Path) -> None:
        self._finish(folder)
        words = line[1:].split()
        self.keyword = words[0].upper() if words else ""
        self.id_width = I10_ID_WIDTH if I10_FLAG in words[1:] else NODE_ID_WIDTH
        self.card = []
        self.block = _block_of(self.keyword)

    def _data(self, line: str) -> None:
        match self.block:
            case Block.NODE:
                self._node(line)
            case Block.SHELL:
                self.shells.append(_ints(line, width=self.id_width, count=2 + SHELL_NODES))
            case Block.SOLID:
                self._solid(line)
            case (
                Block.PART
                | Block.PART_INERTIA
                | Block.SHELL_SECTION
                | Block.SOLID_SECTION
                | Block.MATERIAL
                | Block.TRANSFORMATION
            ):
                self.card.append(line)
                self._card()
            case Block.INCLUDE_TRANSFORM:
                self.card.append(line)

    def _node(self, line: str) -> None:
        if FREE_FORMAT_SEPARATOR in line:
            values = line.split(FREE_FORMAT_SEPARATOR)
            node, xyz = int(values[0]), values[1:4]

        else:
            node, width = int(line[: self.id_width]), self.id_width
            xyz = [line[width + i * COORDINATE_WIDTH : width + (i + 1) * COORDINATE_WIDTH] for i in range(3)]

        self.node_ids.append(node)
        self.nodes.append(tuple(_float(v) for v in xyz))

    def _solid(self, line: str) -> None:
        values = _ints(line, width=self.id_width, count=2 + SOLID_NODES)

        if self.card:  # Two-line format: (eid, pid) then the nodes.
            nodes = _ints(line, width=self.id_width, count=SOLID_NODES)
            self.solids.append([int(self.card[0]), int(self.card[1]), *nodes])
            self.card = []

        elif values[2:].count(0) == SOLID_NODES:
            self.card = [str(v) for v in values[:2]]

        else:
            self.solids.append(values)

    def _card(self) -> None:
        """Complete cards are consumed as soon as all their lines have arrived."""
        titled = self.keyword.endswith(TITLE_SUFFIX)
        offset = 1 if titled else 0

        match self.block:
            case Block.PART if len(self.card) == 2:
                pid, section, material = _ints(self.card[1], width=CARD_FIELD_WIDTH, count=3)
                self.parts[pid] = PartCard(title=self.card[0].strip(), section=section, material=material)
                self.card = []
            case Block.PART_INERTIA if len(self.card) == 3:
                pid, section, material = _ints(self.card[1], width=CARD_FIELD_WIDTH, count=3)
                self.parts[pid] = PartCard(title=self.card[0].strip(), section=section, material=material)
                self.part_masses[pid] = _floats(self.card[2], width=CARD_FIELD_WIDTH, count=INERTIA_MASS_FIELD + 1)[
                    INERTIA_MASS_FIELD
                ]
                self.block = Block.OTHER  # The inertia tensor and initial velocities follow.
            case Block.SHELL_SECTION if len(self.card) == 2 + offset:
                section = _ints(self.card[offset], width=CARD_FIELD_WIDTH, count=1)[0]
                thickness = _floats(self.card[offset + 1], width=CARD_FIELD_WIDTH, count=SHELL_THICKNESS_FIELDS)
                given = [t for t in thickness if t > 0]
                self.shell_thickness[section] = float(np.mean(given)) if given else 0.0
                self.card = []
            case Block.SOLID_SECTION if len(self.card) == 1 + offset:
                self.solid_sections.add(_ints(self.card[offset], width=CARD_FIELD_WIDTH, count=1)[0])
                self.card = []
            case Block.MATERIAL if len(self.card) == 1 + offset:
                values = _floats(self.card[offset], width=CARD_FIELD_WIDTH, count=3)
                name = self.keyword.removesuffix(TITLE_SUFFIX)
                self.materials[int(values[0])] = MaterialCard(keyword=name, density=values[1], stiffness=values[2])
                self.block = Block.OTHER  # Further cards of a material carry no density.
            case Block.TRANSFORMATION if len(self.card) > 1 + offset:
                transformation = _ints(self.card[offset], width=CARD_FIELD_WIDTH, count=1)[0]
                self.transforms[transformation] = tuple(TransformStep.of(line) for line in self.card[offset + 1 :])

    def deck(self) -> KeywordDeck:
        return KeywordDeck(
            node_ids=np.asarray(self.node_ids, dtype=np.int64),
            nodes=np.asarray(self.nodes, dtype=np.float64).reshape(-1, 3),
            shells=np.asarray(self.shells, dtype=np.int64).reshape(-1, 2 + SHELL_NODES)[:, 1:],
            solids=np.asarray(self.solids, dtype=np.int64).reshape(-1, 2 + SOLID_NODES)[:, 1:],
            parts=self.parts,
            shell_thickness=self.shell_thickness,
            solid_sections=self.solid_sections,
            materials=self.materials,
            part_masses=self.part_masses,
        )


def _block_of(keyword: str) -> Block:
    if keyword == "NODE":
        return Block.NODE

    if keyword in ("ELEMENT_SHELL", "ELEMENT_SHELL_ID"):
        return Block.SHELL

    if keyword == "ELEMENT_SOLID":
        return Block.SOLID

    if keyword in ("PART", "PART_TITLE"):
        return Block.PART

    if keyword in ("PART_INERTIA", "PART_INERTIA_TITLE"):
        return Block.PART_INERTIA

    if keyword in ("SECTION_SHELL", "SECTION_SHELL_TITLE"):
        return Block.SHELL_SECTION

    if keyword in ("SECTION_SOLID", "SECTION_SOLID_TITLE"):
        return Block.SOLID_SECTION

    if keyword.startswith("MAT_") and not keyword.startswith(("MAT_ADD", "MAT_THERMAL")):
        return Block.MATERIAL

    if keyword == "INCLUDE":
        return Block.INCLUDE

    if keyword == "INCLUDE_TRANSFORM":
        return Block.INCLUDE_TRANSFORM

    if keyword in ("DEFINE_TRANSFORMATION", "DEFINE_TRANSFORMATION_TITLE"):
        return Block.TRANSFORMATION

    return Block.OTHER


def _renumbered(element: list[int], include: IncludeTransform) -> list[int]:
    """An element (id, part, nodes) of an included file with the include's offsets; unused node slots stay 0."""
    element_id, part, *nodes = element
    return [element_id, part + include.part_offset, *(n + include.node_offset if n else 0 for n in nodes)]


def _rotation(axis: NDArray[np.float64], angle_deg: float) -> NDArray[np.float64]:
    """Rotation matrix about an axis (Rodrigues)."""
    k = axis / np.linalg.norm(axis)
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    angle = np.deg2rad(angle_deg)
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


def _split(line: str, width: int, count: int) -> list[str]:
    if FREE_FORMAT_SEPARATOR in line:
        return (line.split(FREE_FORMAT_SEPARATOR) + [""] * count)[:count]

    return [line[i * width : (i + 1) * width] for i in range(count)]


def _float(text: str) -> float:
    """A real field; blank, or digits-free like a lone decimal point (read as zero by fixed-format readers). The
    exponent's E may be left out (7.89000-9)."""
    text = text.strip()

    if not any(c.isdigit() for c in text):
        return 0.0

    try:
        return float(text)

    except ValueError:
        return float(EXPONENT_WITHOUT_E.sub(r"e\1", text))


def _ints(line: str, width: int, count: int) -> list[int]:
    return [int(v) if v.strip() else 0 for v in _split(line, width=width, count=count)]


def _floats(line: str, width: int, count: int) -> list[float]:
    return [_float(v) for v in _split(line, width=width, count=count)]


def read_deck(path: str | Path, excluded: tuple[str, ...] = ()) -> KeywordDeck:
    """Read a keyword deck and the files it includes, except those whose path contains one of `excluded`
    (test barriers, dummies)."""
    reader = _Reader(excluded=excluded)
    reader.read(Path(path))
    return reader.deck()
