"""Asset catalogues with deterministic train / validation / test splits.

Every asset (vehicle model, body shape, weapon variant, ...) is identified by (family, variant
index). Its fixed shape parameters are drawn from a generator seeded by that identity, so the same
variant is identical in every sample. Splits are assigned per variant, so test vehicles, bodies and
weapons are never seen during training (spec section 5.4.5). Converted real vehicles are split by
`real_vehicles.HELD_OUT_VEHICLES`, converted threat models by `real_threats.threat_keys`.
"""

import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Final

import numpy as np

HUMAN_FAMILY: Final = "human"
ANATOMY_FAMILY: Final = "anatomy"
FAMILY_VARIANTS: Final = MappingProxyType({HUMAN_FAMILY: 400, ANATOMY_FAMILY: 400})
"""Families with more variants than the default: bodies vary in many independent ways (sex, height, sitting
height, breadth, girth, belly, age), so a detector needs many of them to generalize."""


class AssetSplit(Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class SplitFractions:
    train: float = 0.70
    validation: float = 0.15
    """The remainder (1 - train - validation) is the test split."""


@dataclass(frozen=True, slots=True)
class AssetCatalog:
    """Number of distinct variants per asset family and how they are split."""

    variants_per_family: int = 60
    """Default number of variants of a family (vehicle models, threat and cargo variants)."""
    fractions: SplitFractions = SplitFractions()
    family_variants: Mapping[str, int] = field(default_factory=lambda: dict(FAMILY_VARIANTS))

    def count(self, family: str) -> int:
        return self.family_variants.get(family, self.variants_per_family)

    def split_of(self, family: str, variant: int) -> AssetSplit:
        u = _unit_hash(family, variant)

        if u < self.fractions.train:
            return AssetSplit.TRAIN

        if u < self.fractions.train + self.fractions.validation:
            return AssetSplit.VALIDATION

        return AssetSplit.TEST

    def variants(self, family: str, split: AssetSplit) -> list[int]:
        """Variant indices of `family` that belong to `split` (never empty)."""
        chosen = [v for v in range(self.count(family)) if self.split_of(family, v) == split]
        return chosen or [0]

    def sample_variant(self, family: str, split: AssetSplit, rng: np.random.Generator) -> int:
        return int(rng.choice(self.variants(family, split)))


def variant_rng(family: str, variant: int) -> np.random.Generator:
    """Generator for the fixed parameters of one asset variant."""
    return np.random.default_rng([zlib.crc32(family.encode()), variant])


def asset_id(family: str, variant: int) -> str:
    return f"{family}/{variant:03d}"


_HASH_RESOLUTION = 2**32


def _unit_hash(family: str, variant: int) -> float:
    return zlib.crc32(f"{family}:{variant}".encode()) / _HASH_RESOLUTION
