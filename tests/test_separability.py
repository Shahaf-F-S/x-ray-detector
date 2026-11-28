"""Material signatures of explosives and look-alike goods in the portal (`detection.separability`)."""

import pytest

from xray_detector.detection.separability import compare, effective_atomic_number, signatures
from xray_detector.physics.materials import MATERIAL_SPECS, Material

WATER_ZEFF = 7.42
"""The power-law effective atomic number of water found in the literature."""


@pytest.fixture(scope="module")
def comparisons():
    return {c.signature.material: c for c in compare(signatures())}


def test_effective_atomic_numbers_match_known_values():
    assert effective_atomic_number(MATERIAL_SPECS[Material.WATER]) == pytest.approx(WATER_ZEFF, abs=0.02)
    assert effective_atomic_number(MATERIAL_SPECS[Material.BLACK_POWDER]) > 12.0


def test_potassium_salt_powders_stand_out_from_every_look_alike(comparisons):
    """Black and flash powder carry potassium, sulfur and chlorine: a few pixels set them apart."""

    for powder in (Material.BLACK_POWDER, Material.FLASH_POWDER):
        assert comparisons[powder].d_prime > 1.0
        assert comparisons[powder].signature.backscatter < 0.9


def test_organic_explosives_share_the_dual_energy_ratio_of_food(comparisons):
    """C-4, TNT and smokeless powder have an effective atomic number of about 7, as food and water do: no pixel
    tells them apart by material alone."""

    for explosive in (Material.PLASTIC_EXPLOSIVE, Material.TNT, Material.SMOKELESS_POWDER):
        assert comparisons[explosive].d_prime < 0.1
        assert comparisons[explosive].pixels_for_target > 1000
