"""License plates: random registration numbers and the physical front plate seen by the front camera."""

from typing import Final

import numpy as np

from xray_detector.geometry import box
from xray_detector.physics.materials import Material
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import SceneObject

PLATE_SIZE_M: Final = (0.52, 0.11)
"""Width and height of a European-format plate."""
PLATE_THICKNESS_M: Final = 0.002
PLATE_CENTER_ABOVE_CLEARANCE_M: Final = 0.32
"""Plate centre height above the vehicle's ground clearance (on the front bumper fascia)."""
PLATE_LETTERS: Final = "ABCDEFGHJKLMNPRSTUVWXYZ"
"""Letters used on plates (I, O and Q are excluded in most registration systems: they look like 1 and 0)."""
DIGIT, LETTER = "D", "L"


def random_plate_text(pattern: str, rng: np.random.Generator) -> str:
    """Registration number following `pattern`: D = digit, L = letter, any other character is literal."""
    characters = []

    for symbol in pattern:
        if symbol == DIGIT:
            characters.append(str(rng.integers(10)))

        elif symbol == LETTER:
            characters.append(PLATE_LETTERS[rng.integers(len(PLATE_LETTERS))])

        else:
            characters.append(symbol)

    return "".join(characters)


def front_plate(vehicle_length_m: float, ground_clearance_m: float, text: str) -> SceneObject:
    """The front plate, mounted on the bumper fascia and facing forward (+x)."""
    width, height = PLATE_SIZE_M
    center = (
        vehicle_length_m + 0.5 * PLATE_THICKNESS_M + 0.0005,
        0.0,
        ground_clearance_m + PLATE_CENTER_ABOVE_CLEARANCE_M,
    )
    solid = box(center, (PLATE_THICKNESS_M, width, height), Material.ALUMINIUM)
    return SceneObject(kind=ObjectKind.LICENSE_PLATE, asset_id=f"license_plate/{text}", solids=[solid], label=None)
