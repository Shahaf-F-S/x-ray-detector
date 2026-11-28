"""Label vocabulary: detection classes, fine-grained object kinds and concealment zones."""

from enum import Enum, IntEnum
from typing import Final


class DetectionClass(IntEnum):
    """Classes predicted by the scan detector. 0 is reserved for background (torchvision convention)."""

    OCCUPANT = 1
    """A person in a normal seated position: labeled so the model learns it is *not* a target."""
    HIDDEN_PERSON = 2
    WEAPON = 3
    """Firearms, firearm components, magazines, ammunition, blades, grenades."""
    EXPLOSIVE = 4
    """Bulk explosives and improvised explosive devices."""
    HEAVY_METAL = 5
    """High-Z material (lead sheets, lead-lined containers) that is not part of the vehicle: possible X-ray
    shielding of a concealed threat, therefore suspicious in itself."""

    @property
    def is_threat(self) -> bool:
        return self in THREAT_CLASSES


THREAT_CLASSES = frozenset(
    {DetectionClass.HIDDEN_PERSON, DetectionClass.WEAPON, DetectionClass.EXPLOSIVE, DetectionClass.HEAVY_METAL}
)
PERSON_CLASSES = frozenset({DetectionClass.OCCUPANT, DetectionClass.HIDDEN_PERSON})


class ObjectKind(Enum):
    """Fine-grained asset type (stored in annotations for per-kind evaluation breakdowns)."""

    HUMAN = "human"
    # Weapons
    HANDGUN = "handgun"
    RIFLE = "rifle"
    KNIFE = "knife"
    GRENADE = "grenade"
    MAGAZINE = "magazine"
    AMMUNITION_BOX = "ammunition_box"
    # Explosives
    PLASTIC_EXPLOSIVE = "plastic_explosive"
    PIPE_BOMB = "pipe_bomb"
    ANFO_CHARGE = "anfo_charge"
    TNT_BLOCK = "tnt_block"
    DYNAMITE = "dynamite"
    LANDMINE = "landmine"
    GUNPOWDER = "gunpowder"
    # X-ray shielding
    LEAD_LINED_CASE = "lead_lined_case"
    LEAD_SHEET = "lead_sheet"
    # Benign clutter / confusers
    SUITCASE = "suitcase"
    BACKPACK = "backpack"
    TOOLBOX = "toolbox"
    CAR_JACK = "car_jack"
    WATER_PACK = "water_pack"
    GROCERIES = "groceries"
    CHILD_SEAT = "child_seat"
    GAS_CYLINDER = "gas_cylinder"
    GRAIN_SACK = "grain_sack"
    BOOKS = "books"
    BLANKET = "blanket"
    SUBWOOFER = "subwoofer"
    POWER_DRILL = "power_drill"
    # Explosive look-alikes: organic goods with an explosive's material signature
    SUGAR = "sugar"
    FLOUR = "flour"
    CHEESE = "cheese"
    CHOCOLATE = "chocolate"
    SOAP = "soap"
    CANDLES = "candles"
    HONEY = "honey"
    FERTILIZER = "fertilizer"
    # Vehicle identification
    LICENSE_PLATE = "license_plate"


class ZoneKind(Enum):
    """Places in a vehicle where objects are put (openly or concealed)."""

    CARGO_AREA = "cargo_area"
    """Trunk / boot, SUV or van cargo bay, covered pickup bed."""
    REAR_SEAT_AREA = "rear_seat_area"
    """On the rear bench but not in a seated posture (lying / curled, usually under a blanket)."""
    FOOTWELL = "footwell"
    SEAT_SURFACE = "seat_surface"
    UNDER_FRONT_SEAT = "under_front_seat"
    UNDER_REAR_SEAT = "under_rear_seat"
    DASHBOARD = "dashboard"
    DOOR_CAVITY = "door_cavity"
    SPARE_WHEEL_WELL = "spare_wheel_well"
    BUMPER = "bumper"
    ENGINE_BAY = "engine_bay"
    ROOF_LINER = "roof_liner"
    FALSE_FLOOR = "false_floor"
    """Smuggling compartment between the original cargo floor and a raised false floor."""
    LUGGAGE = "luggage"
    """Inside a container carried as cargo (suitcase, backpack)."""


NORMALLY_EMPTY: Final = frozenset(
    {
        ZoneKind.DOOR_CAVITY,
        ZoneKind.ROOF_LINER,
        ZoneKind.BUMPER,
        ZoneKind.DASHBOARD,
        ZoneKind.UNDER_FRONT_SEAT,
        ZoneKind.UNDER_REAR_SEAT,
        ZoneKind.ENGINE_BAY,
    }
)
"""Zone kinds that are empty by design: the concealment places of scenes and the evaluation's breakdowns. Cargo
areas, seats and footwells legitimately hold things, and the spare-wheel well holds varying equipment."""
