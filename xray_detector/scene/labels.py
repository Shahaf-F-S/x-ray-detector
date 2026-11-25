"""Label vocabulary: detection classes, fine-grained object kinds and concealment zones."""

from enum import Enum, IntEnum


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
NUM_CLASSES_WITH_BACKGROUND = len(DetectionClass) + 1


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
    # Vehicle identification
    LICENSE_PLATE = "license_plate"

    @property
    def threat_class(self) -> DetectionClass | None:
        """Detection class of a threat kind, None for benign kinds (humans are labeled by placement)."""
        return _THREAT_CLASS_OF_KIND.get(self)


_THREAT_CLASS_OF_KIND = {
    **{
        k: DetectionClass.WEAPON
        for k in (
            ObjectKind.HANDGUN,
            ObjectKind.RIFLE,
            ObjectKind.KNIFE,
            ObjectKind.GRENADE,
            ObjectKind.MAGAZINE,
            ObjectKind.AMMUNITION_BOX,
        )
    },
    **{
        k: DetectionClass.EXPLOSIVE
        for k in (ObjectKind.PLASTIC_EXPLOSIVE, ObjectKind.PIPE_BOMB, ObjectKind.ANFO_CHARGE)
    },
    **{k: DetectionClass.HEAVY_METAL for k in (ObjectKind.LEAD_LINED_CASE, ObjectKind.LEAD_SHEET)},
}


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
