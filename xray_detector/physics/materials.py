"""Material catalogue: elemental composition, density and optical (NIR) appearance.

Compositions are given as (xraylib formula or NIST compound name, mass fraction).
Densities are bulk densities of the material *as it appears in a vehicle* (e.g. seat foam,
packed clothing), because path length x density is what the X-ray beam sees.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType


class Material(IntEnum):
    """Scene materials. The integer value is the row index in attenuation tables."""

    AIR = 0
    STEEL = 1
    ALUMINIUM = 2
    CAST_IRON = 3
    COPPER = 4
    LEAD = 5
    BRASS = 6
    GLASS = 7
    RUBBER = 8
    POLYPROPYLENE = 9
    POLYAMIDE = 10
    POLYURETHANE_FOAM = 11
    FABRIC = 12
    WOOD = 13
    PAPER = 14
    WATER = 15
    GASOLINE = 16
    BATTERY_ACID = 17
    LI_ION_CELL = 18
    ELECTRONICS = 19
    SOFT_TISSUE = 20
    LUNG = 21
    CORTICAL_BONE = 22
    SPONGY_BONE = 23
    FOOD = 24
    PROPANE = 25
    PLASTIC_EXPLOSIVE = 26
    TNT = 27
    ANFO = 28
    ADIPOSE_TISSUE = 29
    MUSCLE = 30
    DYNAMITE = 31
    BLACK_POWDER = 32
    SMOKE_COMPOSITION = 33
    SMOKELESS_POWDER = 34
    FLASH_POWDER = 35
    SUGAR = 36
    FLOUR = 37
    CHEESE = 38
    CHOCOLATE = 39
    SOAP = 40
    PARAFFIN_WAX = 41
    HONEY = 42
    AMMONIUM_NITRATE = 43


@dataclass(frozen=True, slots=True)
class MaterialSpec:
    """Physical description of one homogeneous material."""

    components: tuple[tuple[str, float], ...]
    """(xraylib chemical formula or NIST compound name, mass fraction); fractions sum to 1."""
    density_g_cm3: float
    nir_reflectance: float = 0.5
    """Diffuse reflectance at the occupant cameras' NIR wavelength (850 nm), 0..1."""
    optically_transparent: bool = False
    """True if the NIR occupant cameras see through it (air, glazing)."""


_SOFT_TISSUE = "Tissue, Soft (ICRP)"
_PROTEIN = "C4.41H6.94N1.14O1.44S0.03"
"""An average food protein by its elements (53 % C, 7 % H, 16 % N, 23 % O, 1 % S by mass), per 100 g."""
_CORTICAL_BONE = "Bone, Cortical (ICRP)"

MATERIAL_SPECS: Mapping[Material, MaterialSpec] = MappingProxyType(
    {
        Material.AIR: MaterialSpec(
            components=(("Air, Dry (near sea level)", 1.0),),
            density_g_cm3=0.001205,
            nir_reflectance=0.0,
            optically_transparent=True,
        ),
        # Low-carbon body / structural steel.
        Material.STEEL: MaterialSpec(
            components=(("Fe", 0.985), ("Mn", 0.012), ("C", 0.003)), density_g_cm3=7.85, nir_reflectance=0.55
        ),
        Material.ALUMINIUM: MaterialSpec(components=(("Al", 1.0),), density_g_cm3=2.70, nir_reflectance=0.60),
        # Grey cast iron (engine blocks, brake discs).
        Material.CAST_IRON: MaterialSpec(
            components=(("Fe", 0.94), ("C", 0.035), ("Si", 0.025)), density_g_cm3=7.20, nir_reflectance=0.35
        ),
        Material.COPPER: MaterialSpec(components=(("Cu", 1.0),), density_g_cm3=8.96, nir_reflectance=0.50),
        Material.LEAD: MaterialSpec(components=(("Pb", 1.0),), density_g_cm3=11.35, nir_reflectance=0.40),
        # Cartridge brass (70/30).
        Material.BRASS: MaterialSpec(components=(("Cu", 0.70), ("Zn", 0.30)), density_g_cm3=8.50, nir_reflectance=0.60),
        Material.GLASS: MaterialSpec(
            components=(("Glass, Plate", 1.0),), density_g_cm3=2.40, nir_reflectance=0.05, optically_transparent=True
        ),
        # Tyre compound: natural rubber with ~25 % carbon-black filler.
        Material.RUBBER: MaterialSpec(
            components=(("Rubber, Natural", 0.75), ("C", 0.25)), density_g_cm3=1.15, nir_reflectance=0.05
        ),
        Material.POLYPROPYLENE: MaterialSpec(
            components=(("Polypropylene", 1.0),), density_g_cm3=0.90, nir_reflectance=0.30
        ),
        # Polymer firearm frames and grips.
        Material.POLYAMIDE: MaterialSpec(
            components=(("Nylon, type 6 and type 6/6", 1.0),), density_g_cm3=1.14, nir_reflectance=0.25
        ),
        # Moulded seat foam, ~50 kg/m^3; repeat unit of an MDI-polyether polyurethane.
        Material.POLYURETHANE_FOAM: MaterialSpec(
            components=(("C17H16N2O4", 1.0),), density_g_cm3=0.05, nir_reflectance=0.40
        ),
        # Packed clothing / blankets: cotton cellulose + polyester (PET repeat unit).
        Material.FABRIC: MaterialSpec(
            components=(("C6H10O5", 0.6), ("C10H8O4", 0.4)), density_g_cm3=0.30, nir_reflectance=0.50
        ),
        Material.WOOD: MaterialSpec(components=(("C6H10O5", 1.0),), density_g_cm3=0.60, nir_reflectance=0.50),
        Material.PAPER: MaterialSpec(components=(("C6H10O5", 1.0),), density_g_cm3=0.80, nir_reflectance=0.80),
        Material.WATER: MaterialSpec(components=(("H2O", 1.0),), density_g_cm3=1.00, nir_reflectance=0.20),
        # Gasoline approximated by iso-octane (also used for engine oil).
        Material.GASOLINE: MaterialSpec(components=(("C8H18", 1.0),), density_g_cm3=0.74, nir_reflectance=0.20),
        # Lead-acid battery electrolyte, ~37 % sulphuric acid.
        Material.BATTERY_ACID: MaterialSpec(
            components=(("H2SO4", 0.37), ("H2O", 0.63)), density_g_cm3=1.28, nir_reflectance=0.20
        ),
        # Li-ion cell, cell-level average: graphite anode, oxide cathode, Cu/Al foils, carbonate electrolyte.
        Material.LI_ION_CELL: MaterialSpec(
            components=(("C", 0.20), ("LiCoO2", 0.35), ("Cu", 0.15), ("Al", 0.15), ("C3H4O3", 0.15)),
            density_g_cm3=2.60,
            nir_reflectance=0.30,
        ),
        # Populated circuit boards: FR4 glass/epoxy with copper layers.
        Material.ELECTRONICS: MaterialSpec(
            components=(("SiO2", 0.45), ("C21H25O5", 0.40), ("Cu", 0.15)), density_g_cm3=1.90, nir_reflectance=0.20
        ),
        Material.SOFT_TISSUE: MaterialSpec(components=((_SOFT_TISSUE, 1.0),), density_g_cm3=1.03, nir_reflectance=0.60),
        Material.LUNG: MaterialSpec(components=(("Lung (ICRP)", 1.0),), density_g_cm3=0.26, nir_reflectance=0.60),
        Material.CORTICAL_BONE: MaterialSpec(
            components=((_CORTICAL_BONE, 1.0),), density_g_cm3=1.92, nir_reflectance=0.60
        ),
        # Trabecular bone + marrow (vertebrae, pelvis, rib cage averaged with intercostal tissue).
        Material.SPONGY_BONE: MaterialSpec(
            components=((_CORTICAL_BONE, 0.35), (_SOFT_TISSUE, 0.65)), density_g_cm3=1.18, nir_reflectance=0.60
        ),
        # Generic packed food: water, sugars, fats.
        Material.FOOD: MaterialSpec(
            components=(("H2O", 0.6), ("C12H22O11", 0.3), ("C51H98O6", 0.1)), density_g_cm3=0.90, nir_reflectance=0.50
        ),
        Material.PROPANE: MaterialSpec(components=(("C3H8", 1.0),), density_g_cm3=0.50, nir_reflectance=0.20),
        # C-4 type plastic explosive: RDX in a sebacate plasticiser binder.
        Material.PLASTIC_EXPLOSIVE: MaterialSpec(
            components=(("C3H6N6O6", 0.91), ("C26H50O4", 0.09)), density_g_cm3=1.63, nir_reflectance=0.50
        ),
        Material.TNT: MaterialSpec(components=(("C7H5N3O6", 1.0),), density_g_cm3=1.65, nir_reflectance=0.50),
        # ICRP Publication 145 adipose tissue (medium 23) and muscle (medium 39), elemental mass fractions.
        Material.ADIPOSE_TISSUE: MaterialSpec(
            components=(
                ("H", 0.114),
                ("C", 0.581),
                ("N", 0.008),
                ("O", 0.294),
                ("Na", 0.001),
                ("S", 0.001),
                ("Cl", 0.001),
            ),
            density_g_cm3=0.95,
            nir_reflectance=0.60,
        ),
        Material.MUSCLE: MaterialSpec(
            components=(
                ("H", 0.102),
                ("C", 0.142),
                ("N", 0.034),
                ("O", 0.711),
                ("Na", 0.001),
                ("P", 0.002),
                ("S", 0.003),
                ("Cl", 0.001),
                ("K", 0.004),
            ),
            density_g_cm3=1.05,
            nir_reflectance=0.60,
        ),
        # Ammonium nitrate / fuel oil 94/6, poured bulk density.
        Material.ANFO: MaterialSpec(
            components=(("NH4NO3", 0.94), ("C12H26", 0.06)), density_g_cm3=0.85, nir_reflectance=0.70
        ),
        # Ammonia dynamite: nitroglycerin absorbed in nitrates and wood meal, with a chalk antacid.
        Material.DYNAMITE: MaterialSpec(
            components=(
                ("C3H5N3O9", 0.30),
                ("NH4NO3", 0.35),
                ("NaNO3", 0.20),
                ("C6H10O5", 0.14),
                ("CaCO3", 0.01),
            ),
            density_g_cm3=1.30,
            nir_reflectance=0.60,
        ),
        # Black powder (loose grains): saltpetre, charcoal and sulfur.
        Material.BLACK_POWDER: MaterialSpec(
            components=(("KNO3", 0.75), ("C", 0.15), ("S", 0.10)), density_g_cm3=1.00, nir_reflectance=0.05
        ),
        # Coloured-smoke mix of a smoke grenade: potassium chlorate and sugar burning off an anthraquinone dye,
        # with sodium bicarbonate as coolant; pressed into the can.
        Material.SMOKE_COMPOSITION: MaterialSpec(
            components=(("KClO3", 0.26), ("C12H22O11", 0.18), ("C15H11NO2", 0.40), ("NaHCO3", 0.16)),
            density_g_cm3=1.20,
            nir_reflectance=0.40,
        ),
        # Smokeless powder (double base) as poured: nitrocellulose of 13.15 % nitrogen (tri- and dinitrate),
        # nitroglycerin, diphenylamine stabiliser, potassium sulfate flash suppressant and a graphite glaze. Bulk
        # density between flake (0.6) and ball powders (1.0); the grains themselves are 1.6.
        Material.SMOKELESS_POWDER: MaterialSpec(
            components=(
                ("C6H7N3O11", 0.54),
                ("C6H8N2O9", 0.26),
                ("C3H5N3O9", 0.18),
                ("C12H11N", 0.01),
                ("K2SO4", 0.005),
                ("C", 0.005),
            ),
            density_g_cm3=0.90,
            nir_reflectance=0.10,
        ),
        # Flash powder: potassium perchlorate and aluminium dust, loose.
        Material.FLASH_POWDER: MaterialSpec(
            components=(("KClO4", 0.70), ("Al", 0.30)), density_g_cm3=0.90, nir_reflectance=0.45
        ),
        # Explosive look-alikes: organic goods with an explosive's effective atomic number (about 7) and, packed,
        # a similar density. Granulated sugar and flour as poured into their bags.
        Material.SUGAR: MaterialSpec(
            components=(("C12H22O11", 0.999), ("H2O", 0.001)), density_g_cm3=0.85, nir_reflectance=0.85
        ),
        Material.FLOUR: MaterialSpec(
            components=(
                ("C6H10O5", 0.73),
                ("H2O", 0.13),
                (_PROTEIN, 0.11),
                ("C51H98O6", 0.015),
                ("KH2PO4", 0.015),
            ),
            density_g_cm3=0.59,
            nir_reflectance=0.85,
        ),
        # Hard cheese (cheddar): water, milk fat, casein, salt and calcium phosphate.
        Material.CHEESE: MaterialSpec(
            components=(
                ("H2O", 0.37),
                ("C51H98O6", 0.33),
                (_PROTEIN, 0.25),
                ("NaCl", 0.018),
                ("Ca3(PO4)2", 0.032),
            ),
            density_g_cm3=1.09,
            nir_reflectance=0.60,
        ),
        # Milk chocolate: sugar, cocoa butter, cocoa solids and milk protein.
        Material.CHOCOLATE: MaterialSpec(
            components=(
                ("C12H22O11", 0.48),
                ("C51H98O6", 0.31),
                ("C6H10O5", 0.14),
                (_PROTEIN, 0.06),
                ("H2O", 0.01),
            ),
            density_g_cm3=1.25,
            nir_reflectance=0.30,
        ),
        # Bar soap: sodium stearate with water and glycerol.
        Material.SOAP: MaterialSpec(
            components=(("C18H35NaO2", 0.80), ("H2O", 0.12), ("C3H8O3", 0.08)), density_g_cm3=1.05, nir_reflectance=0.70
        ),
        Material.PARAFFIN_WAX: MaterialSpec(components=(("C25H52", 1.0),), density_g_cm3=0.90, nir_reflectance=0.70),
        # Honey: fructose and glucose in water, with a trace of potassium.
        Material.HONEY: MaterialSpec(
            components=(("C6H12O6", 0.82), ("H2O", 0.175), ("K", 0.005)), density_g_cm3=1.42, nir_reflectance=0.40
        ),
        # Ammonium nitrate fertiliser (34-0-0 prills with a clay anti-caking coat), as poured: ANFO without its fuel.
        Material.AMMONIUM_NITRATE: MaterialSpec(
            components=(("NH4NO3", 0.98), ("Al2Si2O9H4", 0.02)), density_g_cm3=0.85, nir_reflectance=0.80
        ),
    }
)


def optically_opaque_mask() -> list[bool]:
    """Per-material flag (indexed by Material value): True if the NIR cameras cannot see through it."""
    return [not MATERIAL_SPECS[m].optically_transparent for m in Material]
