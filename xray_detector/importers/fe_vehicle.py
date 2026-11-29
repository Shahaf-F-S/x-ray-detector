"""A finite-element vehicle model converted into a radiographic vehicle asset.

Conversion (once per model, `python -m xray_detector import-models`):
1. Read the keyword deck; keep the parts that represent matter.
2. Frame: the project's vehicle frame (x forward with 0 at the rear-most point, y to the left, z up with 0 at
   the tyres' contact patch); the front is where the engine is, the driver's side where the steering wheel is.
3. Every part becomes a triangle surface (a shell with its thickness, or the closed boundary of its solid
   elements) with an X-ray composition that keeps its mass (`fe_parts`).
4. Seats are found from their foam: cushions are wide and flat, backs tall and thin, each back behind its
   cushion. A seat's H-point, backrest angle, footwell floor and knee room come from the surfaces around it;
   the parts named as seat parts above each front seat's rails move with the seat (track) and those of its
   back turn about the recliner hinge (recline).
5. Free volumes come from a 2 cm occupancy grid: the cabin and cargo spaces connected to the seats, closed
   cavities (doors, sills, roof, bumpers), the space under the front seats and in the footwells.
6. The asset is written as one .npz (surfaces and part table) and one .json (frame, dimensions, seats, zones).
"""

import json
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage

from xray_detector.geometry.mesh import SurfaceKind, TriangleMesh, voxel_surface
from xray_detector.geometry.mesh_queries import PlacedMeshes, points_inside
from xray_detector.geometry.transform import Pose
from xray_detector.geometry.voxels import SurfaceGrid, surface_samples
from xray_detector.importers.fe_parts import (
    BULK_SHELL_THICKNESS_MM,
    DECK_DENSITY_TO_G_CM3,
    DECK_LENGTH_TO_M,
    DECK_MASS_TO_KG,
    MAX_FOAM_DENSITY_G_CM3,
    TYRE_NAMES,
    Composition,
    PartComposition,
    part_surfaces,
    path_weights,
    recognise,
    structural,
)
from xray_detector.importers.lsdyna import KeywordDeck, read_deck
from xray_detector.physics.materials import MATERIAL_SPECS, Material
from xray_detector.scene.labels import ZoneKind

ASSET_FORMAT_VERSION: Final = 1
GRID_M: Final = 0.02
"""Occupancy grid resolution of the free-volume analysis."""
SEAL_VOXELS: Final = 2
"""Gaps up to twice this many voxels (panel joints, vents) are closed before separating inside from outside."""
MIN_CAVITY_M3: Final = 0.002
MIN_FOAM_VOLUME_M3: Final = 0.008
"""Foam parts smaller than this are bolsters, pads and headrests, not seat cushions or backs."""
MIN_SEAT_FOAM_THICKNESS_M: Final = 0.05
"""Foam thinner than this is a sheet (a sandwich floor panel's core, a contact pad), not seat foam: the library's
cushions, backs and headrests are 13-21 cm thick."""
MAX_CUSHION_HEIGHT_M: Final = 1.3
"""Seat cushions lie below this height (headrests and roof padding above it)."""
MAX_ROWS: Final = 3
ROW_NAMES: Final = {1: "front", 2: "rear", 3: "third"}
ROW_SPREAD_M: Final = 0.3
"""Cushions whose centres are this close along the vehicle are one row."""
FLOOR_PROBE_TOP_M: Final = 1.1
"""Floors are found below this height."""
BENCH_PROBE_HEIGHT_M: Final = 0.6
"""The cabin's free width for a lent bench is measured at this height."""
BENCH_GAP_M: Final = 0.08
"""Cushions of a row this close across the vehicle are one (split) bench."""
CUSHION_FLATNESS: Final = 0.8
"""A cushion is less tall than this fraction of its depth; a back is taller than its depth."""
BENCH_WIDTH_M: Final = 1.0
"""Cushions wider than this are benches (two or three places)."""
BENCH_THREE_PLACES_M: Final = 1.2
HIP_ABOVE_CUSHION_M: Final = 0.06
"""H-point above the unloaded cushion surface (hip joint 8 cm above the compressed seat, 2 cm compression)."""
BACKREST_RANGE_RAD: Final = (float(np.deg2rad(15.0)), float(np.deg2rad(32.0)))
"""Fitted backrest angles are kept in the range of seats in use (side bolsters can bias the fit)."""
HIP_FORWARD_OF_BACK_M: Final = 0.13
"""H-point ahead of the backrest surface at hip height."""
HIP_HEIGHT_ABOVE_CUSHION_M: Final = 0.12
"""Height above the cushion at which the backrest surface is measured for the H-point."""
FOOTWELL_REACH_M: Final = 0.55
"""Footwell floor probed this far ahead of the H-point..."""
FOOTWELL_PROBE_M: Final = 0.1
"""...but no further than this ahead of the cushion (a rear footwell ends at the front seats)."""
KNEE_HEIGHT_M: Final = 0.15
"""Knee room probed this far above the H-point."""
SEAT_NAME: Final = "seat"
DOOR_NAME: Final = "door"
FRONT_ROW: Final = 1
PROBE_DEVICE: Final = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TANK_CELL_M: Final = 0.01
TANK_NAMES: Final = ("gastank", "fueltank", "tankfuel", "gastnk", "fueltnk")
TANK_FITTINGS: Final = ("strap", "plate", "housing", "cover", "frame", "bracket", "brkt", "part", "shield")
MIN_TANK_M3: Final = 0.01
TANK_SEAL_STEPS: Final = (2, 3, 4)
"""Two half shells joined at a flange need wider sealing than one shell; wider openings (pump and sender holes,
halves that do not meet) are left to the column fill."""
ENVELOPE_SEAL_STEPS: Final = (2, 3, 4)
"""Gaps closed in the skin of a component with a prescribed mass."""
MIN_ENVELOPE_M3: Final = 1e-4
G_CM3_PER_KG_M3: Final = 1e-3
GROUND_CONTACT_M: Final = 0.05
GLAZING_THICKNESS_M: Final = 0.004
"""Side glass given to a model that has none (tempered door glass is 3.5 to 5 mm)."""
GLAZING_REACH_M: Final = (2.2, 0.1)
"""Openings shorter than this across the view (longer than any window) are bridged; the frame follows the
surface's slope over this height (z): the roof leans in from the door (tumblehome)."""
GLAZING_DEPTH_M: Final = 0.1
"""A side window lets the view this much deeper than the frame around it (doors are nearly flat)."""
REAR_GLAZING_DEPTH_M: Final = 0.3
MIN_WINDOW_M2: Final = 0.02
"""Smaller patches of the view are gaps between parts, not windows."""
"""A rear window lets the view in to the seat backs, deeper than the tailgate's and the lamps' relief."""
GLAZING_INSET_M: Final = 0.01
"""The glass sits this far inside the outer face of its frame."""
GLAZING_MARGIN_M: Final = 0.3
"""Windows reach this far behind the last seat row and ahead of the front seats' knee room."""
"""Road tyres reach the ground (z = 0); a spare tyre does not."""
MIN_BOOT_M3: Final = 0.15
"""An enclosed space behind the last seat row this large is a separate boot."""
REAR_SEAT_AREA_HEIGHT_M: Final = 0.45
BED_FLOOR_FILL: Final = 0.3
"""A grid layer of a pickup bed this full is its floor."""
PICKUP: Final = "pickup"
SEDAN: Final = "sedan"
SEDAN_BOOT_ABOVE_BELT_M: Final = 0.05
"""A sedan's boot ends under the parcel shelf, about at the belt line."""
SEAL_STEPS: Final = (SEAL_VOXELS, 4, 6, 8)
OPEN_TO_GROUND_M: Final = 0.05
BED_WALL_FROM_CENTER: Final = 0.8
"""Bed side walls lie beyond this fraction of the half width."""
BED_WALL_FILL: Final = 0.02
DOOR_DEPTH_M: Final = 0.25
"""Cavities whose centre is within this distance of the body side are door (or sill) cavities."""
BUMPER_REACH_M: Final = 0.45
"""Cavities whose centre is within this distance of either end are bumper cavities."""


class PartRole(Enum):
    """What a part does at runtime: stays with the body, slides with a front seat, or reclines with its back.
    Rear seats stay where they are (their parts are recorded to lend them to models without seats)."""

    BODY = "body"
    SEAT_BASE = "seat_base"
    SEAT_BACK = "seat_back"
    REAR_SEAT = "rear_seat"


class Kit(Enum):
    """Assemblies a complete model lends to models that lack them (structural crash models without interior)."""

    FRONT_LEFT_SEAT = "front_left"
    FRONT_RIGHT_SEAT = "front_right"
    BENCH = "bench"
    COCKPIT = "cockpit"


COCKPIT_NAMES: Final = (
    "dash",
    "steering",
    "ipbeam",
    "radio",
    "display",
    "kneeairbag",
    "passairbag",
    "passagerairbag",
    "glove",
    "airbagbrkt",
    "airbagcavity",
    "emergencybrake",
)
"""Name fragments of the instrument panel, steering column and wheel, radio, airbags and their brackets."""
COCKPIT_REACH_M: Final = 0.85
"""Cockpit parts lie within this distance behind the firewall."""
BENCH_MAX_STRETCH: Final = 1.15
"""A lent bench is widened at most this much to fit a wider cabin."""


@dataclass(frozen=True)
class FittedKit:
    """A donor assembly fitted to a model at a point of the model's own deck frame (mm): a seat's cushion centre
    or the front seats' midpoint for the cockpit; it stands on the model's floor there."""

    kit: Kit
    x_mm: float
    y_mm: float = 0.0
    only: tuple[str, ...] = ()
    """Name fragments of the donor parts lent (the whole kit when empty): a model with its own dashboard borrows
    only the steering column and wheel."""


@dataclass(frozen=True)
class VehicleSource:
    """A downloaded finite-element model and what is known about the vehicle it represents."""

    key: str
    vehicle_type: str
    """Project vehicle type (sedan, hatchback, suv, pickup, van)."""
    deck: str
    """Keyword deck, relative to the external models folder."""
    title: str
    curb_mass_kg: float
    """Test-vehicle mass from the model's documentation (checks the conversion)."""
    provenance: str
    fitted: tuple[FittedKit, ...] = ()
    """Assemblies lent by the donor model; read from the model's own parts (seat bases, seat anchors, rear-seat
    brackets or test instrumentation at the seats)."""
    excluded: tuple[str, ...] = ()
    """Included files of the deck that are not the vehicle (test barriers), as path fragments."""
    label: str = ""
    """Make, model and year as a camera sees the vehicle (default: the title). Variants with the same exterior
    share it: the camera cannot tell them apart."""

    @property
    def recognition_label(self) -> str:
        return self.label or self.title


REAL_VEHICLE_SOURCES: Final = (
    VehicleSource(
        key="toyota_camry_2012",
        vehicle_type="sedan",
        deck="ccsa-camry-2012/2012-toyota-camry-detailed-v5a/camry-detailed-v5a.key",
        title="2012 Toyota Camry",
        curb_mass_kg=1452.0,
        provenance="CCSA, George Mason University (FHWA); detailed model v5a",
    ),
    VehicleSource(
        key="toyota_yaris_2010",
        vehicle_type="sedan",
        deck="ccsa-yaris-2010/2010-toyota-yaris-detailed-v2j/yaris-detailed-v2j.key",
        title="2010 Toyota Yaris",
        curb_mass_kg=1078.0,
        provenance="CCSA, George Mason University (FHWA); detailed model v2j",
    ),
    VehicleSource(
        key="nissan_rogue_2020",
        vehicle_type="suv",
        deck="ccsa-rogue-2020/2020-nissan-rogue-v3/rogue-v3.key",
        title="2020 Nissan Rogue",
        curb_mass_kg=1609.0,
        provenance="CCSA, George Mason University (NHTSA); model v3",
    ),
    VehicleSource(
        key="chevrolet_silverado_2014",
        vehicle_type="pickup",
        deck="ccsa-silverado-2014/2014-chevy-silverado-detailed-v3a/silverado2014-detailed-v3a.key",
        title="2014 Chevrolet Silverado 1500",
        curb_mass_kg=2270.0,
        provenance="CCSA, George Mason University (FHWA); detailed model v3a",
        # Own seat bases (frames without cushions) and rear-seat brackets.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-2290.0, y_mm=456.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-2290.0, y_mm=-456.0),
            FittedKit(Kit.BENCH, x_mm=-3250.0),
        ),
    ),
    VehicleSource(
        key="dodge_caravan_1997",
        vehicle_type="van",
        deck="nhtsa-caravan-1997/Caravan_FEM_2007/Caravan_V07.key",
        title="1997 Dodge Grand Caravan",
        curb_mass_kg=1880.0,
        provenance="NCAC, George Washington University (NHTSA); version 7",
        # Front seat brackets on the floor pan; second and third row on the seat-anchor rail.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-2100.0, y_mm=390.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-2100.0, y_mm=-390.0),
            FittedKit(Kit.BENCH, x_mm=-3000.0),
            FittedKit(Kit.BENCH, x_mm=-3850.0),
            FittedKit(Kit.COCKPIT, x_mm=-2100.0),
        ),
    ),
    VehicleSource(
        key="ford_econoline_1999",
        vehicle_type="van",
        deck="nhtsa-econoline-1999/Econoline_FEM_2007/econoline-0.1e/Econoline.k",
        title="1999 Ford Econoline",
        curb_mass_kg=2540.0,
        provenance="NCAC, George Washington University (NHTSA); version 0.1e",
        # Front seats behind the engine cover; the second row where the test placed its rear-seat sensors.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-2050.0, y_mm=450.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-2050.0, y_mm=-450.0),
            FittedKit(Kit.BENCH, x_mm=-3300.0),
            FittedKit(Kit.COCKPIT, x_mm=-2050.0),
        ),
    ),
    VehicleSource(
        key="honda_accord_2014",
        vehicle_type="sedan",
        deck="nhtsa-accord-2014/01_OBLIQUE/01_LEFT_SIDE_IMPACT/25_50_NHTSA_OBLIQUE_L-ACCORD_Full_model.key",
        title="2014 Honda Accord",
        curb_mass_kg=1460.0,
        provenance="NHTSA oblique-impact model (updated passenger airbag); production curb weight",
        # The front seats are the model's; the rear bench keeps the donor's spacing behind them (same front
        # cushion to axle distance and wheelbase as the donor).
        fitted=(FittedKit(Kit.BENCH, x_mm=3150.0),),
        excluded=("90_BARRIER",),
    ),
    VehicleSource(
        key="ram_1500_2018",
        vehicle_type="pickup",
        deck="ccsa-ram-2018/2018-dodge-ram-detailed-v3a/ram-detailed-v3a.key",
        title="2018 Ram 1500 Quad Cab",
        curb_mass_kg=2337.0,
        provenance="CCSA, George Mason University (FHWA); detailed model v3a",
    ),
    VehicleSource(
        key="ford_explorer_2003",
        vehicle_type="suv",
        deck="nhtsa-explorer-2003/Explorer/Explorer_V4a.key",
        title="2003 Ford Explorer",
        curb_mass_kg=2040.0,
        provenance="NCAC, George Washington University (NHTSA); version 4a, NCAC 2012-W-002",
        # Front seats at the test's seat accelerometers; the bench on the model's own rear-seat frames; the
        # cockpit lends its steering wheel and column to the model's own dashboard.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-2400.0, y_mm=390.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-2400.0, y_mm=-390.0),
            FittedKit(Kit.BENCH, x_mm=-3120.0),
            FittedKit(Kit.COCKPIT, x_mm=-2400.0, only=("steering",)),
        ),
    ),
    VehicleSource(
        key="ford_taurus_2001",
        vehicle_type="sedan",
        deck="nhtsa-taurus-2001/TaurusBL/TaurusD_BL_V4d.key",
        title="2001 Ford Taurus",
        curb_mass_kg=1515.0,
        provenance="NCAC, George Washington University (NHTSA); version 4d, NCAC 2012-W-004; production curb weight",
    ),
    VehicleSource(
        key="ford_f250_2006",
        vehicle_type="pickup",
        deck="nhtsa-f250-2006/F250_ver.1.key",
        title="2006 Ford F-250 Super Duty SuperCab",
        curb_mass_kg=2700.0,
        provenance="NCAC, George Washington University (NHTSA); version 1; production curb weight",
        # Front seats on the floor's seat crossmember. The 0.57 m behind them is too short for the donor's sedan
        # bench: the rear jump seats are left folded (free cabin space).
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-1990.0, y_mm=460.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-1990.0, y_mm=-460.0),
            FittedKit(Kit.COCKPIT, x_mm=-1990.0),
        ),
    ),
    VehicleSource(
        key="dodge_neon_1996",
        vehicle_type="sedan",
        deck="nhtsa-neon-1996/neon-0.7/Neon.k",
        title="1996 Dodge Neon",
        curb_mass_kg=1354.0,
        provenance="NCAC, George Washington University (NHTSA); version 7, NCAP test vehicle mass",
        # Front seats behind the seat reinforcement of the floor, the bench between the rear-seat accelerometers
        # (the deck's centre line is at y = 159 mm).
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=2440.0, y_mm=519.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=2440.0, y_mm=-201.0),
            FittedKit(Kit.BENCH, x_mm=1640.0, y_mm=159.0),
            FittedKit(Kit.COCKPIT, x_mm=2440.0),
        ),
    ),
    VehicleSource(
        key="toyota_rav4_1997",
        vehicle_type="suv",
        deck="nhtsa-rav4-1997/Rav4_V2.key",
        title="1997 Toyota RAV4",
        curb_mass_kg=1230.0,
        provenance="NCAC, George Washington University (NHTSA); version 2; production curb weight",
        # Front seats just behind the driver-seat crossmember, the bench on the floor panel below the back seat.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-1850.0, y_mm=350.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-1850.0, y_mm=-350.0),
            FittedKit(Kit.BENCH, x_mm=-2600.0),
            FittedKit(Kit.COCKPIT, x_mm=-1850.0),
        ),
    ),
    VehicleSource(
        key="toyota_camry_2015",
        vehicle_type="sedan",
        deck="ccsa-camry-2015/2015-toyota-camry-bm-v1/camry-bm-v1.key",
        title="2015 Toyota Camry",
        curb_mass_kg=1452.0,
        provenance="CCSA, George Mason University (NHTSA); detailed baseline model v1",
    ),
    VehicleSource(
        key="chevrolet_silverado_2007",
        vehicle_type="pickup",
        deck="nhtsa-silverado-2007/Silverado/SilveradoD_V3a.key",
        title="2007 Chevrolet Silverado 1500",
        curb_mass_kg=2270.0,
        provenance="NCAC, George Washington University (NHTSA); version 3a",
        # Front seats at the 2014 Silverado's spacing behind the instrument-panel beam, the bench at its spacing
        # ahead of the cab's back wall.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-2250.0, y_mm=456.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-2250.0, y_mm=-456.0),
            FittedKit(Kit.BENCH, x_mm=-3190.0),
            FittedKit(Kit.COCKPIT, x_mm=-2250.0),
        ),
    ),
    VehicleSource(
        key="toyota_venza_2009",
        vehicle_type="suv",
        deck="nhtsa-venza/VenzaBL/Venza_BL_V1c.key",
        title="2009 Toyota Venza",
        curb_mass_kg=1805.0,
        provenance="NCAC, George Washington University (NHTSA); baseline model v1c (mass of the validated model)",
        # Front seats at the donor's distance behind the front axle, the bench ahead of the rear-seat supports.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-2160.0, y_mm=400.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-2160.0, y_mm=-400.0),
            FittedKit(Kit.BENCH, x_mm=-3150.0),
            FittedKit(Kit.COCKPIT, x_mm=-2160.0),
        ),
    ),
    VehicleSource(
        key="toyota_venza_lotus_lo",
        vehicle_type="suv",
        label="2009 Toyota Venza",
        deck="nhtsa-venza-lightweight/VenzaLO/Venza_LO_V1c.key",
        title="Toyota Venza, Lotus low-mass design (low option)",
        curb_mass_kg=1503.0,
        provenance=(
            "Lotus Engineering for CARB (mass reduction for a 2017-2020 model-year programme); model by NCAC, "
            "George Washington University (NHTSA), low option v1c; mass of the FE model (1459 kg + 44 kg added)"
        ),
        # The baseline Venza's deck frame: the same seat and cockpit positions.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-2160.0, y_mm=400.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-2160.0, y_mm=-400.0),
            FittedKit(Kit.BENCH, x_mm=-3150.0),
            FittedKit(Kit.COCKPIT, x_mm=-2160.0),
        ),
    ),
    VehicleSource(
        key="toyota_venza_lotus_ho",
        vehicle_type="suv",
        label="2009 Toyota Venza",
        deck="nhtsa-venza-lightweight/VenzaHO/Lotus_V27_baseline_mod.key",
        title="Toyota Venza, Lotus low-mass design (high option, hybrid)",
        curb_mass_kg=1151.0,
        provenance=(
            "Lotus Engineering for CARB (mass reduction for a 2017-2020 model-year programme); model by NCAC, "
            "George Washington University (NHTSA), high option; mass of the FE model"
        ),
        # Lotus's own frame (front at low x, the driver at negative y): front seats on the model's simplified seat
        # pans, the bench over its rear-seat risers.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=2600.0, y_mm=-421.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=2600.0, y_mm=421.0),
            FittedKit(Kit.BENCH, x_mm=3500.0),
            FittedKit(Kit.COCKPIT, x_mm=2600.0),
        ),
    ),
    VehicleSource(
        key="chevrolet_c1500_1994",
        vehicle_type="pickup",
        deck="ncac-c1500/C1500D-V4f.key",
        title="1994 Chevrolet C-1500 Regular Cab",
        curb_mass_kg=1814.0,
        provenance=(
            "NCAC, George Washington University (FHWA, NHTSA); detailed model v4f of a regular-cab long-box C-1500, "
            "from the NCAC archive (Internet Archive copy); production curb weight"
        ),
    ),
    VehicleSource(
        key="geo_metro_hatchback",
        vehicle_type="hatchback",
        deck="ncac-metro/MetroD-V01.key",
        title="Geo Metro hatchback (1995-2001 generation)",
        label="Geo Metro",
        curb_mass_kg=850.0,
        provenance=(
            "NCAC, George Washington University (FHWA); detailed model v1 (2000), from the NCAC archive (Internet "
            "Archive copy); curb weight of the 1995-2001 three-door hatchback"
        ),
        # A structural model: front seats on the floor's seat mounts, the bench ahead of the rear-seat support.
        fitted=(
            FittedKit(Kit.FRONT_LEFT_SEAT, x_mm=-1940.0, y_mm=334.0),
            FittedKit(Kit.FRONT_RIGHT_SEAT, x_mm=-1940.0, y_mm=-378.0),
            FittedKit(Kit.BENCH, x_mm=-2850.0, y_mm=-10.0),
            FittedKit(Kit.COCKPIT, x_mm=-1940.0),
        ),
    ),
)


@dataclass
class ImportedPart:
    name: str
    kind: SurfaceKind
    thickness_m: float
    composition: PartComposition
    density_g_cm3: float
    vertices: NDArray[np.float32]
    faces: NDArray[np.int32]
    role: PartRole = PartRole.BODY
    seat: str = ""
    """Seat position (front_left / front_right) of a seat part."""

    @property
    def mesh(self) -> TriangleMesh:
        return TriangleMesh(self.vertices, self.faces)

    @property
    def mass_kg(self) -> float:
        mesh = self.mesh
        volume = mesh.area * self.thickness_m if self.kind == SurfaceKind.SHELL else mesh.enclosed_volume
        return volume * self.density_g_cm3 * 1000.0


@dataclass
class SeatGeometry:
    position: str
    row: int
    h_point: list[float]
    floor_z: float
    knee_room_x: float
    backrest_rad: float
    is_driver: bool
    hinge: list[float] = field(default_factory=list)
    """Recliner axis point (front seats); the axis is the vehicle's y axis."""
    cushion_top_z: float = 0.0
    cushion_x: list[float] = field(default_factory=list)
    """Cushion rear and front x."""
    back_rear_x: float = 0.0
    """Rear-most x of the seat's back (the boot or cargo space begins behind the last row's backs)."""
    width_y: list[float] = field(default_factory=list)


@dataclass
class ZoneGeometry:
    name: str
    kind: str
    minimum: list[float]
    maximum: list[float]


@dataclass
class VehicleGeometry:
    """Everything the scene generator needs besides the surfaces."""

    key: str
    vehicle_type: str
    title: str
    provenance: str
    length: float
    width: float
    height: float
    wheelbase: float
    rear_axle_x: float
    ground_clearance: float
    wheel_radius: float
    tire_width: float
    belt_height: float
    hood_height: float
    body_gauge: float
    seats: list[SeatGeometry]
    zones: list[ZoneGeometry]
    mass_kg: float
    mass_by_material_kg: dict[str, float]
    grid_origin: list[float]
    grid_m: float
    ceiling: list[list[float]]
    """Height of the lowest overhead surface above the cabin floor, per grid column (x, y) (NaN outside)."""
    format_version: int = ASSET_FORMAT_VERSION


# --------------------------------------------------------------------------- conversion


@dataclass
class DonorKits:
    """Assemblies of a complete model and the point each one is placed by (cushion centre on the floor; for
    the cockpit, the front seats' midpoint on the floor)."""

    parts: dict[Kit, list[ImportedPart]]
    anchors: dict[Kit, NDArray[np.float64]]


@dataclass
class ImportedVehicle:
    parts: list[ImportedPart]
    geometry: VehicleGeometry
    structure: Occupancy
    tank: Occupancy | None
    """Interior of the fuel tank (filled to each scene's fuel level), None if the model has no closed tank."""


def import_vehicle(source: VehicleSource, external: Path, donor: DonorKits | None = None) -> ImportedVehicle:
    """Convert one model; assemblies it lacks (`source.fitted`) are lent by `donor`."""
    deck = read_deck(external / source.deck, excluded=source.excluded)
    nodes, to_frame = _vehicle_frame(deck)
    parts = _parts(deck, nodes=nodes)
    occupancy = _occupancy(parts)

    if source.fitted and donor is not None:
        parts = _fit_kits(parts, occupancy=occupancy, fitted=source.fitted, donor=donor, to_frame=to_frame)
        occupancy = _occupancy(parts)

    seats = _seats(parts, occupancy=occupancy)
    _assign_seat_roles(parts, seats=seats)

    if seats and not _cabin(occupancy, seats=seats)[1]:  # Crash models often leave out some of the glass.
        parts = parts + _glazing(parts, occupancy=occupancy, seats=seats)
        occupancy = _occupancy(parts)

    geometry = _geometry(source, parts=parts, seats=seats, occupancy=occupancy)
    return ImportedVehicle(parts=parts, geometry=geometry, structure=occupancy, tank=_tank_interior(parts))


def _tank_interior(parts: list[ImportedPart]) -> Occupancy | None:
    """Cells inside the fuel tank's shells: the walls are drawn on a fine grid, gaps up to a few cells (seams, the
    flange between two halves, the filler neck) are sealed, and what the outside cannot reach is the interior;
    when the openings are wider, the interior is what lies between the tank's bottom and top in each column."""
    walls = [p for p in parts if p.kind == SurfaceKind.SHELL and _is_tank(p.name)]

    if not walls:
        return None

    grid = SurfaceGrid.of([p.vertices[p.faces].astype(np.float64) for p in walls], cell_m=TANK_CELL_M)
    interior = grid.sealed(seal_steps=TANK_SEAL_STEPS, min_m3=MIN_TANK_M3)
    interior = grid.between() if interior is None else interior

    if interior.sum() * TANK_CELL_M**3 < MIN_TANK_M3:
        return None

    return Occupancy(solid=interior, origin=grid.origin, cell_m=TANK_CELL_M)


def _is_tank(name: str) -> bool:
    plain = _plain(name)
    return any(f in plain for f in TANK_NAMES) and not any(f in plain for f in TANK_FITTINGS)


def donor_kits(parts: list[ImportedPart], seats: list[SeatGeometry]) -> DonorKits:
    """The seat and cockpit assemblies of a complete model (after `import_vehicle`)."""
    kits = {
        Kit.FRONT_LEFT_SEAT: [p for p in parts if p.seat == "front_left"],
        Kit.FRONT_RIGHT_SEAT: [p for p in parts if p.seat == "front_right"],
        Kit.BENCH: [p for p in parts if p.role == PartRole.REAR_SEAT and p.seat == "rear"],
    }
    front = [s for s in seats if s.row == FRONT_ROW]
    firewall = min((s.knee_room_x for s in front), default=0.0)
    kits[Kit.COCKPIT] = [
        p
        for p in parts
        if p.role == PartRole.BODY
        and any(f in _plain(p.name) for f in COCKPIT_NAMES)
        and firewall - COCKPIT_REACH_M <= p.vertices[:, 0].mean() <= firewall + 0.1
    ]
    anchors = {kit: _kit_anchor(members) for kit, members in kits.items() if members}
    floor = min((s.floor_z for s in front), default=0.0)
    anchors[Kit.COCKPIT] = np.array([np.mean([s.cushion_x for s in front]), 0.0, floor])
    return DonorKits(parts=kits, anchors=anchors)


def _plain(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


def _kit_anchor(parts: list[ImportedPart]) -> NDArray[np.float64]:
    """Cushion centre (x, y) of a seat kit on the floor (its lowest point)."""
    foam = [p for p in parts if p.composition.composition == Composition.FOAM]
    cushion = min(foam, key=lambda p: float(p.vertices[:, 2].mean())) if foam else parts[0]
    center = 0.5 * (cushion.vertices.min(axis=0) + cushion.vertices.max(axis=0))
    lowest = min(float(p.vertices[:, 2].min()) for p in parts)
    return np.array([center[0], center[1], lowest])


def _fit_kits(
    parts: list[ImportedPart],
    occupancy: Occupancy,
    fitted: tuple[FittedKit, ...],
    donor: DonorKits,
    to_frame: Pose,
) -> list[ImportedPart]:
    """The model's parts with the donor's assemblies standing on its floor at the fitted points; the model's
    own seat parts inside a fitted seat (bare frames, cushion shells without foam) give way to the complete donor
    seat, so the floor and the cabin width are measured without them."""
    added: list[ImportedPart] = []
    front_shift = None
    seatless = [p for p in parts if SEAT_NAME not in p.name.lower()]
    floors = occupancy if len(seatless) == len(parts) else _occupancy(seatless)

    for fit in sorted(fitted, key=lambda f: f.kit == Kit.COCKPIT):
        target = to_frame.apply(np.array([fit.x_mm, fit.y_mm, 0.0]) * DECK_LENGTH_TO_M)
        anchor = donor.anchors[fit.kit]

        if fit.kit == Kit.COCKPIT:
            shift = front_shift if front_shift is not None else np.zeros(3)
            stretch = 1.0

        else:
            floor = _floor_under(floors, x=target[0], ys=(target[1] - 0.15, target[1] + 0.15))
            shift = np.array([target[0], target[1], floor]) - anchor
            stretch = _bench_stretch(floors, donor=donor.parts[fit.kit], x=target[0]) if fit.kit == Kit.BENCH else 1.0
            front_shift = shift if fit.kit in (Kit.FRONT_LEFT_SEAT, Kit.FRONT_RIGHT_SEAT) else front_shift

        kit = [
            _moved_part(p, shift=shift, stretch_y=stretch, about_y=anchor[1] + shift[1])
            for p in donor.parts[fit.kit]
            if not fit.only or any(fragment in _plain(p.name) for fragment in fit.only)
        ]
        lower = np.min([p.vertices.min(axis=0) for p in kit], axis=0)
        upper = np.max([p.vertices.max(axis=0) for p in kit], axis=0)
        parts = [p for p in parts if not (SEAT_NAME in p.name.lower() and _inside(p, lower=lower, upper=upper))]
        added += kit

    return parts + added


def _moved_part(part: ImportedPart, shift: NDArray[np.float64], stretch_y: float, about_y: float) -> ImportedPart:
    vertices = part.vertices.astype(np.float64) + shift
    vertices[:, 1] = about_y + (vertices[:, 1] - about_y) * stretch_y
    return replace(part, name=f"fitted:{part.name}", vertices=vertices.astype(np.float32), role=PartRole.BODY, seat="")


def _inside(part: ImportedPart, lower: NDArray[np.float64], upper: NDArray[np.float64]) -> bool:
    center = 0.5 * (part.vertices.min(axis=0) + part.vertices.max(axis=0))
    return bool(np.all(center >= lower) and np.all(center <= upper))


def _floor_under(occupancy: Occupancy, x: float, ys: tuple[float, ...]) -> float:
    """Height of the floor surface under a point (the median of probes across the seat)."""
    found = [_down_to_surface(occupancy, point=(x, y, FLOOR_PROBE_TOP_M)) for y in ys]
    heights = [h for h in found if h is not None]
    return float(np.median(heights)) if heights else 0.3


def _bench_stretch(occupancy: Occupancy, donor: list[ImportedPart], x: float) -> float:
    """Widening of a lent bench to the cabin's free width at its height (never narrower than the donor's)."""
    width = np.ptp(np.concatenate([p.vertices[:, 1] for p in donor]))
    index = occupancy.index(np.array([x, 0.0, BENCH_PROBE_HEIGHT_M]))
    row = occupancy.solid[
        np.clip(index[0], 0, occupancy.solid.shape[0] - 1), :, np.clip(index[2], 0, occupancy.solid.shape[2] - 1)
    ]
    middle = int(np.clip(index[1], 0, len(row) - 1))
    left = np.flatnonzero(row[middle:])
    right = np.flatnonzero(row[: middle + 1][::-1])
    free = ((left[0] if len(left) else 0) + (right[0] if len(right) else 0)) * GRID_M
    return float(np.clip(free / width, 1.0, BENCH_MAX_STRETCH)) if free > 0 else 1.0


def _vehicle_frame(deck: KeywordDeck) -> tuple[NDArray[np.float64], Pose]:
    """Node coordinates [m] in the vehicle frame, and the map from deck metres to that frame."""
    nodes = deck.nodes * DECK_LENGTH_TO_M
    engine = _named_centroid(deck, nodes=nodes, fragments=("engine", "transmission", "radiator"))
    lower, upper = nodes.min(axis=0), nodes.max(axis=0)
    turned = engine is not None and engine[0] < 0.5 * (lower[0] + upper[0])  # Front at -x: turn around.
    rotation = np.diag([-1.0, -1.0, 1.0]) if turned else np.eye(3)
    nodes = nodes @ rotation.T
    tyres = _named_points(deck, nodes=nodes, fragments=TYRE_NAMES)
    reference = tyres if len(tyres) else nodes
    lower = nodes.min(axis=0)
    shift = np.array([lower[0], 0.5 * (reference[:, 1].min() + reference[:, 1].max()), reference[:, 2].min()])
    return nodes - shift, Pose(rotation, -shift)


def _named_rows(deck: KeywordDeck, fragments: tuple[str, ...]) -> NDArray[np.int64]:
    pids = [pid for pid, part in deck.parts.items() if any(f in _plain(part.title) for f in fragments)]
    shell_rows = deck.node_index(deck.shells[np.isin(deck.shells[:, 0], pids), 1:].ravel())
    solid_rows = deck.node_index(deck.solids[np.isin(deck.solids[:, 0], pids), 1:].ravel())
    return np.concatenate([shell_rows, solid_rows])


def _named_points(deck: KeywordDeck, nodes: NDArray[np.float64], fragments: tuple[str, ...]) -> NDArray[np.float64]:
    return nodes[_named_rows(deck, fragments)]


def _named_centroid(
    deck: KeywordDeck, nodes: NDArray[np.float64], fragments: tuple[str, ...]
) -> NDArray[np.float64] | None:
    points = _named_points(deck, nodes=nodes, fragments=fragments)
    return points.mean(axis=0) if len(points) else None


def _parts(deck: KeywordDeck, nodes: NDArray[np.float64]) -> list[ImportedPart]:
    parts = []

    for pid, surface in sorted(part_surfaces(deck).items()):
        card = deck.parts.get(pid)
        material = deck.materials.get(card.material) if card else None

        if card is None or not structural(material) or len(surface.triangles) == 0:
            continue

        used, faces = np.unique(surface.triangles, return_inverse=True)
        vertices, faces = nodes[used].astype(np.float32), faces.reshape(-1, 3).astype(np.int32)
        kind, thickness = surface.kind, surface.thickness_m
        density = material.density * DECK_DENSITY_TO_G_CM3
        filled = _filled(vertices, faces=faces, kind=kind, deck_mass=deck.part_masses.get(pid))

        if filled is not None:
            vertices, faces, density = filled
            kind, thickness = SurfaceKind.CLOSED, 0.0

        bulk = kind == SurfaceKind.CLOSED or thickness >= BULK_SHELL_THICKNESS_MM * DECK_LENGTH_TO_M
        recognised = recognise(card, card=material, bulk=bulk)
        density = min(density, MAX_FOAM_DENSITY_G_CM3) if recognised == Composition.FOAM else density
        parts.append(
            ImportedPart(
                name=f"{pid}:{card.title}",
                kind=kind,
                thickness_m=thickness,
                composition=path_weights(recognised, density_g_cm3=density),
                density_g_cm3=density,
                vertices=vertices,
                faces=faces,
            )
        )

    return parts


def _filled(
    vertices: NDArray[np.float32], faces: NDArray[np.int32], kind: SurfaceKind, deck_mass: float | None
) -> tuple[NDArray[np.float32], NDArray[np.int32], float] | None:
    """A component whose mass is prescribed (`*PART_INERTIA`, drawn by its skin; deck units) as the solid its skin
    encloses: its vertices, faces and the density that spreads the mass over it. None for other parts, and when
    the skin encloses nothing (its mass is then not drawn)."""

    if deck_mass is None:
        return None

    if kind == SurfaceKind.SHELL:
        walls = SurfaceGrid.of([vertices[faces].astype(np.float64)], cell_m=TANK_CELL_M)
        interior = walls.sealed(seal_steps=ENVELOPE_SEAL_STEPS, min_m3=MIN_ENVELOPE_M3)

        if interior is None:
            return None

        vertices, faces = voxel_surface(interior | walls.wall, origin=walls.origin, cell_m=walls.cell_m)

    volume = TriangleMesh(vertices, faces).enclosed_volume
    return vertices, faces, deck_mass * DECK_MASS_TO_KG / volume * G_CM3_PER_KG_M3


# --------------------------------------------------------------------------- occupancy


@dataclass
class Occupancy:
    """Occupied cells of a regular grid (the vehicle's structure, or a tank's interior)."""

    solid: NDArray[np.bool_]
    origin: NDArray[np.float64]
    cell_m: float = GRID_M

    def index(self, points: NDArray[np.float64]) -> NDArray[np.int64]:
        return np.floor((np.asarray(points) - self.origin) / self.cell_m).astype(np.int64)

    def centers(self, index: NDArray[np.int64]) -> NDArray[np.float64]:
        return self.origin + (np.asarray(index) + 0.5) * self.cell_m


def _occupancy(parts: list[ImportedPart]) -> Occupancy:
    lower = np.min([p.vertices.min(axis=0) for p in parts], axis=0) - 2 * GRID_M
    upper = np.max([p.vertices.max(axis=0) for p in parts], axis=0) + 2 * GRID_M
    shape = np.ceil((upper - lower) / GRID_M).astype(int)
    solid = np.zeros(shape, dtype=bool)
    grid = Occupancy(solid=solid, origin=lower)

    for part in parts:
        if part.kind == SurfaceKind.SHELL:
            points = surface_samples(part.vertices[part.faces].astype(np.float64))
            index = grid.index(points)
            solid[index[:, 0], index[:, 1], index[:, 2]] = True
            continue

        lo, hi = grid.index(part.vertices.min(axis=0)), grid.index(part.vertices.max(axis=0)) + 1
        cells = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), axis=-1).reshape(-1, 3)
        inside = points_inside(part.mesh, points=grid.centers(cells))
        solid[cells[inside, 0], cells[inside, 1], cells[inside, 2]] = True
        index = grid.index(surface_samples(part.vertices[part.faces].astype(np.float64)))
        solid[index[:, 0], index[:, 1], index[:, 2]] = True

    return grid


# --------------------------------------------------------------------------- seats


@dataclass
class _Foam:
    index: int
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


def _foams(parts: list[ImportedPart]) -> list[_Foam]:
    foams = []

    for index, part in enumerate(parts):
        if part.composition.composition != Composition.FOAM or part.kind != SurfaceKind.CLOSED:
            continue

        if part.mesh.enclosed_volume < MIN_FOAM_VOLUME_M3:
            continue

        foams.append(
            _Foam(index, lower=part.vertices.min(axis=0).astype(float), upper=part.vertices.max(axis=0).astype(float))
        )

    return foams


def _seats(parts: list[ImportedPart], occupancy: Occupancy) -> list[SeatGeometry]:
    """Seat places from the foam: rows of cushions front to back, each row's adjacent cushions (split benches)
    forming one bench, each place with the back behind it."""
    foams = _foams(parts)
    size = lambda f: f.upper - f.lower  # noqa: E731
    flat = [
        f
        for f in foams
        if MIN_SEAT_FOAM_THICKNESS_M <= size(f)[2] < CUSHION_FLATNESS * size(f)[0] and f.upper[2] < MAX_CUSHION_HEIGHT_M
    ]
    backs = [f for f in foams if size(f)[2] >= size(f)[0]]
    flat = [f for f in flat if _back_of(f, backs=backs) is not None]  # Carpet underlay and bumper foam are flat too.
    flat.sort(key=lambda f: -0.5 * (f.lower[0] + f.upper[0]))
    seats = []

    for row, members in enumerate(_rows(flat)[:MAX_ROWS], start=1):
        places = [
            (y, cushion) for bench in _benches(members) for y, cushion in _bench_places(bench, front=row == FRONT_ROW)
        ]
        places.sort(key=lambda place: -place[0])  # +y is the left side

        sides = _sides(len(places)) if len(places) > 1 else ("left" if places[0][0] > 0 else "right",)

        for (y, cushion), side in zip(places, sides):
            seat = _seat_at(
                cushion, back=_back_of(cushion, backs=backs), y=y, row=row, parts=parts, occupancy=occupancy
            )
            seats.append(
                replace(seat, position=f"{ROW_NAMES[row]}_{side}", is_driver=row == FRONT_ROW and side == "left")
            )

    return seats


def _rows(cushions: list[_Foam]) -> list[list[_Foam]]:
    """Cushions grouped by their centre along the vehicle (sorted front to back)."""
    rows: list[list[_Foam]] = []

    for cushion in cushions:
        center = 0.5 * (cushion.lower[0] + cushion.upper[0])

        if rows and abs(center - 0.5 * (rows[-1][0].lower[0] + rows[-1][0].upper[0])) < ROW_SPREAD_M:
            rows[-1].append(cushion)

        else:
            rows.append([cushion])

    return rows


def _benches(row: list[_Foam]) -> list[list[_Foam]]:
    """Cushions of one row that touch across the vehicle form one bench (a 60/40 split bench is one bench)."""
    row = sorted(row, key=lambda f: f.lower[1])
    benches = [[row[0]]]

    for cushion in row[1:]:
        if cushion.lower[1] - max(f.upper[1] for f in benches[-1]) < BENCH_GAP_M:
            benches[-1].append(cushion)

        else:
            benches.append([cushion])

    return benches


def _bench_places(bench: list[_Foam], front: bool) -> list[tuple[float, _Foam]]:
    """(y, cushion under it) of each place on a bench: one place on a single seat, two or three on a wide bench
    (never a centre place in the front row)."""
    low, high = min(f.lower[1] for f in bench), max(f.upper[1] for f in bench)
    width = high - low

    if width <= BENCH_WIDTH_M:
        count = 1

    else:
        count = 3 if width > BENCH_THREE_PLACES_M and not front else 2

    ys = low + width * (np.arange(count) + 0.5) / count
    return [(float(y), min(bench, key=lambda f: abs(0.5 * (f.lower[1] + f.upper[1]) - y))) for y in ys]


def _sides(count: int) -> tuple[str, ...]:
    """Names of `count` places sorted from the left (+y) to the right."""
    return {1: ("left",), 2: ("left", "right"), 3: ("left", "center", "right")}.get(count, ("left", "center", "right"))


def _back_of(cushion: _Foam, backs: list[_Foam]) -> _Foam | None:
    """The back behind a cushion that overlaps it most across the vehicle."""
    candidates = []

    for back in backs:
        overlap = min(back.upper[1], cushion.upper[1]) - max(back.lower[1], cushion.lower[1])
        behind = back.lower[0] < cushion.lower[0] + 0.2 and back.upper[0] > cushion.lower[0] - 0.3

        if overlap > 0.2 * (cushion.upper[1] - cushion.lower[1]) and behind:
            candidates.append((overlap, back))

    return max(candidates, key=lambda c: c[0])[1] if candidates else None


def _seat_at(
    cushion: _Foam, back: _Foam | None, y: float, row: int, parts: list[ImportedPart], occupancy: Occupancy
) -> SeatGeometry:
    """One seat place: H-point, backrest angle, hinge, footwell floor and knee room (named by the caller)."""
    cushion_part, back_part = parts[cushion.index], parts[back.index] if back else None
    probe_x = cushion.lower[0] + 0.35 * (cushion.upper[0] - cushion.lower[0])
    top = _surface_along(cushion_part, origin=(probe_x, y, cushion.upper[2] + 0.5), direction=(0.0, 0.0, -1.0))
    top_z = float(top) if top is not None else float(cushion.upper[2])
    hip_z = top_z + HIP_ABOVE_CUSHION_M

    if back_part is not None:
        front = _surface_along(
            back_part,
            origin=(cushion.upper[0] + 0.5, y, top_z + HIP_HEIGHT_ABOVE_CUSHION_M),
            direction=(-1.0, 0.0, 0.0),
        )
        back_x = front if front is not None else float(back.upper[0])
        angle = _backrest_angle(back_part, y=y, low_z=top_z + 0.1, high_z=float(back.upper[2]) - 0.08)
        hinge = [float(back.lower[0] + 0.03), y, float(top_z - 0.02)]

    else:
        back_x, angle, hinge = float(cushion.lower[0]), np.deg2rad(24.0), []

    h_point = np.array([back_x + HIP_FORWARD_OF_BACK_M, y, hip_z])
    probe_x = min(h_point[0] + FOOTWELL_REACH_M, float(cushion.upper[0]) + FOOTWELL_PROBE_M)
    floor_z = _down_to_surface(occupancy, point=(probe_x, y, hip_z)) or float(cushion.lower[2] - 0.2)
    knee_x = _forward_to_surface(occupancy, point=(h_point[0] + 0.2, y, hip_z + KNEE_HEIGHT_M)) or float(
        h_point[0] + 0.8
    )
    return SeatGeometry(
        position="",
        row=row,
        h_point=h_point.round(4).tolist(),
        floor_z=round(float(floor_z), 4),
        knee_room_x=round(float(knee_x), 4),
        backrest_rad=round(float(angle), 4),
        is_driver=False,
        hinge=[round(v, 4) for v in hinge],
        cushion_top_z=round(top_z, 4),
        cushion_x=[round(float(cushion.lower[0]), 4), round(float(cushion.upper[0]), 4)],
        back_rear_x=round(float(back.lower[0]) if back else float(cushion.lower[0]), 4),
        width_y=[round(float(cushion.lower[1]), 4), round(float(cushion.upper[1]), 4)],
    )


def _surface_along(
    part: ImportedPart, origin: tuple[float, float, float], direction: tuple[float, float, float]
) -> float | None:
    """Coordinate (along the direction's axis) of the first crossing of a ray with one part."""
    mesh = part.mesh
    placed = PlacedMeshes(
        [mesh],
        rotations=np.eye(3)[None],
        translations=np.zeros((1, 3)),
        lower=mesh.bounds.minimum[None],
        upper=mesh.bounds.maximum[None],
        device=PROBE_DEVICE,
    )
    o = torch.tensor([origin], dtype=torch.float32, device=PROBE_DEVICE)
    d = torch.tensor([direction], dtype=torch.float32, device=PROBE_DEVICE)
    crossings = placed.crossings(o, directions=d, first_ray=0)

    if crossings.distance.numel() == 0:
        return None

    t = float(crossings.distance.min())
    axis = int(np.argmax(np.abs(direction)))
    return origin[axis] + direction[axis] * t


def _backrest_angle(back: ImportedPart, y: float, low_z: float, high_z: float) -> float:
    """Recline from vertical of the backrest's front surface, fitted between two heights."""
    heights = np.linspace(low_z, high_z, 7)
    fronts = [
        _surface_along(back, origin=(float(back.vertices[:, 0].max()) + 0.5, y, z), direction=(-1.0, 0.0, 0.0))
        for z in heights
    ]
    valid = [(z, x) for z, x in zip(heights, fronts) if x is not None]

    if len(valid) < 3:
        return float(np.deg2rad(24.0))

    z, x = np.array(valid).T
    slope = np.polyfit(z, x, 1)[0]  # dx/dz < 0: the back leans rearwards going up
    return float(np.clip(np.arctan(-slope), *BACKREST_RANGE_RAD))


def _down_to_surface(occupancy: Occupancy, point: tuple[float, float, float]) -> float | None:
    index = occupancy.index(np.array(point))

    if np.any(index < 0) or np.any(index >= occupancy.solid.shape):
        return None

    column = occupancy.solid[index[0], index[1], : index[2] + 1]
    hits = np.flatnonzero(column)
    return float(occupancy.origin[2] + (hits[-1] + 1) * GRID_M) if len(hits) else None


def _forward_to_surface(occupancy: Occupancy, point: tuple[float, float, float]) -> float | None:
    index = occupancy.index(np.array(point))

    if np.any(index < 0) or np.any(index >= occupancy.solid.shape):
        return None

    row = occupancy.solid[index[0] :, index[1], index[2]]
    hits = np.flatnonzero(row)
    return float(occupancy.origin[0] + (index[0] + hits[0]) * GRID_M) if len(hits) else None


def _assign_seat_roles(parts: list[ImportedPart], seats: list[SeatGeometry]) -> None:
    """Front seat parts (named as seat parts, or the seat's own foam) slide with the seat; those of its back
    (above the hinge, behind the cushion's middle) also recline."""

    for seat in seats:
        if seat.row != FRONT_ROW or not seat.hinge:
            continue

        y_low, y_high = sorted(seat.width_y)
        x_low, x_high = seat.cushion_x[0] - 0.35, seat.cushion_x[1] + 0.1
        hinge_z = seat.hinge[2]

        for part in parts:
            lower, upper = part.vertices.min(axis=0), part.vertices.max(axis=0)
            center = 0.5 * (lower + upper)

            if not _is_seat_part(part) or part.role != PartRole.BODY:
                continue

            if not (
                y_low - 0.05 <= center[1] <= y_high + 0.05
                and x_low <= center[0] <= x_high
                and lower[2] > seat.floor_z - 0.05
            ):
                continue

            if upper[2] - lower[2] > 1.2 or upper[1] - lower[1] > 0.9:
                continue

            reclines = center[2] > hinge_z + 0.08 and center[0] < 0.5 * (seat.cushion_x[0] + seat.cushion_x[1])
            part.role = PartRole.SEAT_BACK if reclines else PartRole.SEAT_BASE
            part.seat = seat.position

    _assign_rear_seats(parts, seats=[s for s in seats if s.row == FRONT_ROW + 1])


def _is_seat_part(part: ImportedPart) -> bool:
    """Named as a seat part, or foam (cushions, backs, bolsters, headrests), but not a door's armrest foam nor a
    foam sheet (a sandwich floor panel's core)."""
    name = part.name.lower()

    if DOOR_NAME in name:
        return False

    if SEAT_NAME in name:
        return True

    thinnest = float(np.ptp(part.vertices, axis=0).min())
    return part.composition.composition == Composition.FOAM and thinnest >= MIN_SEAT_FOAM_THICKNESS_M


def _assign_rear_seats(parts: list[ImportedPart], seats: list[SeatGeometry]) -> None:
    """Parts of the second-row seats, recorded to lend the bench."""

    if not seats:
        return

    x_low = min(s.back_rear_x for s in seats) - 0.1
    x_high = max(s.cushion_x[1] for s in seats) + 0.1
    y_low = min(min(s.width_y) for s in seats) - 0.1
    y_high = max(max(s.width_y) for s in seats) + 0.1
    floor = min(s.floor_z for s in seats)

    for part in parts:
        center = 0.5 * (part.vertices.min(axis=0) + part.vertices.max(axis=0))

        if (
            _is_seat_part(part)
            and part.role == PartRole.BODY
            and x_low <= center[0] <= x_high
            and y_low <= center[1] <= y_high
        ):
            if center[2] > floor - 0.05 and np.ptp(part.vertices[:, 0]) < 1.0:
                part.role = PartRole.REAR_SEAT
                part.seat = "rear"


# --------------------------------------------------------------------------- free volumes and dimensions


@dataclass
class _Body:
    """Overall dimensions used to name cavities."""

    length: float
    half_width: float
    belt_height: float
    axle_x: tuple[float, float]
    ground_clearance: float = 0.0
    """Underside of the body between the axles: the space under a seat ends there (a structural model's floor may
    leave the space under it open to the road)."""


def _free_volumes(occupancy: Occupancy, seats: list[SeatGeometry], body: _Body) -> tuple[NDArray[np.int32], int, int]:
    """Enclosed free regions of the sealed vehicle (exterior removed), the cabin's label and, for a separate
    boot, its label (0 when the cargo space is part of the cabin)."""
    labels, cabin = _cabin(occupancy, seats=seats)
    last_row_x = min((s.cushion_x[0] for s in seats), default=body.axle_x[0])
    sizes = np.bincount(labels.ravel())
    sums = np.bincount(
        labels.ravel(), weights=np.broadcast_to(np.arange(labels.shape[0])[:, None, None], labels.shape).ravel()
    )
    boot = 0

    for label in np.argsort(-sizes):
        if label in (0, cabin) or sizes[label] * GRID_M**3 < MIN_BOOT_M3:
            continue

        if occupancy.origin[0] + (sums[label] / sizes[label] + 0.5) * GRID_M < last_row_x:
            boot = int(label)
            break

    return labels, int(cabin), boot


def _cabin(occupancy: Occupancy, seats: list[SeatGeometry]) -> tuple[NDArray[np.int32], int]:
    """Enclosed free regions (narrowest seal that encloses the space above the seats) and the cabin's label, 0
    when no seal encloses it."""

    for seal in SEAL_STEPS:  # Structural models with open apertures need wider sealing to enclose the cabin.
        labels = _enclosed(occupancy, seal=seal)
        above_seats = [occupancy.index(np.array(s.h_point) + np.array([0.0, 0.0, 0.25])) for s in seats]
        found = [int(labels[tuple(np.clip(i, 0, np.array(labels.shape) - 1))]) for i in above_seats]
        cabin = max(set(found) - {0}, key=found.count, default=0)

        if cabin or not seats:
            return labels, int(cabin)

    return labels, 0


@dataclass(frozen=True)
class _GlazingView:
    """A direction a model is looked at from: the axis looked along (0: x, 1: y) and the side of the grid the eye
    is on (+1 beyond its upper face, -1 below its lower face)."""

    name: str
    axis: int
    side: int
    depth_m: float
    """A window lets the view this much deeper than the frame around it."""


GLAZING_VIEWS: Final = (
    _GlazingView("side_window_left", axis=1, side=1, depth_m=GLAZING_DEPTH_M),
    _GlazingView("side_window_right", axis=1, side=-1, depth_m=GLAZING_DEPTH_M),
    _GlazingView("rear_window", axis=0, side=-1, depth_m=REAR_GLAZING_DEPTH_M),
)


def _glazing(parts: list[ImportedPart], occupancy: Occupancy, seats: list[SeatGeometry]) -> list[ImportedPart]:
    """Windows for a model without some of its glass (crash models often leave out the door glass or the rear
    window). Seen from a side or from behind, an open window is a dent in the outer surface, deeper than the door
    skin, the pillars and the roof edge that frame it (the view reaches the seats or the far side). The dents above
    the lower edge of the model's own glazing (the windscreen's base) with structure above them, and for the side
    windows between the last row's backs and the front seats' knee room, are closed by glass leaning from the frame
    below (a door, the tailgate) to the frame above (the roof)."""
    cell = occupancy.cell_m
    front = [s for s in seats if s.row == FRONT_ROW] or seats
    x_range = (
        min(s.back_rear_x for s in seats) - GLAZING_MARGIN_M,
        max(s.knee_room_x for s in front) + GLAZING_MARGIN_M,
    )
    glass = [p for p in parts if p.composition.composition == Composition.GLASS]
    z_low = min(float(p.vertices[:, 2].min()) for p in glass) if glass else min(s.h_point[2] for s in seats)
    reach = tuple(int(np.ceil(r / cell)) for r in GLAZING_REACH_M)
    density = MATERIAL_SPECS[Material.GLASS].density_g_cm3
    panes = []

    for view in GLAZING_VIEWS:
        across = 1 - view.axis
        ordered = np.moveaxis(occupancy.solid, view.axis, 1)  # (across, looked along, z)
        from_outside = ordered[:, ::-1, :] if view.side > 0 else ordered  # Index 0 is the outer face.
        seen = from_outside.any(axis=1)
        depth = np.where(seen, from_outside.argmax(axis=1), ordered.shape[1]).astype(float) * cell
        positions = occupancy.origin[across] + (np.arange(ordered.shape[0]) + 0.5) * cell
        heights = occupancy.origin[2] + (np.arange(ordered.shape[2]) + 0.5) * cell
        inside = (positions > x_range[0]) & (positions < x_range[1]) if across == 0 else np.ones_like(positions, bool)
        band = inside[:, None] & (heights[None, :] > z_low - GLAZING_INSET_M)
        frame = ndimage.grey_opening(depth, size=reach)  # The outer surface with the openings bridged.
        dent = band & ndimage.binary_fill_holes(seen) & (depth - frame > view.depth_m)
        window = _framed(ndimage.binary_fill_holes(dent), seen=seen)
        labels, _ = ndimage.label(window)
        sizes = np.bincount(labels.ravel()) * cell**2
        window &= sizes[labels] >= MIN_WINDOW_M2

        if not window.any():
            continue

        outer = occupancy.origin[view.axis] + (ordered.shape[1] * cell if view.side > 0 else 0.0)
        level = outer - view.side * (_bridged(depth, window=window) + GLAZING_INSET_M)
        vertices, faces = _pane(window, level=level, origin=occupancy.origin, cell_m=cell, axis=view.axis)
        panes.append(
            ImportedPart(
                name=f"glazing:{view.name}",
                kind=SurfaceKind.SHELL,
                thickness_m=GLAZING_THICKNESS_M,
                composition=path_weights(Composition.GLASS, density_g_cm3=density),
                density_g_cm3=density,
                vertices=vertices,
                faces=faces,
            )
        )

    return panes


def _framed(window: NDArray[np.bool_], seen: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The vertical runs of window cells that have structure right above them (a window ends at the roof rail, not
    in the open above the roof)."""
    framed = window.copy()
    height = window.shape[1]

    for i in np.flatnonzero(window.any(axis=1)):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], window[i].astype(int), [0]])))

        for start, end in zip(edges[::2], edges[1::2], strict=True):
            if end >= height or not seen[i, end]:
                framed[i, start:end] = False

    return framed


def _bridged(depth: NDArray[np.float64], window: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Side-view depth with each vertical run of window cells interpolated between the frame cells just below and
    just above it."""
    bridged = depth.copy()

    for i in np.flatnonzero(window.any(axis=1)):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], window[i].astype(int), [0]])))

        for start, end in zip(edges[::2], edges[1::2], strict=True):
            below = depth[i, start - 1] if start > 0 else depth[i, min(end, depth.shape[1] - 1)]
            above = depth[i, end] if end < depth.shape[1] else below
            bridged[i, start:end] = np.linspace(below, above, end - start + 2)[1:-1]

    return bridged


def _pane(
    window: NDArray[np.bool_], level: NDArray[np.float64], origin: NDArray[np.float64], cell_m: float, axis: int
) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """A continuous sheet over the cells of a view's mask (across, z): two triangles per cell, the corners shared
    and placed at the mean `level` (the coordinate along the view's `axis`) of the cells around them."""
    padded = np.pad(window, 1)
    weights = padded[:-1, :-1].astype(float) + padded[1:, :-1] + padded[:-1, 1:] + padded[1:, 1:]
    levels = np.pad(np.where(window, level, 0.0), 1)
    corner = (levels[:-1, :-1] + levels[1:, :-1] + levels[:-1, 1:] + levels[1:, 1:]) / np.maximum(weights, 1.0)
    used = weights > 0
    number = np.full(used.shape, -1)
    number[used] = np.arange(used.sum())
    i, k = np.nonzero(used)
    vertices = np.zeros((len(i), 3))
    vertices[:, axis] = corner[used]
    vertices[:, 1 - axis] = origin[1 - axis] + i * cell_m
    vertices[:, 2] = origin[2] + k * cell_m
    ci, ck = np.nonzero(window)
    a, b, c, d = number[ci, ck], number[ci + 1, ck], number[ci + 1, ck + 1], number[ci, ck + 1]
    faces = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    return vertices.astype(np.float32), faces.astype(np.int32)


def _enclosed(occupancy: Occupancy, seal: int) -> NDArray[np.int32]:
    """Labelled free regions after closing gaps of up to 2 x `seal` cells; regions reaching the grid's border
    (the outside) are 0."""
    structure = ndimage.generate_binary_structure(3, 1)
    sealed = ndimage.binary_dilation(occupancy.solid, structure=structure, iterations=seal)
    labels, _ = ndimage.label(~sealed, structure=structure)
    faces = (labels[[0, -1]], labels[:, [0, -1]], labels[:, :, [0, -1]])
    labels[np.isin(labels, np.unique(np.concatenate([f.ravel() for f in faces])))] = 0
    return labels


def _geometry(
    source: VehicleSource, parts: list[ImportedPart], seats: list[SeatGeometry], occupancy: Occupancy
) -> VehicleGeometry:
    vertices = np.concatenate([p.vertices for p in parts])
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    tyres = [
        p for p in parts if p.composition.composition == Composition.TYRE and p.vertices[:, 2].min() < GROUND_CONTACT_M
    ]
    tyre_points = np.concatenate([p.vertices for p in tyres]) if tyres else vertices
    axle_x = _axles(tyres)
    sides = vertices[(vertices[:, 2] > 0.45) & (vertices[:, 2] < 0.9)]
    width = float(2 * np.percentile(np.abs(sides[:, 1]), 99.5)) if len(sides) else float(np.ptp(vertices[:, 1]))
    side_glass = [
        p.vertices[:, 2].min()
        for p in parts
        if p.composition.composition == Composition.GLASS and abs(p.vertices[:, 1].mean()) > 0.3 * width
    ]
    belt = float(np.min(side_glass)) if side_glass else float(0.68 * upper[2])
    middle = (vertices[:, 0] > axle_x[0] + 0.4) & (vertices[:, 0] < axle_x[1] - 0.4) & (np.abs(vertices[:, 1]) < 0.5)
    clearance = float(np.percentile(vertices[middle, 2], 0.5)) if middle.any() else 0.15
    body = _Body(
        length=float(upper[0]), half_width=0.5 * width, belt_height=belt, axle_x=axle_x, ground_clearance=clearance
    )
    front = vertices[vertices[:, 0] > upper[0] - 0.15]
    steel = [p for p in parts if p.kind == SurfaceKind.SHELL and p.composition.material == Material.STEEL]
    masses: dict[str, float] = {}

    for part in parts:
        key = part.composition.composition.value
        masses[key] = masses.get(key, 0.0) + part.mass_kg

    labels, cabin, boot = _free_volumes(occupancy, seats=seats, body=body)
    zones = _zones(
        occupancy, labels=labels, cabin=cabin, boot=boot, seats=seats, vehicle_type=source.vehicle_type, body=body
    )
    return VehicleGeometry(
        key=source.key,
        vehicle_type=source.vehicle_type,
        title=source.title,
        provenance=source.provenance,
        length=float(upper[0] - lower[0]),
        width=width,
        height=float(upper[2]),
        wheelbase=float(axle_x[1] - axle_x[0]),
        rear_axle_x=float(axle_x[0]),
        ground_clearance=clearance,
        wheel_radius=float(0.5 * np.ptp(tyre_points[:, 2])) if tyres else 0.32,
        tire_width=float(np.median([np.ptp(p.vertices[:, 1]) for p in tyres])) if tyres else 0.21,
        belt_height=belt,
        hood_height=float(front[:, 2].max()) if len(front) else float(0.55 * upper[2]),
        body_gauge=_area_weighted_median([p.thickness_m for p in steel], weights=[p.mesh.area for p in steel]),
        seats=seats,
        zones=zones,
        mass_kg=float(sum(masses.values())),
        mass_by_material_kg={k: round(v, 1) for k, v in sorted(masses.items(), key=lambda kv: -kv[1])},
        grid_origin=occupancy.origin.round(5).tolist(),
        grid_m=GRID_M,
        ceiling=_ceiling(occupancy, labels=labels, cabin=cabin),
    )


def _area_weighted_median(values: list[float], weights: list[float]) -> float:
    """Median sheet gauge by area (the large outer panels decide, not the many small brackets)."""

    if not values:
        return 0.0008

    order = np.argsort(values)
    cumulative = np.cumsum(np.asarray(weights)[order])
    return float(np.asarray(values)[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def _axles(tyres: list[ImportedPart]) -> tuple[float, float]:
    """(rear, front) axle x from the tyres' centres."""

    if not tyres:
        return 0.9, 3.6

    centers = np.array([0.5 * (p.vertices[:, 0].min() + p.vertices[:, 0].max()) for p in tyres])
    areas = np.array([p.mesh.area for p in tyres])
    order = np.argsort(centers)
    gaps = np.diff(centers[order])
    split = int(np.argmax(gaps)) + 1  # The largest gap along the vehicle separates the axles.
    rear, front = order[:split], order[split:]
    weighted = lambda rows: float(np.average(centers[rows], weights=areas[rows]))  # noqa: E731
    return weighted(rear), weighted(front)


def _box_of(occupancy: Occupancy, mask: NDArray[np.bool_]) -> tuple[list[float], list[float]] | None:
    index = np.argwhere(mask)

    if len(index) == 0:
        return None

    lower = occupancy.origin + index.min(axis=0) * GRID_M
    upper = occupancy.origin + (index.max(axis=0) + 1) * GRID_M
    return lower.round(4).tolist(), upper.round(4).tolist()


def _append(
    zones: list[ZoneGeometry], occupancy: Occupancy, mask: NDArray[np.bool_], name: str, kind: ZoneKind
) -> None:
    box = _box_of(occupancy, mask)

    if box is not None and np.prod(np.subtract(box[1], box[0])) > MIN_CAVITY_M3:
        zones.append(ZoneGeometry(name=name, kind=kind.value, minimum=box[0], maximum=box[1]))


@dataclass
class _Axes:
    """Cell-centre coordinates of the occupancy grid along x, y and z."""

    x: NDArray[np.float64]
    y: NDArray[np.float64]
    z: NDArray[np.float64]

    @classmethod
    def of(cls, occupancy: Occupancy) -> _Axes:
        shape = occupancy.solid.shape
        return cls(*[occupancy.origin[i] + (np.arange(shape[i]) + 0.5) * GRID_M for i in range(3)])

    def box(self, x: tuple[float, float], y: tuple[float, float], z: tuple[float, float]) -> NDArray[np.bool_]:
        inside_x = (self.x >= x[0]) & (self.x <= x[1])
        inside_y = (self.y >= y[0]) & (self.y <= y[1])
        inside_z = (self.z >= z[0]) & (self.z <= z[1])
        return inside_x[:, None, None] & inside_y[None, :, None] & inside_z[None, None, :]


def _zones(
    occupancy: Occupancy,
    labels: NDArray[np.int32],
    cabin: int,
    boot: int,
    seats: list[SeatGeometry],
    vehicle_type: str,
    body: _Body,
) -> list[ZoneGeometry]:
    zones: list[ZoneGeometry] = []
    axes = _Axes.of(occupancy)
    inside_cabin = labels == cabin
    free = ~occupancy.solid
    last_row = max((s.row for s in seats), default=FRONT_ROW)
    behind_x = min((s.back_rear_x for s in seats if s.row == last_row), default=body.axle_x[0] + 0.5)
    everywhere = (-np.inf, np.inf)

    if vehicle_type == PICKUP:
        floor = _bed_floor(occupancy, axes=axes, x_range=(body.axle_x[0] - 0.3, behind_x - 0.4))
        rail = _bed_rail(occupancy, axes=axes, x_range=(body.axle_x[0] - 0.3, behind_x - 0.4), body=body)
        bed_y = (-0.8 * body.half_width, 0.8 * body.half_width)
        bed = free & axes.box(x=(-np.inf, behind_x - 0.25), y=bed_y, z=(floor, rail))
        _append(zones, occupancy, mask=bed, name="bed", kind=ZoneKind.CARGO_AREA)

    elif boot:
        _append(zones, occupancy, mask=labels == boot, name="boot", kind=ZoneKind.CARGO_AREA)

    elif cabin:
        roof = body.belt_height + SEDAN_BOOT_ABOVE_BELT_M if vehicle_type == SEDAN else np.inf
        cargo = inside_cabin & axes.box(x=(-np.inf, behind_x - 0.05), y=everywhere, z=(-np.inf, roof))
        _append(zones, occupancy, mask=cargo, name="cargo", kind=ZoneKind.CARGO_AREA)

    for seat in seats:
        y_range = (seat.h_point[1] - 0.25, seat.h_point[1] + 0.25)
        front = seat.cushion_x[1]
        below_cushion = seat.cushion_top_z - 0.08

        below_seat = axes.box(x=tuple(seat.cushion_x), y=y_range, z=(body.ground_clearance, below_cushion))

        if seat.row == FRONT_ROW:
            under = inside_cabin & below_seat
            _append(zones, occupancy, mask=under, name=f"under_{seat.position}", kind=ZoneKind.UNDER_FRONT_SEAT)

        else:
            under = free & (labels > 0) & below_seat
            _append(zones, occupancy, mask=under, name=f"under_{seat.position}", kind=ZoneKind.UNDER_REAR_SEAT)

        reach = (front, front + FOOTWELL_REACH_M)
        footwell = inside_cabin & axes.box(x=reach, y=y_range, z=(-np.inf, seat.cushion_top_z - 0.05))
        _append(zones, occupancy, mask=footwell, name=f"footwell_{seat.position}", kind=ZoneKind.FOOTWELL)

    for row in sorted({s.row for s in seats if s.row > FRONT_ROW}):
        members = [s for s in seats if s.row == row]
        top = min(s.cushion_top_z for s in members)
        y_range = (min(min(s.width_y) for s in members), max(max(s.width_y) for s in members))
        x_range = (min(s.cushion_x[0] for s in members), max(s.cushion_x[1] for s in members))
        area = inside_cabin & axes.box(x=x_range, y=y_range, z=(top, top + REAR_SEAT_AREA_HEIGHT_M))
        _append(zones, occupancy, mask=area, name=f"seat_area_row{row}", kind=ZoneKind.REAR_SEAT_AREA)

    bay_box = axes.box(x=(body.axle_x[1] - 0.35, np.inf), y=(-0.6, 0.6), z=(0.35, body.belt_height))
    bay = free & (labels == 0) & bay_box
    _append(zones, occupancy, mask=bay & _below_structure(occupancy), name="engine_bay", kind=ZoneKind.ENGINE_BAY)
    sizes = np.bincount(labels.ravel())

    for label in np.flatnonzero(sizes * GRID_M**3 >= MIN_CAVITY_M3):
        if label in (0, cabin, boot):
            continue

        box = _box_of(occupancy, labels == label)

        if box[0][2] < OPEN_TO_GROUND_M:  # A pocket under the body, open to the road.
            continue

        kind = _cavity_kind(np.array(box[0]), upper=np.array(box[1]), body=body, seats=seats)
        zones.append(ZoneGeometry(name=f"{kind.value}_{label}", kind=kind.value, minimum=box[0], maximum=box[1]))

    return zones


def _below_structure(occupancy: Occupancy) -> NDArray[np.bool_]:
    """Free cells with structure somewhere above them (under the hood, not in open air)."""
    covered = np.flip(np.logical_or.accumulate(np.flip(occupancy.solid, axis=2), axis=2), axis=2)
    return covered & ~occupancy.solid


def _bed_floor(occupancy: Occupancy, axes: _Axes, x_range: tuple[float, float]) -> float:
    """Height of the top of a pickup bed's floor: the highest densely filled layer near the centre line."""
    region = occupancy.solid[(axes.x >= x_range[0]) & (axes.x <= x_range[1])][:, np.abs(axes.y) < 0.4]
    filled = region.mean(axis=(0, 1))
    floors = np.flatnonzero(filled > BED_FLOOR_FILL)
    return float(axes.z[floors[-1]] + 0.5 * GRID_M) if len(floors) else 0.8


def _bed_rail(occupancy: Occupancy, axes: _Axes, x_range: tuple[float, float], body: _Body) -> float:
    """Height of a pickup bed's side walls: the top of the structure along the bed's sides."""
    sides = np.abs(axes.y) > BED_WALL_FROM_CENTER * body.half_width
    region = occupancy.solid[(axes.x >= x_range[0]) & (axes.x <= x_range[1])][:, sides]
    layers = np.flatnonzero(region.mean(axis=(0, 1)) > BED_WALL_FILL)
    return float(axes.z[layers[-1]] + 0.5 * GRID_M) if len(layers) else body.belt_height


def _cavity_kind(
    lower: NDArray[np.float64], upper: NDArray[np.float64], body: _Body, seats: list[SeatGeometry]
) -> ZoneKind:
    """Name a closed cavity by where it is: roof, ends (bumpers), sides (doors, sills), under a seat, below the
    boot floor (spare wheel well), or else under the windscreen (dashboard)."""
    center = 0.5 * (lower + upper)

    if lower[2] > body.belt_height + 0.15:
        return ZoneKind.ROOF_LINER

    for seat in seats:
        if seat.cushion_x[0] <= center[0] <= seat.cushion_x[1] and upper[2] <= seat.cushion_top_z:
            return ZoneKind.UNDER_FRONT_SEAT if seat.row == FRONT_ROW else ZoneKind.UNDER_REAR_SEAT

    if center[0] < BUMPER_REACH_M or center[0] > body.length - BUMPER_REACH_M:
        return ZoneKind.BUMPER

    if abs(center[1]) > body.half_width - DOOR_DEPTH_M:
        return ZoneKind.DOOR_CAVITY

    if center[0] < body.axle_x[0] + 0.3 and upper[2] < body.belt_height - 0.3:
        return ZoneKind.SPARE_WHEEL_WELL

    return ZoneKind.DASHBOARD


def _ceiling(occupancy: Occupancy, labels: NDArray[np.int32], cabin: int) -> list[list[float]]:
    """Per (x, y) grid column of the cabin, the height of the first structure above the cabin space."""
    inside = labels == cabin
    top = inside.shape[2] - 1 - np.argmax(np.flip(inside, axis=2), axis=2)
    heights = np.where(inside.any(axis=2), occupancy.origin[2] + (top + 1) * GRID_M, np.nan)
    return np.round(heights, 3).tolist()


# --------------------------------------------------------------------------- storage


def write_asset(vehicle: ImportedVehicle, folder: Path) -> Path:
    """`<key>.npz` (surfaces, part table, structure and tank grids) and `<key>.json` (geometry) in `folder`."""
    parts, geometry = vehicle.parts, vehicle.geometry
    folder.mkdir(parents=True, exist_ok=True)
    grids = {"structure": vehicle.structure} | ({"tank": vehicle.tank} if vehicle.tank is not None else {})
    packed = {
        f"{name}_{field_name}": value
        for name, grid in grids.items()
        for field_name, value in (
            ("origin", grid.origin),
            ("cell", np.float64(grid.cell_m)),
            ("shape", np.array(grid.solid.shape)),
            ("bits", np.packbits(grid.solid.ravel())),
        )
    }
    vertex_starts = np.cumsum([0] + [len(p.vertices) for p in parts])
    face_starts = np.cumsum([0] + [len(p.faces) for p in parts])
    weights = np.zeros((len(parts), len(Material)), dtype=np.float32)

    for row, part in enumerate(parts):
        for material, weight in part.composition.weights:
            weights[row, material] += weight

    np.savez_compressed(
        folder / f"{geometry.key}.npz",
        vertices=np.concatenate([p.vertices for p in parts]),
        faces=np.concatenate([p.faces for p in parts]),
        vertex_starts=vertex_starts,
        face_starts=face_starts,
        kind=np.array([int(p.kind) for p in parts], dtype=np.int8),
        thickness=np.array([p.thickness_m for p in parts], dtype=np.float32),
        material=np.array([int(p.composition.material) for p in parts], dtype=np.int16),
        weights=weights,
        **packed,
    )
    table = [
        {"name": p.name, "composition": p.composition.composition.value, "role": p.role.value, "seat": p.seat}
        for p in parts
    ]
    (folder / f"{geometry.key}.json").write_text(
        json.dumps({"geometry": asdict(geometry), "parts": table}), encoding="utf-8"
    )
    return folder / f"{geometry.key}.json"
