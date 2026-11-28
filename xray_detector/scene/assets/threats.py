"""Threat assets: firearms, firearm components, blades, grenades and explosive devices.

Each builder takes a catalogue `variant` (fixes dimensions and materials) and a per-sample `rng`
(configuration such as magazine fill or a folded stock). Local frame: x along the main axis.
Ammunition is modelled as slabs whose thickness is reduced by the packing fraction of round cartridges
(pi/4), which preserves the mean attenuation of a cartridge row: the cases are brass walls around a core of
smokeless powder (each taking its share of the case's volume, the rest air), the bullets lead.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np

from xray_detector.geometry import (
    Solid,
    box,
    cylinder_along,
    cylinder_between,
    ellipsoid,
    filled_shell,
    hollow_box,
    rotation_from_euler,
    tube_between,
)
from xray_detector.physics.materials import MATERIAL_SPECS, Material
from xray_detector.scene.assets.catalog import asset_id, variant_rng
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import AssetTemplate

CARTRIDGE_PACKING_FRACTION: Final = np.pi / 4
TNT_BLOCK_MASSES_KG: Final = (0.113, 0.227, 0.454)
"""Quarter-, half- and one-pound demolition blocks."""
TNT_BLOCK_ASPECT: Final = 2.1
"""Length of a block over the side of its square section."""
CARDBOARD_M: Final = 0.001
DYNAMITE_STICK: Final = (0.0159, 0.203)
"""Radius and length of a 1 1/4 by 8 inch stick."""
DYNAMITE_WRAPPER_M: Final = 0.0006
TAPE_M: Final = (0.0003, 0.025)
"""Thickness and width of a tape band."""
BLAST_MINE_SHARE: Final = 0.5
"""Share of landmine variants that are anti-tank blast mines (the others directional mines)."""
BLAST_MINE_RADIUS_M: Final = (0.150, 0.170)
BLAST_MINE_HEIGHT_M: Final = (0.080, 0.110)
BLAST_MINE_WALL_M: Final = 0.0015
BLAST_MINE_FUZE_M: Final = (0.030, 0.035)
"""Radius and height of the (plastic) fuze on a blast mine's top."""
DIRECTIONAL_MINE_M: Final = (0.216, 0.035, 0.083)
"""Width, depth and height of a directional fragmentation mine's case (M18A1 pattern)."""
DIRECTIONAL_MINE_WALL_M: Final = 0.002
FRAGMENT_LAYER: Final = (0.010, 0.36)
"""Depth of the layer of steel balls in epoxy in front of the charge, and the steel's volume share of it."""
MINE_LEG_M: Final = (0.004, 0.012, 0.060)
PIPE_BOMB_FILLS: Final = {Material.BLACK_POWDER: 0.4, Material.SMOKELESS_POWDER: 0.4, Material.FLASH_POWDER: 0.2}
"""Low explosives pipe bombs are filled with, and their shares."""
POWDER_FILL: Final = (0.3, 0.95)
"""Range of the share of a powder container still filled."""
CONTAINER_GAP_M: Final = 0.005
MAX_CONTAINERS: Final = 3
MINE_SCALE: Final = (0.95, 1.05)
"""Size range of directional mines relative to the M18A1."""
X_AXIS: Final = np.array([1.0, 0.0, 0.0])
Z_AXIS: Final = np.array([0.0, 0.0, 1.0])


def _template(kind: ObjectKind, variant: int, solids: list[Solid]) -> AssetTemplate:
    return AssetTemplate(kind=kind, asset_id=asset_id(kind.value, variant), solids=tuple(solids))


@dataclass(frozen=True)
class CartridgeSpec:
    """A cartridge's make-up: the bullet's share of its length, and the volume shares of brass and powder in
    its case (the rest is air)."""

    bullet_fraction: float
    brass_share: float
    powder_share: float


PISTOL_CARTRIDGE: Final = CartridgeSpec(bullet_fraction=0.35, brass_share=0.32, powder_share=0.27)
"""9 mm Luger: a 4 g brass case holding 0.4 g of powder under a 7.5 g bullet."""
RIFLE_CARTRIDGE: Final = CartridgeSpec(bullet_fraction=0.25, brass_share=0.26, powder_share=0.57)
"""5.56 mm NATO: a 6.2 g brass case nearly full of 1.6 g of ball powder."""


def _cartridge_column(
    center: np.ndarray, size: tuple[float, float, float], rotation: np.ndarray, cartridge: CartridgeSpec
) -> list[Solid]:
    """Stack of cartridges lying along local x: cases (brass around powder) behind, lead bullets in front."""
    length, width, height = size
    effective_width = width * CARTRIDGE_PACKING_FRACTION
    case_length = length * (1.0 - cartridge.bullet_fraction)
    bullet_length = length * cartridge.bullet_fraction
    case_center = center + rotation @ np.array([-0.5 * length + 0.5 * case_length, 0.0, 0.0])
    bullet_center = center + rotation @ np.array([0.5 * length - 0.5 * bullet_length, 0.0, 0.0])
    case_width = effective_width * (cartridge.brass_share + cartridge.powder_share)
    powder_width = effective_width * cartridge.powder_share
    return [
        box(case_center, (case_length, case_width, height), Material.BRASS, rotation),
        box(
            case_center,
            (case_length, powder_width, height),
            Material.SMOKELESS_POWDER,
            rotation,
            displaced=Material.BRASS,
        ),
        box(bullet_center, (bullet_length, effective_width, height), Material.LEAD, rotation),
    ]


def _box_magazine(
    center: np.ndarray,
    size: tuple[float, float, float],
    rotation: np.ndarray,
    fill: float,
    shell: Material = Material.STEEL,
    cartridge: CartridgeSpec = PISTOL_CARTRIDGE,
) -> list[Solid]:
    """Sheet-metal magazine (long axis local z) with a cartridge column filling `fill` of it."""
    depth, width, length = size
    wall = 0.0008
    solids = hollow_box(center, size, wall, shell, rotation)

    if fill > 0.05:
        column_height = (length - 2 * wall - 0.01) * fill
        column_center = center + rotation @ np.array(
            [0.0, 0.0, 0.5 * (length - 2 * wall) - 0.5 * column_height - 0.004]
        )
        solids += _cartridge_column(
            column_center,
            size=(depth - 2 * wall - 0.002, width - 2 * wall - 0.001, column_height),
            rotation=rotation,
            cartridge=cartridge,
        )

    return solids


def build_handgun(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.HANDGUN.value, variant)
    frame_material = Material.STEEL if p.random() < 0.35 else Material.POLYAMIDE
    barrel = p.uniform(0.085, 0.127)
    slide_length = barrel + p.uniform(0.05, 0.07)
    width, height = p.uniform(0.022, 0.030), p.uniform(0.028, 0.034)
    grip_length, grip_depth = p.uniform(0.10, 0.125), p.uniform(0.045, 0.055)
    grip_angle = np.deg2rad(p.uniform(15.0, 22.0))
    solids = hollow_box((0.5 * slide_length, 0.0, 0.0), (slide_length, width, height), 0.0035, Material.STEEL)
    solids += tube_between(
        (slide_length - barrel - 0.004, 0.0, 0.002), (slide_length - 0.004, 0.0, 0.002), 0.0072, 0.0027, Material.STEEL
    )
    frame_z = -0.5 * height - 0.0115
    solids.append(box((0.45 * slide_length, 0.0, frame_z), (0.85 * slide_length, 0.95 * width, 0.022), frame_material))
    solids.append(
        cylinder_along(
            (0.55 * slide_length, 0.0, frame_z + 0.004), X_AXIS, 0.004, 0.06, Material.STEEL, displaced=frame_material
        )
    )
    grip_axis = np.array([-np.sin(grip_angle), 0.0, -np.cos(grip_angle)])
    grip_top = np.array([0.03 + 0.5 * grip_depth, 0.0, frame_z - 0.011 - 0.5 * grip_depth * np.sin(grip_angle)])
    grip_center = grip_top + 0.5 * grip_length * grip_axis
    rotation = rotation_from_euler(pitch=grip_angle)
    solids += hollow_box(grip_center, (grip_depth, width, grip_length), 0.003, frame_material, rotation)
    fill = float(rng.choice([0.0, 0.5, 1.0], p=[0.15, 0.25, 0.60]))
    solids += _box_magazine(
        grip_center, size=(grip_depth - 0.012, width - 0.008, grip_length - 0.012), rotation=rotation, fill=fill
    )
    solids.append(box((0.30 * slide_length + 0.03, 0.0, frame_z - 0.022), (0.05, 0.6 * width, 0.004), frame_material))
    return _template(ObjectKind.HANDGUN, variant, solids=solids)


def build_rifle(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.RIFLE.value, variant)
    stamped_steel = p.random() < 0.5  # AK-type steel receiver + wood, otherwise AR-type alloy + polymer.
    receiver_material = Material.STEEL if stamped_steel else Material.ALUMINIUM
    furniture = Material.WOOD if stamped_steel and p.random() < 0.7 else Material.POLYAMIDE
    barrel = p.uniform(0.37, 0.52)
    receiver = (p.uniform(0.22, 0.26), 0.040, 0.060)
    wall = 0.0012 if stamped_steel else 0.004
    solids = hollow_box((0.0, 0.0, 0.0), receiver, wall, receiver_material)
    solids.append(box((0.01, 0.0, 0.005), (0.12, 0.024, 0.028), Material.STEEL))
    front = 0.5 * receiver[0]
    solids += tube_between((front + 0.001, 0.0, 0.012), (front + barrel, 0.0, 0.012), 0.0105, 0.0077, Material.STEEL)
    guard_length = 0.42 * barrel
    solids += tube_between(
        (front + 0.01, 0.0, 0.012), (front + 0.01 + guard_length, 0.0, 0.012), 0.026, 0.005, furniture
    )
    solids.append(
        cylinder_between((front + 0.02, 0.0, 0.029), (front + guard_length, 0.0, 0.029), 0.0035, Material.STEEL)
    )
    magazine_tilt = np.deg2rad(p.uniform(5.0, 18.0))
    rotation = rotation_from_euler(pitch=-magazine_tilt)
    magazine_center = np.array([0.03, 0.0, -0.5 * receiver[2] - 0.085])
    solids += _box_magazine(
        magazine_center,
        size=(0.06, 0.024, 0.16),
        rotation=rotation,
        fill=float(rng.choice([0.0, 1.0], p=[0.2, 0.8])),
        shell=Material.STEEL if stamped_steel else Material.POLYAMIDE,
        cartridge=RIFLE_CARTRIDGE,
    )
    solids += hollow_box(
        (-0.04, 0.0, -0.5 * receiver[2] - 0.05),
        (0.035, 0.030, 0.095),
        0.003,
        Material.POLYAMIDE,
        rotation_from_euler(pitch=np.deg2rad(20.0)),
    )
    stock_state = rng.choice(["fixed", "folded", "removed"], p=[0.6, 0.25, 0.15])
    stock_size = (0.25, 0.035, 0.10)

    if stock_state == "fixed":
        solids += hollow_box((-0.5 * receiver[0] - 0.126, 0.0, -0.02), stock_size, 0.004, furniture)

    elif stock_state == "folded":
        solids += hollow_box(
            (0.5 * receiver[0] - 0.126 + 0.12, 0.5 * receiver[1] + 0.02, -0.02), stock_size, 0.004, furniture
        )

    return _template(ObjectKind.RIFLE, variant, solids=solids)


def build_knife(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.KNIFE.value, variant)
    blade = (p.uniform(0.09, 0.22), p.uniform(0.022, 0.040), p.uniform(0.002, 0.004))
    handle_material = Material.WOOD if p.random() < 0.4 else Material.POLYAMIDE
    handle = (p.uniform(0.09, 0.13), 0.026, 0.018)
    solids = [
        box((0.5 * blade[0], 0.0, 0.0), blade, Material.STEEL),
        box((-0.5 * handle[0] - 0.004, 0.0, 0.0), handle, handle_material),
        box((-0.002, 0.0, 0.0), (0.004, 0.012, blade[1] + 0.012), Material.STEEL, rotation_from_euler(roll=np.pi / 2)),
    ]
    solids.append(
        cylinder_along(
            (-0.5 * handle[0] - 0.004, 0.0, 0.0),
            X_AXIS,
            0.003,
            0.8 * handle[0],
            Material.STEEL,
            displaced=handle_material,
        )
    )
    return _template(ObjectKind.KNIFE, variant, solids=solids)


def build_grenade(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.GRENADE.value, variant)
    semi = np.array([p.uniform(0.027, 0.032), p.uniform(0.027, 0.032), p.uniform(0.040, 0.050)])
    wall = p.uniform(0.002, 0.004)
    solids = [
        ellipsoid((0, 0, 0), semi, Material.STEEL),
        ellipsoid((0, 0, 0), semi - wall, Material.TNT, displaced=Material.STEEL),
        cylinder_along((0, 0, semi[2] + 0.018), Z_AXIS, 0.009, 0.036, Material.ALUMINIUM),
        box(
            (semi[0] * 0.7, 0.0, semi[2] - 0.01),
            (0.004, 0.015, 0.075),
            Material.STEEL,
            rotation_from_euler(pitch=np.deg2rad(-12.0)),
        ),
    ]
    return _template(ObjectKind.GRENADE, variant, solids=solids)


def build_magazine(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.MAGAZINE.value, variant)
    rifle = p.random() < 0.5
    size = (0.06, 0.024, 0.16) if rifle else (0.035, 0.024, 0.115)
    count = int(rng.integers(1, 4))
    solids: list[Solid] = []

    for i in range(count):
        solids += _box_magazine(
            np.array([0.0, i * (size[1] + 0.004), 0.0]),
            size=size,
            rotation=np.eye(3),
            fill=1.0,
            cartridge=RIFLE_CARTRIDGE if rifle else PISTOL_CARTRIDGE,
        )

    return _template(ObjectKind.MAGAZINE, variant, solids=solids)


def build_ammunition_box(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.AMMUNITION_BOX.value, variant)
    steel_can = p.random() < 0.5

    if steel_can:
        size, wall, shell, rows, cartridge = (0.27, 0.10, 0.18), 0.0015, Material.STEEL, 8, RIFLE_CARTRIDGE

    else:
        size, wall, shell, rows, cartridge = (0.11, 0.07, 0.04), 0.001, Material.PAPER, 5, PISTOL_CARTRIDGE

    solids = hollow_box((0, 0, 0), size, wall, shell)
    row_pitch = (size[1] - 2 * wall) / rows
    fill_height = (size[2] - 2 * wall) * (0.95 if steel_can else 0.9)
    n_full = max(1, int(round(rows * rng.uniform(0.5, 1.0))))

    for r in range(n_full):
        y = -0.5 * size[1] + wall + (r + 0.5) * row_pitch
        solids += _cartridge_column(
            np.array([0.0, y, -0.5 * size[2] + wall + 0.5 * fill_height]),
            size=(size[0] - 2 * wall - 0.004, row_pitch * 0.95, fill_height),
            rotation=np.eye(3),
            cartridge=cartridge,
        )

    return _template(ObjectKind.AMMUNITION_BOX, variant, solids=solids)


# --------------------------------------------------------------------------- explosives


def _initiation_set(anchor: np.ndarray, rng: np.random.Generator, host: Material) -> list[Solid]:
    """Detonator inserted at `anchor` (displacing `host`), lead wires, 9 V battery and timer board."""
    detonator_end = anchor + np.array([0.0, 0.0, 0.040])
    battery_center = anchor + np.array([rng.uniform(0.06, 0.10), 0.0, 0.07])
    timer_center = battery_center + np.array([0.0, 0.045, 0.0])
    solids = [cylinder_between(anchor, detonator_end, 0.0035, Material.ALUMINIUM, displaced=host)]
    solids += [
        cylinder_between(
            detonator_end + np.array([0.0, dy, 0.001]),
            battery_center + np.array([-0.026, dy, 0.0]),
            0.0007,
            Material.COPPER,
        )
        for dy in (-0.003, 0.003)
    ]
    solids += filled_shell(battery_center, (0.048, 0.026, 0.017), 0.0006, Material.STEEL, Material.ELECTRONICS)
    solids.append(box(timer_center, (0.06, 0.04, 0.015), Material.ELECTRONICS))
    return solids


def build_plastic_explosive(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.PLASTIC_EXPLOSIVE.value, variant)
    sheet = p.random() < 0.3
    block = (0.25, 0.15, 0.006) if sheet else (0.279, 0.051, 0.038)
    count = int(rng.integers(1, 4 if sheet else 5))
    solids: list[Solid] = []

    for i in range(count):
        offset = np.array([0.0, 0.0, i * (block[2] + 0.002)]) if sheet else np.array([0.0, i * (block[1] + 0.002), 0.0])
        solids += filled_shell(offset, block, 0.0005, Material.POLYPROPYLENE, Material.PLASTIC_EXPLOSIVE)

    if not sheet:
        top = np.array([0.0, 0.0, 0.5 * block[2] - 0.035])
        solids += _initiation_set(top, rng=rng, host=Material.PLASTIC_EXPLOSIVE)

    return _template(ObjectKind.PLASTIC_EXPLOSIVE, variant, solids=solids)


def build_tnt_block(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """A cast TNT demolition block in its cardboard container (sized for TNT's density)."""
    p = variant_rng(ObjectKind.TNT_BLOCK.value, variant)
    mass = float(p.choice(TNT_BLOCK_MASSES_KG))
    side = (mass / (MATERIAL_SPECS[Material.TNT].density_g_cm3 * 1000.0) / TNT_BLOCK_ASPECT) ** (1.0 / 3.0)
    size = (TNT_BLOCK_ASPECT * side + 2 * CARDBOARD_M, side + 2 * CARDBOARD_M, side + 2 * CARDBOARD_M)
    solids = filled_shell((0.0, 0.0, 0.0), size, CARDBOARD_M, Material.PAPER, Material.TNT)
    return _template(ObjectKind.TNT_BLOCK, variant, solids=solids)


def build_dynamite(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """A bundle of paper-wrapped dynamite sticks held by tape bands, sometimes with an initiation set."""
    p = variant_rng(ObjectKind.DYNAMITE.value, variant)
    radius, length = DYNAMITE_STICK
    rows, columns = (int(n) for n in p.choice([(1, 3), (2, 2), (2, 3), (2, 4)]))
    pitch = 2 * (radius + DYNAMITE_WRAPPER_M)
    solids = []

    for row in range(rows):
        for column in range(columns):
            y, z = (column - 0.5 * (columns - 1)) * pitch, (row - 0.5 * (rows - 1)) * pitch
            solids += tube_between(
                (-0.5 * length, y, z),
                (0.5 * length, y, z),
                radius + DYNAMITE_WRAPPER_M,
                DYNAMITE_WRAPPER_M,
                Material.PAPER,
                fill=Material.DYNAMITE,
            )

    thickness, width = TAPE_M
    outer = (columns * pitch + 2 * thickness, rows * pitch + 2 * thickness)

    for x in (-0.25 * length, 0.25 * length):
        solids += hollow_box((x, 0.0, 0.0), (width, *outer), thickness, Material.POLYPROPYLENE)

    if rng.random() < 0.5:
        top = np.array([0.5 * length - 0.04, 0.0, 0.5 * rows * pitch - radius])
        solids += _initiation_set(top, rng=rng, host=Material.DYNAMITE)

    return _template(ObjectKind.DYNAMITE, variant, solids=solids)


def build_pipe_bomb(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.PIPE_BOMB.value, variant)
    radius, wall = p.uniform(0.021, 0.040), p.uniform(0.0035, 0.005)
    length = p.uniform(0.15, 0.30)
    fill = Material(int(p.choice(list(PIPE_BOMB_FILLS), p=list(PIPE_BOMB_FILLS.values()))))
    half = 0.5 * length
    solids = tube_between((-half, 0, 0), (half, 0, 0), radius, wall, Material.STEEL, fill=fill)

    for sign in (-1.0, 1.0):
        solids.append(cylinder_along((sign * (half + 0.0125), 0, 0), X_AXIS, radius + 0.004, 0.025, Material.STEEL))

    solids += _initiation_set(np.array([half - 0.05, 0.0, radius - wall - 0.042]), rng=rng, host=fill)
    return _template(ObjectKind.PIPE_BOMB, variant, solids=solids)


def build_anfo_charge(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.ANFO_CHARGE.value, variant)
    radius, height = p.uniform(0.13, 0.19), p.uniform(0.32, 0.48)
    wall = 0.002
    fill = rng.uniform(0.75, 0.97)
    inner_h = height - 2 * wall
    fill_h = fill * inner_h
    solids = [
        cylinder_along((0, 0, 0), Z_AXIS, radius, height, Material.POLYPROPYLENE),
        cylinder_along((0, 0, 0), Z_AXIS, radius - wall, inner_h, Material.AIR, displaced=Material.POLYPROPYLENE),
        cylinder_along((0, 0, -0.5 * inner_h + 0.5 * fill_h), Z_AXIS, radius - wall, fill_h, Material.ANFO),
    ]
    booster_top = -0.5 * inner_h + fill_h - 0.01
    solids.append(cylinder_along((0, 0, booster_top - 0.05), Z_AXIS, 0.03, 0.08, Material.TNT, displaced=Material.ANFO))
    solids += _initiation_set(np.array([0.0, 0.0, booster_top - 0.03]), rng=rng, host=Material.TNT)
    return _template(ObjectKind.ANFO_CHARGE, variant, solids=solids)


def build_landmine(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """An anti-tank blast mine (a steel can of TNT with a fuze on top) or a directional fragmentation mine (a
    polymer case of plastic explosive behind a layer of steel balls in epoxy, on folding legs)."""
    p = variant_rng(ObjectKind.LANDMINE.value, variant)
    solids = _blast_mine(p) if p.random() < BLAST_MINE_SHARE else _directional_mine(p.uniform(*MINE_SCALE))
    return _template(ObjectKind.LANDMINE, variant, solids=solids)


def _blast_mine(p: np.random.Generator) -> list[Solid]:
    radius, height = p.uniform(*BLAST_MINE_RADIUS_M), p.uniform(*BLAST_MINE_HEIGHT_M)
    wall = BLAST_MINE_WALL_M
    fuze_radius, fuze_height = BLAST_MINE_FUZE_M
    return [
        cylinder_along((0, 0, 0), Z_AXIS, radius, height, Material.STEEL),
        cylinder_along((0, 0, 0), Z_AXIS, radius - wall, height - 2 * wall, Material.TNT, displaced=Material.STEEL),
        cylinder_along((0, 0, 0.5 * (height + fuze_height)), Z_AXIS, fuze_radius, fuze_height, Material.POLYAMIDE),
    ]


def _directional_mine(scale: float) -> list[Solid]:
    width, depth, height = (scale * d for d in DIRECTIONAL_MINE_M)
    wall = DIRECTIONAL_MINE_WALL_M
    layer, steel_share = FRAGMENT_LAYER
    front = 0.5 * depth - wall - 0.5 * layer
    inner = (width - 2 * wall, layer, height - 2 * wall)
    solids = filled_shell((0, 0, 0), (width, depth, height), wall, Material.POLYPROPYLENE, Material.PLASTIC_EXPLOSIVE)
    solids += [
        box((0, front, 0), inner, Material.POLYAMIDE, displaced=Material.PLASTIC_EXPLOSIVE),
        box((0, front, 0), (inner[0], steel_share * layer, inner[2]), Material.STEEL, displaced=Material.POLYAMIDE),
    ]
    leg_x, leg_y, leg_z = MINE_LEG_M

    for sign in (-1.0, 1.0):
        solids.append(
            box((sign * (0.5 * width - 0.02), 0, -0.5 * (height + leg_z)), (leg_x, leg_y, leg_z), Material.STEEL)
        )

    return solids


@dataclass(frozen=True)
class PowderContainer:
    """A retail container of gunpowder, sized so that its nominal weight fills about nine tenths of it."""

    size_m: tuple[float, float, float]
    wall_m: float
    shell: Material
    powder: Material


POWDER_CONTAINERS: Final = {
    PowderContainer(
        (0.088, 0.058, 0.123), wall_m=0.0015, shell=Material.POLYPROPYLENE, powder=Material.SMOKELESS_POWDER
    ): 0.45,
    PowderContainer(
        (0.153, 0.103, 0.303), wall_m=0.0020, shell=Material.POLYPROPYLENE, powder=Material.SMOKELESS_POWDER
    ): 0.25,
    PowderContainer((0.1006, 0.0406, 0.1206), wall_m=0.0003, shell=Material.STEEL, powder=Material.BLACK_POWDER): 0.30,
}
"""1-lb and 8-lb plastic jugs of smokeless powder, and 1-lb tinplate flasks of black powder, with their shares."""


def build_gunpowder(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """Propellant in its retail containers (smokeless powder in plastic jugs, black powder in tinplate flasks),
    one to three side by side, each filled to its own level."""
    p = variant_rng(ObjectKind.GUNPOWDER.value, variant)
    containers = list(POWDER_CONTAINERS)
    container = containers[int(p.choice(len(containers), p=list(POWDER_CONTAINERS.values())))]
    size = np.array(container.size_m)
    solids: list[Solid] = []

    for i in range(int(p.integers(1, MAX_CONTAINERS + 1))):
        center = np.array([0.0, i * (size[1] + CONTAINER_GAP_M), 0.0])
        solids += _powder_container(center, container=container, fill=float(rng.uniform(*POWDER_FILL)))

    return _template(ObjectKind.GUNPOWDER, variant, solids=solids)


def _powder_container(center: np.ndarray, container: PowderContainer, fill: float) -> list[Solid]:
    """An upright container with its powder settled in the lower `fill` share of it."""
    size = np.array(container.size_m)
    inner = size - 2 * container.wall_m
    height = fill * inner[2]
    return [
        box(center, size, container.shell),
        box(center, inner, Material.AIR, displaced=container.shell),
        box(center + np.array([0.0, 0.0, 0.5 * (height - inner[2])]), (inner[0], inner[1], height), container.powder),
    ]
