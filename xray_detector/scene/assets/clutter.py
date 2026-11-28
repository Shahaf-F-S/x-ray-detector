"""Benign cargo and confusers: luggage, tools, electronics, food, liquids, bulk organics.

Confusers matter for a low false-alarm rate: tools and power drills resemble firearms in shape and
density, electronics with batteries and wires resemble IED components, grain sacks and bundled
clothing resemble a human body's organic mass. Containers expose a free interior volume in which
the randomizer may conceal a threat.

Explosive look-alikes carry an explosive's material signature: organic goods whose effective atomic number (about
7) and packed density lie among the explosives' and propellants' (sugar and flour in packs and sacks, cheese,
chocolate, soap, candles, honey, ammonium nitrate fertiliser). Without them a detector could learn that any dense
organic block is an explosive.
"""

from typing import Final

import numpy as np

from xray_detector.geometry import (
    AABB,
    Solid,
    box,
    cylinder_along,
    filled_shell,
    hollow_box,
    rotation_from_euler,
    tube_between,
)
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import asset_id, variant_rng
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import AssetTemplate

X_AXIS = np.array([1.0, 0.0, 0.0])
Y_AXIS = np.array([0.0, 1.0, 0.0])
Z_AXIS = np.array([0.0, 0.0, 1.0])
PACKING_MARGIN = 0.004
"""Clearance [m] between items packed inside a container."""
SACK_SHARE: Final = 0.25
"""Share of sugar, flour and fertiliser variants that are one large sack (the others smaller packs)."""
SUGAR_PACK_M: Final = (0.155, 0.095, 0.085)
"""A 1 kg pack of granulated sugar."""
SUGAR_SACK_M: Final = (0.62, 0.40, 0.14)
"""A 25 kg woven sack of sugar."""
FLOUR_PACK_M: Final = (0.16, 0.10, 0.11)
FLOUR_SACK_M: Final = (0.75, 0.45, 0.13)
"""A 25 kg paper sack of flour."""
FERTILIZER_BAG_M: Final = (0.35, 0.22, 0.08)
"""A 5 kg bag of ammonium nitrate prills."""
FERTILIZER_SACK_M: Final = (0.62, 0.42, 0.12)
"""A 25 kg woven sack."""
PACK_WALL_M: Final = 0.0005
SACK_WALL_M: Final = 0.0008
MAX_PACKS: Final = (3, 2, 2)
"""Most packs along x, y and z."""
CHEESE_WHEEL_RADIUS_M: Final = (0.15, 0.20)
CHEESE_WHEEL_HEIGHT_M: Final = (0.08, 0.12)
CHEESE_WAX_M: Final = 0.002
CHEESE_BLOCK_M: Final = (0.30, 0.10, 0.10)
"""A 3 kg vacuum-packed block."""
FILM_M: Final = 0.0002
CARTON_M: Final = (0.28, 0.18, 0.10)
"""A carton of chocolate bars or soap bars."""
CARTON_WALL_M: Final = 0.001
BAR_PACKING: Final = 0.85
"""Volume share of a carton its bars fill."""
CANDLE_M: Final = (0.035, 0.15)
"""Radius and height of a pillar candle."""
JAR_M: Final = (0.038, 0.11, 0.003)
"""Radius, height and glass wall of a 500 g honey jar."""
JAR_FILL: Final = 0.9
MAX_ROWS: Final = (4, 3)
"""Most candles or jars along x and y in their carton."""


def _template(
    kind: ObjectKind, variant: int, solids: list[Solid], interior: AABB | None = None, host: Material = Material.AIR
) -> AssetTemplate:
    return AssetTemplate(
        kind=kind, asset_id=asset_id(kind.value, variant), solids=tuple(solids), interior=interior, interior_host=host
    )


def _bottle(
    center: np.ndarray,
    radius: float,
    height: float,
    shell: Material,
    liquid: Material,
    wall: float,
    fill: float = 0.95,
    host: Material = Material.AIR,
) -> list[Solid]:
    """Upright bottle / can with its liquid filling the lower `fill` fraction."""
    inner_h = height - 2 * wall
    liquid_h = fill * inner_h
    return [
        cylinder_along(center, Z_AXIS, radius, height, shell, displaced=host),
        cylinder_along(center, Z_AXIS, radius - wall, inner_h, Material.AIR, displaced=shell),
        cylinder_along(center - np.array([0, 0, 0.5 * (inner_h - liquid_h)]), Z_AXIS, radius - wall, liquid_h, liquid),
    ]


def _laptop(center: np.ndarray, host: Material) -> list[Solid]:
    size = np.array([0.32, 0.22, 0.018])
    return [
        box(center, size, Material.ALUMINIUM, displaced=host),
        box(center, size - 0.003, Material.AIR, displaced=Material.ALUMINIUM),
        box(center + np.array([0.0, -0.06, 0.0]), (0.26, 0.07, 0.008), Material.LI_ION_CELL),
        box(center + np.array([0.0, 0.05, 0.0]), (0.24, 0.08, 0.004), Material.ELECTRONICS),
    ]


def build_suitcase(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """Hard-shell suitcase lying flat, packed with clothing; half of it holds benign items."""
    p = variant_rng(ObjectKind.SUITCASE.value, variant)
    size = np.array([p.uniform(0.55, 0.80), p.uniform(0.38, 0.52), p.uniform(0.20, 0.30)])
    wall = 0.003
    solids = filled_shell((0, 0, 0), size, wall, Material.POLYPROPYLENE, Material.FABRIC)
    inner = 0.5 * size - wall - PACKING_MARGIN

    for sign in (-1.0, 1.0):  # Telescopic handle tubes along the bottom wall.
        handle = tube_between(
            (-inner[0], sign * 0.25 * size[1], -inner[2] + 0.008),
            (inner[0], sign * 0.25 * size[1], -inner[2] + 0.008),
            0.008,
            0.001,
            Material.ALUMINIUM,
        )
        solids += [handle[0].with_displaced(Material.FABRIC), handle[1]]
        solids.append(
            cylinder_along(
                (-0.5 * size[0] - 0.026, sign * 0.4 * size[1], -0.5 * size[2] + 0.026),
                Y_AXIS,
                0.025,
                0.02,
                Material.RUBBER,
            )
        )

    # Benign contents in the rear half (x < 0), each displacing the clothing.
    bottom = -inner[2] + 0.02

    if rng.random() < 0.5:
        solids += [
            box((-0.5 * inner[0], 0.0, bottom + 0.05), (0.26, 0.10, 0.10), Material.RUBBER, displaced=Material.FABRIC)
        ]

    if rng.random() < 0.5:
        solids += _bottle(
            np.array([-0.75 * inner[0], 0.6 * inner[1], bottom + 0.07]),
            radius=0.03,
            height=0.14,
            shell=Material.POLYPROPYLENE,
            liquid=Material.WATER,
            wall=0.0015,
            host=Material.FABRIC,
        )

    if rng.random() < 0.3:
        solids.append(
            box(
                (-0.5 * inner[0], -0.5 * inner[1], bottom + 0.02),
                (0.20, 0.13, 0.03),
                Material.PAPER,
                displaced=Material.FABRIC,
            )
        )

    interior = AABB(np.array([0.02, -inner[1], -inner[2] + 0.02]), inner.copy())
    return _template(ObjectKind.SUITCASE, variant, solids=solids, interior=interior, host=Material.FABRIC)


def build_backpack(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.BACKPACK.value, variant)
    size = np.array([p.uniform(0.40, 0.50), p.uniform(0.28, 0.34), p.uniform(0.15, 0.22)])
    solids = hollow_box((0, 0, 0), size, 0.003, Material.FABRIC)
    inner = 0.5 * size - 0.003 - PACKING_MARGIN
    laptop_present = rng.random() < 0.5

    if laptop_present:  # Laptop sleeve lying on the bottom.
        solids += _laptop(np.array([0.0, 0.0, -inner[2] + 0.010]), Material.AIR)

    solids += _bottle(
        np.array([inner[0] - 0.04, inner[1] - 0.04, 0.0]),
        radius=0.035,
        height=min(0.2, 2 * inner[2]),
        shell=Material.POLYPROPYLENE,
        liquid=Material.WATER,
        wall=0.001,
        fill=float(rng.uniform(0.2, 0.95)),
    )
    floor = -inner[2] + (0.024 if laptop_present else 0.0)
    interior = AABB(np.array([-inner[0], -inner[1], floor]), np.array([inner[0] - 0.08, inner[1], inner[2]]))
    return _template(ObjectKind.BACKPACK, variant, solids=solids, interior=interior)


def build_toolbox(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.TOOLBOX.value, variant)
    size = np.array([p.uniform(0.40, 0.55), p.uniform(0.18, 0.24), p.uniform(0.17, 0.24)])
    shell = Material.STEEL if p.random() < 0.6 else Material.POLYPROPYLENE
    solids = hollow_box((0, 0, 0), size, 0.0008 if shell == Material.STEEL else 0.004, shell)
    floor = -0.5 * size[2] + 0.006
    y = -0.5 * size[1] + 0.02

    while y < 0.5 * size[1] - 0.03:  # Tools laid side by side across the width.
        kind = rng.choice(["wrench", "hammer", "screwdriver", "pliers"])

        if kind == "wrench":
            solids.append(box((0.0, y, floor + 0.003), (0.20, 0.025, 0.006), Material.STEEL))
            y += 0.032

        elif kind == "hammer":
            solids += [
                box(
                    (0.12, y + 0.012, floor + 0.015),
                    (0.03, 0.10, 0.03),
                    Material.STEEL,
                    rotation_from_euler(yaw=np.pi / 2),
                ),
                box((-0.05, y + 0.012, floor + 0.012), (0.24, 0.03, 0.022), Material.WOOD),
            ]
            y += 0.075

        elif kind == "screwdriver":
            solids += [
                cylinder_along((0.05, y, floor + 0.012), X_AXIS, 0.003, 0.12, Material.STEEL),
                cylinder_along((-0.06, y, floor + 0.012), X_AXIS, 0.012, 0.10, Material.POLYPROPYLENE),
            ]
            y += 0.03

        else:
            solids.append(box((0.0, y + 0.01, floor + 0.006), (0.18, 0.04, 0.012), Material.STEEL))
            y += 0.05

    return _template(ObjectKind.TOOLBOX, variant, solids=solids)


def build_car_jack(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.CAR_JACK.value, variant)
    length = p.uniform(0.30, 0.38)
    solids = [
        box((0, 0, 0.005), (length, 0.10, 0.01), Material.STEEL),
        box((0, 0, 0.13), (0.12, 0.06, 0.015), Material.STEEL),
        cylinder_along((0, 0, 0.068), X_AXIS, 0.006, length * 1.1, Material.STEEL),
    ]

    for sx in (-1.0, 1.0):
        for sz, z in ((1.0, 0.038), (-1.0, 0.098)):
            solids.append(
                box(
                    (sx * 0.07, 0.0, z),
                    (0.14, 0.04, 0.004),
                    Material.STEEL,
                    rotation_from_euler(pitch=-sx * sz * np.deg2rad(25.0)),
                )
            )

    return _template(ObjectKind.CAR_JACK, variant, solids=solids)


def build_water_pack(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.WATER_PACK.value, variant)
    radius, height = (0.045, 0.30) if p.random() < 0.6 else (0.035, 0.22)
    solids: list[Solid] = []

    for i in range(3):
        for j in range(2):
            center = np.array([i * (2 * radius + 0.002), j * (2 * radius + 0.002), 0.5 * height])
            solids += _bottle(
                center, radius=radius, height=height, shell=Material.POLYPROPYLENE, liquid=Material.WATER, wall=0.0004
            )

    return _template(ObjectKind.WATER_PACK, variant, solids=solids)


def build_groceries(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.GROCERIES.value, variant)
    size = np.array([p.uniform(0.28, 0.36), p.uniform(0.16, 0.22), p.uniform(0.26, 0.34)])
    solids = hollow_box((0, 0, 0), size, 0.001, Material.PAPER)
    floor = -0.5 * size[2] + 0.002
    slots = [(-0.25, -0.2), (0.25, -0.2), (-0.25, 0.25), (0.25, 0.25)]

    for fx, fy in slots:
        center = np.array([fx * size[0], fy * size[1], floor])
        item = rng.choice(["can", "box", "bottle"])

        if item == "can":
            solids += _bottle(
                center + np.array([0, 0, 0.06]),
                radius=0.037,
                height=0.115,
                shell=Material.STEEL,
                liquid=Material.FOOD,
                wall=0.0003,
            )

        elif item == "box":
            solids.append(box(center + np.array([0, 0, 0.09]), (0.12, 0.06, 0.18), Material.FOOD))

        else:
            solids += _bottle(
                center + np.array([0, 0, 0.13]),
                radius=0.035,
                height=0.25,
                shell=Material.GLASS,
                liquid=Material.WATER,
                wall=0.003,
            )

    return _template(ObjectKind.GROCERIES, variant, solids=solids)


def build_child_seat(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.CHILD_SEAT.value, variant)
    size = np.array([0.45, p.uniform(0.42, 0.47), p.uniform(0.55, 0.66)])
    solids = hollow_box((0, 0, 0), size, 0.004, Material.POLYPROPYLENE)
    solids.append(box((0.04, 0.0, -0.05), size - np.array([0.20, 0.10, 0.25]), Material.POLYURETHANE_FOAM))

    for sign in (-1.0, 1.0):
        solids += tube_between(
            (-0.20, sign * 0.15, -0.30 + 0.02), (0.18, sign * 0.15, -0.30 + 0.02), 0.008, 0.002, Material.STEEL
        )

    return _template(ObjectKind.CHILD_SEAT, variant, solids=solids)


def build_gas_cylinder(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.GAS_CYLINDER.value, variant)
    radius, height = p.uniform(0.11, 0.15), p.uniform(0.32, 0.50)
    solids = _bottle(
        np.array([0.0, 0.0, 0.5 * height]),
        radius=radius,
        height=height,
        shell=Material.STEEL,
        liquid=Material.PROPANE,
        wall=0.0025,
        fill=float(rng.uniform(0.1, 0.85)),
    )
    solids.append(cylinder_along((0.0, 0.0, height + 0.03), Z_AXIS, 0.015, 0.06, Material.BRASS))
    return _template(ObjectKind.GAS_CYLINDER, variant, solids=solids)


def build_grain_sack(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.GRAIN_SACK.value, variant)
    size = (p.uniform(0.55, 0.75), p.uniform(0.38, 0.48), p.uniform(0.12, 0.18))
    return _template(
        ObjectKind.GRAIN_SACK,
        variant,
        solids=filled_shell((0, 0, 0), size, 0.001, Material.POLYPROPYLENE, Material.FOOD),
    )


def build_books(variant: int, rng: np.random.Generator) -> AssetTemplate:
    solids: list[Solid] = []
    z = 0.0

    for _ in range(int(rng.integers(2, 8))):
        size = (rng.uniform(0.18, 0.30), rng.uniform(0.13, 0.22), rng.uniform(0.01, 0.05))
        solids.append(box((0.0, 0.0, z + 0.5 * size[2]), size, Material.PAPER))
        z += size[2] + 0.001

    return _template(ObjectKind.BOOKS, variant, solids=solids)


def build_blanket(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """Folded blanket; the randomizer spreads a thin one over concealed persons."""
    p = variant_rng(ObjectKind.BLANKET.value, variant)
    size = (p.uniform(0.40, 0.55), p.uniform(0.30, 0.45), p.uniform(0.05, 0.10))
    return _template(ObjectKind.BLANKET, variant, solids=[box((0, 0, 0), size, Material.FABRIC)])


def spread_blanket(width_x: float, width_y: float, thickness: float = 0.015) -> AssetTemplate:
    """A blanket laid flat to cover an area (used to conceal a person)."""
    return AssetTemplate(
        kind=ObjectKind.BLANKET,
        asset_id="blanket/spread",
        solids=(box((0, 0, 0), (width_x, width_y, thickness), Material.FABRIC),),
    )


def build_subwoofer(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.SUBWOOFER.value, variant)
    size = np.array([p.uniform(0.50, 0.70), p.uniform(0.30, 0.40), p.uniform(0.30, 0.40)])
    solids = hollow_box((0, 0, 0), size, 0.018, Material.WOOD)
    magnet_center = np.array([0.0, 0.0, 0.5 * size[2] - 0.018 - 0.03])
    solids += [
        cylinder_along(magnet_center, Z_AXIS, 0.06, 0.05, Material.STEEL),
        cylinder_along(magnet_center + np.array([0, 0, 0.04]), Z_AXIS, 0.13, 0.002, Material.POLYPROPYLENE),
    ]
    amp_center = np.array([0.5 * size[0] + 0.155, 0.0, -0.5 * size[2] + 0.025])
    solids += filled_shell(amp_center, (0.30, 0.20, 0.05), 0.002, Material.ALUMINIUM, Material.ELECTRONICS)
    return _template(ObjectKind.SUBWOOFER, variant, solids=solids)


def build_power_drill(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """Cordless drill: firearm-like silhouette with a motor, chuck and Li-ion pack."""
    p = variant_rng(ObjectKind.POWER_DRILL.value, variant)
    body = (p.uniform(0.16, 0.21), 0.06, 0.07)
    solids = hollow_box((0, 0, 0), body, 0.003, Material.POLYPROPYLENE)
    solids += [
        cylinder_along((0.01, 0, 0), X_AXIS, 0.02, 0.07, Material.COPPER),
        cylinder_along((0.5 * body[0] + 0.025, 0, 0), X_AXIS, 0.02, 0.05, Material.STEEL),
    ]
    grip_rotation = rotation_from_euler(pitch=np.deg2rad(15.0))
    solids += hollow_box((-0.02, 0, -0.10), (0.05, 0.045, 0.12), 0.003, Material.POLYPROPYLENE, grip_rotation)
    solids += filled_shell((-0.04, 0, -0.185), (0.11, 0.075, 0.05), 0.002, Material.POLYPROPYLENE, Material.LI_ION_CELL)
    return _template(ObjectKind.POWER_DRILL, variant, solids=solids)


def _pack_grid(
    size: np.ndarray, counts: tuple[int, int, int], contents: Material, wrapper: Material, wall: float
) -> list[Solid]:
    """Packs of `contents` in `wrapper` (filled shells of `size`) on a grid of `counts` along x, y and z, centred."""
    solids: list[Solid] = []
    pitch = np.asarray(size) + PACKING_MARGIN

    for index in np.ndindex(*counts):
        center = (np.array(index) - 0.5 * (np.array(counts) - 1)) * pitch
        solids += filled_shell(center, size, wall, wrapper, contents)

    return solids


def _bulk_goods(
    kind: ObjectKind, variant: int, contents: Material, pack: tuple, sack: tuple, sack_wrapper: Material
) -> AssetTemplate:
    """One large sack of a bulk good, or a few smaller packs of it."""
    p = variant_rng(kind.value, variant)

    if p.random() < SACK_SHARE:
        solids = filled_shell((0, 0, 0), sack, SACK_WALL_M, sack_wrapper, contents)

    else:
        counts = tuple(int(p.integers(1, n + 1)) for n in MAX_PACKS)
        solids = _pack_grid(np.array(pack), counts=counts, contents=contents, wrapper=Material.PAPER, wall=PACK_WALL_M)

    return _template(kind, variant, solids=solids)


def build_sugar(variant: int, rng: np.random.Generator) -> AssetTemplate:
    return _bulk_goods(
        ObjectKind.SUGAR,
        variant=variant,
        contents=Material.SUGAR,
        pack=SUGAR_PACK_M,
        sack=SUGAR_SACK_M,
        sack_wrapper=Material.POLYPROPYLENE,
    )


def build_flour(variant: int, rng: np.random.Generator) -> AssetTemplate:
    return _bulk_goods(
        ObjectKind.FLOUR,
        variant=variant,
        contents=Material.FLOUR,
        pack=FLOUR_PACK_M,
        sack=FLOUR_SACK_M,
        sack_wrapper=Material.PAPER,
    )


def build_fertilizer(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """Ammonium nitrate fertiliser: ANFO's main ingredient without its fuel oil or a detonator."""
    return _bulk_goods(
        ObjectKind.FERTILIZER,
        variant=variant,
        contents=Material.AMMONIUM_NITRATE,
        pack=FERTILIZER_BAG_M,
        sack=FERTILIZER_SACK_M,
        sack_wrapper=Material.POLYPROPYLENE,
    )


def build_cheese(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """Wax-coated wheels stacked flat, or vacuum-packed blocks side by side."""
    p = variant_rng(ObjectKind.CHEESE.value, variant)
    solids: list[Solid] = []

    if p.random() < 0.5:
        radius, height = p.uniform(*CHEESE_WHEEL_RADIUS_M), p.uniform(*CHEESE_WHEEL_HEIGHT_M)

        for i in range(int(p.integers(1, 3))):
            center = np.array([0.0, 0.0, i * (height + PACKING_MARGIN)])
            solids += [
                cylinder_along(center, Z_AXIS, radius, height, Material.PARAFFIN_WAX),
                cylinder_along(
                    center,
                    Z_AXIS,
                    radius - CHEESE_WAX_M,
                    height - 2 * CHEESE_WAX_M,
                    Material.CHEESE,
                    displaced=Material.PARAFFIN_WAX,
                ),
            ]

    else:
        counts = (1, int(p.integers(1, 5)), 1)
        solids = _pack_grid(
            np.array(CHEESE_BLOCK_M),
            counts=counts,
            contents=Material.CHEESE,
            wrapper=Material.POLYPROPYLENE,
            wall=FILM_M,
        )

    return _template(ObjectKind.CHEESE, variant, solids=solids)


def _cartons_of_bars(kind: ObjectKind, variant: int, bars: Material) -> AssetTemplate:
    """Cartons stacked flat, each filled with bars (chocolate, soap) to BAR_PACKING of its volume."""
    p = variant_rng(kind.value, variant)
    size = np.array(CARTON_M)
    inner = size - 2 * CARTON_WALL_M
    layer = np.array([inner[0], inner[1], BAR_PACKING * inner[2]])
    solids: list[Solid] = []

    for i in range(int(p.integers(1, 4))):
        center = np.array([0.0, 0.0, i * (size[2] + PACKING_MARGIN)])
        solids += hollow_box(center, size, CARTON_WALL_M, Material.PAPER)
        solids.append(box(center - np.array([0.0, 0.0, 0.5 * (inner[2] - layer[2])]), layer, bars))

    return _template(kind, variant, solids=solids)


def build_chocolate(variant: int, rng: np.random.Generator) -> AssetTemplate:
    return _cartons_of_bars(ObjectKind.CHOCOLATE, variant, bars=Material.CHOCOLATE)


def build_soap(variant: int, rng: np.random.Generator) -> AssetTemplate:
    return _cartons_of_bars(ObjectKind.SOAP, variant, bars=Material.SOAP)


def _upright_grid(kind: ObjectKind, variant: int, radius: float, height: float) -> tuple[list[np.ndarray], np.ndarray]:
    """Bottom centres of upright cylinders on a grid inside a carton, and the carton's size."""
    p = variant_rng(kind.value, variant)
    nx, ny = (int(p.integers(2, n + 1)) for n in MAX_ROWS)
    pitch = 2 * radius + PACKING_MARGIN
    size = np.array([nx * pitch, ny * pitch, height + 2 * PACKING_MARGIN]) + 2 * CARTON_WALL_M
    centers = [
        np.array([(i - 0.5 * (nx - 1)) * pitch, (j - 0.5 * (ny - 1)) * pitch, -0.5 * height])
        for i in range(nx)
        for j in range(ny)
    ]
    return centers, size


def build_candles(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """A carton of paraffin pillar candles."""
    radius, height = CANDLE_M
    bottoms, size = _upright_grid(ObjectKind.CANDLES, variant, radius=radius, height=height)
    solids = hollow_box((0, 0, 0), size, CARTON_WALL_M, Material.PAPER)
    solids += [
        cylinder_along(b + np.array([0.0, 0.0, 0.5 * height]), Z_AXIS, radius, height, Material.PARAFFIN_WAX)
        for b in bottoms
    ]
    return _template(ObjectKind.CANDLES, variant, solids=solids)


def build_honey(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """A carton of glass jars of honey."""
    radius, height, wall = JAR_M
    bottoms, size = _upright_grid(ObjectKind.HONEY, variant, radius=radius, height=height)
    solids = hollow_box((0, 0, 0), size, CARTON_WALL_M, Material.PAPER)

    for bottom in bottoms:
        solids += _bottle(
            bottom + np.array([0.0, 0.0, 0.5 * height]),
            radius=radius,
            height=height,
            shell=Material.GLASS,
            liquid=Material.HONEY,
            wall=wall,
            fill=JAR_FILL,
        )

    return _template(ObjectKind.HONEY, variant, solids=solids)
