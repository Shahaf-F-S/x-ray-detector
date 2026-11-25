"""Single entry point to all asset builders, restricted to one catalogue split."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from xray_detector.scene.assets import clutter, shielding, threats
from xray_detector.scene.assets.catalog import AssetCatalog, AssetSplit
from xray_detector.scene.assets.humans import HUMAN_FAMILY, BodyShape, sample_body_shape
from xray_detector.scene.assets.vehicles import VehicleModel, VehicleType, sample_vehicle_model
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import AssetTemplate

AssetBuilder = Callable[[int, np.random.Generator], AssetTemplate]

BUILDERS: Mapping[ObjectKind, AssetBuilder] = MappingProxyType(
    {
        ObjectKind.HANDGUN: threats.build_handgun,
        ObjectKind.RIFLE: threats.build_rifle,
        ObjectKind.KNIFE: threats.build_knife,
        ObjectKind.GRENADE: threats.build_grenade,
        ObjectKind.MAGAZINE: threats.build_magazine,
        ObjectKind.AMMUNITION_BOX: threats.build_ammunition_box,
        ObjectKind.PLASTIC_EXPLOSIVE: threats.build_plastic_explosive,
        ObjectKind.PIPE_BOMB: threats.build_pipe_bomb,
        ObjectKind.ANFO_CHARGE: threats.build_anfo_charge,
        ObjectKind.LEAD_SHEET: shielding.build_lead_sheet,
        ObjectKind.LEAD_LINED_CASE: shielding.build_lead_lined_case,
        ObjectKind.SUITCASE: clutter.build_suitcase,
        ObjectKind.BACKPACK: clutter.build_backpack,
        ObjectKind.TOOLBOX: clutter.build_toolbox,
        ObjectKind.CAR_JACK: clutter.build_car_jack,
        ObjectKind.WATER_PACK: clutter.build_water_pack,
        ObjectKind.GROCERIES: clutter.build_groceries,
        ObjectKind.CHILD_SEAT: clutter.build_child_seat,
        ObjectKind.GAS_CYLINDER: clutter.build_gas_cylinder,
        ObjectKind.GRAIN_SACK: clutter.build_grain_sack,
        ObjectKind.BOOKS: clutter.build_books,
        ObjectKind.BLANKET: clutter.build_blanket,
        ObjectKind.SUBWOOFER: clutter.build_subwoofer,
        ObjectKind.POWER_DRILL: clutter.build_power_drill,
    }
)


def _vehicle_family(vehicle_type: VehicleType) -> str:
    return f"vehicle_{vehicle_type.value}"


@dataclass(frozen=True)
class AssetLibrary:
    """Draws asset variants of one split (train / validation / test) from the catalogue."""

    split: AssetSplit = AssetSplit.TRAIN
    catalog: AssetCatalog = field(default_factory=AssetCatalog)

    def vehicle_model(self, vehicle_type: VehicleType, rng: np.random.Generator) -> VehicleModel:
        variant = self.catalog.sample_variant(_vehicle_family(vehicle_type), split=self.split, rng=rng)
        return sample_vehicle_model(vehicle_type, variant)

    def body_shape(self, rng: np.random.Generator, child: bool | None = None, attempts: int = 50) -> BodyShape:
        """A body of this split; `child` restricts to children (True) or adults (False)."""
        shape = sample_body_shape(self.catalog.sample_variant(HUMAN_FAMILY, split=self.split, rng=rng))

        for _ in range(attempts):
            if child is None or shape.is_child == child:
                return shape

            shape = sample_body_shape(self.catalog.sample_variant(HUMAN_FAMILY, split=self.split, rng=rng))

        return shape

    def template(self, kind: ObjectKind, rng: np.random.Generator) -> AssetTemplate:
        variant = self.catalog.sample_variant(kind.value, split=self.split, rng=rng)
        return BUILDERS[kind](variant, rng)
