"""Single entry point to all asset builders, restricted to one catalogue split."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from xray_detector.scene.assets import clutter, shielding, threats
from xray_detector.scene.assets.anatomy import AnatomicalBody, anatomical_body
from xray_detector.scene.assets.catalog import ANATOMY_FAMILY, AssetCatalog, AssetSplit
from xray_detector.scene.assets.humans import HUMAN_FAMILY, BodyShape, sample_body_shape
from xray_detector.scene.assets.real_threats import threat_keys, threat_template
from xray_detector.scene.assets.real_vehicles import VehicleSplit, real_model, real_models_by_type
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
        ObjectKind.TNT_BLOCK: threats.build_tnt_block,
        ObjectKind.DYNAMITE: threats.build_dynamite,
        ObjectKind.LANDMINE: threats.build_landmine,
        ObjectKind.GUNPOWDER: threats.build_gunpowder,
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
        ObjectKind.SUGAR: clutter.build_sugar,
        ObjectKind.FLOUR: clutter.build_flour,
        ObjectKind.CHEESE: clutter.build_cheese,
        ObjectKind.CHOCOLATE: clutter.build_chocolate,
        ObjectKind.SOAP: clutter.build_soap,
        ObjectKind.CANDLES: clutter.build_candles,
        ObjectKind.HONEY: clutter.build_honey,
        ObjectKind.FERTILIZER: clutter.build_fertilizer,
    }
)


def _vehicle_family(vehicle_type: VehicleType) -> str:
    return f"vehicle_{vehicle_type.value}"


@dataclass(frozen=True)
class AssetLibrary:
    """Draws asset variants of one split (train / validation / test) from the catalogue."""

    split: AssetSplit = AssetSplit.TRAIN
    catalog: AssetCatalog = field(default_factory=AssetCatalog)
    bodies: tuple[int, ...] = ()
    """Body variants people are drawn from (empty: the split's own bodies)."""
    vehicle_split: VehicleSplit = VehicleSplit.HELD_OUT
    """Whether converted vehicles are drawn from the split's own models or from every model."""

    def _body_variant(self, family: str, rng: np.random.Generator) -> int:
        """A body variant: one of `bodies` when given, otherwise one of the split's."""

        if self.bodies:
            return int(self.bodies[int(rng.integers(len(self.bodies)))])

        return self.catalog.sample_variant(family, split=self.split, rng=rng)

    def vehicle_model(self, vehicle_type: VehicleType, rng: np.random.Generator) -> VehicleModel:
        variant = self.catalog.sample_variant(_vehicle_family(vehicle_type), split=self.split, rng=rng)
        return sample_vehicle_model(vehicle_type, variant)

    def real_vehicle_model(self, vehicle_types: Mapping[VehicleType, float], rng: np.random.Generator) -> VehicleModel:
        """A converted real vehicle: the type by the configured weights (over the types that have models in
        this split), then one of its models. With held-out vehicles, validation and test scenes use models no
        training scene uses."""
        available = real_models_by_type(self.split if self.vehicle_split == VehicleSplit.HELD_OUT else None)
        types = [t for t in vehicle_types if t in available]

        if not types:
            wanted = ", ".join(sorted(t.value for t in vehicle_types))
            raise RuntimeError(f"no converted vehicle of the {self.split.value} split is a {wanted}")

        weights = np.array([vehicle_types[t] for t in types], dtype=float)
        chosen = types[rng.choice(len(types), p=weights / weights.sum())]
        return real_model(available[chosen][int(rng.integers(len(available[chosen])))])

    def anatomical_body(
        self, rng: np.random.Generator, child: bool | None = None, attempts: int = 50
    ) -> AnatomicalBody:
        """An anatomical body of this split; `child` restricts to children (True) or adults (False)."""

        for _ in range(attempts):
            body = anatomical_body(self._body_variant(ANATOMY_FAMILY, rng))

            if child is None or body.is_child == child:
                return body

        return body

    def body_shape(self, rng: np.random.Generator, child: bool | None = None, attempts: int = 50) -> BodyShape:
        """A body of this split; `child` restricts to children (True) or adults (False)."""
        shape = sample_body_shape(self._body_variant(HUMAN_FAMILY, rng))

        for _ in range(attempts):
            if child is None or shape.is_child == child:
                return shape

            shape = sample_body_shape(self._body_variant(HUMAN_FAMILY, rng))

        return shape

    def template(self, kind: ObjectKind, rng: np.random.Generator, real_share: float = 0.0) -> AssetTemplate:
        """An asset of `kind`: with probability `real_share` a converted 3-D model of this split, where the kind
        has any, otherwise a variant of its parametric builder."""
        keys = threat_keys(kind, split=self.split) if real_share > 0.0 else []

        if keys and rng.random() < real_share:
            return threat_template(keys[int(rng.integers(len(keys)))])

        variant = self.catalog.sample_variant(kind.value, split=self.split, rng=rng)
        return BUILDERS[kind](variant, rng)
