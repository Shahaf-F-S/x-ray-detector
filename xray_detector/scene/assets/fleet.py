"""All vehicle models behind one interface: real vehicles (converted finite-element models, `real_<type>/<key>`)
and procedural catalogue vehicles (`vehicle_<type>/<variant>`)."""

from xray_detector.scene.assets import real_vehicles, vehicles
from xray_detector.scene.assets.catalog import AssetCatalog, AssetSplit
from xray_detector.scene.assets.vehicles import Vehicle, VehicleModel, VehicleOptions


def model_from_id(model_id: str) -> VehicleModel:
    """The model of a vehicle id (stands in for make / model recognition)."""
    return real_vehicles.real_model(model_id) if real_vehicles.is_real(model_id) else vehicles.model_from_id(model_id)


def resolve_vehicle_id(name: str) -> str:
    """The full id of a vehicle model named by its id or, for a converted model, by its key alone
    (`toyota_camry_2012` -> `real_sedan/toyota_camry_2012`)."""

    if "/" in name:
        return name

    keys = real_vehicles.available_keys()

    if name in keys:
        return real_vehicles.model_id_of(name, vehicle_type=real_vehicles.load_geometry(name)["vehicle_type"])

    converted = ", ".join(keys) or "none (python -m xray_detector import-models converts them)"
    raise ValueError(
        f"unknown vehicle model {name!r}. Converted models: {converted}. Procedural models are named by id, e.g. "
        "'vehicle_suv/007' (python -m xray_detector catalog lists every model)."
    )


def split_of_vehicle(model_id: str) -> AssetSplit:
    """The dataset split a vehicle model belongs to: a converted model's by `real_vehicles.HELD_OUT_VEHICLES`, a
    procedural one's by the catalogue."""

    if real_vehicles.is_real(model_id):
        return real_vehicles.vehicle_split_of(real_vehicles.key_of(model_id))

    family, variant = model_id.split("/", 1)
    return AssetCatalog().split_of(family, int(variant))


def build_vehicle(model: VehicleModel, options: VehicleOptions = VehicleOptions()) -> Vehicle:
    if real_vehicles.is_real(model.model_id):
        return real_vehicles.build_real_vehicle(model, options)

    return vehicles.build_vehicle(model, options)
