"""All vehicle models behind one interface: real vehicles (converted finite-element models, `real_<type>/<key>`)
and procedural catalogue vehicles (`vehicle_<type>/<variant>`)."""

from xray_detector.scene.assets import real_vehicles, vehicles
from xray_detector.scene.assets.vehicles import Vehicle, VehicleModel, VehicleOptions


def model_from_id(model_id: str) -> VehicleModel:
    """The model of a vehicle id (stands in for make / model recognition)."""
    return real_vehicles.real_model(model_id) if real_vehicles.is_real(model_id) else vehicles.model_from_id(model_id)


def build_vehicle(model: VehicleModel, options: VehicleOptions = VehicleOptions()) -> Vehicle:
    if real_vehicles.is_real(model.model_id):
        return real_vehicles.build_real_vehicle(model, options)

    return vehicles.build_vehicle(model, options)
