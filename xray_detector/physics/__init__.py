"""X-ray physics: materials, interaction coefficients, tube spectra and dosimetry."""

from xray_detector.physics.materials import MATERIAL_SPECS, Material, MaterialSpec
from xray_detector.physics.spectrum import EnergyGrid, Filter, Spectrum, TubeSpec, tube_spectrum

__all__ = [
    "MATERIAL_SPECS",
    "Material",
    "MaterialSpec",
    "EnergyGrid",
    "Filter",
    "Spectrum",
    "TubeSpec",
    "tube_spectrum",
]
