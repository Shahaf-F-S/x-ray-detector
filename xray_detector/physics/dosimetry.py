"""Occupant dose estimates for drive-through scanning.

Effective dose is estimated as air kerma at the occupant times a spectrum-weighted
conversion coefficient E/K_air for antero-posterior (AP) whole-body irradiation.
"""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from xray_detector.physics.attenuation import linear_energy_absorption
from xray_detector.physics.materials import MATERIAL_SPECS, Material
from xray_detector.physics.spectrum import Spectrum
from xray_detector.units import J_PER_KEV, KG_PER_G, M_PER_CM, PER_CM_TO_PER_M, UGY_PER_GY

ANSI_N43_17_GENERAL_USE_LIMIT_USV: Final = 0.25
"""Effective dose limit per screening, ANSI/HPS N43.17 general-use systems (verify current edition)."""

# Effective dose per unit air kerma, AP geometry [Sv/Gy] vs photon energy [keV].
# ICRP Publication 74, Table A.17 (verify against ICRP 116, Table A.1, before certification).
_E_PER_KAIR_ENERGY_KEV: Final = np.array([10, 15, 20, 30, 40, 50, 60, 70, 80, 100, 150, 200, 300, 400, 500.0])
_E_PER_KAIR_SV_PER_GY: Final = np.array(
    [0.00653, 0.0402, 0.122, 0.416, 0.788, 1.106, 1.308, 1.407, 1.433, 1.394, 1.256, 1.173, 1.093, 1.056, 1.036]
)


def air_kerma_per_bin_ugy(spectrum: Spectrum, charge_mas: float, distance_m: float) -> NDArray[np.float64]:
    """Air kerma contributed by each energy bin [uGy] at `distance_m`, computed from fluence and mu_en/rho.

    Independent of SpekPy's own kerma value, so the two can be cross-checked.
    """
    air = MATERIAL_SPECS[Material.AIR]
    mu_en_rho_cm2_g = linear_energy_absorption(air, spectrum.grid.key) / (air.density_g_cm3 * PER_CM_TO_PER_M)
    fluence_cm2 = spectrum.photons(charge_mas, area_m2=1.0, distance_m=distance_m) * M_PER_CM**2
    gray = fluence_cm2 * spectrum.grid.centers * J_PER_KEV * mu_en_rho_cm2_g / KG_PER_G
    return gray * UGY_PER_GY


def effective_dose_per_air_kerma(spectrum: Spectrum) -> float:
    """Kerma-weighted mean of E/K_air over the spectrum [Sv/Gy]."""
    kerma = air_kerma_per_bin_ugy(spectrum, charge_mas=1.0, distance_m=1.0)
    coefficient = np.interp(spectrum.grid.centers, _E_PER_KAIR_ENERGY_KEV, _E_PER_KAIR_SV_PER_GY)
    return float((kerma * coefficient).sum() / kerma.sum())


def effective_dose_usv(spectrum: Spectrum, charge_mas: float, distance_m: float) -> float:
    """Effective dose [uSv] to a person at `distance_m` from the focal spot receiving `charge_mas`."""
    air_kerma_ugy = spectrum.air_kerma_ugy_per_mas * charge_mas / distance_m**2
    return air_kerma_ugy * effective_dose_per_air_kerma(spectrum)
