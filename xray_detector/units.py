"""Unit conversion and physical constants.

Internal units: length m, energy keV, time s, tube current mA, linear attenuation 1/m.
"""

from typing import Final

M_PER_MM: Final = 1e-3
M_PER_CM: Final = 1e-2
PER_CM_TO_PER_M: Final = 100.0
"""xraylib returns cm^2/g; multiplied by density (g/cm^3) gives 1/cm; times this gives 1/m."""
CM2_PER_M2: Final = 1e4
MM_PER_M: Final = 1e3
MPS_PER_KMH: Final = 1.0 / 3.6

ELECTRON_REST_ENERGY_KEV: Final = 510.99895
J_PER_KEV: Final = 1.602176634e-16
KG_PER_G: Final = 1e-3
UGY_PER_GY: Final = 1e6
USV_PER_SV: Final = 1e6
AVOGADRO: Final = 6.02214076e23
