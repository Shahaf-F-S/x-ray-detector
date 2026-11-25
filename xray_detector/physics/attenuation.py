"""Photon interaction coefficients from xraylib (NIST XCOM / EPDL based data).

All functions return *linear* coefficients in SI units (1/m, or 1/(m sr) for differential
cross-sections) on an arbitrary energy grid. Results are cached per (material, grid).
"""

from collections.abc import Callable
from functools import lru_cache

import numpy as np
import xraylib
from numpy.typing import NDArray

from xray_detector.physics.materials import MATERIAL_SPECS, Material, MaterialSpec
from xray_detector.units import ELECTRON_REST_ENERGY_KEV, PER_CM_TO_PER_M

EnergyKey = tuple[float, ...]


def _mixture_coefficient(
    spec: MaterialSpec, energies_kev: EnergyKey, cross_section: Callable[[str, float], float]
) -> NDArray[np.float64]:
    """Mass-fraction weighted cross-section [cm^2/g] times density, converted to 1/m."""
    per_mass = np.zeros(len(energies_kev))

    for compound, fraction in spec.components:
        per_mass += fraction * np.array([cross_section(compound, e) for e in energies_kev])

    return per_mass * spec.density_g_cm3 * PER_CM_TO_PER_M


@lru_cache(maxsize=512)
def linear_attenuation(spec: MaterialSpec, energies_kev: EnergyKey) -> NDArray[np.float64]:
    """Total linear attenuation coefficient mu(E) [1/m], coherent scattering included."""
    return _mixture_coefficient(spec, energies_kev=energies_kev, cross_section=xraylib.CS_Total_CP)


@lru_cache(maxsize=512)
def linear_energy_absorption(spec: MaterialSpec, energies_kev: EnergyKey) -> NDArray[np.float64]:
    """Linear energy-absorption coefficient mu_en(E) [1/m] (dose and detector deposition)."""
    return _mixture_coefficient(spec, energies_kev=energies_kev, cross_section=xraylib.CS_Energy_CP)


@lru_cache(maxsize=512)
def linear_compton_differential(spec: MaterialSpec, energies_kev: EnergyKey, angle_rad: float) -> NDArray[np.float64]:
    """Differential incoherent (Compton) scattering coefficient at a fixed angle [1/(m sr)].

    Uses xraylib's DCS_Compt (Klein-Nishina times the incoherent scattering function), so
    electron binding at low energy is included.
    """
    return _mixture_coefficient(
        spec, energies_kev=energies_kev, cross_section=lambda compound, e: xraylib.DCS_Compt_CP(compound, e, angle_rad)
    )


def compton_scattered_energy(energies_kev: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    """Energy of a photon after Compton scattering by `angle_rad` (free-electron kinematics)."""
    return energies_kev / (1.0 + energies_kev / ELECTRON_REST_ENERGY_KEV * (1.0 - np.cos(angle_rad)))


def material_attenuation_table(energies_kev: EnergyKey) -> NDArray[np.float64]:
    """mu [1/m] for every scene material, shape (n_materials, n_energies), rows indexed by Material."""
    return np.stack([linear_attenuation(MATERIAL_SPECS[m], energies_kev) for m in Material])


def material_compton_table(energies_kev: EnergyKey, angle_rad: float) -> NDArray[np.float64]:
    """Differential Compton coefficient [1/(m sr)] for every material, shape (n_materials, n_energies)."""
    return np.stack(
        [
            linear_compton_differential(MATERIAL_SPECS[m], energies_kev=energies_kev, angle_rad=angle_rad)
            for m in Material
        ]
    )
