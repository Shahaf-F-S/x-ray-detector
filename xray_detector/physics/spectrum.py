"""X-ray tube spectra (SpekPy) rebinned onto a coarse simulation energy grid."""

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np
import spekpy
from numpy.typing import NDArray

from xray_detector.units import CM2_PER_M2


@dataclass(frozen=True, slots=True)
class Filter:
    """One beam-hardening filter in front of the tube window."""

    element: str
    """SpekPy material name, e.g. 'Al', 'Cu', 'Be'."""
    thickness_mm: float


@dataclass(frozen=True, slots=True)
class TubeSpec:
    """Tungsten-anode X-ray tube operating point."""

    peak_kv: float
    current_ma: float
    filters: tuple[Filter, ...]
    anode_angle_deg: float = 12.0
    focal_spot_mm: float = 0.8
    """Optical focal spot size; sets the geometric penumbra (unsharpness)."""

    def with_kv_offset(self, fraction: float) -> TubeSpec:
        """Copy with the high voltage changed by `fraction` (e.g. 0.01 = +1 %): models kVp drift."""
        return replace(self, peak_kv=self.peak_kv * (1.0 + fraction))


@dataclass(frozen=True)
class EnergyGrid:
    """Uniform energy bins used by the simulator; coarse enough to be fast, fine enough for K-edges
    that matter (none of the dominant scene materials has a K-edge above 30 keV except Pb, Cs, I)."""

    min_kev: float
    max_kev: float
    bin_kev: float

    @cached_property
    def edges(self) -> NDArray[np.float64]:
        return np.arange(self.min_kev, self.max_kev + self.bin_kev, self.bin_kev)

    @cached_property
    def centers(self) -> NDArray[np.float64]:
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def key(self) -> tuple[float, ...]:
        """Hashable energies (bin centres) for cached coefficient lookups."""
        return tuple(float(e) for e in self.centers)


@dataclass(frozen=True)
class Spectrum:
    """Photon fluence of a tube, per unit tube charge, at 1 m from the focal spot."""

    grid: EnergyGrid
    fluence_per_mas_m2: NDArray[np.float64]
    """Photons per energy bin per mAs per m^2 at 1 m."""
    air_kerma_ugy_per_mas: float
    """Air kerma at 1 m per mAs [uGy/mAs] (SpekPy)."""

    @property
    def total_fluence_per_mas_m2(self) -> float:
        return float(self.fluence_per_mas_m2.sum())

    @property
    def mean_energy_kev(self) -> float:
        return float((self.fluence_per_mas_m2 * self.grid.centers).sum() / self.total_fluence_per_mas_m2)

    def photons(self, charge_mas: float, area_m2: float, distance_m: float | NDArray[np.float64]) -> NDArray:
        """Photons per bin hitting `area_m2` at `distance_m` for a tube charge of `charge_mas`.

        Inverse-square law; broadcasting over an array of distances gives shape (..., n_bins).
        """
        distance = np.asarray(distance_m, dtype=np.float64)[..., None]
        return self.fluence_per_mas_m2 * charge_mas * area_m2 / distance**2


def tube_spectrum(tube: TubeSpec, grid: EnergyGrid) -> Spectrum:
    """Spectrum per mAs of a tube (independent of the tube current, which only scales the charge)."""
    return _spectrum(tube.peak_kv, anode_angle_deg=tube.anode_angle_deg, filters=tube.filters, grid=grid)


@lru_cache(maxsize=64)
def _spectrum(peak_kv: float, anode_angle_deg: float, filters: tuple[Filter, ...], grid: EnergyGrid) -> Spectrum:
    """Compute the spectrum with SpekPy (validated against measured tube spectra) and rebin it."""
    model = spekpy.Spek(kvp=peak_kv, th=anode_angle_deg)

    for f in filters:
        model.filter(f.element, f.thickness_mm)

    fine_energies, fine_fluence_cm2 = model.get_spectrum(diff=False)  # photons / cm^2 / bin / mAs @ 1 m
    bins = np.floor((fine_energies - grid.min_kev) / grid.bin_kev).astype(int)
    inside = (bins >= 0) & (bins < len(grid.centers))
    fluence = np.zeros(len(grid.centers))
    np.add.at(fluence, bins[inside], fine_fluence_cm2[inside] * CM2_PER_M2)
    return Spectrum(grid=grid, fluence_per_mas_m2=fluence, air_kerma_ugy_per_mas=float(model.get_kerma()))
