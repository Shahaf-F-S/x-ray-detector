"""How well the portal tells explosives and propellants from look-alike goods by their material signature.

Per material, at equal mass per area (the same amount of material in a pixel's line of sight, so the same
attenuation to first order) behind a steel vehicle background:
* transmission: the residual dual-energy ratio R = A_low / A_high (the material's own attenuation above the
  background, as `detection.material` measures it) and its noise in one pixel, from the photon statistics of the
  view's spectrum, detector layers and electronics;
* backscatter: the single-scatter yield into the backscatter panels, through the background and back out, relative
  to water's.

Each material is compared with the nearest material of the other group (an explosive with the nearest look-alike,
a look-alike with the nearest explosive): d' = |delta R| / noise in one pixel, and the number of pixels a detector
must average for d' = 3. These are upper bounds: a uniform background, no other object in the line of sight, no
scatter. Effective atomic numbers are the power-law (Spiers) values.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import xraylib
from numpy.typing import NDArray

from xray_detector.data.sample import HIGH_ENERGY, LOW_ENERGY
from xray_detector.physics.attenuation import (
    compton_scattered_energy,
    linear_compton_differential,
    material_attenuation_table,
)
from xray_detector.physics.materials import MATERIAL_SPECS, Material, MaterialSpec
from xray_detector.scanner.backscatter import BackscatterViewSpec
from xray_detector.scanner.motion import MotionSpec
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scanner.transmission import TransmissionViewSpec
from xray_detector.scanner.views import ScanView
from xray_detector.units import MPS_PER_KMH

EXPLOSIVES: Final = (
    Material.PLASTIC_EXPLOSIVE,
    Material.TNT,
    Material.ANFO,
    Material.DYNAMITE,
    Material.BLACK_POWDER,
    Material.SMOKELESS_POWDER,
    Material.FLASH_POWDER,
)
LOOKALIKES: Final = (
    Material.SUGAR,
    Material.FLOUR,
    Material.CHEESE,
    Material.CHOCOLATE,
    Material.SOAP,
    Material.PARAFFIN_WAX,
    Material.HONEY,
    Material.AMMONIUM_NITRATE,
    Material.FOOD,
    Material.WATER,
    Material.PAPER,
    Material.WOOD,
    Material.POLYAMIDE,
    Material.POLYPROPYLENE,
    Material.SOFT_TISSUE,
)
"""Benign organic goods, packaging and people."""
DEFAULT_MASS_G_CM2: Final = 10.0
"""About 6 cm of C-4 or 12 cm of sugar in the line of sight."""
DEFAULT_STEEL_MM: Final = 2.0
"""A door's outer and inner skins."""
TARGET_D_PRIME: Final = 3.0
MIN_D_PRIME: Final = 1e-9
"""Identical signatures: the pixel count is reported as unbounded in practice."""
ZEFF_EXPONENT: Final = 2.94
TABLE_HEADER: Final = (
    "| Material | Group | Density g/cm^3 | Z_eff | Dual-energy ratio R | R noise per pixel | Backscatter vs water "
    "| Nearest of the other group | d' per pixel | Pixels for d'=3 |"
)
TABLE_RULE: Final = "|---|---|---|---|---|---|---|---|---|---|"
CM_PER_M: Final = 100.0
MM_PER_M: Final = 1000.0


@dataclass(frozen=True)
class Signature:
    """A material's signature in the portal at one mass per area behind one background."""

    material: Material
    explosive: bool
    density_g_cm3: float
    effective_z: float
    ratio: float
    """Residual dual-energy ratio A_low / A_high (transmission)."""
    ratio_sigma: float
    """Its noise in one pixel."""
    backscatter: float
    """Backscatter yield relative to water's."""


@dataclass(frozen=True)
class Comparison:
    signature: Signature
    nearest: Material
    """The nearest material of the other group by dual-energy ratio."""
    d_prime: float
    """Separation from it in one pixel."""

    @property
    def pixels_for_target(self) -> int:
        """Pixels to average for d' = TARGET_D_PRIME (at least one)."""
        return max(1, int(np.ceil((TARGET_D_PRIME / max(self.d_prime, MIN_D_PRIME)) ** 2)))


def _element_fractions(spec: MaterialSpec) -> dict[int, float]:
    """Mass fraction of every element (by atomic number) of a material."""
    fractions: dict[int, float] = {}

    for component, share in spec.components:
        try:
            data = xraylib.CompoundParser(component)

        except ValueError:
            data = xraylib.GetCompoundDataNISTByName(component)

        for z, fraction in zip(data["Elements"], data["massFractions"], strict=True):
            fractions[z] = fractions.get(z, 0.0) + share * fraction

    return fractions


def effective_atomic_number(spec: MaterialSpec) -> float:
    """Power-law effective atomic number: the electron-weighted mean of Z^2.94, to the power 1/2.94."""
    fractions = _element_fractions(spec)
    electrons = {z: w * z / xraylib.AtomicWeight(z) for z, w in fractions.items()}
    total = sum(electrons.values())
    return sum(e / total * z**ZEFF_EXPONENT for z, e in electrons.items()) ** (1.0 / ZEFF_EXPONENT)


def _thickness_m(material: Material, mass_g_cm2: float) -> float:
    return mass_g_cm2 / MATERIAL_SPECS[material].density_g_cm3 / CM_PER_M


def _channels(
    photons: NDArray[np.float64], responses: NDArray[np.float64], optical_depth: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean and variance of the deposited energy in the (low, high) layers (compound Poisson)."""
    transmitted = photons * np.exp(-optical_depth)
    return responses @ transmitted, responses**2 @ transmitted


def transmission_ratio(
    spec: TransmissionViewSpec, material: Material, mass_g_cm2: float, steel_m: float, speed_m_s: float
) -> tuple[float, float]:
    """Residual dual-energy ratio of `mass_g_cm2` of a material behind `steel_m` of steel, and its noise in one
    output pixel (the photons of the detector lines that make up one output column)."""
    energies = spec.energy_grid.key
    mu = material_attenuation_table(energies)
    responses = np.stack(spec.detector.responses(energies))
    lines = max(1.0, spec.output_pitch_m * spec.line_rate_hz / speed_m_s)
    distance = float(np.median(spec.fan.distances_m))
    photons = (
        spec.spectrum().fluence_per_mas_m2 *
        spec.line_charge_mas *
        spec.element_area_m2 *
        lines / distance ** 2
    )
    background = steel_m * mu[Material.STEEL]
    flat, _ = _channels(photons, responses=responses, optical_depth=np.zeros_like(background))
    behind, _ = _channels(photons, responses=responses, optical_depth=background)
    mean, variance = _channels(
        photons, responses=responses,
        optical_depth=background + _thickness_m(material, mass_g_cm2) * mu[material]
    )
    noise = np.sqrt(variance + (spec.effects.electronic_noise * flat) ** 2) / mean
    residual = np.log(behind / mean)
    ratio = residual[LOW_ENERGY] / residual[HIGH_ENERGY]
    sigma = ratio * np.hypot(
        noise[LOW_ENERGY] / residual[LOW_ENERGY],
        noise[HIGH_ENERGY] / residual[HIGH_ENERGY]
    )
    return float(ratio), float(sigma)


def backscatter_yield(
    spec: BackscatterViewSpec, material: Material, mass_g_cm2: float, steel_m: float
) -> float:
    """Single-scatter yield (arbitrary units) of a slab of `mass_g_cm2` behind `steel_m` of steel: Compton
    scattering at the view's angle, attenuated on the way in and, at the scattered energy, on the way out."""
    energies = spec.energy_grid.key
    angle = np.deg2rad(spec.scatter_angle_deg)
    mu = material_attenuation_table(energies)
    scattered = compton_scattered_energy(np.array(energies), angle_rad=angle)
    exit_path = 1.0 / abs(np.cos(np.pi - angle))
    mu_out = np.stack([np.interp(scattered, energies, row) for row in mu])
    total = mu[material] + exit_path * mu_out[material]
    through = np.exp(-steel_m * (mu[Material.STEEL] + exit_path * mu_out[Material.STEEL]))
    slab = 1.0 - np.exp(-total * _thickness_m(material, mass_g_cm2))
    compton = linear_compton_differential(
        MATERIAL_SPECS[material], energies_kev=energies, angle_rad=angle
    )
    return float(
        np.sum(spec.spectrum().fluence_per_mas_m2 * compton * through * slab / total)
    )


def signatures(
    portal: PortalSpec | None = None,
    mass_g_cm2: float = DEFAULT_MASS_G_CM2,
    steel_m: float = DEFAULT_STEEL_MM / MM_PER_M,
    view: ScanView = ScanView.TRANSMISSION_TOP,
    backscatter_view: ScanView = ScanView.BACKSCATTER_LEFT,
) -> list[Signature]:
    """Signatures of the explosives and the look-alikes in one transmission and one backscatter view."""
    views = (portal or PortalSpec()).views
    speed = MotionSpec().nominal_speed_kmh * MPS_PER_KMH
    # noinspection bad-argument-type
    water = backscatter_yield(
        views[backscatter_view], material=Material.WATER,
        mass_g_cm2=mass_g_cm2, steel_m=steel_m
    )
    rows = []

    for material in (*EXPLOSIVES, *LOOKALIKES):
        # noinspection bad-argument-type
        ratio, sigma = transmission_ratio(
            views[view], material=material, mass_g_cm2=mass_g_cm2,
            steel_m=steel_m, speed_m_s=speed
        )
        # noinspection bad-argument-type
        backscatter = backscatter_yield(
            views[backscatter_view], material=material,
            mass_g_cm2=mass_g_cm2, steel_m=steel_m
        )
        rows.append(
            Signature(
                material=material,
                explosive=material in EXPLOSIVES,
                density_g_cm3=MATERIAL_SPECS[material].density_g_cm3,
                effective_z=effective_atomic_number(MATERIAL_SPECS[material]),
                ratio=ratio,
                ratio_sigma=sigma,
                backscatter=backscatter / water,
            )
        )

    return rows


def compare(rows: list[Signature]) -> list[Comparison]:
    """Every material against the nearest material of the other group by dual-energy ratio."""
    comparisons = []

    for row in rows:
        others = [o for o in rows if o.explosive != row.explosive]
        nearest = min(others, key=lambda o: abs(o.ratio - row.ratio))
        d_prime = abs(nearest.ratio - row.ratio) / np.hypot(row.ratio_sigma, nearest.ratio_sigma)
        comparisons.append(Comparison(row, nearest=nearest.material, d_prime=float(d_prime)))

    return comparisons


def format_table(comparisons: list[Comparison], mass_g_cm2: float, steel_mm: float) -> str:
    """A Markdown table of the comparisons."""
    title = (
        f"Material signatures at {mass_g_cm2:g} g/cm^2 behind {steel_mm:g} mm of steel (top transmission view, "
        "left backscatter view):"
    )
    lines = [title, "", TABLE_HEADER, TABLE_RULE]

    for c in comparisons:
        s = c.signature
        lines.append(
            f"| {s.material.name.lower()} | {'explosive' if s.explosive else 'look-alike'} | {s.density_g_cm3:.2f} "
            f"| {s.effective_z:.2f} | {s.ratio:.4f} | {s.ratio_sigma:.4f} | {s.backscatter:.2f} "
            f"| {c.nearest.name.lower()} | {c.d_prime:.2f} | {c.pixels_for_target:,} |"
        )

    return "\n".join(lines)
