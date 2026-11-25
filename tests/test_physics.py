import numpy as np
import pytest

from xray_detector.physics.attenuation import compton_scattered_energy, linear_attenuation, material_attenuation_table
from xray_detector.physics.dosimetry import ANSI_N43_17_GENERAL_USE_LIMIT_USV, air_kerma_per_bin_ugy
from xray_detector.physics.materials import MATERIAL_SPECS, Material
from xray_detector.physics.spectrum import EnergyGrid, Filter, TubeSpec, tube_spectrum
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec, dose_budget, reference_views

NIST_WATER_MU_RHO_80KEV_CM2_G = 0.1837
"""NIST XCOM total attenuation (with coherent) of water at 80 keV."""


def test_every_material_has_finite_positive_attenuation():
    table = material_attenuation_table((30.0, 80.0, 150.0))
    assert table.shape == (len(Material), 3)
    assert np.all(np.isfinite(table)) and np.all(table > 0)


def test_water_attenuation_matches_nist():
    mu = linear_attenuation(MATERIAL_SPECS[Material.WATER], (80.0,))[0]
    assert mu / 100.0 == pytest.approx(NIST_WATER_MU_RHO_80KEV_CM2_G, rel=0.01)


def test_attenuation_orders_materials_by_density_and_z():
    mu = material_attenuation_table((80.0,))[:, 0]
    assert mu[Material.LEAD] > mu[Material.STEEL] > mu[Material.ALUMINIUM] > mu[Material.WATER] > mu[Material.AIR]


def test_spekpy_kerma_matches_fluence_based_kerma():
    spectrum = tube_spectrum(
        TubeSpec(peak_kv=160.0, current_ma=1.0, filters=(Filter("Al", 2.0), Filter("Cu", 1.0))),
        EnergyGrid(min_kev=10, max_kev=170, bin_kev=2),
    )
    ours = air_kerma_per_bin_ugy(spectrum, charge_mas=1.0, distance_m=1.0).sum()
    assert ours == pytest.approx(spectrum.air_kerma_ugy_per_mas, rel=0.05)


def test_compton_backscatter_energy():
    assert compton_scattered_energy(np.array([100.0]), np.pi)[0] == pytest.approx(71.9, abs=0.1)


def test_reference_portal_is_within_the_dose_limit():
    doses, total = dose_budget(PortalSpec())
    assert len(doses) == 5
    assert all(d.effective_dose_usv > 0 for d in doses)
    assert total <= ANSI_N43_17_GENERAL_USE_LIMIT_USV


def _dual_energy_ratio(material: Material, thickness: float) -> float:
    """A_low / A_high of a slab in the reference top view."""
    spec = reference_views()[ScanView.TRANSMISSION_TOP]
    mu = material_attenuation_table(spec.energy_grid.key)
    low, high = spec.detector.responses(spec.energy_grid.key)
    phi = spec.spectrum().fluence_per_mas_m2
    t = np.exp(-mu[material] * thickness)
    return np.log((phi * low).sum() / (phi * t * low).sum()) / np.log((phi * high).sum() / (phi * t * high).sum())


def test_dual_energy_ratio_separates_organic_from_steel():
    assert (
        _dual_energy_ratio(Material.STEEL, 0.005)
        > _dual_energy_ratio(Material.ALUMINIUM, 0.02)
        > _dual_energy_ratio(Material.WATER, 0.2)
    )


def test_lead_has_the_lowest_dual_energy_ratio():
    """Lead's K-edge (88 keV) inside the detector band gives it the lowest ratio of all materials."""
    lead = _dual_energy_ratio(Material.LEAD, 0.002)
    assert lead < _dual_energy_ratio(Material.WATER, 0.4) < _dual_energy_ratio(Material.STEEL, 0.04)
