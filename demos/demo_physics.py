"""Demo: X-ray physics building blocks - tube spectra, attenuation, dual-energy ratios, dose budget.

python demos/demo_physics.py --out outputs
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from xray_detector.physics.attenuation import material_attenuation_table  # noqa: E402
from xray_detector.physics.materials import Material  # noqa: E402
from xray_detector.scanner.geometry import ScanView  # noqa: E402
from xray_detector.scanner.portal import PortalSpec  # noqa: E402
from xray_detector.scanner.report import portal_report  # noqa: E402

SHOWN_MATERIALS = (
    Material.SOFT_TISSUE,
    Material.CORTICAL_BONE,
    Material.PLASTIC_EXPLOSIVE,
    Material.ALUMINIUM,
    Material.STEEL,
    Material.LEAD,
)
SLABS = (
    (Material.WATER, 0.20),
    (Material.PLASTIC_EXPLOSIVE, 0.04),
    (Material.ALUMINIUM, 0.02),
    (Material.STEEL, 0.005),
    (Material.STEEL, 0.02),
    (Material.LEAD, 0.002),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    spec = PortalSpec()
    top, backscatter = spec.views[ScanView.TRANSMISSION_TOP], spec.views[ScanView.BACKSCATTER_LEFT]
    grid = top.energy_grid
    mu = material_attenuation_table(grid.key)
    low, high = top.detector.responses(grid.key)
    photons = top.spectrum().fluence_per_mas_m2

    print("Dual-energy response of the transmission detector (low / high attenuation, ratio):")

    for material, thickness in SLABS:
        transmitted = np.exp(-mu[material] * thickness)
        a_low = -np.log((photons * transmitted * low).sum() / (photons * low).sum())
        a_high = -np.log((photons * transmitted * high).sum() / (photons * high).sum())
        print(
            f"  {thickness * 100:5.1f} cm {material.name:18s} A_low={a_low:6.3f} A_high={a_high:6.3f} "
            f"R={a_low / a_high:.3f}"
        )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for view in (top, backscatter):
        s = view.spectrum()
        axes[0].plot(
            s.grid.centers,
            s.fluence_per_mas_m2 / s.fluence_per_mas_m2.max(),
            label=f"{view.tube.peak_kv:g} kV ({view.view.value})",
        )

    axes[0].set(title="Tube spectra (SpekPy, normalised)", xlabel="keV")

    for material in SHOWN_MATERIALS:
        axes[1].semilogy(grid.centers, mu[material] / 100, label=material.name.lower())

    axes[1].set(title="Linear attenuation (xraylib)", xlabel="keV", ylabel="1/cm")
    axes[2].plot(grid.centers, low / grid.centers, label="front 0.5 mm CsI (low)")
    axes[2].plot(grid.centers, high / grid.centers, label="back 4 mm CsI (high)")
    axes[2].set(title="Absorbed fraction per photon", xlabel="keV")

    for ax in axes:
        ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out / "physics.png", dpi=120)
    print(f"\nwrote {out / 'physics.png'}\n")
    print(portal_report(spec))


if __name__ == "__main__":
    main()
