"""Demo: lead shielding - simulate shielded concealment and flag unexplained heavy metal.

The physics-based inspector compares each transmission view with the empty reference scan of the
identified vehicle model and reports regions with a lead dual-energy signature (HIGH_Z) or regions the beam
cannot penetrate where the vehicle should be transparent (OPAQUE). Person boxes (here from ground truth,
in deployment from the scan detector) explain opaque bodies.

    python demos/demo_heavy_metal.py --ids 0 1 2 --out outputs
"""

import argparse
from pathlib import Path

import numpy as np

from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.visualization import plot_sample
from xray_detector.detection.heavy_metal import HeavyMetalInspector
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.labels import PERSON_CLASSES, DetectionClass
from xray_detector.scene.randomizer import RandomizationConfig, ShieldingRates, ThreatRates

VIEWS = (ScanView.TRANSMISSION_TOP, ScanView.TRANSMISSION_SIDE)
SHIELDED = RandomizationConfig(
    threats=ThreatRates(weapon=0.8, explosive=0.5),
    shielding=ShieldingRates(given_threat=1.0, decoy=0.1)
)


def person_boxes(sample) -> dict[ScanView, np.ndarray]:
    """Stand-in for the scan detector's person detections."""
    return {
        view: np.array(
            [
                o.boxes[view].box for o in sample.objects
                if o.label in PERSON_CLASSES and view in o.boxes
            ]
        ).reshape(-1, 4)
        for view in sample.views
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    portal = PortalSpec().with_views(*VIEWS)
    simulator = SampleSimulator(
        SimulationConfig(
            split=AssetSplit.TEST, portal=portal,
            randomization=SHIELDED, cameras=None
        )
    )
    inspector = HeavyMetalInspector(portal, simulator.portal.device)

    for sample_id in args.ids:
        sample = simulator.simulate(sample_id)
        lead = [o for o in sample.objects if o.label == DetectionClass.HEAVY_METAL]
        print(
            f"\nsample {sample_id} ({sample.metadata.vehicle_type}): lead in scene: "
            f"{[(o.kind.value, o.zone.value if o.zone else '-') for o in lead] or 'none'}"
        )

        findings = inspector.inspect(sample, person_boxes=person_boxes(sample))

        for f in findings:
            thickness = f"{f.lead_equivalent_mm:.1f} mm Pb-equivalent" if f.kind.value == "high_z" else "opaque"
            print(
                f"  SUSPICIOUS {f.kind.value:7s} in {f.view.value:18s} at x={f.x_m:.2f} m, "
                f"{'y' if f.view.is_top else 'z'}={f.across_m:+.2f} m, area {f.area_m2 * 1e4:.0f} cm^2, {thickness}"
            )

        if not findings:
            print("  no unexplained heavy metal")

        flagged = {
            view: (
                np.array([f.box for f in findings if f.view == view]).reshape(-1, 4),
                np.full(sum(f.view == view for f in findings), int(DetectionClass.HEAVY_METAL)),
                np.ones(sum(f.view == view for f in findings)),
            )
            for view in VIEWS
        }
        plot_sample(sample, views=list(VIEWS), predictions=flagged, path=out / f"heavy_metal_{sample_id}.png")

    print(f"\nfigures (ground truth solid, analyzer findings dashed) written to {out}")


if __name__ == "__main__":
    main()
