"""Demo: the lane pipeline end to end, and the inspection record.

Three kinds of passage are simulated: benign traffic, contraband in a normally empty space of the vehicle
(door, roof liner, dashboard, bumper, engine bay; half of it inside lead), and a hidden person. Each passage
goes through ALPR, make / model recognition, scan-based model verification, the scan detector, the heavy-
metal and empty-space checks and the occupancy reconciliation. Alarms and the complete inputs are recorded in
a compressed SQLite database, which is then searched by plate (tolerating a misread) and one passage is
re-analysed from its record.

The scan detector is the ground-truth oracle unless trained weights are given (--weights VIEW=PATH).

    python demos/demo_inspection.py --out outputs
    python demos/demo_inspection.py --weights transmission_top=runs/top_r50/best.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.visualization import plot_sample
from xray_detector.detection.empty_space import NORMALLY_EMPTY
from xray_detector.detection.model import GroundTruthDetector, MultiViewDetector
from xray_detector.detection.training import load_detector
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.labels import DetectionClass, ZoneKind
from xray_detector.scene.randomizer import RandomizationConfig, ShieldingRates, ThreatRates
from xray_detector.system.alarms import SECURITY_ALARMS
from xray_detector.system.database import InspectionDatabase
from xray_detector.system.pipeline import InspectionPipeline, InspectionResult

VIEWS = (ScanView.TRANSMISSION_TOP, ScanView.TRANSMISSION_SIDE)
SEED = 11
SCENARIOS = {
    "benign": (
        RandomizationConfig(
            threats=ThreatRates(hidden_person=0.0, weapon=0.0, explosive=0.0),
            shielding=ShieldingRates(given_threat=0.0, decoy=0.0),
        ),
        0,
    ),
    "cavity": (
        RandomizationConfig(
            threats=ThreatRates(hidden_person=0.0, weapon=1.0, explosive=0.0),
            uniform_zone_fraction=0.0,
            zone_weights={
                DetectionClass.HIDDEN_PERSON: {ZoneKind.CARGO_AREA: 1.0},
                DetectionClass.WEAPON: {kind: 1.0 for kind in NORMALLY_EMPTY},
                DetectionClass.EXPLOSIVE: {kind: 1.0 for kind in NORMALLY_EMPTY},
            },
            shielding=ShieldingRates(given_threat=0.5, decoy=0.0),
        ),
        2,
    ),
    "hidden_person": (
        RandomizationConfig(
            threats=ThreatRates(hidden_person=1.0, weapon=0.0, explosive=0.0),
            shielding=ShieldingRates(given_threat=0.0, decoy=0.0),
        ),
        1,
    ),
}
"""Scenario name: (randomization, sample id)."""


def describe(result: InspectionResult) -> None:
    print(
        f"  plate {result.plate.text} ({result.plate.confidence:.2f}), model {result.model_id} "
        f"(verified: {result.verification.verified}, scan mismatch "
        f"{min(result.verification.mismatch.values(), default=float('nan')):.2f})"
    )
    print(
        f"  alarm: {[r.name for r in result.alarm] or 'none'}"
        f" -> {'SECONDARY INSPECTION' if result.secondary_inspection else 'REFER' if result.referred else 'clear'}"
        f", evidence: {[e.name for e in result.evidence] or 'none'}"
    )

    for cavity in result.filled_cavities:
        print(
            f"    filled {cavity.zone}: {cavity.material.value}, {cavity.volume_m3 * 1e3:.2f} L at "
            f"x={cavity.center_m[0]:.2f} y={cavity.center_m[1]:+.2f} z={cavity.center_m[2]:.2f} m"
            f"{' - POSSIBLE LEAD COVER' if cavity.possible_lead_cover else ''}"
        )

    for finding in result.heavy_metal:
        print(f"    heavy metal ({finding.kind.value}) in {finding.view.value} at x={finding.x_m:.2f} m")

    if result.occupancy:
        print(f"    occupancy: {result.occupancy.visible_count} visible, {result.occupancy.scan_person_count} in scan")

    if result.blind_cavities:
        print(f"    not inspectable: {sorted(result.blind_cavities)}")

    print(f"  times: {', '.join(f'{k} {v:.2f}s' for k, v in result.timings_s.items())}")


def detector_for(weights: list[str], device: torch.device) -> MultiViewDetector | GroundTruthDetector:
    if not weights:
        return GroundTruthDetector(VIEWS)

    return MultiViewDetector(
        {ScanView(v): load_detector(p, device=device) for v, p in (w.split("=", 1) for w in weights)}, device
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--weights", nargs="*", default=[], metavar="VIEW=PATH")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    database_path = out / "demo_inspection.sqlite"
    database_path.unlink(missing_ok=True)

    portal = PortalSpec().with_views(*VIEWS)
    simulators = {
        name: SampleSimulator(
            SimulationConfig(split=AssetSplit.TEST, base_seed=SEED, portal=portal, randomization=randomization)
        )
        for name, (randomization, _) in SCENARIOS.items()
    }
    first = next(iter(simulators.values()))
    device = first.portal.device

    with InspectionDatabase(database_path) as database:
        pipeline = InspectionPipeline.simulated(
            portal,
            rig=first.rig,
            rng=np.random.default_rng(SEED),
            detector=detector_for(args.weights, device),
            database=database,
            device=device,
        )
        results = {}

        for name, (_, sample_id) in SCENARIOS.items():
            sample = simulators[name].simulate(sample_id)
            truth = [
                f"{o.label.name.lower()}:{o.kind.value}@{o.zone.value if o.zone else '-'}"
                for o in sample.objects
                if o.label != DetectionClass.OCCUPANT
            ]
            print(
                f"\n{name}: {sample.metadata.vehicle_model_id}, plate {sample.cameras.true_plate}, "
                f"contents {truth or 'occupants only'}"
            )
            results[name] = pipeline.inspect(sample)
            describe(results[name])
            plot_sample(
                sample,
                views=list(VIEWS),
                predictions=results[name].predictions(),
                path=out / f"inspection_{name}.png",
                findings=results[name].overlay(),
            )

        stats = database.storage()
        print(
            f"\nrecorded {stats.passages} passages: {stats.raw_bytes / 1e6:.1f} MB of inputs stored in "
            f"{stats.stored_bytes / 1e6:.1f} MB ({stats.compression_ratio:.2f}x)"
        )

        plate = results["cavity"].plate.text or ""
        misread = plate[:-1] + ("0" if plate[-1:] != "0" else "1")
        print(
            f"search '{misread}' (one character off): "
            f"{[(p.passage_id, p.plate) for p in database.find_by_plate(misread, max_edits=1)]}"
        )
        print(f"secondary inspections: {[(p.passage_id, p.plate) for p in database.passages(alarm=SECURITY_ALARMS)]}")

        passage = results["cavity"].passage_id
        again = pipeline.inspect(database.load_sample(passage), record=False)
        print(
            f"re-analysis of passage {passage} from its record: alarm {[r.name for r in again.alarm]} "
            f"(recorded: {[r.name for r in database.passage(passage).alarm]})"
        )

    print(f"\nfigures (ground truth solid, detections dashed, physics findings dotted) and {database_path} in {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
