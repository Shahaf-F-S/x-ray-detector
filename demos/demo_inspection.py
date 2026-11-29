"""Demo: the lane pipeline end to end, and the inspection record.

Three kinds of passage are simulated: benign traffic, contraband in a normally empty space of the vehicle (door,
roof liner, dashboard, bumper, engine bay; half of it inside lead), and a hidden person. Each passage goes
through the 3-D detector, which reads the scan alone, and the pipeline's add-ons: the occupancy fusion with the
stop cameras and the plate reader (simulated sensor models here) and, with --identify-vehicles, the zero-shot vehicle
identifier. Alarms, the plate, the recognised vehicle and the complete inputs are recorded in a compressed SQLite
database, which is then searched by plate (tolerating a misread) and one passage is re-analysed from its record.

The detector is the ground-truth oracle unless trained weights are given, which isolates the rest of the lane.

    python demos/demo_inspection.py --out outputs
    python demos/demo_inspection.py --weights runs/volume/best.pt --report runs/volume/test_report.json
    python demos/demo_inspection.py --identify-vehicles             # OpenCLIP's weights download on first use
"""

import argparse
from pathlib import Path
from typing import Final

import numpy as np
import torch

from xray_detector.cameras.person_detection import SimulatedPersonDetector
from xray_detector.cameras.plate_reading import SimulatedPlateReader
from xray_detector.cameras.vehicle_identification import ZeroShotVehicleIdentifier
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.visualization import plot_sample
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.labels import NORMALLY_EMPTY, DetectionClass, ZoneKind
from xray_detector.scene.randomizer import RandomizationConfig, ShieldingRates, ThreatRates
from xray_detector.system.alarms import SECURITY_ALARMS
from xray_detector.system.database import InspectionDatabase
from xray_detector.system.pipeline import InspectionPipeline, InspectionResult
from xray_detector.volumetric.inference import GroundTruthDetector, PassageDetector, VolumeScanDetector

SEED: Final = 11
SCENARIOS: Final = {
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
    vehicle = f", vehicle {result.vehicle} ({result.identification.confidence:.2f})" if result.identification else ""
    print(f"  plate {result.plate.text} ({result.plate.confidence:.2f}){vehicle}, roof {result.roof_height_m:.2f} m")
    print(
        f"  alarm: {[r.name for r in result.alarm] or 'none'}"
        f" -> {'SECONDARY INSPECTION' if result.secondary_inspection else 'REFER' if result.referred else 'clear'}"
    )
    print("  " + result.detections.summary().replace("\n", "\n  "))

    if result.occupancy:
        unseen = sum(p.unseen for p in result.occupancy.persons)
        print(
            f"    occupancy: {len(result.occupancy.persons)} persons in the scan, {len(result.occupancy.heads)} heads "
            f"seen by the cameras, {unseen} unseen"
        )

    print(f"  times: {', '.join(f'{k} {v:.2f}s' for k, v in result.timings_s.items())}")


def detector_for(weights: str | None, report: str | None, device: torch.device) -> PassageDetector:
    if not weights:
        return GroundTruthDetector()

    return VolumeScanDetector.from_weights(weights, report=report, device=device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--weights", help="trained 3-D detector (default: the ground-truth oracle)")
    parser.add_argument("--report", help="the detector's evaluate-volume report (operating thresholds)")
    parser.add_argument("--identify-vehicles", action="store_true", help="add the zero-shot vehicle identifier")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    database_path = out / "demo_inspection.sqlite"
    database_path.unlink(missing_ok=True)

    portal = PortalSpec()
    simulators = {
        name: SampleSimulator(
            SimulationConfig(split=AssetSplit.TEST, base_seed=SEED, portal=portal, randomization=randomization)
        )
        for name, (randomization, _) in SCENARIOS.items()
    }
    first = next(iter(simulators.values()))
    device = first.portal.device

    with InspectionDatabase(database_path) as database:
        rng = np.random.default_rng(SEED)
        pipeline = InspectionPipeline(
            detector_for(args.weights, report=args.report, device=device),
            plate_reader=SimulatedPlateReader(rng),
            identifier=ZeroShotVehicleIdentifier.from_vocabulary(device=device) if args.identify_vehicles else None,
            person_detector=SimulatedPersonDetector(rng),
            rig=first.rig,
            portal=portal,
            database=database,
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
            plot_sample(sample, predictions=results[name].view_boxes, path=out / f"inspection_{name}.png")

        stats = database.storage()
        print(
            f"\nrecorded {stats.passages} passages: {stats.raw_bytes / 1e6:.1f} MB of inputs stored in "
            f"{stats.stored_bytes / 1e6:.1f} MB ({stats.compression_ratio:.2f}x)"
        )

        plate = results["cavity"].plate.text or ""
        misread = plate[:-1] + ("0" if plate[-1:] != "0" else "1")
        print(
            f"search '{misread}' (one character off): "
            f"{[(p.passage_id, p.plate, p.vehicle) for p in database.find_by_plate(misread, max_edits=1)]}"
        )
        print(f"secondary inspections: {[(p.passage_id, p.plate) for p in database.passages(alarm=SECURITY_ALARMS)]}")

        passage = results["cavity"].passage_id
        again = pipeline.inspect(database.load_sample(passage), record=False)
        print(
            f"re-analysis of passage {passage} from its record: alarm {[r.name for r in again.alarm]} "
            f"(recorded: {[r.name for r in database.passage(passage).alarm]})"
        )

    print(f"\nfigures (ground truth solid, detections dashed) and {database_path} in {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
