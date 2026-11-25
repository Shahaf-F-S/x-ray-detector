"""Demo: visible-occupant cameras vs persons in the scan -> counts, matches and suspected hidden persons.

Person detections in the scan come from a trained top-view detector (--weights) or, without weights,
from the ground-truth boxes (an oracle that isolates the reconciliation logic).

    python demos/demo_occupancy.py --ids 16 29 7 --out outputs
    python demos/demo_occupancy.py --ids 16 --weights runs/top_r50/best.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from xray_detector.cameras.occupancy import CameraOccupantLocator, OccupancyReconciler, ScanPersonLocator
from xray_detector.cameras.person_detection import SimulatedPersonDetector
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.visualization import plot_cameras, plot_sample
from xray_detector.detection.model import MultiViewDetector
from xray_detector.detection.training import load_detector
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.vehicles import build_vehicle, model_from_id
from xray_detector.scene.labels import DetectionClass

VIEW = ScanView.TRANSMISSION_TOP
MIN_PERSON_SCORE = 0.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=int, nargs="+", default=[16, 29, 7])
    parser.add_argument("--weights", help="trained top-view detector (otherwise ground-truth scan boxes)")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    simulator = SampleSimulator(SimulationConfig(portal=PortalSpec().with_views(VIEW)))
    device = simulator.portal.device
    detector = MultiViewDetector({VIEW: load_detector(args.weights, device=device)}, device) if args.weights else None
    camera_locator = CameraOccupantLocator(simulator.rig)
    scan_locator = ScanPersonLocator(simulator.portal.spec.views[VIEW].fan)
    reconciler = OccupancyReconciler()

    for sample_id in args.ids:
        sample = simulator.simulate(sample_id)
        # Make/model recognition gives the seat layout of the vehicle.
        seats = build_vehicle(model_from_id(sample.metadata.vehicle_model_id)).seats
        person_detector = SimulatedPersonDetector(np.random.default_rng(sample_id))
        detections = {p: person_detector.detect(f) for p, f in sample.cameras.frames.items()}
        visible, unexplained = camera_locator.locate(
            [d for ds in detections.values() for d in ds],
            seats,
            sample.cameras.measured_pose,
            sample.cameras.vehicle_length_m,
        )

        if detector:
            boxes, labels, scores = detector.predict(sample)[VIEW]
            keep = scores >= MIN_PERSON_SCORE
            boxes, labels, scores = boxes[keep], labels[keep], scores[keep]

        else:
            boxes, labels = sample.targets(VIEW, include_difficult=True)
            scores = np.ones(len(labels))

        scanned = scan_locator.locate(
            boxes, labels, scores, sample.views[VIEW], sample.metadata.measured_lateral_offset_m
        )
        report = reconciler.reconcile(visible, scanned=scanned, unexplained_camera_detections=unexplained)

        truth = {c.name: sample.count(c) for c in DetectionClass}
        print(f"\nsample {sample_id} ({sample.metadata.vehicle_type}) ground truth: {truth}")
        print(
            f"  cameras: {report.visible_count} visible at {[p.seat.value for p in visible]}"
            f" (+{unexplained} unexplained detections)"
        )
        print(
            f"  scan:    {report.scan_person_count} persons, matched {len(report.matched)}, "
            f"excess {report.excess_persons}, ALARM={report.alarm}"
        )

        for person in report.unexplained_in_scan:
            print(
                f"    suspected hidden person at x={person.x_m:.2f} m, y={person.y_m:+.2f} m "
                f"(scan class {person.label.name})"
            )

        plot_cameras(sample.cameras, detections, path=out / f"occupancy_cameras_{sample_id}.png")
        plot_sample(
            sample,
            views=[VIEW],
            predictions={VIEW: (boxes, labels, scores)} if detector else None,
            path=out / f"occupancy_scan_{sample_id}.png",
        )

    print(f"\nfigures written to {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
