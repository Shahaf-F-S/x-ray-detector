"""Demo: the stop cameras' heads against the 3-D detector's persons -> who is seen, who should be seen but is not.

The 3-D detector places every person in the vehicle frame. The occupant cameras' person detections become lines of
sight through the heads, and lines of two cameras that nearly meet give 3-D heads. A person counts as seen when a
head or a line of sight falls in the upper part of their box; a person in the cabin whose head is above the
window line but whom no camera sees is reported, as is a person the X-ray classes as concealed. The window line
comes from the scan (the roof height read from the side view): nothing here knows the vehicle's model.

The X-ray persons come from a trained 3-D detector (--weights) or, without weights, from the ground truth (an
oracle that isolates the fusion).

    python demos/demo_occupancy.py --ids 16 29 7 --out outputs
    python demos/demo_occupancy.py --ids 16 --weights runs/volume/best.pt --report runs/volume/test_report.json
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from xray_detector.cameras.camera import OCCUPANT_CAMERAS
from xray_detector.cameras.person_detection import SimulatedPersonDetector
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.visualization import plot_cameras, plot_sample
from xray_detector.scene.labels import DetectionClass
from xray_detector.volumetric.inference import GroundTruthDetector, VolumeScanDetector, project_detections
from xray_detector.volumetric.occupancy import OccupancyFusion, roof_height_m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", type=int, nargs="+", default=[16, 29, 7])
    parser.add_argument("--weights", help="trained 3-D detector (default: the ground-truth oracle)")
    parser.add_argument("--report", help="the detector's evaluate-volume report (operating thresholds)")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    simulator = SampleSimulator(SimulationConfig())
    device = simulator.portal.device
    detector = (
        VolumeScanDetector.from_weights(args.weights, report=args.report, device=device)
        if args.weights
        else GroundTruthDetector()
    )
    fusion = OccupancyFusion(simulator.rig)

    for sample_id in args.ids:
        sample = simulator.simulate(sample_id)
        found = detector.detect(sample)
        cameras = SimulatedPersonDetector(np.random.default_rng(sample_id))
        heads = {p: cameras.detect(f) for p, f in sample.cameras.frames.items() if p in OCCUPANT_CAMERAS}
        roof = roof_height_m(sample, portal=simulator.config.portal)
        report = fusion.fuse(
            found.decoded,
            [d for detections in heads.values() for d in detections],
            capture=sample.cameras,
            roof_height_m=roof,
        )
        hidden = sum(o.label == DetectionClass.HIDDEN_PERSON for o in sample.objects)
        print(
            f"\npassage {sample_id}: roof {roof:.2f} m, window line {fusion.settings.belt_share * roof:.2f} m; "
            f"truth: {hidden} hidden person(s); "
            f"{sum(len(d) for d in heads.values())} camera detections, {len(report.heads)} triangulated heads"
        )

        for person in report.persons:
            x, y, z = person.center_m
            state = (
                "HIDDEN (X-ray class)"
                if person.label == DetectionClass.HIDDEN_PERSON
                else (
                    "UNSEEN"
                    if person.unseen
                    else f"seen by {', '.join(person.seen_by) or 'nobody (below the windows)'}"
                )
            )
            print(
                f"  {person.label.name.lower():<14} score {person.score:.2f} at x {x:.2f} y {y:+.2f} z {z:.2f} m: {state}"
            )

        print(
            f"  -> {'OCCUPANCY ALARM' if report.alarm else 'consistent'} ({report.unexplained_heads} unexplained heads)"
        )
        plot_cameras(sample.cameras, detections=heads, path=out / f"occupancy_{sample_id}_cameras.png")
        plot_sample(
            sample,
            predictions=project_detections(sample, result=found, portal=simulator.portal.spec),
            path=out / f"occupancy_{sample_id}.png",
        )

    print(f"\nfigures in {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
