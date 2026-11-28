"""Demo: a live lane, from the controller's event stream to decisions, as a real lane would run.

The lane controller is played by a simulation (or by a stored dataset with --replay). It reports what a real
controller reports: the passage start and end, light-curtain crossings of the bumpers, radar speed, the lateral
position, the stop cameras' frames and, per view, blocks of raw detector lines. The demo
1. wraps that feed to show the event stream a real controller must deliver (the integration contract);
2. assembles every passage from its events (calibration, speed integration, resampling onto the program's grid);
3. analyses passages in the inspector's worker thread while the next one is acquired: the 3-D detector at the
   operating point of its evaluation report and, with --add-ons, the lane's optional add-ons: the plate reader
   and the occupancy fusion with the stop cameras (their simulated sensor models here) and, with
   --identify-vehicles, the zero-shot vehicle identifier, whose make and model go into the record;
4. renders each passage with an alarm, its detections projected into every view, and prints a tally.

Nothing in the analysis needs the vehicle's make or model: the passage is assembled from the controller's events
alone, and the detector reads the scan alone.

    python demos/demo_realtime.py --weights runs/volume/best.pt --report runs/volume/test_report.json
    python demos/demo_realtime.py --weights runs/volume/best.pt --replay data/xray3d/test --count 8 --add-ons
"""

import argparse
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import numpy as np

from xray_detector.cameras.person_detection import SimulatedPersonDetector
from xray_detector.cameras.plate_reading import SimulatedPlateReader
from xray_detector.cameras.vehicle_identification import ZeroShotVehicleIdentifier
from xray_detector.data.simulation import SimulationConfig
from xray_detector.data.visualization import plot_sample
from xray_detector.realtime import (
    Lane,
    LaneEvent,
    LaneFeed,
    LinesAcquired,
    LiveInspector,
    LiveResult,
    PassageEnded,
    ReplayLaneFeed,
    SimulatedLaneFeed,
)
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.labels import DetectionClass

SEED: Final = 7
MS_PER_S: Final = 1000.0


class CountingFeed:
    """Passes a lane feed through and counts its events per passage: what a real controller has to deliver."""

    def __init__(self, feed: LaneFeed) -> None:
        self.feed = feed
        self.counts: Counter = Counter()

    def events(self) -> Iterator[LaneEvent]:
        for event in self.feed.events():
            key = (
                f"{type(event).__name__}({event.view.value})"
                if isinstance(event, LinesAcquired)
                else type(event).__name__
            )
            self.counts[key] += 1

            if isinstance(event, PassageEnded):
                print(
                    "  controller events of the passage: "
                    + ", ".join(f"{k} x{n}" for k, n in sorted(self.counts.items()))
                )
                self.counts.clear()

            yield event


def report_result(result: LiveResult, inspector: LiveInspector, truth: dict, out: Path) -> None:
    print(result.summary())
    threats = [o for o in truth.get(result.sample.metadata.sample_id, []) if o.label != DetectionClass.OCCUPANT]
    print("  truth: " + (", ".join(f"{o.label.name.lower()} ({o.kind.value})" for o in threats) or "no threat"))

    if result.alarm and result.inspection is not None:
        path = out / f"live_passage_{result.sample.metadata.sample_id}.png"
        plot_sample(result.sample, predictions=result.inspection.view_boxes, path=path)
        print(f"  rendered {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="trained 3-D detector")
    parser.add_argument("--report", help="the detector's evaluate-volume report (operating thresholds)")
    parser.add_argument("--replay", help="a stored dataset split to deliver as the live feed (default: simulate)")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--add-ons", action="store_true", help="plate reader and occupancy fusion (simulated)")
    parser.add_argument("--identify-vehicles", action="store_true", help="the zero-shot vehicle identifier add-on")
    parser.add_argument("--out", default="renders/live")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.replay:
        source = ReplayLaneFeed(args.replay, ids=range(args.count))

    else:
        source = SimulatedLaneFeed(SimulationConfig(split=AssetSplit.TEST, base_seed=SEED), count=args.count)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    inspector = LiveInspector.create(
        weights=args.weights,
        report=args.report,
        plate_reader=SimulatedPlateReader(rng) if args.add_ons else None,
        identifier=ZeroShotVehicleIdentifier.from_vocabulary() if args.identify_vehicles else None,
        person_detector=SimulatedPersonDetector(rng) if args.add_ons else None,
        device=args.device,
    )
    results = []

    for result in Lane(CountingFeed(source), inspector=inspector).run():
        report_result(result, inspector=inspector, truth=source.truth, out=out)
        results.append(result)

    decisions = Counter(r.decision for r in results)
    latency = np.mean([r.latency_s for r in results]) * MS_PER_S
    print(
        f"\n{len(results)} passages: "
        + ", ".join(f"{d} {n}" for d, n in decisions.items())
        + f"; mean time from passage end to decision {latency:.0f} ms (queueing behind earlier passages included)"
    )


if __name__ == "__main__":
    main()
