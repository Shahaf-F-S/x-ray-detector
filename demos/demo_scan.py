"""Demo: full portal scan of one sample - all five views with exact labels, stop-camera frames, timing.

python demos/demo_scan.py --id 16 --out outputs            # reference resolution (GPU recommended)
python demos/demo_scan.py --id 16 --scale 4 --device cpu   # 4x coarser preview on the CPU
"""

import argparse
import time
from pathlib import Path

import torch

from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.visualization import plot_cameras, plot_sample
from xray_detector.scanner.portal import PortalSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=int, default=16, help="sample index (fully determines the scene)")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    portal = PortalSpec() if args.scale == 1.0 else PortalSpec().scaled(args.scale)
    simulator = SampleSimulator(SimulationConfig(portal=portal), torch.device(args.device) if args.device else None)
    start = time.perf_counter()
    sample = simulator.simulate(args.id)
    elapsed = time.perf_counter() - start

    m = sample.metadata
    print(
        f"sample {m.sample_id}: {m.vehicle_type} {m.powertrain}, {m.speed_kmh:.1f} km/h, lateral "
        f"{m.lateral_offset_m:+.3f} m, simulated in {elapsed:.2f} s on {simulator.portal.device}"
    )

    for view, image in sample.views.items():
        print(f"  {view.value:18s} image {image.shape} float32, {image.column_pitch_m * 1000:.0f} mm/column")

    print("objects (label, kind, zone) and per-view boxes [x0, y0, x1, y1] (visibility):")

    for obj in sample.objects:
        print(f"  {obj.label.name:14s} {obj.kind.value:18s} {obj.zone.value if obj.zone else '-'}")

        for view, box in obj.boxes.items():
            flag = " difficult" if box.difficult else ""
            print(f"      {view.value:18s} {[round(v) for v in box.box]} ({box.visibility:.2f}){flag}")

    print(
        f"image-level flag hidden={int(sample.hidden_flag)}  "
        f"{dict((k.name, v) for k, v in sample.threat_flags.items())}"
    )
    plot_sample(sample, path=out / f"scan_{args.id}.png")

    if sample.cameras:
        plot_cameras(sample.cameras, path=out / f"cameras_{args.id}.png")

    print(f"wrote {out / f'scan_{args.id}.png'} and the camera frames")


if __name__ == "__main__":
    main()
