"""Demo: the zero-shot vehicle identifier, the lane pipeline's optional record add-on, step by step on one passage.

1. **Input:** the front stop camera's near-infrared frame.
2. **What the identifier sees:** the whole frame padded to a square (a centre crop would cut off the sides of the
   vehicle) at the model's input size.
3. **How it decides:** the frame is compared with a text prompt per vehicle name of its vocabulary
   (`configs/vehicle_names.txt` plus the library vehicles' labels); the most similar name is the label.
4. **Output:** the recognised label, its confidence and the ranked alternatives, printed as JSON. The lane records
   the label and its confidence with the passage in the inspection database, next to the plate; the scan analysis
   does not use them.

Needs OpenCLIP (`pip install .[openclip]`; 1.7 GB of weights download from Hugging Face on first use).

    python demos/demo_vehicle_identification.py --data data/xray3d/test --id 7 --out renders/vehicle_identification.png
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from xray_detector.cameras.camera import CameraPosition  # noqa: E402
from xray_detector.cameras.vehicle_identification import ZeroShotVehicleIdentifier, letterboxed_input  # noqa: E402
from xray_detector.cameras.vehicle_labels import vehicle_label  # noqa: E402
from xray_detector.data.simulation import SampleSimulator, SimulationConfig  # noqa: E402
from xray_detector.data.storage import SampleStore  # noqa: E402
from xray_detector.scene.assets.catalog import AssetSplit  # noqa: E402

GREY_RANGE: Final = (0, 255)
DISPLAY: Final = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
"""Mean and deviation that leave the identifier's input in 0..1, for the figure."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="a stored split (default: simulate the passage)")
    parser.add_argument("--id", type=int, default=7)
    parser.add_argument("--vocabulary", help="vehicle names (default: configs/vehicle_names.txt)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="renders/vehicle_identification.png")
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.data:
        capture = SampleStore(args.data).read_cameras(args.id)

    else:
        capture = SampleSimulator(SimulationConfig(split=AssetSplit.TEST), device=device).simulate(args.id).cameras

    frame = capture.frames[CameraPosition.FRONT].image
    print(f"input: front camera frame {frame.shape[1]} x {frame.shape[0]} px, grey {frame.dtype}")
    print(f"  truth (simulation only): {vehicle_label(capture.true_model_id)}")

    identifier = ZeroShotVehicleIdentifier.from_vocabulary(args.vocabulary, device=device)
    size = identifier.encoder.input_size
    seen = letterboxed_input(frame, size=size, mean=DISPLAY[0], std=DISPLAY[1])
    print(f"  identifier input {tuple(seen.shape)}: the whole frame padded to a square ({identifier.settings.model})")
    print(f"  vocabulary: {len(identifier.labels)} vehicle names")
    identification = identifier.identify(capture)
    print("\nidentification, recorded with the passage as vehicle and vehicle_confidence:")
    print(json.dumps(asdict(identification), indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.2))
    axes[0].imshow(frame, cmap="gray", vmin=GREY_RANGE[0], vmax=GREY_RANGE[1])
    axes[0].set_title("input: front camera frame", fontsize=9)
    axes[1].imshow(seen[0].permute(1, 2, 0).mean(dim=2).numpy(), cmap="gray")
    axes[1].set_title(f"what the identifier sees ({size} x {size})", fontsize=9)
    labels = [label for label, _ in identification.candidates][::-1]
    scores = [score for _, score in identification.candidates][::-1]
    axes[2].barh(labels, scores, color="#3b6fd8")
    axes[2].set_xlim(0.0, 1.0)
    axes[2].set_title(f"ranked names (truth: {vehicle_label(capture.true_model_id)})", fontsize=9)

    for ax in axes[:2]:
        ax.set_xticks([])
        ax.set_yticks([])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
