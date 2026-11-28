"""Demo: vehicle make / model recognition, the lane pipeline's optional add-on, step by step on one passage.

1. **Input:** the front stop camera's near-infrared frame.
2. **What the identifier sees:** the classifier the frame resized to 224 x 224; the zero-shot identifier the whole
   frame padded to a square (a centre crop would cut off the sides of the vehicle).
3. **Output:** the recognised label, its confidence and the ranked alternatives, printed as JSON. The lane records
   the label and its confidence with the passage, next to the plate; the scan analysis does not use them.

Identifiers (--identifier): `simulated` (the sensor model of simulated passages: 93 % top-1, confusions within the
vehicle type), `classifier` (a `train-identifier` run, --classifier-run) or `zero-shot` (OpenCLIP: any vehicle of
its vocabulary, `pip install .[openclip]`).

    python demos/demo_vehicle_identification.py --data data/xray3d/test --id 7 --out renders/vehicle_identification.png
    python demos/demo_vehicle_identification.py --data data/xray3d/test --id 7 --identifier zero-shot
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from xray_detector.cameras.camera import CameraPosition  # noqa: E402
from xray_detector.cameras.vehicle_identification import (  # noqa: E402
    IdentifierKind,
    IdentifierOptions,
    ZeroShotSettings,
    classifier_input,
    letterboxed_input,
    make_identifier,
)
from xray_detector.cameras.vehicle_labels import vehicle_label  # noqa: E402
from xray_detector.data.simulation import SampleSimulator, SimulationConfig  # noqa: E402
from xray_detector.data.storage import SampleStore  # noqa: E402
from xray_detector.scene.assets.catalog import AssetSplit  # noqa: E402

SEED: Final = 7
GREY_RANGE: Final = (0, 255)
ZERO_SHOT_INPUT: Final = 224
"""Input size of the default zero-shot model (ViT-L/14), for the figure."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="a stored split (default: simulate the passage)")
    parser.add_argument("--id", type=int, default=7)
    parser.add_argument(
        "--identifier", choices=[k.value for k in IdentifierKind], default=IdentifierKind.SIMULATED.value
    )
    parser.add_argument("--classifier-run", help="a train-identifier run folder (the classifier)")
    parser.add_argument("--vocabulary", help="open vocabulary of the zero-shot identifier")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="renders/vehicle_identification.png")
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.data:
        capture = SampleStore(args.data).read_cameras(args.id)

    else:
        capture = SampleSimulator(SimulationConfig(split=AssetSplit.TEST), device=device).simulate(args.id).cameras

    frame = capture.frames[CameraPosition.FRONT].image
    kind = IdentifierKind(args.identifier)
    print(f"input: front camera frame {frame.shape[1]} x {frame.shape[0]} px, grey {frame.dtype}")
    print(f"  truth (simulation only): {vehicle_label(capture.true_model_id)}")

    if kind == IdentifierKind.ZERO_SHOT:
        seen = letterboxed_input(frame, size=ZERO_SHOT_INPUT, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
        print(f"  zero-shot input {tuple(seen.shape)}: the whole frame padded to a square ({ZeroShotSettings().model})")

    else:
        seen = classifier_input(frame)
        print(f"  classifier input {tuple(seen.shape)}: resized to 224 x 224, ImageNet-normalised")

    options = IdentifierOptions(classifier_run=args.classifier_run, vocabulary=args.vocabulary)
    identifier = make_identifier(kind, rng=np.random.default_rng(SEED), options=options, device=device)
    identification = identifier.identify(capture)
    print(f"\nidentification ({kind.value}), recorded with the passage as vehicle and vehicle_confidence:")
    print(json.dumps(asdict(identification), indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.2))
    axes[0].imshow(frame, cmap="gray", vmin=GREY_RANGE[0], vmax=GREY_RANGE[1])
    axes[0].set_title("input: front camera frame", fontsize=9)
    axes[1].imshow(seen[0].permute(1, 2, 0).mean(dim=2).numpy(), cmap="gray")
    axes[1].set_title(f"what the {kind.value} identifier sees", fontsize=9)
    labels = [label for label, _ in identification.candidates][::-1]
    scores = [score for _, score in identification.candidates][::-1]
    axes[2].barh(labels, scores, color="#3b6fd8")
    axes[2].set_xlim(0.0, 1.0)
    axes[2].set_title(f"ranked labels (truth: {vehicle_label(capture.true_model_id)})", fontsize=9)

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
