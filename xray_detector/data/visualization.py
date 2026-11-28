"""Rendering of scans, boxes and camera frames (matplotlib).

Transmission views use the security-screening convention: hue encodes the dual-energy ratio
A_low / A_high (orange = organic, green = mixed / light metal, blue = steel and heavier), brightness
encodes the transmitted intensity (dense = dark). Backscatter views are shown in grey scale
(bright = strong scatter from low-Z material near the surface).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import hsv_to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from xray_detector.cameras.camera import CameraCapture  # noqa: E402
from xray_detector.data.sample import HIGH_ENERGY, LOW_ENERGY, ScanSample, ViewImage  # noqa: E402
from xray_detector.scanner.geometry import Modality, ScanView  # noqa: E402
from xray_detector.scene.labels import DetectionClass  # noqa: E402

CLASS_COLORS: Final = {
    DetectionClass.OCCUPANT: "#38bdf8",
    DetectionClass.HIDDEN_PERSON: "#ef4444",
    DetectionClass.WEAPON: "#facc15",
    DetectionClass.EXPLOSIVE: "#d946ef",
    DetectionClass.HEAVY_METAL: "#a3e635",
}
RATIO_ORGANIC: Final = 1.08
"""Dual-energy ratio of thick organic material (water / tissue) for this detector."""
RATIO_METAL: Final = 1.45
"""Ratio from which material is shown as metal (thin to medium steel)."""
HUE_ORGANIC_DEG, HUE_METAL_DEG = 30.0, 220.0
DISPLAY_ATTENUATION: Final = 2.5
"""High-energy attenuation that is displayed at exp(-1) brightness."""
MIN_ATTENUATION_FOR_COLOR: Final = 0.05
BACKSCATTER_DISPLAY_MAX: Final = 1.0
VIEW_HEIGHT_M: Final = {
    ScanView.TRANSMISSION_SIDE: 2.6,
    ScanView.TRANSMISSION_TOP: 2.4,
    ScanView.BACKSCATTER_LEFT: 2.3,
    ScanView.BACKSCATTER_RIGHT: 2.3,
    ScanView.BACKSCATTER_TOP: 2.4,
}
"""Approximate physical height covered by each view (for panel proportions)."""

FINDING_COLOR: Final = "#fb923c"
"""Physics-based findings (heavy metal, filled cavities), drawn dotted with their description."""

Predictions = Mapping[ScanView, tuple[NDArray, NDArray, NDArray]]
Findings = Mapping[ScanView, Sequence[tuple[tuple[float, float, float, float], str]]]
"""Per view: (pixel box, text) of findings that are not detector classes."""


def dual_energy_rgb(image: NDArray) -> NDArray:
    """(2, H, W) attenuation -> (H, W, 3) pseudo-colour."""
    a_low, a_high = image[LOW_ENERGY], image[HIGH_ENERGY]
    coloured = a_high > MIN_ATTENUATION_FOR_COLOR
    ratio = np.where(coloured, a_low / np.maximum(a_high, MIN_ATTENUATION_FOR_COLOR), RATIO_ORGANIC)
    t = np.clip((ratio - RATIO_ORGANIC) / (RATIO_METAL - RATIO_ORGANIC), 0.0, 1.0)
    hue = (HUE_ORGANIC_DEG + t * (HUE_METAL_DEG - HUE_ORGANIC_DEG)) / 360.0
    saturation = 0.85 * np.clip(a_high / 0.5, 0.0, 1.0)
    value = np.clip(np.exp(-np.clip(a_high, 0.0, None) / DISPLAY_ATTENUATION), 0.03, 1.0)
    return hsv_to_rgb(np.stack([hue, saturation, value], axis=-1))


def backscatter_gray(image: NDArray) -> NDArray:
    return np.clip(image[0] / BACKSCATTER_DISPLAY_MAX, 0.0, 1.0) ** 0.7


def render_view(image: ViewImage) -> NDArray:
    return dual_energy_rgb(image.data) if image.view.modality == Modality.TRANSMISSION else backscatter_gray(image.data)


def draw_boxes(ax, boxes: NDArray, labels: NDArray, scores: NDArray | None = None, dashed: bool = False) -> None:
    for i, (box, label) in enumerate(zip(boxes, labels)):
        label = DetectionClass(int(label))
        color = CLASS_COLORS[label]
        x0, y0, x1, y1 = box
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=color,
                linewidth=1.4,
                linestyle="--" if dashed else "-",
            )
        )
        text = label.name.lower() + (f" {scores[i]:.2f}" if scores is not None else "")
        ax.text(x0, y0 - 2, text, color=color, fontsize=6, va="bottom")


def draw_findings(ax, findings: Sequence[tuple[tuple[float, float, float, float], str]]) -> None:
    for (x0, y0, x1, y1), text in findings:
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=FINDING_COLOR, linewidth=1.4, linestyle=":")
        )
        ax.text(x0, y1 + 2, text, color=FINDING_COLOR, fontsize=6, va="top")


def plot_sample(
    sample: ScanSample,
    views: list[ScanView] | None = None,
    predictions: Predictions | None = None,
    path: str | Path | None = None,
    include_difficult: bool = True,
    findings: Findings | None = None,
):
    """All (or the selected) views of a sample with ground truth (solid), predictions (dashed) and findings
    (dotted)."""
    views = views or list(sample.views)
    heights = [VIEW_HEIGHT_M[v] for v in views]
    fig, axes = plt.subplots(
        len(views), 1, figsize=(12, 1.6 * sum(heights)), gridspec_kw={"height_ratios": heights}, squeeze=False
    )
    m = sample.metadata
    fig.suptitle(
        f"sample {m.sample_id} | {m.vehicle_type} {m.powertrain} | {m.speed_kmh:.1f} km/h | "
        f"hidden={int(sample.hidden_flag)}",
        fontsize=9,
    )

    for ax, view in zip(axes[:, 0], views):
        image = sample.views[view]
        ax.imshow(render_view(image), aspect="auto", cmap="gray", interpolation="nearest")
        boxes, labels = sample.targets(view, include_difficult=include_difficult)
        draw_boxes(ax, boxes=boxes, labels=labels)

        if predictions and view in predictions:
            draw_boxes(ax, *predictions[view], dashed=True)

        if findings and view in findings:
            draw_findings(ax, findings[view])

        ax.set_title(
            f"{view.value}  {image.shape[1]}x{image.shape[2]} px, {image.column_pitch_m * 1e3:.0f} mm/column",
            fontsize=8,
            loc="left",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()

    if path:
        fig.savefig(path, dpi=130)
        plt.close(fig)

    return fig


def plot_cameras(capture: CameraCapture, detections: Mapping | None = None, path: str | Path | None = None):
    """Camera frames with ground-truth visible-person boxes (solid) and detections (dashed)."""
    fig, axes = plt.subplots(1, len(capture.frames), figsize=(5 * len(capture.frames), 3.4), squeeze=False)

    for ax, (position, frame) in zip(axes[0], capture.frames.items()):
        ax.imshow(frame.image, cmap="gray", vmin=0, vmax=255)

        for person in frame.persons.values():
            if person.box:
                x0, y0, x1, y1 = person.box
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#38bdf8", linewidth=1.2))

        for detection in (detections or {}).get(position, []):
            x0, y0, x1, y1 = detection.box
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#22c55e", linestyle="--"))

        ax.set_title(f"camera {position.value}", fontsize=9)
        ax.axis("off")

    fig.tight_layout()

    if path:
        fig.savefig(path, dpi=120)
        plt.close(fig)

    return fig
