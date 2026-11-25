"""Demo: one randomized scene - inventory of vehicle, occupants, cargo and threats, plus a schematic.

python demos/demo_scene.py --seed 16 --out outputs
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from xray_detector.data.visualization import CLASS_COLORS  # noqa: E402
from xray_detector.physics.materials import Material  # noqa: E402
from xray_detector.scene.randomizer import SceneRandomizer  # noqa: E402

METAL = frozenset({Material.STEEL, Material.CAST_IRON, Material.ALUMINIUM, Material.COPPER, Material.LEAD})
AXES = {"top (x-y)": (0, 1), "side (x-z)": (0, 2)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=16)
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    scene = SceneRandomizer().sample(np.random.default_rng(args.seed))
    model = scene.vehicle.model
    print(
        f"vehicle {model.model_id}: {model.vehicle_type.value}, {model.powertrain.value}, "
        f"{model.length:.2f} x {model.width:.2f} x {model.height:.2f} m, {len(scene.vehicle.solids)} solids, "
        f"fuel {scene.vehicle.options.fuel_level:.0%}, false floor {scene.vehicle.options.false_floor}"
    )
    print(f"zones: {sorted({z.kind.value for z in scene.vehicle.zones})}")

    for obj in scene.objects:
        label = obj.label.name if obj.label else "clutter"
        print(
            f"  {label:14s} {obj.kind.value:18s} zone={obj.zone.value if obj.zone else '-':16s} "
            f"centre={np.round(obj.center, 2)} solids={len(obj.solids)}"
        )

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    for ax, (title, (i, j)) in zip(axes, AXES.items()):
        for solid in scene.vehicle.solids:
            b = solid.aabb()
            ax.add_patch(
                Rectangle(
                    (b.minimum[i], b.minimum[j]),
                    b.size[i],
                    b.size[j],
                    fill=False,
                    linewidth=0.3,
                    edgecolor="#64748b" if solid.material in METAL else "#cbd5e1",
                )
            )

        for zone in scene.vehicle.zones:
            r = zone.region
            ax.add_patch(Rectangle((r.minimum[i], r.minimum[j]), r.size[i], r.size[j], alpha=0.08, color="#22c55e"))

        for obj in scene.objects:
            b = obj.bounds
            color = CLASS_COLORS.get(obj.label, "#94a3b8")
            ax.add_patch(Rectangle((b.minimum[i], b.minimum[j]), b.size[i], b.size[j], alpha=0.35, color=color))

        ax.set_xlim(-0.2, model.length + 0.2)
        ax.set_ylim(*(np.array([-1.2, 1.2]) if j == 1 else np.array([0.0, 2.3])))
        ax.set_aspect("equal")
        ax.set_title(f"{title}: vehicle parts (grey), zones (green), objects (coloured by label)", fontsize=9)

    fig.tight_layout()
    fig.savefig(out / "scene.png", dpi=130)
    print(f"wrote {out / 'scene.png'}")


if __name__ == "__main__":
    main()
