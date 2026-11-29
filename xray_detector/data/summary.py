"""Plain-text summaries of stored samples and datasets (`python -m xray_detector info`).

Both work from the samples' JSON records, without loading the images, so a dataset of thousands of passages is
summarised in seconds.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Final

from xray_detector.data.sample import LIVE_SPLIT, ScanSample
from xray_detector.data.storage import SampleStore, sample_record
from xray_detector.scene.labels import THREAT_CLASSES, DetectionClass

PERCENT: Final = 100.0
TOP_ROWS: Final = 12
"""Rows of the per-model and per-kind tables in a dataset summary."""
OBJECT_HEADER: Final = (
    f"  {'#':>3}  {'class':<14}{'kind':<20}{'zone':<18}{'asset':<40}{'centre x, y, z [m]':<22}{'size [m]':<20}views"
)


def describe_sample(sample: ScanSample) -> str:
    """One passage: vehicle, scan conditions, views, cameras and every labelled object."""
    return describe_record(sample_record(sample))


def describe_record(record: dict[str, Any]) -> str:
    """One passage from its stored JSON record (`SampleStore.read_record`)."""
    md = record["metadata"]
    objects = record["objects"]
    # noinspection unresolved-references
    flags = {c: any(o["label"] == c.name for o in objects) for c in sorted(THREAT_CLASSES)}
    views = ", ".join(f"{name} {tuple(v['shape'])}" for name, v in record["views"].items())
    cameras = ", ".join(record["cameras"]["persons"]) if record["cameras"] else "none"
    seed = "-".join(str(s) for s in md["seed"]) or "-"
    # noinspection string-format
    vehicle = (
        f"  vehicle   {md['vehicle_length_m']:.2f} m long (live passage: model and options are not in the scan)"
        if md["split"] == LIVE_SPLIT
        else f"  vehicle   {md['vehicle_model_id']} ({md['vehicle_type']}, {md['powertrain']}), "
        f"{md['vehicle_length_m']:.2f} m; fuel {md['fuel_level'] * PERCENT:.0f} %, "
        f"false floor {_yes(md['false_floor'])}, spare wheel {_yes(md['spare_wheel'])}"
    )
    # noinspection unresolved-references
    lines = [
        f"Passage {md['sample_id']} ({md['split']} split, seed {seed})",
        vehicle,
        f"  scan      {md['speed_kmh']:.2f} km/h, lateral offset {md['lateral_offset_m']:+.3f} m "
        f"(sensor {md['measured_lateral_offset_m']:+.3f} m), plate {md['license_plate'] or '-'}",
        f"  views     {views}",
        f"  cameras   {cameras}",
        "  contents  " + ", ".join(f"{c.name.lower()} {_yes(present)}" for c, present in flags.items()),
        f"  objects   {len(objects)}",
    ]

    if objects:
        lines.append(OBJECT_HEADER)

    for o in objects:
        centre = ", ".join(f"{v:.2f}" for v in o["center_m"])
        size = " x ".join(f"{v:.2f}" for v in o["size_m"])
        lines.append(
            f"  {o['object_id']:>3}  {o['label']:<14}{o['kind']:<20}{o['zone'] or '-':<18}{o['asset_id']:<40}"
            f"{centre:<22}{size:<20}{len(o['boxes'])}"
        )

    return "\n".join(lines)


def describe_dataset(root: str | Path) -> str:
    """A dataset split: size, vehicles, how many passages carry each class, and the objects by kind and zone."""
    store = SampleStore(root)
    ids = store.sample_ids()

    if not ids:
        return f"{root}: no samples"

    records = [store.read_record(i) for i in ids]
    manifest = store.read_manifest() or {}
    passages = Counter()
    kinds, zones, models = Counter(), Counter(), Counter()

    for record in records:
        models[record["metadata"]["vehicle_model_id"]] += 1
        labels = {o["label"] for o in record["objects"]}
        passages.update(labels)
        passages["any threat"] += bool(labels & {c.name for c in THREAT_CLASSES})

        for o in record["objects"]:
            kinds[(o["label"], o["kind"])] += 1
            zones[(o["label"], o["zone"] or "-")] += 1

    n = len(records)
    lines = [
        f"{root}: {n} passages, ids {ids[0]}-{ids[-1]} ({manifest.get('split', '?')} split, seed "
        f"{manifest.get('base_seed', '?')}, views {', '.join(manifest.get('views', [])) or '?'}, "
        f"cameras {_yes(manifest.get('cameras', False))})",
        "",
        "Passages carrying each class:",
    ]

    for name in [c.name for c in DetectionClass] + ["any threat"]:
        lines.append(f"  {name.lower():<16}{passages[name]:>6}  {passages[name] / n * PERCENT:5.1f} %")

    lines += ["", f"Vehicle models ({len(models)}):"]
    lines += [f"  {model:<44}{count:>6}" for model, count in models.most_common(TOP_ROWS)]
    lines += ["", "Objects by class and kind:"]
    lines += [f"  {label.lower():<16}{kind:<22}{count:>6}" for (label, kind), count in sorted(kinds.items())]
    lines += ["", f"Most common hiding places (top {TOP_ROWS}):"]
    lines += [
        f"  {label.lower():<16}{zone:<22}{count:>6}"
        for (label, zone), count in zones.most_common(TOP_ROWS + len(DetectionClass))
        if label != DetectionClass.OCCUPANT.name
    ][:TOP_ROWS]
    return "\n".join(lines)


def _yes(flag: bool) -> str:
    return "yes" if flag else "no"
