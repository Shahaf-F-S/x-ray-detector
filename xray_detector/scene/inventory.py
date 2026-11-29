"""What scenes can be made of (`python -m xray_detector catalog`): vehicle models, bodies, threat models and kinds.

Names printed here are the names a scene settings file takes (`vehicle_models`, `bodies`, the kind tables).
"""

from collections.abc import Iterable
from typing import Final

from xray_detector.scene.assets.anatomy import anatomical_body, anatomy_available
from xray_detector.scene.assets.catalog import ANATOMY_FAMILY, HUMAN_FAMILY, AssetCatalog, AssetSplit
from xray_detector.scene.assets.humans import sample_body_shape
from xray_detector.scene.assets.real_threats import threat_keys, threat_records
from xray_detector.scene.assets.real_vehicles import available_keys, load_geometry, model_id_of, vehicle_split_of
from xray_detector.scene.assets.vehicles import VehicleType
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.randomizer import RandomizationConfig

SPLITS: Final = tuple(AssetSplit)
SPLIT_LETTERS: Final = {AssetSplit.TRAIN: "T", AssetSplit.VALIDATION: "V", AssetSplit.TEST: "E"}
"""Train, validation, tEst: the splits that draw a threat model."""


def compact(numbers: Iterable[int]) -> str:
    """Sorted numbers as ranges: 0-3, 7, 9-12."""
    ordered = sorted(numbers)
    parts: list[str] = []
    start = previous = None

    for n in ordered:
        if previous is not None and n == previous + 1:
            previous = n
            continue

        if start is not None:
            parts.append(f"{start}" if start == previous else f"{start}-{previous}")

        start = previous = n

    if start is not None:
        parts.append(f"{start}" if start == previous else f"{start}-{previous}")

    return ", ".join(parts)


def vehicle_lines() -> list[str]:
    """Converted real vehicles with the split that draws each one, then the procedural catalogue by type and
    split."""
    keys = available_keys()
    lines = [f"Real vehicles ({len(keys)} converted; each split draws its own models):"]

    if not keys:
        lines.append("  none: python -m xray_detector import-models converts the downloaded models (README)")

    for key in keys:
        g = load_geometry(key)
        lines.append(
            f"  {key:<28}{model_id_of(key, vehicle_type=g['vehicle_type']):<38}{g['vehicle_type']:<11}"
            f"{vehicle_split_of(key).value:<12}{len(g['seats'])} seats  {g['length']:.2f} m  {g['title']}"
        )

    catalog = AssetCatalog()
    lines += ["", "Procedural vehicles (used when no real vehicles are converted), id vehicle_<type>/<NNN>:"]

    for vehicle_type in VehicleType:
        family = f"vehicle_{vehicle_type.value}"
        splits = "  ".join(f"{s.value} {compact(catalog.variants(family, split=s))}" for s in SPLITS)
        lines.append(f"  {vehicle_type.value:<10}{splits}")

    return lines


def body_lines(details: bool = False, split: AssetSplit | None = None) -> list[str]:
    """Catalogue bodies by split; with `details`, every body's sex, age, stature and mass (slow: a few minutes for
    all of them, since each body is built)."""
    anatomical = anatomy_available()
    family = ANATOMY_FAMILY if anatomical else HUMAN_FAMILY
    kind = "anatomical (Anny + ICRP)" if anatomical else "procedural phantoms"
    catalog = AssetCatalog()
    lines = [f"Bodies ({catalog.count(family)} {kind}; a settings file's `bodies` takes these numbers):"]
    splits = [split] if split else list(SPLITS)

    for s in splits:
        variants = catalog.variants(family, split=s)
        lines.append(f"  {s.value:<11}{len(variants):>4}  {compact(variants)}")

    if not details:
        return lines

    lines += ["", f"  {'body':>5}  {'split':<11}{'sex':<8}{'age':>6}{'stature':>9}{'mass':>8}"]

    for s in splits:
        for variant in catalog.variants(family, split=s):
            lines.append(_body_line(variant, split=s, anatomical=anatomical))

    return lines


def _body_line(variant: int, split: AssetSplit, anatomical: bool) -> str:
    if anatomical:
        body = anatomical_body(variant)
        return (
            f"  {variant:>5}  {split.value:<11}{body.sex.value:<8}{body.age_years:>6.0f}{body.stature:>8.2f}m"
            f"{body.mass_kg:>6.0f}kg"
        )

    shape = sample_body_shape(variant)
    age = "child" if shape.is_child else "adult"
    return f"  {variant:>5}  {split.value:<11}{shape.sex.value:<8}{age:>6}{shape.stature:>8.2f}m{'-':>8}"


def threat_lines() -> list[str]:
    """Converted weapon and explosive models, with the splits that draw them."""
    records = threat_records()
    lines = [f"Threat models ({len(records)} converted; splits T = train, V = validation, E = test):"]

    if not records:
        lines.append("  none: python -m xray_detector import-models --only threats converts the downloaded pack")

    for key, record in sorted(records.items(), key=lambda item: (item[1]["kind"], item[0])):
        from_kind = {s for s in SPLITS if key in threat_keys(ObjectKind(record["kind"]), split=s)}
        splits = "".join(SPLIT_LETTERS[s] if s in from_kind else "-" for s in SPLITS)
        lines.append(f"  {key:<28}{record['kind']:<20}{splits:<6}{record['mass_kg']:>6.2f} kg  {record['title']}")

    return lines


def kind_lines(config: RandomizationConfig | None = None) -> list[str]:
    """The object kinds of each settings table, with their default weights."""
    config = config or RandomizationConfig()
    lines = ["Object kinds (settings tables, default relative weights):"]

    for table in ("weapon_kinds", "explosive_kinds", "clutter_kinds"):
        weights = getattr(config, table)
        lines.append(f"  [{table}] " + ", ".join(f"{k.value} {w:g}" for k, w in weights.items()))

    return lines
