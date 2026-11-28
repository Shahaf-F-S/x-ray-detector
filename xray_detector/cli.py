"""Command line: `python -m xray_detector <command> ...` (or the `xray-detector` script).

spec      print the physical portal specification with derived pixel sizes, photon counts and dose
settings  write a scene settings file (what passages contain) with every default, to edit
catalog   list the vehicle models, bodies, threat models and object kinds scenes are made of
generate  simulate a dataset split to disk (--settings: a scene settings file)
info      summarise a stored dataset, or describe one of its passages
render    draw a stored or freshly simulated sample (all views, boxes, camera frames)
evaluate-checks  calibrate the physics checks on validation passages, report them on held-out test passages
separability     how well the portal's material signature tells explosives from look-alike goods
records   query the inspection database (plate, time, alarms), render a passage, purge old records
view      browse stored datasets and the vehicle / body models in a local web viewer
train-volume     train the 3-D detector on all views (stored dataset with model priors)
evaluate-volume  evaluate a 3-D detector: 3-D average precision, passage-level detection, camera fusion
report    read an evaluate-volume report in plain language
train-identifier     train the closed-set vehicle classifier on stored front frames
evaluate-identifier  compare vehicle identifiers (simulated, classifier, zero-shot): accuracy, speed, memory
live      run the real-time lane: a live (simulated or replayed) feed through the 3-D detector and lane pipeline
"""

import argparse
import json
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from enum import Enum
from functools import partial
from pathlib import Path

import anny
import numpy as np
import torch

from xray_detector.cameras.identifier_evaluation import describe_identifiers, evaluate_identifier, stored_captures
from xray_detector.cameras.identifier_training import IdentifierTrainingConfig, train_image_identifier
from xray_detector.cameras.vehicle_identification import (
    CLASSIFIER_MODEL_IDS,
    CLASSIFIER_WEIGHTS,
    IdentifierKind,
    IdentifierOptions,
    make_identifier,
)
from xray_detector.data.generation import generate_dataset
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.storage import SampleStore, StoredSamples
from xray_detector.data.summary import describe_dataset, describe_record
from xray_detector.data.visualization import plot_cameras, plot_sample
from xray_detector.detection.check_evaluation import CheckEvaluator, calibrate, report, save_outcomes
from xray_detector.detection.model_prior import ModelPriorProvider, UnrecognizedSamples
from xray_detector.detection.reference import ReferenceScans
from xray_detector.detection.separability import DEFAULT_MASS_G_CM2, DEFAULT_STEEL_MM, compare, format_table, signatures
from xray_detector.importers.anatomy_rig import Sex as AnatomySex
from xray_detector.importers.anatomy_rig import rig_anatomy, write_rig
from xray_detector.importers.fe_vehicle import REAL_VEHICLE_SOURCES, donor_kits, import_vehicle, write_asset
from xray_detector.importers.threat_models import THREAT_SOURCES, import_threat, write_threat
from xray_detector.realtime import Lane, LiveInspector, ReplayLaneFeed, SimulatedLaneFeed
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scanner.report import portal_report
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.real_threats import THREATS_FOLDER
from xray_detector.scene.assets.real_vehicles import CONVERTED_FOLDER, EXTERNAL_ENV, external_root
from xray_detector.scene.inventory import body_lines, kind_lines, threat_lines, vehicle_lines
from xray_detector.scene.labels import DetectionClass
from xray_detector.scene.settings import load_scene_settings, settings_template
from xray_detector.system.alarms import REFERRALS, SECURITY_ALARMS, AlarmReason, Evidence
from xray_detector.system.database import InspectionDatabase, PassageSummary
from xray_detector.viewer.server import DEFAULT_HOST, DEFAULT_PORT, serve
from xray_detector.volumetric.dataset import VolumeAugmentation, VolumeDataset
from xray_detector.volumetric.evaluation import OPERATING_FALSE_ALARM_RATES, describe_report
from xray_detector.volumetric.evaluation import evaluate as evaluate_volume
from xray_detector.volumetric.evaluation import predict as volume_predict
from xray_detector.volumetric.model import VolumeModelConfig
from xray_detector.volumetric.occupancy import FusionSettings, evaluate_occupancy
from xray_detector.volumetric.training import VolumeTrainer, VolumeTrainingConfig, load_volume_detector
from xray_detector.volumetric.training import make_loader as make_volume_loader

DEFAULT_DATABASE = "records/inspections.sqlite"
LIBRARY_ONLY = "zero-shot-library"
"""Evaluation variant: the zero-shot identifier over the library's labels only (no open vocabulary)."""
EMPTY_VOCABULARY = Path(__file__).resolve().parents[1] / "configs" / "empty_vocabulary.txt"


def _simulation_config(args: argparse.Namespace, split: str) -> SimulationConfig:
    portal = PortalSpec()

    if getattr(args, "views", None):
        portal = portal.with_views(*[ScanView(v) for v in args.views])

    if getattr(args, "scale", 1.0) != 1.0:
        portal = portal.scaled(args.scale)

    config = SimulationConfig(split=AssetSplit(split), base_seed=args.seed, portal=portal)

    if getattr(args, "settings", None):
        config = replace(config, randomization=load_scene_settings(args.settings))

    return replace(config, cameras=None) if getattr(args, "no_cameras", False) else config


def cmd_spec(args: argparse.Namespace) -> None:
    print(portal_report(PortalSpec().scaled(args.scale) if args.scale != 1.0 else PortalSpec()))


def cmd_generate(args: argparse.Namespace) -> None:
    config = _simulation_config(args, args.split)
    prepare = None

    if args.unrecognized and not args.model_prior:
        raise SystemExit("--unrecognized needs --model-prior (it decides which passages get no prior)")

    if args.model_prior:
        references = ReferenceScans(config.portal, device=torch.device(args.device) if args.device else None)
        prepare = ModelPriorProvider(references, unrecognized_share=args.unrecognized, seed=args.seed).attach

    generate_dataset(
        config,
        root=args.out,
        n_samples=args.count,
        start_id=args.start,
        workers=args.workers,
        device=args.device,
        prepare=prepare,
    )


def cmd_render(args: argparse.Namespace) -> None:
    if args.data:
        sample = SampleStore(args.data).read(args.id)

    else:
        sample = SampleSimulator(_simulation_config(args, args.split)).simulate(args.id)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_sample(sample, path=out)

    if sample.cameras:
        plot_cameras(sample.cameras, path=out.with_name(out.stem + "_cameras.png"))

    print(f"wrote {out}")


def cmd_separability(args: argparse.Namespace) -> None:
    table = format_table(
        compare(signatures(mass_g_cm2=args.mass, steel_m=args.steel_mm / 1000.0)),
        mass_g_cm2=args.mass,
        steel_mm=args.steel_mm,
    )
    print(table)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table + "\n", encoding="utf-8")
        print(f"wrote {out}")


def cmd_evaluate_checks(args: argparse.Namespace) -> None:
    out = Path(args.out)
    evaluator = CheckEvaluator()
    validation = evaluator.outcomes(AssetSplit.VALIDATION, seed=args.validation_seed, count=args.count)
    save_outcomes(validation, out / "validation_outcomes.json")
    thresholds = calibrate(validation, false_alarm_rate=args.false_alarm_rate, referral_rate=args.referral_rate)
    test = evaluator.outcomes(AssetSplit.TEST, seed=args.test_seed, count=args.count)
    save_outcomes(test, out / "test_outcomes.json")
    reports = {"validation": report(validation, thresholds), "test": report(test, thresholds)}
    (out / "report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports["test"], indent=2))


def _decision(alarm: AlarmReason) -> str:
    return "SECONDARY" if alarm & SECURITY_ALARMS else "REFER" if alarm & REFERRALS else "clear"


def _flags(alarm: AlarmReason, evidence: Evidence) -> str:
    reasons = ",".join(r.name for r in alarm) or "-"
    observed = ",".join(e.name.lower() for e in evidence)
    return f"{reasons}  [evidence: {observed}]" if observed else reasons


def _print_passage(passage: PassageSummary) -> None:
    print(
        f"{passage.passage_id:>6}  {passage.recorded_at:%Y-%m-%d %H:%M:%S}  {passage.lane:<8} "
        f"{passage.plate or '?':<10} ({passage.plate_confidence:.2f})  {passage.model_id or '?':<22} "
        f"{_decision(passage.alarm):<9}  {_flags(passage.alarm, evidence=passage.evidence)}"
    )


def cmd_records(args: argparse.Namespace) -> None:
    with InspectionDatabase(args.db) as database:
        if args.purge_days is not None:
            cutoff = datetime.now(UTC) - timedelta(days=args.purge_days)
            print(f"purged {database.purge_older_than(cutoff)} passages recorded before {cutoff:%Y-%m-%d %H:%M}")

        if args.render is not None:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            sample = database.load_sample(args.render)
            plot_sample(sample, path=out)
            print(f"wrote {out}")

        since = datetime.fromisoformat(args.since) if args.since else None
        passages = (
            database.find_by_plate(args.plate, args.max_edits)
            if args.plate
            else database.passages(since, alarm=SECURITY_ALARMS if args.alarms else None, limit=args.limit)
        )

        for passage in passages:
            _print_passage(passage)

        stats = database.storage()

    print(f"{stats.passages} passages, {stats.stored_bytes / 1e6:.1f} MB stored ({stats.compression_ratio:.2f}x)")


def _volume_portal(args: argparse.Namespace) -> PortalSpec:
    return PortalSpec().scaled(args.scale) if args.scale != 1.0 else PortalSpec()


def cmd_train_volume(args: argparse.Namespace) -> None:
    config = VolumeTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        accumulation=args.accumulation,
        learning_rate=args.lr,
        num_workers=args.workers,
        output_dir=args.out,
        model=VolumeModelConfig(width=args.width),
    )
    portal = _volume_portal(args)
    augmentation = None if args.no_augment else _augmentation(config.augmentation, args=args)
    train = VolumeDataset(
        StoredSamples(args.train, limit=args.train_count), portal=portal, augmentation=augmentation, seed=args.seed
    )
    validation = VolumeDataset(StoredSamples(args.val), portal=portal) if args.val else None
    VolumeTrainer(train, validation_set=validation, config=config).train(resume=args.resume)


def _augmentation(base: VolumeAugmentation, args: argparse.Namespace) -> VolumeAugmentation:
    """The training augmentation: `base` with --prior-dropout and every --augment NAME=VALUE applied (tuples as
    comma-separated numbers)."""
    names = {f.name: f for f in fields(VolumeAugmentation)}
    changes: dict = {"prior_dropout": args.prior_dropout}

    for item in args.augment or ():
        name, _, text = item.partition("=")

        if name not in names or not text:
            raise SystemExit(f"--augment {item}: give NAME=VALUE with NAME one of {', '.join(names)}")

        default = getattr(base, name)
        values = [type(default[0] if isinstance(default, tuple) else default)(v) for v in text.split(",")]
        changes[name] = tuple(values) if isinstance(default, tuple) else values[0]

    return replace(base, **changes)


def cmd_evaluate_volume(args: argparse.Namespace) -> None:
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_volume_detector(args.weights, config=VolumeModelConfig(width=args.width), device=device)
    source = UnrecognizedSamples(StoredSamples(args.data), unrecognized_share=args.unrecognized, seed=args.seed)
    dataset = VolumeDataset(source, portal=_volume_portal(args))
    loader = make_volume_loader(dataset, args.batch_size, shuffle=False, num_workers=args.workers)
    results, seconds = volume_predict(model, loader, volume=dataset.volume, device=device)
    report = {
        "unrecognized_share": args.unrecognized,
        "detection": evaluate_volume(results, seconds_per_passage=seconds).summary(),
    }

    if SampleStore(args.data).read(results[0].sample_id).cameras is not None:
        report["occupancy"] = evaluate_occupancy(results, store=SampleStore(args.data), settings=FusionSettings())

    print(describe_report(report))

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.report}")


class ModelGroup(Enum):
    """Groups of downloaded models that `import-models` converts."""

    VEHICLES = "vehicles"
    THREATS = "threats"
    ANATOMY = "anatomy"


def cmd_import_models(args: argparse.Namespace) -> None:
    """Convert the downloaded models: every real vehicle (the first complete one lends seats and a cockpit to
    structural models), the weapon and explosive models, and the reference anatomy rigged to Anny for both
    sexes."""
    external = Path(args.external) if args.external else external_root()
    out = external / CONVERTED_FOLDER
    groups = {ModelGroup(g) for g in args.only} if args.only else set(ModelGroup)

    if ModelGroup.VEHICLES in groups:
        _import_vehicles(external, out=out, keys=tuple(args.vehicles or ()))

    if ModelGroup.THREATS in groups:
        _import_threats(external, out=out / THREATS_FOLDER)

    if ModelGroup.ANATOMY in groups:
        _import_anatomy(external, out=out)


def _import_vehicles(external: Path, out: Path, keys: tuple[str, ...] = ()) -> None:
    """Convert the downloaded vehicles (only `keys` when given). The first complete model lends seats and a
    cockpit to structural models, so it is read even when it is not among `keys`."""
    unknown = set(keys) - {s.key for s in REAL_VEHICLE_SOURCES}

    if unknown:
        raise SystemExit(f"unknown vehicle keys {sorted(unknown)}; known: {[s.key for s in REAL_VEHICLE_SOURCES]}")

    donor = None

    for source in REAL_VEHICLE_SOURCES:
        wanted = not keys or source.key in keys

        if not wanted and donor is not None:
            continue

        if not (external / source.deck).exists():
            print(f"skipped {source.title}: {source.deck} not found under {external}")
            continue

        vehicle = import_vehicle(source, external=external, donor=donor)
        donor = donor or donor_kits(vehicle.parts, seats=vehicle.geometry.seats)

        if wanted:
            write_asset(vehicle, folder=out)
            print(f"{source.title}: {len(vehicle.parts)} parts, {len(vehicle.geometry.seats)} seats -> {out}")


def _import_threats(external: Path, out: Path) -> None:
    for source in THREAT_SOURCES:
        if not (external / source.file).exists():
            print(f"skipped {source.title}: {source.file} not found under {external}")
            continue

        threat = import_threat(source, external=external)
        write_threat(threat, folder=out)
        print(
            f"{source.title}: {len(threat.parts)} parts, {threat.mass_kg:.2f} kg (real {source.mass_kg:.2f} kg), "
            f"{max(threat.size_m) * 1000:.0f} mm -> {out}"
        )


def _import_anatomy(external: Path, out: Path) -> None:
    model = anny.Anny()

    for sex in AnatomySex:
        rig = rig_anatomy(model, external=external, sex=sex)
        print(
            f"{sex.value} anatomy: {len(rig.organs)} organs, fit {rig.fit_error_m * 1000:.1f} mm -> {write_rig(rig, folder=out)}"
        )


def cmd_view(args: argparse.Namespace) -> None:
    serve(args.data, host=args.host, port=args.port, open_browser=not args.no_browser)


def cmd_settings(args: argparse.Namespace) -> None:
    text = settings_template(load_scene_settings(args.start_from) if args.start_from else None)

    if not args.out:
        print(text, end="")
        return

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}: edit it, then python -m xray_detector generate --settings {out} ...")


def cmd_catalog(args: argparse.Namespace) -> None:
    split = AssetSplit(args.split) if args.split else None
    sections = [vehicle_lines(), body_lines(details=args.bodies, split=split), threat_lines(), kind_lines()]
    print("\n\n".join("\n".join(lines) for lines in sections))


def cmd_info(args: argparse.Namespace) -> None:
    if args.id is None:
        print(describe_dataset(args.data))
        return

    store = SampleStore(args.data)

    for sample_id in args.id:
        print(describe_record(store.read_record(sample_id)))


def cmd_report(args: argparse.Namespace) -> None:
    print(describe_report(json.loads(Path(args.report).read_text(encoding="utf-8"))))


def cmd_live(args: argparse.Namespace) -> None:
    if not args.weights and not (args.checks or args.db):
        raise SystemExit("live needs --weights (the 3-D detector) and/or --checks (the lane pipeline)")

    if args.replay:
        feed = ReplayLaneFeed(args.replay, ids=args.ids)

    else:
        feed = SimulatedLaneFeed(_simulation_config(args, args.split), count=args.count, start=args.start)

    identifier = None

    if (args.checks or args.db) and args.identifier != IdentifierKind.SIMULATED.value:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        identifier = make_identifier(
            IdentifierKind(args.identifier),
            rng=np.random.default_rng(args.seed),
            options=_identifier_options(args),
            device=device,
        )

    inspector = LiveInspector.create(
        weights=args.weights,
        report=args.report,
        false_alarm_rate=args.false_alarm_rate,
        checks=args.checks,
        database=args.db,
        capture=args.capture,
        device=args.device,
        seed=args.seed,
        identifier=identifier,
    )

    for result in Lane(feed, inspector=inspector).run():
        print(result.summary())
        print(f"  truth: {_truth(feed.truth.get(result.sample.metadata.sample_id, []))}")


def _truth(objects: list) -> str:
    """The labelled threats of a delivered passage, for comparison with the result."""
    threats = [o for o in objects if o.label != DetectionClass.OCCUPANT]
    described = [f"{o.label.name.lower()} ({o.kind.value}, {o.zone.value if o.zone else '-'})" for o in threats]
    return ", ".join(described) or "no threat"


def _identifier_options(args: argparse.Namespace) -> IdentifierOptions:
    return IdentifierOptions(classifier_run=args.classifier_run, vocabulary=args.vocabulary)


def cmd_train_identifier(args: argparse.Namespace) -> None:
    config = IdentifierTrainingConfig(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)
    train_image_identifier(args.train, validation=args.val, out=args.out, config=config)
    print(f"wrote {Path(args.out) / CLASSIFIER_WEIGHTS} and {Path(args.out) / CLASSIFIER_MODEL_IDS}")


def cmd_evaluate_identifier(args: argparse.Namespace) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    captures = list(stored_captures(args.data))
    reports = []

    for name in args.identifier:
        options = _identifier_options(args)

        if name == LIBRARY_ONLY:
            options = replace(options, vocabulary=EMPTY_VOCABULARY)

        kind = IdentifierKind.ZERO_SHOT if name == LIBRARY_ONLY else IdentifierKind(name)
        build = partial(make_identifier, kind, rng=np.random.default_rng(args.seed), options=options, device=device)
        reports.append(evaluate_identifier(name, build=build, captures=captures, device=device))
        print(describe_identifiers(reports[-1:]), flush=True)

    print("\n" + describe_identifiers(reports))

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps([r.summary() for r in reports], indent=2), encoding="utf-8")
        print(f"\nwrote {args.report}")


def _add_simulation_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seed", type=int, default=0, help="base seed of the simulation")
    p.add_argument("--scale", type=float, default=1.0, help="detector sampling coarsening (1 = reference)")
    p.add_argument("--settings", help="scene settings file (TOML or JSON; python -m xray_detector settings)")


def _add_identifier_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--classifier-run", help="a train-identifier run folder (the classifier)")
    p.add_argument(
        "--vocabulary", help="open vocabulary of the zero-shot identifier (default: configs/vehicle_names.txt)"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xray-detector", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("spec", help="print the portal specification")
    p.add_argument("--scale", type=float, default=1.0)
    p.set_defaults(func=cmd_spec)

    p = sub.add_parser("settings", help="write a scene settings file with every default, to edit")
    p.add_argument("--out", help="file to write (default: print it)")
    p.add_argument("--from", dest="start_from", help="start from this settings file instead of the defaults")
    p.set_defaults(func=cmd_settings)

    p = sub.add_parser("catalog", help="list vehicle models, bodies, threat models and object kinds")
    p.add_argument("--bodies", action="store_true", help="every body's sex, age, stature and mass (a few minutes)")
    p.add_argument("--split", choices=[s.value for s in AssetSplit], help="bodies of one split only")
    p.set_defaults(func=cmd_catalog)

    p = sub.add_parser("info", help="summarise a stored dataset, or describe passages of it")
    p.add_argument("--data", required=True, help="a dataset split folder")
    p.add_argument("--id", type=int, nargs="*", help="passages to describe (default: summarise the dataset)")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("report", help="read an evaluate-volume report in plain language")
    p.add_argument("--report", required=True)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("live", help="run the real-time lane on a simulated or replayed live feed")
    _add_simulation_arguments(p)
    p.add_argument("--weights", help="trained 3-D detector (best.pt)")
    p.add_argument("--report", help="its evaluate-volume report: the per-class operating thresholds")
    p.add_argument("--false-alarm-rate", type=float, default=0.05, choices=OPERATING_FALSE_ALARM_RATES)
    p.add_argument("--replay", help="stored dataset split delivered as a live feed (default: simulate passages)")
    p.add_argument("--ids", type=int, nargs="*", help="passages of --replay to deliver (default: all)")
    p.add_argument("--split", choices=[s.value for s in AssetSplit], default="test", help="simulated passages")
    p.add_argument("--count", type=int, default=5, help="simulated passages")
    p.add_argument("--start", type=int, default=0, help="first simulated passage id")
    p.add_argument(
        "--checks",
        action="store_true",
        help="also run the lane pipeline: plate, vehicle verification, physics checks, occupancy (simulated networks)",
    )
    p.add_argument("--db", help="record every passage in this inspection database (runs the lane pipeline)")
    p.add_argument("--capture", help="keep every passage as a sample in this dataset folder")
    p.add_argument(
        "--identifier",
        choices=[k.value for k in IdentifierKind],
        default=IdentifierKind.SIMULATED.value,
        help="vehicle model identifier of the lane pipeline (--checks)",
    )
    _add_identifier_arguments(p)
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("train-identifier", help="train the closed-set vehicle classifier on stored front frames")
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--out", default="runs/identifier")
    p.add_argument("--epochs", type=int, default=IdentifierTrainingConfig().epochs)
    p.add_argument("--batch-size", type=int, default=IdentifierTrainingConfig().batch_size)
    p.add_argument("--lr", type=float, default=IdentifierTrainingConfig().learning_rate)
    p.set_defaults(func=cmd_train_identifier)

    p = sub.add_parser("evaluate-identifier", help="compare vehicle identifiers: accuracy, speed, memory")
    p.add_argument("--data", required=True, help="a stored split with camera frames")
    p.add_argument(
        "--identifier",
        nargs="+",
        default=[k.value for k in IdentifierKind],
        choices=[k.value for k in IdentifierKind] + [LIBRARY_ONLY],
        help=f"identifiers to compare ({LIBRARY_ONLY}: zero-shot over the library's labels only)",
    )
    _add_identifier_arguments(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--report", help="write the reports as JSON")
    p.set_defaults(func=cmd_evaluate_identifier)

    p = sub.add_parser("generate", help="simulate a dataset to disk")
    _add_simulation_arguments(p)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=[s.value for s in AssetSplit], default="train")
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--views", nargs="*", choices=[v.value for v in ScanView])
    p.add_argument("--no-cameras", action="store_true")
    p.add_argument("--model-prior", action="store_true", help="attach the true model's reference and cavity mask")
    p.add_argument(
        "--unrecognized",
        type=float,
        default=0.0,
        metavar="SHARE",
        help="share of passages stored as unrecognized vehicles, without the model prior (needs --model-prior)",
    )
    p.add_argument("--workers", type=int, default=0, help="CPU worker processes (0: simulate on --device)")
    p.add_argument("--device", default=None, help="cuda / cpu for workers=0 (default: cuda if available)")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("render", help="render one sample")
    _add_simulation_arguments(p)
    p.add_argument("--data", help="dataset directory (otherwise the sample is simulated)")
    p.add_argument("--split", choices=[s.value for s in AssetSplit], default="train")
    p.add_argument("--id", type=int, default=0)
    p.add_argument("--out", default="renders/sample.png")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("evaluate-checks", help="calibrate (validation) and evaluate (test) the physics checks")
    p.add_argument("--count", type=int, default=30, help="passages per scenario and split")
    p.add_argument("--validation-seed", type=int, default=2001)
    p.add_argument("--test-seed", type=int, default=1001)
    p.add_argument("--false-alarm-rate", type=float, default=0.05, help="target share of ordinary vehicles flagged")
    p.add_argument("--referral-rate", type=float, default=0.02, help="target share of true models not verified")
    p.add_argument("--out", default="runs/checks")
    p.set_defaults(func=cmd_evaluate_checks)

    p = sub.add_parser("separability", help="material signatures of explosives against look-alike goods")
    p.add_argument("--mass", type=float, default=DEFAULT_MASS_G_CM2, help="material per area in a pixel [g/cm^2]")
    p.add_argument("--steel-mm", type=float, default=DEFAULT_STEEL_MM, help="steel of the vehicle in front [mm]")
    p.add_argument("--out", help="also write the table (Markdown)")
    p.set_defaults(func=cmd_separability)

    p = sub.add_parser("records", help="query the inspection database")
    p.add_argument("--db", default=DEFAULT_DATABASE)
    p.add_argument("--plate", help="registration number to search")
    p.add_argument("--max-edits", type=int, default=1, help="tolerated plate misread characters")
    p.add_argument("--since", help="ISO date/time (UTC) of the oldest passage listed")
    p.add_argument("--alarms", action="store_true", help="only passages sent to secondary inspection")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--render", type=int, metavar="PASSAGE_ID", help="render the recorded scan of a passage")
    p.add_argument("--out", default="renders/passage.png")
    p.add_argument("--purge-days", type=float, help="delete passages older than this many days first")
    p.set_defaults(func=cmd_records)

    p = sub.add_parser("train-volume", help="train the 3-D detector on all views")
    p.add_argument("--train", required=True)
    p.add_argument("--train-count", type=int, help="train on the first N passages by id (default: all)")
    p.add_argument("--val")
    p.add_argument("--out", default="runs/volume")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accumulation", type=int, default=8, help="batches per optimiser step (effective batch 16)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--width", type=int, default=VolumeModelConfig().width, help="base channels of the view encoders")
    p.add_argument("--seed", type=int, default=0, help="augmentation seed")
    p.add_argument("--scale", type=float, default=1.0, help="detector coarsening the data was generated with")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument(
        "--prior-dropout",
        type=float,
        default=VolumeAugmentation().prior_dropout,
        metavar="SHARE",
        help="share of passages trained as unrecognized vehicles (model prior withheld, redrawn every epoch)",
    )
    p.add_argument(
        "--augment",
        nargs="*",
        metavar="NAME=VALUE",
        help="set augmentation modes, e.g. lateral_error_sigma_m=0.01 dropped_lines_max=2 shift_m=0.3,0.06,0.04",
    )
    p.add_argument("--resume", action="store_true", help="continue from --out/checkpoint.pt (same arguments)")
    p.set_defaults(func=cmd_train_volume)

    p = sub.add_parser("evaluate-volume", help="evaluate a 3-D detector on a stored split")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument(
        "--unrecognized",
        type=float,
        default=0.0,
        metavar="SHARE",
        help="evaluate as if this share of vehicles were not recognized (model prior withheld; 1 = none recognized)",
    )
    p.add_argument("--seed", type=int, default=0, help="which passages count as unrecognized")
    p.add_argument("--report", help="write the report as JSON")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--width", type=int, default=VolumeModelConfig().width)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_evaluate_volume)

    p = sub.add_parser("import-models", help="convert the downloaded vehicle and anatomy models (see README)")
    p.add_argument("--external", help=f"downloaded models folder (default: ${EXTERNAL_ENV} or external/)")
    p.add_argument("--only", nargs="*", choices=[g.value for g in ModelGroup], help="convert only these groups")
    p.add_argument("--vehicles", nargs="*", metavar="KEY", help="convert only these vehicles (keys from catalog)")
    p.set_defaults(func=cmd_import_models)

    p = sub.add_parser("view", help="browse datasets and models in a local web viewer")
    p.add_argument(
        "--data", default="data", help="a dataset split, or a directory of splits (train/ validation/ test/)"
    )
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--no-browser", action="store_true", help="do not open the default browser")
    p.set_defaults(func=cmd_view)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
