"""Command line: `python -m xray_detector <command> ...` (or the `xray-detector` script).

spec      print the physical portal specification with derived pixel sizes, photon counts and dose
generate  simulate a dataset split to disk
render    draw a stored or freshly simulated sample (all views, boxes, camera frames)
train     train one view's detector (on a stored dataset or on-the-fly simulation)
evaluate  evaluate trained weights (Pd at fixed Pfa, ROC AUC, mAP, breakdowns, latency)
evaluate-checks  calibrate the physics checks on validation passages, report them on held-out test passages
separability     how well the portal's material signature tells explosives from look-alike goods
inspect   run the lane pipeline on simulated passages and record them in the inspection database
records   query the inspection database (plate, time, alarms), render a passage, purge old records
view      browse stored datasets and the vehicle / body models in a local web viewer
train-volume     train the 3-D detector on all views (stored dataset with model priors)
evaluate-volume  evaluate a 3-D detector: 3-D average precision, passage-level detection, camera fusion
"""

import argparse
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path

import anny
import numpy as np
import torch

from xray_detector.data.generation import SimulatedSamples, generate_dataset
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.storage import SampleStore
from xray_detector.data.visualization import plot_cameras, plot_sample
from xray_detector.detection.check_evaluation import CheckEvaluator, calibrate, report, save_outcomes
from xray_detector.detection.datasets import StoredSamples, ViewDetectionDataset
from xray_detector.detection.encoding import AugmentationSpec, EncodingSpec
from xray_detector.detection.evaluation import evaluate_results, predict_dataset
from xray_detector.detection.model import (
    Architecture,
    DetectorConfig,
    GroundTruthDetector,
    MultiViewDetector,
    encoding_for,
)
from xray_detector.detection.model_prior import ModelPriorProvider, ModelPriorSamples
from xray_detector.detection.reference import ReferenceScans
from xray_detector.detection.separability import DEFAULT_MASS_G_CM2, DEFAULT_STEEL_MM, compare, format_table, signatures
from xray_detector.detection.training import Trainer, TrainingConfig, load_detector, make_loader
from xray_detector.importers.anatomy_rig import Sex as AnatomySex
from xray_detector.importers.anatomy_rig import rig_anatomy, write_rig
from xray_detector.importers.fe_vehicle import REAL_VEHICLE_SOURCES, donor_kits, import_vehicle, write_asset
from xray_detector.importers.threat_models import THREAT_SOURCES, import_threat, write_threat
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scanner.report import portal_report
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.real_threats import THREATS_FOLDER
from xray_detector.scene.assets.real_vehicles import CONVERTED_FOLDER, EXTERNAL_ENV, external_root
from xray_detector.system.alarms import REFERRALS, SECURITY_ALARMS, AlarmReason, Evidence
from xray_detector.system.database import InspectionDatabase, PassageSummary
from xray_detector.system.pipeline import InspectionPipeline, InspectionResult
from xray_detector.viewer.server import DEFAULT_HOST, DEFAULT_PORT, serve
from xray_detector.volumetric.dataset import VolumeDataset
from xray_detector.volumetric.evaluation import evaluate as evaluate_volume
from xray_detector.volumetric.evaluation import predict as volume_predict
from xray_detector.volumetric.model import VolumeModelConfig
from xray_detector.volumetric.occupancy import FusionSettings, evaluate_occupancy
from xray_detector.volumetric.training import VolumeTrainer, VolumeTrainingConfig, load_volume_detector
from xray_detector.volumetric.training import make_loader as make_volume_loader

DEFAULT_DATABASE = "records/inspections.sqlite"
INSPECTION_VIEWS = (ScanView.TRANSMISSION_TOP, ScanView.TRANSMISSION_SIDE)


def _simulation_config(args: argparse.Namespace, split: str) -> SimulationConfig:
    portal = PortalSpec()

    if getattr(args, "views", None):
        portal = portal.with_views(*[ScanView(v) for v in args.views])

    if getattr(args, "scale", 1.0) != 1.0:
        portal = portal.scaled(args.scale)

    config = SimulationConfig(split=AssetSplit(split), base_seed=args.seed, portal=portal)
    return replace(config, cameras=None) if getattr(args, "no_cameras", False) else config


def _source(args: argparse.Namespace, path: str | None, count: int, split: str):
    if path:
        return StoredSamples(path)

    simulated = SimulatedSamples(_simulation_config(args, split), length=count, device="cpu")

    if not getattr(args, "model_prior", False):
        return simulated

    return ModelPriorSamples(simulated, portal_spec=simulated.config.portal, device="cpu")


def cmd_spec(args: argparse.Namespace) -> None:
    print(portal_report(PortalSpec().scaled(args.scale) if args.scale != 1.0 else PortalSpec()))


def cmd_generate(args: argparse.Namespace) -> None:
    config = _simulation_config(args, args.split)
    prepare = None

    if args.model_prior:
        references = ReferenceScans(config.portal, device=torch.device(args.device) if args.device else None)
        prepare = ModelPriorProvider(references).attach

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


def _detector_config(args: argparse.Namespace, encoding: EncodingSpec = EncodingSpec()) -> DetectorConfig:
    return DetectorConfig(
        architecture=Architecture(args.architecture),
        pretrained_backbone=args.pretrained,
        in_channels=encoding.channels,
    )


def cmd_train(args: argparse.Namespace) -> None:
    view = ScanView(args.view)
    args.views = [args.view]
    encoding = EncodingSpec(model_prior=args.model_prior)
    train = ViewDetectionDataset(
        _source(args, path=args.train, count=args.train_count, split="train"),
        view,
        encoding=encoding,
        augmentation=AugmentationSpec(),
        seed=args.seed,
    )
    validation = ViewDetectionDataset(
        _source(args, path=args.val, count=args.val_count, split="validation"), view, encoding=encoding
    )
    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_workers=args.workers,
        output_dir=args.out,
        detector=_detector_config(args, encoding=encoding),
    )
    Trainer(train, validation_set=validation, config=config).train(resume=args.resume)


def cmd_evaluate(args: argparse.Namespace) -> None:
    view = ScanView(args.view)
    args.views = [args.view]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_detector(args.weights, config=_detector_config(args), device=device)
    encoding = encoding_for(model)
    args.model_prior = encoding.model_prior
    dataset = ViewDetectionDataset(
        _source(args, path=args.data, count=args.count, split="test"), view, encoding=encoding
    )
    results, latency = predict_dataset(
        model,
        loader=make_loader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers),
        device=device,
    )
    report = evaluate_results(results, latency)
    print(report.summary())

    if args.report:
        Path(args.report).write_text(json.dumps(report.__dict__, indent=2, default=str), encoding="utf-8")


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


def _scan_detector(args: argparse.Namespace, device: torch.device) -> MultiViewDetector | GroundTruthDetector:
    """Trained detectors from `--weights view=path` pairs, otherwise the ground-truth oracle (simulation only)."""

    if not args.weights:
        return GroundTruthDetector(INSPECTION_VIEWS)

    pairs = [item.split("=", 1) for item in args.weights]
    return MultiViewDetector({ScanView(view): load_detector(path, device=device) for view, path in pairs}, device)


def _decision(alarm: AlarmReason) -> str:
    return "SECONDARY" if alarm & SECURITY_ALARMS else "REFER" if alarm & REFERRALS else "clear"


def _flags(alarm: AlarmReason, evidence: Evidence) -> str:
    reasons = ",".join(r.name for r in alarm) or "-"
    observed = ",".join(e.name.lower() for e in evidence)
    return f"{reasons}  [evidence: {observed}]" if observed else reasons


def _print_result(sample_id: int, result: InspectionResult) -> None:
    print(
        f"passage {result.passage_id or '-':>5}  sample {sample_id:>5}  plate {result.plate.text or '?':<10} "
        f"model {result.model_id or '?':<22} verified {str(result.verification.verified):<5} "
        f"{_decision(result.alarm):<9}  {_flags(result.alarm, evidence=result.evidence)}"
    )


def cmd_inspect(args: argparse.Namespace) -> None:
    args.views = [v.value for v in INSPECTION_VIEWS]
    simulator = SampleSimulator(_simulation_config(args, args.split))
    device = simulator.portal.device

    with InspectionDatabase(args.db) as database:
        pipeline = InspectionPipeline.simulated(
            simulator.portal.spec,
            rig=simulator.rig,
            rng=np.random.default_rng(args.seed),
            detector=_scan_detector(args, device),
            database=database,
            device=device,
        )

        for sample_id in range(args.start, args.start + args.count):
            _print_result(sample_id, pipeline.inspect(simulator.simulate(sample_id)))

        stats = database.storage()

    print(
        f"{stats.passages} passages in {args.db}: {stats.stored_bytes / 1e6:.1f} MB stored "
        f"({stats.compression_ratio:.2f}x compression)"
    )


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
    augmentation = None if args.no_augment else config.augmentation
    train = VolumeDataset(
        StoredSamples(args.train, limit=args.train_count), portal=portal, augmentation=augmentation, seed=args.seed
    )
    validation = VolumeDataset(StoredSamples(args.val), portal=portal) if args.val else None
    VolumeTrainer(train, validation_set=validation, config=config).train(resume=args.resume)


def cmd_evaluate_volume(args: argparse.Namespace) -> None:
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_volume_detector(args.weights, config=VolumeModelConfig(width=args.width), device=device)
    dataset = VolumeDataset(StoredSamples(args.data), portal=_volume_portal(args))
    loader = make_volume_loader(dataset, args.batch_size, shuffle=False, num_workers=args.workers)
    results, seconds = volume_predict(model, loader, volume=dataset.volume, device=device)
    report = {"detection": evaluate_volume(results, seconds_per_passage=seconds).summary()}

    if SampleStore(args.data).read(results[0].sample_id).cameras is not None:
        report["occupancy"] = evaluate_occupancy(results, store=SampleStore(args.data), settings=FusionSettings())

    text = json.dumps(report, indent=2)
    print(text)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text, encoding="utf-8")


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
        _import_vehicles(external, out=out)

    if ModelGroup.THREATS in groups:
        _import_threats(external, out=out / THREATS_FOLDER)

    if ModelGroup.ANATOMY in groups:
        _import_anatomy(external, out=out)


def _import_vehicles(external: Path, out: Path) -> None:
    donor = None

    for source in REAL_VEHICLE_SOURCES:
        if not (external / source.deck).exists():
            print(f"skipped {source.title}: {source.deck} not found under {external}")
            continue

        vehicle = import_vehicle(source, external=external, donor=donor)
        donor = donor or donor_kits(vehicle.parts, seats=vehicle.geometry.seats)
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


def _add_simulation_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seed", type=int, default=0, help="base seed of the simulation")
    p.add_argument("--scale", type=float, default=1.0, help="detector sampling coarsening (1 = reference)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xray-detector", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("spec", help="print the portal specification")
    p.add_argument("--scale", type=float, default=1.0)
    p.set_defaults(func=cmd_spec)

    p = sub.add_parser("generate", help="simulate a dataset to disk")
    _add_simulation_arguments(p)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=[s.value for s in AssetSplit], default="train")
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--views", nargs="*", choices=[v.value for v in ScanView])
    p.add_argument("--no-cameras", action="store_true")
    p.add_argument("--model-prior", action="store_true", help="attach the true model's reference and cavity mask")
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

    for name, func in (("train", cmd_train), ("evaluate", cmd_evaluate)):
        p = sub.add_parser(name)
        _add_simulation_arguments(p)
        p.add_argument("--view", choices=[v.value for v in ScanView], default=ScanView.TRANSMISSION_TOP.value)
        p.add_argument(
            "--architecture",
            choices=[a.value for a in Architecture],
            default=Architecture.FASTER_RCNN_RESNET50_FPN.value,
        )
        p.add_argument("--pretrained", action="store_true", help="ImageNet backbone (downloads weights)")
        p.add_argument("--batch-size", type=int, default=4)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--no-cameras", action="store_true", default=True)
        p.set_defaults(func=func)

    train_parser = sub.choices["train"]
    train_parser.add_argument("--train", help="training dataset directory (otherwise simulated on the fly)")
    train_parser.add_argument("--train-count", type=int, default=20000)
    train_parser.add_argument("--val", help="validation dataset directory (otherwise simulated)")
    train_parser.add_argument("--val-count", type=int, default=500)
    train_parser.add_argument("--epochs", type=int, default=12)
    train_parser.add_argument("--lr", type=float, default=0.01)
    train_parser.add_argument("--out", default="runs/detector")
    train_parser.add_argument(
        "--model-prior", action="store_true", help="model-aware inputs (reference residual and cavity mask channels)"
    )
    train_parser.add_argument(
        "--resume", action="store_true", help="continue an interrupted run from --out/checkpoint.pt (same arguments)"
    )
    evaluate_parser = sub.choices["evaluate"]
    evaluate_parser.add_argument("--weights", required=True)
    evaluate_parser.add_argument("--data", help="test dataset directory (otherwise simulated test split)")
    evaluate_parser.add_argument("--count", type=int, default=500)
    evaluate_parser.add_argument("--report", help="write the report as JSON")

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

    p = sub.add_parser("inspect", help="inspect simulated passages and record them")
    _add_simulation_arguments(p)
    p.add_argument("--db", default=DEFAULT_DATABASE)
    p.add_argument("--split", choices=[s.value for s in AssetSplit], default="test")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--start", type=int, default=0)
    p.add_argument(
        "--weights",
        nargs="*",
        metavar="VIEW=PATH",
        help="trained detectors per view (default: ground-truth oracle, simulation only)",
    )
    p.set_defaults(func=cmd_inspect)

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
    p.add_argument("--resume", action="store_true", help="continue from --out/checkpoint.pt (same arguments)")
    p.set_defaults(func=cmd_train_volume)

    p = sub.add_parser("evaluate-volume", help="evaluate a 3-D detector on a stored split")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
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
