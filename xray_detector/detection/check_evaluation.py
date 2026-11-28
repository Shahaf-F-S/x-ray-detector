"""Calibration and held-out evaluation of the physics-based checks (model verification, empty spaces, heavy metal).

Thresholds are calibrated on the validation split at a stated false-alarm target and reported on the test split
(held-out vehicle models and threat variants, separate seeds). A threshold chosen while looking at test passages
overstates performance. The passages include the vehicle-to-reference variation of `scene.variation`.

Person boxes come from the ground truth here, which isolates the checks from the detector.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import torch

from xray_detector.data.sample import ScanSample
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.detection.empty_space import NORMALLY_EMPTY, EmptySpaceInspector, EmptySpaceSettings
from xray_detector.detection.heavy_metal import HeavyMetalInspector
from xray_detector.detection.reference import VehicleVerifier
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.catalog import AssetCatalog, AssetSplit
from xray_detector.scene.assets.real_vehicles import is_real, real_model, real_models_by_type
from xray_detector.scene.labels import PERSON_CLASSES, DetectionClass, ZoneKind
from xray_detector.scene.randomizer import RandomizationConfig, ShieldingRates, ThreatRates

VIEWS: Final = (ScanView.TRANSMISSION_TOP, ScanView.TRANSMISSION_SIDE)
CONTRABAND: Final = frozenset({DetectionClass.WEAPON, DetectionClass.EXPLOSIVE, DetectionClass.HEAVY_METAL})
MATCH_DISTANCE_M: Final = 0.6
"""A filled cavity of the right kind within this distance along the vehicle finds a contraband item."""
WILSON_Z: Final = 1.96
"""95 % confidence intervals."""
OTHER_MODEL_STEP: Final = 7
"""The 'other model' of a procedural passage is the variant this many places further in the same family (of a
converted vehicle, the next converted model of its type)."""

SCENARIOS: Final = {
    "ordinary": RandomizationConfig(
        threats=ThreatRates(hidden_person=0.2, weapon=0.0, explosive=0.0),
        shielding=ShieldingRates(given_threat=0.0, decoy=0.0),
    ),
    "cavity_contraband": RandomizationConfig(
        threats=ThreatRates(hidden_person=0.0, weapon=0.8, explosive=0.6),
        uniform_zone_fraction=0.0,
        zone_weights={
            DetectionClass.HIDDEN_PERSON: {ZoneKind.CARGO_AREA: 1.0},
            DetectionClass.WEAPON: {kind: 1.0 for kind in NORMALLY_EMPTY},
            DetectionClass.EXPLOSIVE: {kind: 1.0 for kind in NORMALLY_EMPTY},
        },
        shielding=ShieldingRates(given_threat=0.5, decoy=0.0),
    ),
    "shielded": RandomizationConfig(
        threats=ThreatRates(weapon=0.7, explosive=0.5),
        shielding=ShieldingRates(given_threat=1.0, decoy=0.2),
    ),
}
"""Passage kinds: ordinary traffic (false alarms), contraband in normally empty spaces, lead shielding anywhere."""


@dataclass(frozen=True)
class CavityFinding:
    kind: str
    x_m: float
    volume_m3: float


@dataclass(frozen=True)
class PassageOutcome:
    scenario: str
    sample_id: int
    model_id: str
    mismatch_true: float
    mismatch_other: float
    cavity_findings: list[CavityFinding]
    """Every filled-cavity finding, whatever its volume (the volume threshold is applied when scoring)."""
    contraband: list[tuple[str, str, float]]
    """(class, zone kind, x) of contraband placed in normally empty spaces."""
    shielded: bool
    heavy_metal_flagged: bool

    def flagged(self, volume_threshold_m3: float) -> bool:
        return any(f.volume_m3 >= volume_threshold_m3 for f in self.cavity_findings)

    def found(self, kind: str, x_m: float, volume_threshold_m3: float) -> bool:
        return any(
            f.kind == kind and abs(f.x_m - x_m) < MATCH_DISTANCE_M and f.volume_m3 >= volume_threshold_m3
            for f in self.cavity_findings
        )


@dataclass(frozen=True)
class Thresholds:
    fill_volume_m3: float
    max_mismatch: float


@dataclass
class CheckEvaluator:
    portal_spec: PortalSpec = field(default_factory=lambda: PortalSpec().with_views(*VIEWS))
    device: torch.device | None = None

    def __post_init__(self) -> None:
        self.heavy_metal = HeavyMetalInspector(self.portal_spec, device=self.device)
        self.empty_space = EmptySpaceInspector(self.heavy_metal, settings=EmptySpaceSettings(min_fill_volume_m3=0.0))
        registration = self.heavy_metal.analyzers[ScanView.TRANSMISSION_TOP].pixels.registration
        self.verifier = VehicleVerifier(self.heavy_metal.references, registration=registration.registered)

    def outcomes(self, split: AssetSplit, seed: int, count: int) -> list[PassageOutcome]:
        outcomes = []

        for scenario, randomization in SCENARIOS.items():
            config = SimulationConfig(
                split=split, base_seed=seed, portal=self.portal_spec, randomization=randomization, cameras=None
            )
            simulator = SampleSimulator(config, device=self.device)
            outcomes += [self.outcome(scenario, simulator.simulate(i)) for i in range(count)]

        return outcomes

    def outcome(self, scenario: str, sample: ScanSample) -> PassageOutcome:
        model = sample.metadata.vehicle_model_id
        persons = _person_boxes(sample)
        analysis = self.heavy_metal.analyses(sample, model)
        findings = self.empty_space.inspect(sample, model_id=model, person_boxes=persons, analyses=analysis)
        return PassageOutcome(
            scenario=scenario,
            sample_id=sample.metadata.sample_id,
            model_id=model,
            mismatch_true=self.verifier.mismatch(sample, model),
            mismatch_other=self.verifier.mismatch(sample, _other_model(model)),
            cavity_findings=[
                CavityFinding(kind=f.kind.value, x_m=f.center_m[0], volume_m3=f.volume_m3) for f in findings
            ],
            contraband=[
                (o.label.name.lower(), o.zone.value, o.center_m[0])
                for o in sample.objects
                if o.label in CONTRABAND and o.zone in NORMALLY_EMPTY
            ],
            shielded=any(o.label == DetectionClass.HEAVY_METAL for o in sample.objects),
            heavy_metal_flagged=bool(
                self.heavy_metal.inspect(sample, model_id=model, person_boxes=persons, analyses=analysis)
            ),
        )


def _person_boxes(sample: ScanSample) -> dict[ScanView, np.ndarray]:
    return {
        view: np.array(
            [o.boxes[view].box for o in sample.objects if o.label in PERSON_CLASSES and view in o.boxes]
        ).reshape(-1, 4)
        for view in sample.views
    }


def _other_model(model_id: str) -> str:
    """A different model for the verification check to tell apart from the true one."""

    if is_real(model_id):
        by_type = real_models_by_type()
        same = by_type[real_model(model_id).vehicle_type]
        candidates = same if len(same) > 1 else [m for models in by_type.values() for m in models]
        return candidates[(candidates.index(model_id) + 1) % len(candidates)]

    family, variant = model_id.split("/")
    return f"{family}/{(int(variant) + OTHER_MODEL_STEP) % AssetCatalog().variants_per_family:03d}"


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    if trials == 0:
        return 0.0, 1.0

    p, z2 = successes / trials, WILSON_Z**2
    center = (p + z2 / (2 * trials)) / (1 + z2 / trials)
    half = WILSON_Z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials**2)) / (1 + z2 / trials)
    return max(0.0, center - half), min(1.0, center + half)


def calibrate(outcomes: list[PassageOutcome], false_alarm_rate: float, referral_rate: float) -> Thresholds:
    """Smallest fill volume that flags at most `false_alarm_rate` of ordinary vehicles; the mismatch below which
    all but `referral_rate` of true models are accepted."""
    ordinary = [o for o in outcomes if o.scenario == "ordinary"]
    largest = sorted((max((f.volume_m3 for f in o.cavity_findings), default=0.0) for o in ordinary), reverse=True)
    allowed = int(math.floor(false_alarm_rate * len(largest)))
    volume = np.nextafter(largest[allowed], np.inf) if allowed < len(largest) else 0.0
    mismatch = float(np.quantile([o.mismatch_true for o in outcomes], 1.0 - referral_rate))
    return Thresholds(fill_volume_m3=float(volume), max_mismatch=mismatch)


def _rate(successes: int, trials: int) -> dict[str, float]:
    low, high = wilson_interval(successes, trials)
    return {"rate": successes / max(trials, 1), "n": trials, "ci95_low": low, "ci95_high": high}


def report(outcomes: list[PassageOutcome], thresholds: Thresholds) -> dict:
    """Rates with 95 % intervals at the given thresholds."""
    by = {name: [o for o in outcomes if o.scenario == name] for name in SCENARIOS}
    items = [(o, label, kind, x) for o in by["cavity_contraband"] for label, kind, x in o.contraband]
    hit = [o.found(kind, x_m=x, volume_threshold_m3=thresholds.fill_volume_m3) for o, _, kind, x in items]
    found = {
        kind: [h for h, (_, _, k, _) in zip(hit, items, strict=True) if k == kind]
        for kind in sorted({i[2] for i in items})
    }
    by_class = {
        label: [h for h, (_, c, _, _) in zip(hit, items, strict=True) if c == label]
        for label in sorted({i[1] for i in items})
    }
    return {
        "thresholds": asdict(thresholds),
        "verification_accepts_true_model": _rate(
            sum(o.mismatch_true <= thresholds.max_mismatch for o in outcomes), len(outcomes)
        ),
        "verification_prefers_true_model": _rate(
            sum(o.mismatch_true < o.mismatch_other for o in outcomes), len(outcomes)
        ),
        "cavity_items_found": {kind: _rate(sum(hits), len(hits)) for kind, hits in found.items()},
        "cavity_items_found_all": _rate(sum(hit), len(hit)),
        "cavity_items_found_by_class": {label: _rate(sum(hits), len(hits)) for label, hits in by_class.items()},
        "ordinary_vehicles_flagged_cavity": _rate(
            sum(o.flagged(thresholds.fill_volume_m3) for o in by["ordinary"]), len(by["ordinary"])
        ),
        "shielded_vehicles_flagged_heavy_metal": _rate(
            sum(o.heavy_metal_flagged for o in by["shielded"] if o.shielded), sum(o.shielded for o in by["shielded"])
        ),
        "ordinary_vehicles_flagged_heavy_metal": _rate(
            sum(o.heavy_metal_flagged for o in by["ordinary"]), len(by["ordinary"])
        ),
    }


def save_outcomes(outcomes: list[PassageOutcome], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(o) for o in outcomes], indent=1), encoding="utf-8")
