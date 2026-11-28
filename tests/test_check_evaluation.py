"""Calibration on validation outcomes and the scoring of held-out outcomes."""

import pytest

from xray_detector.detection.check_evaluation import (
    CavityFinding,
    PassageOutcome,
    Thresholds,
    _other_model,
    calibrate,
    report,
    wilson_interval,
)
from xray_detector.scene.assets.real_vehicles import real_models_by_type


def _outcome(
    scenario: str, volumes: list[float], contraband: list[tuple[str, str, float]] = (), mismatch: float = 0.05
):
    return PassageOutcome(
        scenario=scenario,
        sample_id=0,
        model_id="vehicle_sedan/001",
        mismatch_true=mismatch,
        mismatch_other=0.5,
        cavity_findings=[CavityFinding(kind="door_cavity", x_m=2.0, volume_m3=v) for v in volumes],
        contraband=list(contraband),
        shielded=False,
        heavy_metal_flagged=False,
    )


def test_wilson_interval_contains_the_rate_and_narrows_with_more_trials():
    low, high = wilson_interval(successes=8, trials=10)
    assert low < 0.8 < high
    wide, narrow = wilson_interval(successes=8, trials=10), wilson_interval(successes=80, trials=100)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]
    assert wilson_interval(successes=0, trials=20)[0] == 0.0


def test_calibration_flags_at_most_the_target_share_of_ordinary_vehicles():
    ordinary = [_outcome("ordinary", volumes=[v]) for v in (0.0, 0.0, 1e-4, 2e-4, 5e-4)] + [
        _outcome("ordinary", volumes=[]) for _ in range(15)
    ]
    thresholds = calibrate(ordinary, false_alarm_rate=0.05, referral_rate=0.0)
    flagged = sum(o.flagged(thresholds.fill_volume_m3) for o in ordinary)
    assert flagged <= 1
    assert 2e-4 < thresholds.fill_volume_m3 <= 5e-4 + 1e-12


def test_report_counts_found_items_at_the_threshold():
    outcomes = [
        _outcome("cavity_contraband", volumes=[3e-4], contraband=[("weapon", "door_cavity", 2.1)]),
        _outcome("cavity_contraband", volumes=[1e-5], contraband=[("explosive", "door_cavity", 2.0)]),
        _outcome("ordinary", volumes=[]),
    ]
    result = report(outcomes, Thresholds(fill_volume_m3=1e-4, max_mismatch=0.1))
    assert result["cavity_items_found"]["door_cavity"]["rate"] == pytest.approx(0.5)
    assert result["cavity_items_found_by_class"]["weapon"]["rate"] == 1.0
    assert result["cavity_items_found_by_class"]["explosive"]["rate"] == 0.0
    assert result["ordinary_vehicles_flagged_cavity"]["rate"] == 0.0
    assert result["verification_accepts_true_model"]["rate"] == 1.0


@pytest.mark.usefixtures("real_external")
def test_the_other_model_of_a_converted_vehicle_is_another_converted_vehicle():
    models = [m for ids in real_models_by_type().values() for m in ids]
    others = {m: _other_model(m) for m in models}
    assert all(other != m and other in models for m, other in others.items())
    assert _other_model("vehicle_sedan/001") == "vehicle_sedan/008"
