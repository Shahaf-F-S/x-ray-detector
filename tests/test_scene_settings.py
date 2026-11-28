"""Scene settings files, the catalogue listing, and the plain-text summaries of datasets and reports."""

import json
import tomllib

import numpy as np
import pytest

from xray_detector.cli import main
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.storage import SampleStore, sample_record
from xray_detector.data.summary import describe_dataset, describe_record
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.assets.fleet import resolve_vehicle_id
from xray_detector.scene.assets.vehicles import VehicleType
from xray_detector.scene.inventory import compact, kind_lines, vehicle_lines
from xray_detector.scene.labels import DetectionClass, ObjectKind, ZoneKind
from xray_detector.scene.randomizer import RandomizationConfig, SceneRandomizer
from xray_detector.scene.settings import SettingsError, load_scene_settings, scene_settings, settings_template
from xray_detector.volumetric.evaluation import describe_report

CHOSEN_MODEL = "vehicle_suv/002"
CHOSEN_BODIES = (5, 9, 31)


def test_the_template_holds_every_default():
    assert scene_settings(tomllib.loads(settings_template())) == RandomizationConfig()


def test_settings_override_only_what_they_name():
    config = scene_settings(
        {
            "threats": {"weapon": 0.9},
            "explosive_kinds": {"pipe_bomb": 2, "gunpowder": 1},
            "zone_weights": {"weapon": {"door_cavity": 1.0}},
            "vehicle_models": [CHOSEN_MODEL],
            "bodies": list(CHOSEN_BODIES),
            "variation": False,
        }
    )
    defaults = RandomizationConfig()
    assert config.threats.weapon == 0.9 and config.threats.explosive == defaults.threats.explosive
    assert config.explosive_kinds == {ObjectKind.PIPE_BOMB: 2.0, ObjectKind.GUNPOWDER: 1.0}
    assert config.zone_weights[DetectionClass.WEAPON] == {ZoneKind.DOOR_CAVITY: 1.0}
    assert config.vehicle_models == (CHOSEN_MODEL,) and config.bodies == CHOSEN_BODIES
    assert config.variation is None and config.vehicle_types == defaults.vehicle_types


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"threats": {"weapn": 0.2}}, "Did you mean weapon"),
        ({"explosive_kinds": {"pipebomb": 1}}, "Did you mean pipe_bomb"),
        ({"weapon_kinds": {"sugar": 1}}, "unknown setting"),
        ({"threats": {"weapon": "often"}}, "expected a number"),
        ({"threats": {"max_items_per_class": 2.5}}, "whole number"),
        ({"bodies": [400]}, "not catalogue bodies"),
        ({"spare_wheel": [0.7]}, "expected a number"),
    ],
)
def test_wrong_settings_are_explained(settings, message):
    with pytest.raises(SettingsError, match=message):
        scene_settings(settings)


def test_settings_files_are_toml_or_json(tmp_path):
    (tmp_path / "scenes.toml").write_text("bodies = [3]\n\n[threats]\nhidden_person = 0.6\n", encoding="utf-8")
    (tmp_path / "scenes.json").write_text(
        json.dumps({"bodies": [3], "threats": {"hidden_person": 0.6}}), encoding="utf-8"
    )
    assert load_scene_settings(tmp_path / "scenes.toml") == load_scene_settings(tmp_path / "scenes.json")
    assert load_scene_settings(tmp_path / "scenes.toml").threats.hidden_person == 0.6


def test_scenes_use_the_chosen_vehicle_and_bodies():
    config = scene_settings(
        {"vehicle_models": [CHOSEN_MODEL], "bodies": list(CHOSEN_BODIES), "threats": {"hidden_person": 1.0}}
    )
    randomizer = SceneRandomizer.for_split(AssetSplit.TRAIN, config)
    people = set()

    for seed in range(4):
        scene = randomizer.sample(np.random.default_rng(seed))
        assert scene.vehicle.model.model_id == CHOSEN_MODEL
        people |= {o.asset_id for o in scene.objects if o.kind == ObjectKind.HUMAN}

    assert people and people <= {f"human/{b:03d}" for b in CHOSEN_BODIES}


def test_vehicle_names_resolve_or_list_the_choices():
    assert resolve_vehicle_id(CHOSEN_MODEL) == CHOSEN_MODEL

    with pytest.raises(ValueError, match="catalog"):
        resolve_vehicle_id("no_such_car_1999")


def test_the_catalogue_lists_choices():
    assert compact([0, 1, 2, 5, 7, 8]) == "0-2, 5, 7-8"
    assert any("[explosive_kinds]" in line and "gunpowder" in line for line in kind_lines())
    lines = vehicle_lines()
    assert any("none" in line for line in lines)  # The tests see no converted vehicles.
    assert sum(line.strip().startswith(t.value) for line in lines for t in VehicleType) == len(VehicleType)


@pytest.fixture(scope="module")
def stored(preview_portal_spec, tmp_path_factory):
    root = tmp_path_factory.mktemp("dataset")
    config = SimulationConfig(split=AssetSplit.TRAIN, portal=preview_portal_spec, cameras=None)
    simulator = SampleSimulator(config, device="cpu")
    store = SampleStore(root)
    store.write_manifest({"split": "train", "base_seed": 0, "views": [v.value for v in preview_portal_spec.views]})

    for i in (0, 1):
        store.write(simulator.simulate(i))

    return root


def test_samples_and_datasets_are_summarised(stored):
    store = SampleStore(stored)
    text = describe_record(store.read_record(1))
    assert "Passage 1 (train split" in text and "transmission_top" in text and "objects" in text
    assert describe_record(store.read_record(1)) == describe_record(sample_record(store.read(1)))
    summary = describe_dataset(stored)
    assert "2 passages" in summary and "Passages carrying each class" in summary and "occupant" in summary


def test_the_cli_writes_settings_and_summarises(stored, tmp_path, capsys):
    main(["settings", "--out", str(tmp_path / "scenes.toml")])
    assert load_scene_settings(tmp_path / "scenes.toml") == RandomizationConfig()
    main(["info", "--data", str(stored)])
    assert "2 passages" in capsys.readouterr().out


def test_a_report_reads_in_plain_language():
    passage = {"auc": 0.9, "positives": 10, "negatives": 90}
    passage |= {"pd@pfa=0.01": 0.3, "threshold@pfa=0.01": 0.7, "pd@pfa=0.05": 0.6, "threshold@pfa=0.05": 0.4}
    report = {
        "detection": {
            "passages": 100,
            "seconds_per_passage": 0.1,
            "passage": {"weapon": passage},
            "average_precision": {"weapon": 0.5},
            "localisation_error_m": {"weapon": 0.04},
            "counts": {"weapon": 12},
            "mean_average_precision_threats": 0.5,
        }
    }
    text = describe_report(report)
    assert "10/100" in text and "60%" in text and "4.0 cm" in text and "How to read it" in text
