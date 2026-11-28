"""Vehicle-to-reference variation and the model-prior network inputs."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from xray_detector.cli import build_parser
from xray_detector.data.sample import HIGH_ENERGY
from xray_detector.data.simulation import SampleSimulator, SimulationConfig
from xray_detector.data.storage import SampleStore
from xray_detector.detection.encoding import NO_DIFFERENCE, EncodingSpec, encode_view
from xray_detector.detection.model_prior import ModelPriorProvider, UnrecognizedSamples, cavity_mask, recognized
from xray_detector.detection.reference import ReferenceScans
from xray_detector.scanner.geometry import ScanView
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.randomizer import RandomizationConfig, SceneRandomizer
from xray_detector.scene.variation import VariationSpec, vary

VIEW = ScanView.TRANSMISSION_TOP


@pytest.fixture(scope="module")
def portal_spec(preview_portal_spec):
    return preview_portal_spec.with_views(VIEW, ScanView.TRANSMISSION_SIDE)


@pytest.fixture(scope="module")
def provider(portal_spec, cpu) -> ModelPriorProvider:
    return ModelPriorProvider(ReferenceScans(portal_spec, device=cpu))


@pytest.fixture(scope="module")
def sample(portal_spec, provider, cpu):
    """A passage without everyday cargo, which carries no labels: only labelled objects differ from the model."""
    config = SimulationConfig(
        portal=portal_spec, randomization=RandomizationConfig(clutter_mean_count=0.0), cameras=None
    )
    return provider.attach(SampleSimulator(config, device=cpu).simulate(2))


def test_variation_lowers_the_loaded_body_and_adds_accessories():
    randomizer = SceneRandomizer.for_split(AssetSplit.TEST, RandomizationConfig(variation=None))
    accessories, drops = 0, []

    for seed in range(12):
        scene = randomizer.sample(np.random.default_rng(seed))
        varied = vary(scene, rng=np.random.default_rng(seed), spec=VariationSpec(ride_height_sigma_m=0.0))
        accessories += len(varied.vehicle.solids) - len(scene.vehicle.solids)
        humans = [i for i, o in enumerate(scene.objects) if o.kind == ObjectKind.HUMAN]
        drops += [scene.objects[i].bounds.center[2] - varied.objects[i].bounds.center[2] for i in humans]

    assert accessories > 0
    assert np.median(drops) > 0.005


def test_cavity_mask_covers_the_doors_in_the_top_view(sample, portal_spec):
    image = sample.views[VIEW]
    mask = cavity_mask(
        sample.metadata.vehicle_model_id,
        image=image,
        fan=portal_spec.views[VIEW].fan,
        lateral_offset_m=sample.metadata.measured_lateral_offset_m,
    )
    assert mask.shape == image.shape[1:]
    assert 0.02 < mask.mean() < 0.6


def test_attached_priors_match_the_scan_where_nothing_was_added(sample):
    prior = sample.priors[VIEW]
    scan = sample.views[VIEW].data
    assert prior.model_id == sample.metadata.vehicle_model_id
    assert prior.reference.shape == scan.shape
    unchanged = prior.reference[HIGH_ENERGY] > 0.3

    for obj in sample.objects:
        if VIEW in obj.boxes:
            x0, y0, x1, y1 = np.round(obj.boxes[VIEW].box).astype(int)
            unchanged[y0:y1, x0:x1] = False

    assert np.median(np.abs(scan[HIGH_ENERGY] - prior.reference[HIGH_ENERGY])[unchanged]) < 0.15


def test_priors_survive_storage(sample, tmp_path):
    store = SampleStore(tmp_path)
    store.write(sample)
    loaded = store.read(sample.metadata.sample_id)
    assert set(loaded.priors) == set(sample.priors)
    assert np.array_equal(loaded.priors[VIEW].cavities, sample.priors[VIEW].cavities)
    assert np.abs(loaded.priors[VIEW].reference - sample.priors[VIEW].reference).max() < 2e-4


def test_prior_encoding_adds_two_channels_and_marks_absent_priors(sample):
    spec = EncodingSpec(model_prior=True)
    with_prior = encode_view(sample.views[VIEW].data, view=VIEW, spec=spec, prior=sample.priors[VIEW])
    without = encode_view(sample.views[VIEW].data, view=VIEW, spec=spec, prior=None)
    assert with_prior.shape[0] == without.shape[0] == spec.channels == 5
    assert torch.all(without[3] == NO_DIFFERENCE) and torch.all(without[4] == 0.0)
    assert with_prior[4].float().mean() > 0.0


def test_recognition_is_deterministic_and_grows_with_the_share():
    ids = range(2000)
    half = {i for i in ids if not recognized(i, unrecognized_share=0.5, seed=3)}
    third = {i for i in ids if not recognized(i, unrecognized_share=0.3, seed=3)}
    assert third <= half and abs(len(half) / len(ids) - 0.5) < 0.05 and abs(len(third) / len(ids) - 0.3) < 0.05
    assert half == {i for i in ids if not recognized(i, unrecognized_share=0.5, seed=3)}
    assert all(recognized(i, unrecognized_share=0.0) for i in ids)
    assert not any(recognized(i, unrecognized_share=1.0) for i in ids)


def test_unrecognized_vehicles_get_no_prior(sample, provider):
    assert ModelPriorProvider(provider.references, unrecognized_share=1.0).attach(sample).priors is None
    assert ModelPriorProvider(provider.references, unrecognized_share=0.0).attach(sample).priors

    passages = [replace(sample, metadata=replace(sample.metadata, sample_id=i)) for i in range(400)]
    withheld = sum(s.priors is None for s in UnrecognizedSamples(passages, unrecognized_share=0.5, seed=1))
    assert 150 < withheld < 250
    assert all(s.priors for s in UnrecognizedSamples(passages, unrecognized_share=0.0))


def test_the_commands_take_the_unrecognized_share():
    parser = build_parser()
    assert parser.parse_args(["train-volume", "--train", "d", "--prior-dropout", "0.5"]).prior_dropout == 0.5
    assert (
        parser.parse_args(["evaluate-volume", "--weights", "w", "--data", "d", "--unrecognized", "1"]).unrecognized
        == 1.0
    )
    assert (
        parser.parse_args(
            ["generate", "--out", "o", "--count", "1", "--model-prior", "--unrecognized", "0.3"]
        ).unrecognized
        == 0.3
    )
