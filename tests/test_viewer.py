"""The dataset and model viewer: split discovery, filtering, rendering and the HTTP API."""

import json
import threading
import urllib.error
import urllib.request
from base64 import b64decode

import numpy as np
import pytest

from xray_detector.data.generation import generate_dataset
from xray_detector.data.simulation import SimulationConfig
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.catalog import HUMAN_FAMILY, AssetCatalog, AssetSplit
from xray_detector.scene.assets.humans import HumanPose
from xray_detector.viewer.browse import DataRoot, ImageMode, LabelFilter, SampleSummary
from xray_detector.viewer.models import catalog_payload, human_payload, vehicle_payload
from xray_detector.viewer.server import make_server
from xray_detector.volumetric.geometry import VolumeSpec
from xray_detector.volumetric.input_volume import VolumeLayer

VIEW = ScanView.TRANSMISSION_TOP
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
INDEX_TIMEOUT_S = 30.0
VOLUME_PORTAL_SCALE = 4.0
"""All five views at a quarter of the reference sampling: what the input volume needs, quickly."""


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory, preview_portal_spec, cpu):
    """Two splits: three train samples and two test samples."""
    root = tmp_path_factory.mktemp("data")
    portal = preview_portal_spec.with_views(VIEW)
    train = SimulationConfig(split=AssetSplit.TRAIN, portal=portal, cameras=None)
    test = SimulationConfig(split=AssetSplit.TEST, base_seed=3, portal=portal, cameras=None)
    generate_dataset(train, root / "train", n_samples=3, device="cpu", show_progress=False)
    generate_dataset(test, root / "test", n_samples=2, device="cpu", show_progress=False)
    return root


@pytest.fixture(scope="module")
def data(data_dir) -> DataRoot:
    root = DataRoot(data_dir)

    for split in root.splits.values():
        assert split.wait(INDEX_TIMEOUT_S)

    return root


def test_splits_are_found_in_order_and_indexed(data, data_dir):
    assert list(data.splits) == ["train", "test"]
    status = data.split("train").status()
    assert status["count"] == status["indexed"] == 3 and status["ready"]
    assert status["views"] == [VIEW.value]
    assert list(DataRoot(data_dir / "test").splits) == ["test"]  # A split directory on its own.


def test_filters_select_by_content_and_vehicle_type(data):
    split = data.split("train")
    everything = split.query()
    assert everything["total"] == 3 and [i["sample_id"] for i in everything["items"]] == [0, 1, 2]
    clean, threats = split.query(label=LabelFilter.CLEAN)["total"], split.query(label=LabelFilter.ANY_THREAT)["total"]
    assert clean + threats == 3
    vehicle_type = everything["items"][0]["vehicle_type"]
    assert all(i["vehicle_type"] == vehicle_type for i in split.query(vehicle_type=vehicle_type)["items"])
    assert split.query(offset=2, limit=5)["items"][0]["sample_id"] == 2


def test_summary_matching():
    summary = SampleSummary(sample_id=0, vehicle_type="sedan", model_id="vehicle_sedan/001", labels={"WEAPON": 1})
    assert summary.matches(LabelFilter.WEAPON, vehicle_type=None)
    assert summary.matches(LabelFilter.ANY_THREAT, vehicle_type="sedan")
    assert not summary.matches(LabelFilter.CLEAN, vehicle_type=None)
    assert not summary.matches(LabelFilter.ALL, vehicle_type="van")


@pytest.mark.parametrize("mode", list(ImageMode))
def test_every_display_mode_renders_a_png(data, mode):
    png = data.split("train").image_png(0, view=VIEW, mode=mode)
    assert png.startswith(PNG_SIGNATURE)


def test_the_input_volume_is_sent_one_byte_per_voxel(tmp_path, cpu):
    portal = PortalSpec().scaled(VOLUME_PORTAL_SCALE)
    config = SimulationConfig(split=AssetSplit.TEST, portal=portal, cameras=None)
    generate_dataset(config, tmp_path / "test", n_samples=1, device="cpu", show_progress=False)
    split = DataRoot(tmp_path, portal=portal).split("test")
    shape = VolumeSpec().shape

    for layer in (VolumeLayer.TRANSMISSION_BOTH, VolumeLayer.BACKSCATTER_LEFT):
        payload = split.volume_payload(0, layer=layer)
        assert payload["layer"] == layer.value and payload["shape"] == list(shape) and payload["scale"] > 0
        assert len(b64decode(payload["values"])) == np.prod(shape)
        assert ("material" in payload) == layer.is_transmission


def test_model_payloads_describe_solids_seats_and_bodies():
    vehicle = vehicle_payload("vehicle_suv/031")
    assert len(vehicle["solids"]) > 100 and vehicle["seats"] and vehicle["zones"]
    assert all(s["material"] != "AIR" for s in vehicle["solids"])
    assert np.allclose(np.array(vehicle["solids"][0]["rotation"]).shape, (3, 3))
    human = human_payload(3, pose=HumanPose.CURLED, seed=1)
    assert human["pose"] == "curled" and len(human["solids"]) > 20
    catalog = catalog_payload()
    assert len(catalog["vehicles"]) == 300 and len(catalog["humans"]) == AssetCatalog().count(HUMAN_FAMILY)
    assert any(h["is_child"] for h in catalog["humans"])


@pytest.fixture(scope="module")
def server(data_dir):
    server = make_server(data_dir, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _get(server, path: str) -> tuple[int, str, bytes]:
    try:
        with urllib.request.urlopen(server.url.rstrip("/") + path) as response:
            return response.status, response.headers["Content-Type"], response.read()

    except urllib.error.HTTPError as error:
        return error.code, error.headers["Content-Type"], error.read()


def test_http_api_serves_the_app_data_and_images(server):
    status, content_type, body = _get(server, "/")
    assert status == 200 and content_type.startswith("text/html") and b"app.js" in body
    assert _get(server, "/static/app.js")[0] == 200
    splits = json.loads(_get(server, "/api/splits")[2])
    assert [s["name"] for s in splits] == ["train", "test"]
    record = json.loads(_get(server, "/api/sample?split=train&id=1")[2])
    assert record["metadata"]["sample_id"] == 1
    status, content_type, body = _get(server, f"/api/image?split=train&id=1&view={VIEW.value}&mode=high")
    assert status == 200 and content_type == "image/png" and body.startswith(PNG_SIGNATURE)
    vehicle = json.loads(_get(server, f"/api/vehicle?model={record['metadata']['vehicle_model_id']}&fuel=0.2")[2])
    assert vehicle["options"]["fuel_level"] == 0.2
    assert json.loads(_get(server, "/api/human?variant=4&pose=lying&seed=2")[2])["pose"] == "lying"


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/api/sample?split=train&id=999", 404),
        ("/api/sample?split=nowhere&id=0", 404),
        ("/api/sample?split=train&id=x", 400),
        ("/api/image?split=train&id=0&view=transmission_top&mode=sepia", 400),
        ("/api/volume?split=train&id=0&layer=nowhere", 400),
        ("/api/volume?split=train&id=0", 422),  # One view, scanned with a coarser portal: no input volume.
        ("/api/volume?split=train&id=999", 404),
        ("/static/../server.py", 404),
        ("/no/such/page", 404),
    ],
)
def test_http_api_rejects_bad_requests(server, path, status):
    code, content_type, body = _get(server, path)
    assert code == status and "error" in json.loads(body)
