"""HTTP server of the viewer: a JSON / PNG API over `browse` and `models`, and the single-page app in `static/`.

Runs on the local machine only (127.0.0.1 by default) with the standard library's threading server.
"""

import json
import mimetypes
import threading
import webbrowser
from enum import Enum
from functools import cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final
from urllib.parse import parse_qs, urlparse

from xray_detector.scanner.geometry import ScanView
from xray_detector.scene.assets.humans import HumanPose
from xray_detector.scene.assets.vehicles import VehicleOptions
from xray_detector.viewer.browse import DataRoot, ImageMode, LabelFilter
from xray_detector.viewer.models import catalog_payload, human_payload, vehicle_payload
from xray_detector.volumetric.input_volume import VolumeLayer

STATIC_DIR: Final = Path(__file__).parent / "static"
DEFAULT_HOST: Final = "127.0.0.1"
DEFAULT_PORT: Final = 8765
NO_STORE: Final = "no-store"
IMMUTABLE_IMAGES: Final = "max-age=3600"
"""Rendered images of a stored sample never change while the server runs."""
BROWSER_DELAY_S: Final = 0.5
"""Pause before opening the browser, so the server is listening when the page asks."""


class Route(Enum):
    INDEX = "/"
    SPLITS = "/api/splits"
    SAMPLES = "/api/samples"
    SAMPLE = "/api/sample"
    IMAGE = "/api/image"
    CAMERA = "/api/camera"
    VOLUME = "/api/volume"
    CATALOG = "/api/catalog"
    VEHICLE = "/api/vehicle"
    HUMAN = "/api/human"


class BadRequest(ValueError):
    """A missing or malformed query parameter."""


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, data: DataRoot, address: tuple[str, int]) -> None:
        super().__init__(address, ViewerHandler)
        self.data = data

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/"


class ViewerHandler(BaseHTTPRequestHandler):
    server: ViewerServer

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        url = urlparse(self.path)
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}

        try:
            self._dispatch(url.path, query=query)

        except BadRequest as error:
            self._error(HTTPStatus.BAD_REQUEST, message=str(error))

        except ValueError as error:  # A valid request for something this sample cannot give (its input volume).
            self._error(HTTPStatus.UNPROCESSABLE_CONTENT, message=str(error))

        except (KeyError, FileNotFoundError) as error:
            self._error(HTTPStatus.NOT_FOUND, message=str(error).strip("'\""))

    def _dispatch(self, path: str, query: dict[str, str]) -> None:
        if path.startswith("/static/"):
            self._static(path.removeprefix("/static/"))
            return

        try:
            route = Route(path)

        except ValueError:
            raise FileNotFoundError(f"no page {path}") from None

        match route:
            case Route.INDEX:
                self._static("index.html")

            case Route.SPLITS:
                self._json([s.status() for s in self.server.data.splits.values()])

            case Route.SAMPLES:
                self._samples(query)

            case Route.SAMPLE:
                self._json(self.server.data.split(_text(query, "split")).record(_integer(query, "id")))

            case Route.IMAGE:
                self._image(query)

            case Route.CAMERA:
                split = self.server.data.split(_text(query, "split"))
                png = split.camera_png(_integer(query, "id"), position=_text(query, "position"))
                self._send(png, content_type="image/png", cache=IMMUTABLE_IMAGES)

            case Route.VOLUME:
                split = self.server.data.split(_text(query, "split"))
                layer = _enum(VolumeLayer, query.get("layer", VolumeLayer.TRANSMISSION_BOTH.value))
                self._json(split.volume_payload(_integer(query, "id"), layer=layer))

            case Route.CATALOG:
                self._json(_catalog())

            case Route.VEHICLE:
                self._json(vehicle_payload(_text(query, "model"), options=_vehicle_options(query)))

            case Route.HUMAN:
                pose = _enum(HumanPose, query.get("pose", HumanPose.SEATED.value))
                self._json(
                    human_payload(_integer(query, "variant"), pose=pose, seed=_integer(query, name="seed", default=0))
                )

    def _samples(self, query: dict[str, str]) -> None:
        split = self.server.data.split(_text(query, "split"))
        result = split.query(
            label=_enum(LabelFilter, query.get("label", LabelFilter.ALL.value)),
            vehicle_type=query.get("type") or None,
            offset=_integer(query, name="offset", default=0),
            limit=_integer(query, name="limit", default=0),
        )
        self._json(result)

    def _image(self, query: dict[str, str]) -> None:
        split = self.server.data.split(_text(query, "split"))
        png = split.image_png(
            _integer(query, "id"),
            view=_enum(ScanView, _text(query, "view")),
            mode=_enum(ImageMode, query.get("mode", ImageMode.MATERIAL.value)),
        )
        self._send(png, content_type="image/png", cache=IMMUTABLE_IMAGES)

    def _static(self, name: str) -> None:
        path = (STATIC_DIR / name).resolve()

        if STATIC_DIR.resolve() not in path.parents or not path.is_file():
            raise FileNotFoundError(f"no file {name}")

        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(path.read_bytes(), content_type=content_type, cache=NO_STORE)

    def _json(self, payload: Any) -> None:
        self._send(json.dumps(payload).encode("utf-8"), content_type="application/json", cache=NO_STORE)

    def _error(self, status: HTTPStatus, message: str) -> None:
        body = json.dumps({"error": message}).encode("utf-8")
        self._send(body, content_type="application/json", cache=NO_STORE, status=status)

    def _send(self, body: bytes, content_type: str, cache: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (http.server signature)
        """Quiet: the viewer is interactive, request logs would flood the terminal."""


@cache
def _catalog() -> dict[str, Any]:
    return catalog_payload()


def _text(query: dict[str, str], name: str) -> str:
    if not query.get(name):
        raise BadRequest(f"missing parameter '{name}'")

    return query[name]


def _integer(query: dict[str, str], name: str, default: int | None = None) -> int:
    if name not in query and default is not None:
        return default

    try:
        return int(_text(query, name))

    except ValueError:
        raise BadRequest(f"parameter '{name}' must be an integer") from None


def _enum[E: Enum](kind: type[E], value: str) -> E:
    try:
        return kind(value)

    except ValueError:
        choices = ", ".join(str(m.value) for m in kind)
        raise BadRequest(f"'{value}' is not one of: {choices}") from None


def _vehicle_options(query: dict[str, str]) -> VehicleOptions:
    defaults = VehicleOptions()
    return VehicleOptions(
        fuel_level=float(query.get("fuel", defaults.fuel_level)),
        spare_wheel=query.get("spare", str(defaults.spare_wheel)).lower() == "true",
        false_floor=query.get("false_floor", str(defaults.false_floor)).lower() == "true",
    )


def make_server(data: str | Path, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ViewerServer:
    """A server over the datasets in `data` (port 0 picks a free port)."""
    return ViewerServer(DataRoot(data), address=(host, port))


def serve(data: str | Path, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    """Serve until interrupted (Ctrl+C), optionally opening the default browser."""
    server = make_server(data, host=host, port=port)
    splits = ", ".join(f"{s.name} ({len(s.ids)})" for s in server.data.splits.values())
    print(f"viewer for {server.data.path}: {splits}", flush=True)
    print(f"open {server.url}  (Ctrl+C stops)", flush=True)

    if open_browser:
        threading.Timer(BROWSER_DELAY_S, webbrowser.open, args=(server.url,)).start()

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        pass

    finally:
        server.server_close()
