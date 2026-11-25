"""NIR occupant cameras at the inspection stop (three directions) and their synthetic rendering.

Stop frame: origin on the road at the stop line on the lane centre line, x along travel, y to the
driver's left, z up. The vehicle stops with its front bumper at stop-frame x = `front_x_m` (< 0).
Cameras see through glazing (850 nm illumination penetrates tinted glass); every other material is
opaque. The renderer produces an NIR intensity image and, per person, exact ground-truth visibility.
"""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import torch
from numpy.typing import NDArray

from xray_detector.physics.materials import MATERIAL_SPECS, Material, optically_opaque_mask
from xray_detector.scanner.tracing import NO_HIT, FirstHitReducer, PathLengthReducer, RayBundle, default_device, trace
from xray_detector.scanner.views import DeviceScene
from xray_detector.scene.labels import PERSON_CLASSES, ObjectKind
from xray_detector.scene.objects import Scene

BACKGROUND_INTENSITY = 0.08
"""NIR intensity of rays that hit nothing (road / booth background), relative to exposure."""
ILLUMINATION_REFERENCE_M = 2.5
"""Distance at which the co-located NIR illuminator gives unit irradiance (inverse-square falloff)."""
EXPOSURE_PERCENTILE = 99.0
"""Auto-exposure: this percentile of the scene radiance is mapped to EXPOSURE_TARGET."""
EXPOSURE_TARGET = 0.9
SENSOR_NOISE_SIGMA = 0.02
MIN_VISIBLE_PIXELS = 12


class CameraPosition(Enum):
    LEFT = "left"
    """Driver side, at the booth window."""
    RIGHT = "right"
    """Passenger side, on a pole."""
    FRONT = "front"
    """On the stop-line gantry, looking through the windshield."""
    PLATE = "plate"
    """License-plate (ALPR) camera, low in front of the stop line, aimed at the front plate."""


OCCUPANT_CAMERAS = frozenset({CameraPosition.LEFT, CameraPosition.RIGHT, CameraPosition.FRONT})
"""Cameras used for counting and locating visible occupants."""


@dataclass(frozen=True, slots=True)
class CameraSpec:
    position: CameraPosition
    location_m: tuple[float, float, float]
    target_m: tuple[float, float, float]
    horizontal_fov_deg: float
    resolution: tuple[int, int]
    """(width, height) in pixels."""


@dataclass(frozen=True, slots=True)
class StopPose:
    front_x_m: float
    lateral_offset_m: float

    def _shift(self, vehicle_length_m: float) -> NDArray:
        return np.array([self.front_x_m - vehicle_length_m, self.lateral_offset_m, 0.0])

    def vehicle_to_stop(self, points: NDArray, vehicle_length_m: float) -> NDArray:
        return np.asarray(points, dtype=np.float64) + self._shift(vehicle_length_m)

    def stop_to_vehicle(self, points: NDArray, vehicle_length_m: float) -> NDArray:
        return np.asarray(points, dtype=np.float64) - self._shift(vehicle_length_m)


@dataclass(frozen=True)
class CameraRigSpec:
    cameras: tuple[CameraSpec, ...] = (
        CameraSpec(
            position=CameraPosition.LEFT,
            location_m=(-2.8, 3.2, 1.45),
            target_m=(-2.8, 0.0, 1.05),
            horizontal_fov_deg=70.0,
            resolution=(480, 300),
        ),
        CameraSpec(
            position=CameraPosition.RIGHT,
            location_m=(-2.8, -3.2, 1.45),
            target_m=(-2.8, 0.0, 1.05),
            horizontal_fov_deg=70.0,
            resolution=(480, 300),
        ),
        CameraSpec(
            position=CameraPosition.FRONT,
            location_m=(1.5, 0.0, 2.4),
            target_m=(-2.6, 0.0, 1.1),
            horizontal_fov_deg=42.0,
            resolution=(480, 300),
        ),
        CameraSpec(
            position=CameraPosition.PLATE,
            location_m=(2.6, 0.6, 0.9),
            target_m=(-0.3, 0.0, 0.50),
            horizontal_fov_deg=24.0,
            resolution=(480, 300),
        ),
    )
    stop_offset_mean_m: float = -0.30
    """Mean stop position of the front bumper relative to the stop line."""
    stop_offset_sigma_m: float = 0.15
    lateral_sigma_m: float = 0.10
    measurement_sigma_m: float = 0.03
    """Accuracy of the laser range / light-curtain measurement of the stop pose."""


@dataclass(frozen=True)
class ObjectVisibility:
    """Ground truth of one object (a person, the license plate) in one camera frame."""

    box: tuple[float, float, float, float] | None
    """Box of the object's visible pixels, None if not visible."""
    visible_fraction: float
    """Visible pixels over pixels the object would cover without occluders."""
    visible_pixels: int = 0


@dataclass
class CameraFrame:
    camera: CameraPosition
    image: NDArray[np.uint8]
    """(height, width) NIR intensity."""
    persons: dict[int, ObjectVisibility] = field(default_factory=dict)
    plate: ObjectVisibility | None = None


@dataclass
class CameraCapture:
    true_pose: StopPose
    measured_pose: StopPose
    vehicle_length_m: float
    frames: dict[CameraPosition, CameraFrame]
    true_plate: str = ""
    """Simulation ground truth used by the simulated plate reader (empty for real captures)."""
    true_model_id: str = ""
    """Simulation ground truth used by the simulated vehicle identifier (empty for real captures)."""


class PinholeCamera:
    """Ideal pinhole camera (rectified; real systems undistort with calibrated intrinsics)."""

    def __init__(self, spec: CameraSpec) -> None:
        self.spec = spec
        width, height = spec.resolution
        self.focal_px = 0.5 * width / np.tan(np.deg2rad(spec.horizontal_fov_deg) / 2)
        self.center = np.array([0.5 * width, 0.5 * height])
        forward = np.subtract(spec.target_m, spec.location_m)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        self.axes = np.stack([right, down, forward])  # camera x (right), y (down), z (forward) in stop frame

    def pixel_directions(self) -> NDArray:
        """(H * W, 3) unit ray directions in the stop frame, row-major."""
        width, height = self.spec.resolution
        u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        local = np.stack(
            [(u - self.center[0]) / self.focal_px, (v - self.center[1]) / self.focal_px, np.ones_like(u)], axis=-1
        ).reshape(-1, 3)
        directions = local @ self.axes
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)

    def ray_through(self, pixel: NDArray) -> tuple[NDArray, NDArray]:
        """Stop-frame origin and unit direction of the ray through an image point (u, v)."""
        local = np.array(
            [
                (pixel[0] - self.center[0]) / self.focal_px,
                (pixel[1] - self.center[1]) / self.focal_px,
                1.0,
            ]
        )
        direction = local @ self.axes
        return np.asarray(self.spec.location_m, dtype=np.float64), direction / np.linalg.norm(direction)

    def project(self, points_stop: NDArray) -> tuple[NDArray, NDArray]:
        """Pixel coordinates (N, 2) and depth (N,) of stop-frame points."""
        local = (np.asarray(points_stop) - np.asarray(self.spec.location_m)) @ self.axes.T
        depth = local[:, 2]
        pixels = local[:, :2] / np.maximum(depth[:, None], 1e-6) * self.focal_px + self.center
        return pixels, depth


class CameraRig:
    """The three stop-line cameras; renders synthetic frames of a scene."""

    def __init__(self, spec: CameraRigSpec | None = None, device: torch.device | None = None) -> None:
        self.spec = spec or CameraRigSpec()
        self.device = device or default_device()
        self.cameras = {c.position: PinholeCamera(c) for c in self.spec.cameras}
        self.opaque = torch.as_tensor(optically_opaque_mask(), device=self.device)
        self.reflectance = torch.as_tensor(
            [MATERIAL_SPECS[m].nir_reflectance for m in Material], dtype=torch.float32, device=self.device
        )

    def sample_pose(self, rng: np.random.Generator) -> tuple[StopPose, StopPose]:
        """True stop pose and the pose reported by the stop-line sensors."""
        s = self.spec
        true = StopPose(
            float(rng.normal(s.stop_offset_mean_m, s.stop_offset_sigma_m)), float(rng.normal(0.0, s.lateral_sigma_m))
        )
        measured = StopPose(
            true.front_x_m + float(rng.normal(0.0, s.measurement_sigma_m)),
            true.lateral_offset_m + float(rng.normal(0.0, s.measurement_sigma_m)),
        )
        return true, measured

    def capture(self, scene: Scene, rng: np.random.Generator) -> CameraCapture:
        true_pose, measured_pose = self.sample_pose(rng)
        device_scene = DeviceScene.from_scene(scene, self.device)
        persons = [i for i, o in scene.labeled() if o.label in PERSON_CLASSES]
        plates = [i for i, o in enumerate(scene.objects) if o.kind == ObjectKind.LICENSE_PLATE]
        frames = {
            position: self._render(camera, scene=device_scene, persons=persons, plates=plates, pose=true_pose, rng=rng)
            for position, camera in self.cameras.items()
        }
        return CameraCapture(
            true_pose=true_pose,
            measured_pose=measured_pose,
            vehicle_length_m=device_scene.vehicle_length_m,
            frames=frames,
            true_plate=scene.license_plate,
            true_model_id=scene.vehicle.model.model_id,
        )

    def _render(
        self,
        camera: PinholeCamera,
        scene: DeviceScene,
        persons: list[int],
        plates: list[int],
        pose: StopPose,
        rng: np.random.Generator,
    ) -> CameraFrame:
        width, height = camera.spec.resolution
        origin_vehicle = pose.stop_to_vehicle(np.asarray(camera.spec.location_m), scene.vehicle_length_m)
        directions = camera.pixel_directions()
        rays = RayBundle.from_numpy(
            np.repeat(origin_vehicle[None], len(directions), axis=0), directions, device=self.device
        )
        solids = scene.solids
        first_hit = FirstHitReducer(len(rays), opaque=self.opaque[solids.material], owner=solids.owner)
        tracked = persons + plates
        owner_columns = (
            torch.stack([solids.owner == p for p in tracked], 1).float()
            if tracked
            else torch.zeros((len(solids), 0), device=self.device)
        )
        coverage = PathLengthReducer(len(rays), owner_columns)
        trace(rays, solids, reducers=[first_hit, coverage])
        image = self._shade(first_hit, materials=solids.material, rng=rng).reshape(height, width)
        owner = first_hit.hit_owner.cpu().numpy().reshape(height, width)
        covered = (coverage.result > 0).cpu().numpy().T.reshape(-1, height, width)
        visibility = self._visibility(tracked, owner=owner, covered=covered)
        plate = visibility[plates[0]] if plates else None
        return CameraFrame(
            camera=camera.spec.position, image=image, persons={p: visibility[p] for p in persons}, plate=plate
        )

    def _shade(self, first_hit: FirstHitReducer, materials: torch.Tensor, rng: np.random.Generator) -> NDArray:
        hit = first_hit.hit_owner != NO_HIT
        material = materials[first_hit.hit_solid.clamp_min(0)]
        falloff = (ILLUMINATION_REFERENCE_M / first_hit.distance.clamp_min(0.3)) ** 2
        radiance = (self.reflectance[material] * falloff).cpu().numpy()
        hit_mask = hit.cpu().numpy()
        exposure = EXPOSURE_TARGET / max(
            float(np.percentile(radiance[hit_mask], EXPOSURE_PERCENTILE)) if hit_mask.any() else 1.0, 1e-6
        )
        intensity = np.where(hit_mask, radiance * exposure, BACKGROUND_INTENSITY)
        noisy = intensity + rng.normal(0.0, SENSOR_NOISE_SIGMA, len(intensity))
        return (np.clip(noisy, 0.0, 1.0) * 255).astype(np.uint8)

    @staticmethod
    def _visibility(objects: list[int], owner: NDArray, covered: NDArray) -> dict[int, ObjectVisibility]:
        result = {}

        for column, person in enumerate(objects):
            visible = owner == person
            footprint = int(covered[column].sum())
            count = int(visible.sum())
            box = None

            if count >= MIN_VISIBLE_PIXELS:
                rows, cols = np.flatnonzero(visible.any(1)), np.flatnonzero(visible.any(0))
                box = (float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1))

            result[person] = ObjectVisibility(
                box=box, visible_fraction=count / footprint if footprint else 0.0, visible_pixels=count
            )

        return result
