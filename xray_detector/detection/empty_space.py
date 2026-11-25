"""Model-aware check of the vehicle's normally empty spaces (structural cavities).

Every vehicle model has known empty volumes: door cavities, the gap above the roof liner, bumper cavities,
the dashboard void, the space under the seats and the free volume of the engine bay. Knowing the exact model
(make / model recognition, verified against the scan), material found in a cavity by subtracting the model's
empty-vehicle reference means the cavity is filled. A filled cavity is suspicious whatever the material; a
lead-like or opaque filling is a possible lead cover.

Localisation is 3-D (back-projection). Each cavity is sampled on a voxel grid and every voxel is projected into
each transmission view; a view sees the voxel filled if the residual on its ray exceeds `fill_attenuation` plus
the residual that the remaining misregistration can produce there. A voxel is filled if no inspecting view sees
its ray empty, and either `min_views` views see it filled, or one view does whose ray does not cross the
occupiable interior (an exclusive ray: from above, a door cavity is nearly all the ray crosses; a roof liner is
not, the luggage below it is on the same ray). The occupiable interior at a position along the vehicle is the
hull of the zones that legitimately hold people and things nearby (seats, footwells, cargo), up to the roof
liner. Fillings shorter than `min_length_m` along the vehicle are dropped (residual edges of transverse
structure), and the largest connected filled volume must exceed `min_fill_volume_m3`.

Rays through regular dense parts (reference) or detected persons cannot inspect. Voxels that neither an
exclusive ray nor `min_views` views inspect are blind spots, reported through `coverage` (typically the space
under an occupied seat, which the top view sees through the occupant and the side view through the seat frame).
"""

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from xray_detector.data.sample import HIGH_ENERGY, ScanSample
from xray_detector.detection.heavy_metal import HeavyMetalInspector, ScanAnalysis, without_boxes
from xray_detector.detection.material import ViewAnalysis
from xray_detector.detection.reference import REFERENCE_OPTIONS
from xray_detector.scanner.geometry import ColumnGrid, FanGeometry, ScanView
from xray_detector.scene.assets.vehicles import build_vehicle, model_from_id
from xray_detector.scene.labels import ZoneKind
from xray_detector.scene.objects import Zone

NORMALLY_EMPTY: Final = frozenset(
    {
        ZoneKind.DOOR_CAVITY,
        ZoneKind.ROOF_LINER,
        ZoneKind.BUMPER,
        ZoneKind.DASHBOARD,
        ZoneKind.UNDER_FRONT_SEAT,
        ZoneKind.UNDER_REAR_SEAT,
        ZoneKind.ENGINE_BAY,
    }
)
"""Zone kinds that are empty by design. Cargo areas, seats and footwells legitimately hold things, and the
spare-wheel well holds varying equipment (spare wheel, repair kit, jack): those are left to the detector and
the heavy-metal check."""

Box = tuple[float, float, float, float]
INTERIOR_REACH_M: Final = 0.3
"""The occupiable interior at a position includes zones this close along the vehicle: it bridges the gaps
between seat rows, footwells and the cargo area, where loose things can lie too."""


@lru_cache(maxsize=256)
def vehicle_zones(model_id: str) -> tuple[Zone, ...]:
    """All zones of a vehicle model (vehicle frame), in its reference configuration."""
    return tuple(build_vehicle(model_from_id(model_id), REFERENCE_OPTIONS).zones)


@dataclass(frozen=True)
class InteriorSlice:
    """Cross-section (y-z rectangle) of the occupiable interior over a set of positions along the vehicle."""

    positions: NDArray[np.bool_]
    minimum_yz: NDArray[np.float64]
    maximum_yz: NDArray[np.float64]


def occupiable_interior(
    model_id: str, x_m: NDArray[np.float64], reach_m: float = INTERIOR_REACH_M
) -> list[InteriorSlice]:
    """Per position `x_m`: hull of the occupiable zones within `reach_m` along the vehicle, up to the roof liner."""
    zones = vehicle_zones(model_id)
    occupiable = [z for z in zones if z.kind not in NORMALLY_EMPTY]
    liners = [z.region.minimum[2] for z in zones if z.kind == ZoneKind.ROOF_LINER]
    covering = np.array(
        [(x_m >= z.region.minimum[0] - reach_m) & (x_m <= z.region.maximum[0] + reach_m) for z in occupiable]
    ).T
    slices = []

    for key in np.unique(covering, axis=0):
        members = [z.region for z, member in zip(occupiable, key) if member]

        if not members:
            continue

        top = max([r.maximum[2] for r in members] + liners)
        slices.append(
            InteriorSlice(
                positions=np.all(covering == key, axis=1),
                minimum_yz=np.min([r.minimum[1:] for r in members], axis=0),
                maximum_yz=np.array([np.max([r.maximum[1] for r in members]), top]),
            )
        )

    return slices


class FillMaterial(Enum):
    ORGANIC = "organic"
    METAL = "metal"
    HIGH_Z = "high_z"
    """Lead-like: possible lead cover."""
    OPAQUE = "opaque"
    """The beam does not get through: possible thick lead cover."""


@dataclass(frozen=True, slots=True)
class EmptySpaceSettings:
    fill_attenuation: float = 0.35
    """Residual high-energy attenuation that counts as material (about 2 cm of organics or 1.3 mm of steel)."""
    voxel_m: float = 0.01
    """Sampling of the cavities (comparable to the views' pixel size at the vehicle)."""
    min_views: int = 2
    """Views that must see a voxel filled unless one of them has an exclusive ray through it."""
    min_crossing_m: float = 0.01
    """A ray crosses the occupiable interior if its chord through it is longer than this (corners are ignored)."""
    min_fill_volume_m3: float = 0.0028
    """Smallest reported filled volume (2.8 L): calibrated on validation passages (`evaluate-checks`, seed 2001) so
    that at most 5 % of ordinary vehicles show filled-cavity evidence. Ordinary vehicles differ from their reference
    (tow bars, stance), so smaller fillings cannot be told from that variation by this rule."""
    min_length_m: float = 0.03
    """Fillings shorter along the vehicle are removed (residual edges of slightly misregistered transverse
    structure: bulkheads, cross members, the vehicle's ends)."""
    person_margin_px: float = 4.0
    """Detected person boxes are widened by this much (smoothing spreads the body's attenuation beyond the box)."""
    material_fraction: float = 0.25
    """Share of the filling's pixels that must be opaque / lead-like for that material to be reported."""


@dataclass(frozen=True)
class EmptySpaceFinding:
    zone: str
    kind: ZoneKind
    material: FillMaterial
    volume_m3: float
    """Volume of the largest connected filled region (an upper bound of the material's volume)."""
    fill_fraction: float
    """Share of the cavity's inspected volume that is filled."""
    boxes: dict[ScanView, Box]
    """Per view: pixel-edge (x_min, y_min, x_max, y_max) of the rays through the filled region."""
    center_m: tuple[float, float, float]
    """Vehicle-frame centroid of the filled region."""
    mean_residual_attenuation: float

    @property
    def possible_lead_cover(self) -> bool:
        return self.material in (FillMaterial.HIGH_Z, FillMaterial.OPAQUE)


def _centers(low: float, high: float, step: float) -> NDArray[np.float64]:
    """Centres of equal cells covering [low, high], at most `step` wide (at least one cell)."""
    n = max(1, int(np.ceil((high - low) / step)))
    return low + (np.arange(n) + 0.5) * (high - low) / n


@dataclass(frozen=True)
class CavityGrid:
    """Voxel centres of a cavity: a (y, z) cross-section grid times positions x along the vehicle."""

    x_m: NDArray[np.float64]
    points_yz: NDArray[np.float64]
    """(N, 2) cross-section points, y-major."""
    shape: tuple[int, int, int]
    """(ny, nz, nx)."""
    voxel_volume_m3: float

    @classmethod
    def of(cls, zone: Zone, step_m: float) -> CavityGrid:
        x, y, z = (_centers(lo, high=hi, step=step_m) for lo, hi in zip(zone.region.minimum, zone.region.maximum))
        grid_y, grid_z = np.meshgrid(y, z, indexing="ij")
        volume = float(np.prod(zone.region.size)) / (len(x) * len(y) * len(z))
        return cls(
            x_m=x,
            points_yz=np.column_stack([grid_y.ravel(), grid_z.ravel()]),
            shape=(len(y), len(z), len(x)),
            voxel_volume_m3=volume,
        )

    def voxel_centers(self, mask: NDArray[np.bool_]) -> NDArray[np.float64]:
        """(K, 3) vehicle-frame centres of the voxels in a (ny, nz, nx) mask."""
        iy, iz, ix = np.nonzero(mask)
        yz = self.points_yz.reshape(self.shape[0], self.shape[1], 2)[iy, iz]
        return np.column_stack([self.x_m[ix], yz])


@dataclass(frozen=True)
class _ViewSamples:
    """One view's verdict on every voxel (N cross-section points x nx positions)."""

    filled: NDArray[np.bool_]
    inspectable: NDArray[np.bool_]
    exclusive: NDArray[np.bool_]
    """The voxel's ray does not cross the occupiable interior: a filling on it is in this cavity."""
    rows: NDArray[np.int64]
    columns: NDArray[np.int64]

    def box(self, voxels: NDArray[np.bool_]) -> Box:
        """Pixel box of the rays through the selected (N, nx) voxels."""
        points, positions = np.nonzero(voxels)
        rows, columns = self.rows[points], self.columns[positions]
        return float(columns.min()), float(rows.min()), float(columns.max() + 1), float(rows.max() + 1)

    def pixel_mask(self, voxels: NDArray[np.bool_], shape: tuple[int, int]) -> NDArray[np.bool_]:
        """Image mask of the pixels that saw the selected voxels filled."""
        points, positions = np.nonzero(voxels & self.filled)
        mask = np.zeros(shape, dtype=bool)
        mask[self.rows[points], self.columns[positions]] = True
        return mask


class EmptySpaceInspector:
    """Checks the normally empty volumes of the identified vehicle model in every transmission view."""

    def __init__(self, heavy_metal: HeavyMetalInspector, settings: EmptySpaceSettings = EmptySpaceSettings()) -> None:
        self.heavy_metal, self.settings = heavy_metal, settings

    @staticmethod
    def cavities(model_id: str) -> list[Zone]:
        """The model's normally empty volumes (vehicle frame)."""
        return [z for z in vehicle_zones(model_id) if z.kind in NORMALLY_EMPTY]

    def inspect(
        self,
        sample: ScanSample,
        model_id: str | None = None,
        person_boxes: dict[ScanView, NDArray] | None = None,
        analyses: ScanAnalysis | None = None,
    ) -> list[EmptySpaceFinding]:
        """Filled cavities of the sample, checked against `model_id` (defaults to the simulation ground truth)."""
        model_id = model_id or sample.metadata.vehicle_model_id
        analyses = analyses or self.heavy_metal.analyses(sample, model_id)
        findings = []

        for zone in self.cavities(model_id):
            finding = self._inspect_cavity(
                sample, model_id=model_id, zone=zone, analyses=analyses, person_boxes=person_boxes or {}
            )

            if finding is not None:
                findings.append(finding)

        return findings

    def coverage(
        self,
        sample: ScanSample,
        model_id: str | None = None,
        analyses: ScanAnalysis | None = None,
        person_boxes: dict[ScanView, NDArray] | None = None,
    ) -> dict[str, float]:
        """Per cavity: share of its volume that enough views can inspect (the rest is a blind spot)."""
        model_id = model_id or sample.metadata.vehicle_model_id
        analyses = analyses or self.heavy_metal.analyses(sample, model_id)
        coverage = {}

        for zone in self.cavities(model_id):
            grid = CavityGrid.of(zone, self.settings.voxel_m)
            views = self._samples(
                sample, model_id=model_id, zone=zone, grid=grid, analyses=analyses, person_boxes=person_boxes or {}
            )
            coverage[zone.name] = float(self._inspected(views).mean())

        return coverage

    def _inspect_cavity(
        self,
        sample: ScanSample,
        model_id: str,
        zone: Zone,
        analyses: ScanAnalysis,
        person_boxes: dict[ScanView, NDArray],
    ) -> EmptySpaceFinding | None:
        grid = CavityGrid.of(zone, self.settings.voxel_m)
        views = self._samples(
            sample, model_id=model_id, zone=zone, grid=grid, analyses=analyses, person_boxes=person_boxes
        )
        inspected = self._inspected(views)
        region = self._largest_region(self._long_enough(self._filled(views).reshape(grid.shape), grid))

        if not region.any() or region.sum() * grid.voxel_volume_m3 < self.settings.min_fill_volume_m3:
            return None

        return self._finding(
            sample,
            zone=zone,
            grid=grid,
            views=views,
            analyses=analyses.views,
            region=region,
            inspected=int(inspected.sum()),
        )

    def _samples(
        self,
        sample: ScanSample,
        model_id: str,
        zone: Zone,
        grid: CavityGrid,
        analyses: ScanAnalysis,
        person_boxes: dict[ScanView, NDArray],
    ) -> dict[ScanView, _ViewSamples]:
        interior = occupiable_interior(model_id, grid.x_m)
        return {
            view: self._view_samples(
                sample,
                view=view,
                analysis=analysis,
                grid=grid,
                interior=interior,
                persons=person_boxes.get(view),
                lateral_offset_m=analyses.lateral_offset_m,
            )
            for view, analysis in analyses.views.items()
        }

    def _view_samples(
        self,
        sample: ScanSample,
        view: ScanView,
        analysis: ViewAnalysis,
        grid: CavityGrid,
        interior: list[InteriorSlice],
        persons: NDArray | None,
        lateral_offset_m: float,
    ) -> _ViewSamples:
        image = sample.views[view]
        fan = self.heavy_metal.analyzers[view].spec.fan
        lateral = np.array([lateral_offset_m, 0.0])
        rows = fan.rows_through(grid.points_yz + lateral)
        column_grid = ColumnGrid(
            x_origin_m=image.column_origin_m, pitch_m=image.column_pitch_m, n_columns=image.shape[2]
        )
        columns = np.rint(column_grid.column_of(grid.x_m)).astype(np.int64)
        valid = (rows >= 0)[:, None] & ((columns >= 0) & (columns < image.shape[2]))[None, :]
        rows, columns = np.clip(rows, 0, image.shape[1] - 1), np.clip(columns, 0, image.shape[2] - 1)
        margin = self.settings.person_margin_px * np.array([-1.0, -1.0, 1.0, 1.0])
        widened = None if persons is None else np.asarray(persons) + margin
        inspectable = without_boxes(~analysis.dense_reference, widened)[np.ix_(rows, columns)] & valid
        threshold = self.settings.fill_attenuation + analysis.registration_error
        material = (analysis.residual[HIGH_ENERGY] >= threshold) | analysis.opaque | analysis.high_z
        exclusive = self._exclusive(fan, grid=grid, interior=interior, lateral=lateral)
        return _ViewSamples(
            filled=material[np.ix_(rows, columns)] & inspectable,
            inspectable=inspectable,
            exclusive=exclusive,
            rows=rows,
            columns=columns,
        )

    def _exclusive(
        self, fan: FanGeometry, grid: CavityGrid, interior: list[InteriorSlice], lateral: NDArray
    ) -> NDArray[np.bool_]:
        """(N, nx) voxels whose ray does not cross the occupiable interior at the voxel's position along the vehicle."""
        exclusive = np.ones((len(grid.points_yz), len(grid.x_m)), dtype=bool)
        points = grid.points_yz + lateral

        for part in interior:
            chords = fan.chords_through(
                points, minimum_yz=part.minimum_yz + lateral, maximum_yz=part.maximum_yz + lateral
            )
            exclusive &= ~((chords > self.settings.min_crossing_m)[:, None] & part.positions[None, :])

        return exclusive

    def _inspected(self, views: dict[ScanView, _ViewSamples]) -> NDArray[np.bool_]:
        """(N, nx) voxels that enough views, or one exclusive ray, can inspect."""
        enough = np.sum([v.inspectable for v in views.values()], axis=0) >= self.settings.min_views
        return enough | np.logical_or.reduce([v.inspectable & v.exclusive for v in views.values()])

    def _filled(self, views: dict[ScanView, _ViewSamples]) -> NDArray[np.bool_]:
        """(N, nx) voxels that no inspecting view sees empty and enough views (or one exclusive ray) see filled."""
        consistent = np.logical_and.reduce([v.filled | ~v.inspectable for v in views.values()])
        enough = np.sum([v.filled for v in views.values()], axis=0) >= self.settings.min_views
        return consistent & (enough | np.logical_or.reduce([v.filled & v.exclusive for v in views.values()]))

    def _long_enough(self, mask: NDArray[np.bool_], grid: CavityGrid) -> NDArray[np.bool_]:
        """Opening along the vehicle: keeps the parts of `mask` at least `min_length_m` long in x."""
        pitch = grid.x_m[1] - grid.x_m[0] if len(grid.x_m) > 1 else self.settings.voxel_m
        length = int(np.ceil(self.settings.min_length_m / pitch))
        return ndimage.binary_opening(mask, structure=np.ones((1, 1, length), dtype=bool)) if length > 1 else mask

    @staticmethod
    def _largest_region(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        regions, count = ndimage.label(mask)

        if count == 0:
            return mask

        sizes = ndimage.sum_labels(mask, regions, index=np.arange(1, count + 1))
        return regions == 1 + int(np.argmax(sizes))

    def _finding(
        self,
        sample: ScanSample,
        zone: Zone,
        grid: CavityGrid,
        views: dict[ScanView, _ViewSamples],
        analyses: dict[ScanView, ViewAnalysis],
        region: NDArray[np.bool_],
        inspected: int,
    ) -> EmptySpaceFinding:
        voxels = region.reshape(-1, grid.shape[2])
        masks = {
            view: v.pixel_mask(voxels, sample.views[view].shape[1:])
            for view, v in views.items()
            if (voxels & v.filled).any()
        }
        residual = np.mean([analyses[view].residual[HIGH_ENERGY][mask].mean() for view, mask in masks.items()])
        center = grid.voxel_centers(region).mean(axis=0)
        return EmptySpaceFinding(
            zone=zone.name,
            kind=zone.kind,
            material=self._material(masks, analyses),
            volume_m3=float(region.sum() * grid.voxel_volume_m3),
            fill_fraction=float(region.sum()) / max(inspected, 1),
            boxes={view: views[view].box(voxels) for view in masks},
            center_m=(float(center[0]), float(center[1]), float(center[2])),
            mean_residual_attenuation=float(residual),
        )

    def _material(
        self, filled: dict[ScanView, NDArray[np.bool_]], analyses: dict[ScanView, ViewAnalysis]
    ) -> FillMaterial:
        if _largest_share(filled, analyses=analyses, mask_name="opaque") >= self.settings.material_fraction:
            return FillMaterial.OPAQUE

        if _largest_share(filled, analyses=analyses, mask_name="high_z") >= self.settings.material_fraction:
            return FillMaterial.HIGH_Z

        view, mask = max(filled.items(), key=lambda item: item[1].sum())
        metal = self.heavy_metal.analyzers[view].pixels.is_metal(analyses[view], mask)
        return FillMaterial.METAL if metal else FillMaterial.ORGANIC


def _largest_share(
    filled: dict[ScanView, NDArray[np.bool_]], analyses: dict[ScanView, ViewAnalysis], mask_name: str
) -> float:
    """Largest share, over the views, of the filled pixels that are also in the named analysis mask."""
    return max(float(getattr(analyses[view], mask_name)[mask].mean()) for view, mask in filled.items())
