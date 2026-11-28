"""Surfaces drawn on a regular grid, and the volumes they enclose.

Used to make closed solids out of surfaces that are not closed: a fuel tank's two half shells, the skin of a
component whose mass is prescribed, a downloaded part whose triangles leave small gaps. Gaps up to a few cells are
sealed by growing the walls, the outside is flooded from the grid's border, and what it cannot reach is the
interior; the interior is then grown back to the walls.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

SAMPLE_SPACING_M: Final = 0.008
"""Default spacing of the points that draw a surface (vehicle shells on 1 to 2 cm grids)."""
MAX_SUBDIVISION: Final = 64
"""A triangle is sampled at most this many steps along an edge."""
MARGIN_CELLS: Final = 3
"""Empty cells around the drawn surfaces, so the outside surrounds them."""


def surface_samples(triangles: NDArray[np.float64], spacing_m: float = SAMPLE_SPACING_M) -> NDArray[np.float64]:
    """Points covering triangles (T, 3, 3) at about `spacing_m` (vertices, edge midpoints, interiors)."""
    edge = np.maximum(
        np.linalg.norm(triangles[:, 1] - triangles[:, 0], axis=1),
        np.linalg.norm(triangles[:, 2] - triangles[:, 0], axis=1),
    )
    steps = np.clip(np.ceil(edge / spacing_m).astype(int), 1, MAX_SUBDIVISION)
    points = [triangles.reshape(-1, 3)]

    for n in np.unique(steps):
        chosen = triangles[steps == n]
        u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (u + v) <= n
        a, b = (u[keep] / n)[None, :, None], (v[keep] / n)[None, :, None]
        points.append(
            (chosen[:, None, 0] * (1 - a - b) + chosen[:, None, 1] * a + chosen[:, None, 2] * b).reshape(-1, 3)
        )

    return np.concatenate(points)


@dataclass
class SurfaceGrid:
    """Surfaces drawn on a regular grid (`wall` cells) with a margin of empty cells; `origin` is the lower corner
    of cell (0, 0, 0)."""

    wall: NDArray[np.bool_]
    origin: NDArray[np.float64]
    cell_m: float

    @classmethod
    def of(
        cls, triangles: list[NDArray[np.float64]], cell_m: float, spacing_m: float = SAMPLE_SPACING_M
    ) -> SurfaceGrid:
        """The grid of triangle sets (each (T, 3, 3)) drawn by points `spacing_m` apart."""
        lower = np.min([t.reshape(-1, 3).min(axis=0) for t in triangles], axis=0) - MARGIN_CELLS * cell_m
        upper = np.max([t.reshape(-1, 3).max(axis=0) for t in triangles], axis=0) + MARGIN_CELLS * cell_m
        wall = np.zeros(np.ceil((upper - lower) / cell_m).astype(int), dtype=bool)

        for part in triangles:
            index = np.floor((surface_samples(part, spacing_m=spacing_m) - lower) / cell_m).astype(int)
            wall[index[:, 0], index[:, 1], index[:, 2]] = True

        return cls(wall=wall, origin=lower, cell_m=cell_m)

    @classmethod
    def padded(cls, wall: NDArray[np.bool_], origin: NDArray[np.float64], cell_m: float) -> SurfaceGrid:
        """A grid of already drawn wall cells, given the margin of empty cells."""
        return cls(wall=np.pad(wall, MARGIN_CELLS), origin=np.asarray(origin) - MARGIN_CELLS * cell_m, cell_m=cell_m)

    def sealed(self, seal_steps: tuple[int, ...], min_m3: float) -> NDArray[np.bool_] | None:
        """The cells the outside cannot reach once gaps of up to twice a seal width are closed (the narrowest seal
        that encloses at least `min_m3`), grown back to the walls; None if none does."""
        structure = ndimage.generate_binary_structure(3, 1)

        for seal in seal_steps:
            sealed = ndimage.binary_dilation(self.wall, structure=structure, iterations=seal)
            outside, _ = ndimage.label(~sealed, structure=structure)
            borders = (outside[[0, -1]], outside[:, [0, -1]], outside[:, :, [0, -1]])
            interior = ~sealed & ~np.isin(outside, np.unique(np.concatenate([b.ravel() for b in borders])))
            interior = ndimage.binary_dilation(interior, structure=structure, iterations=seal) & ~self.wall

            if interior.sum() * self.cell_m**3 >= min_m3:
                return interior

        return None

    def between(self) -> NDArray[np.bool_]:
        """The cells between the lowest and the highest wall of each vertical column."""
        has_wall = self.wall.any(axis=2)
        height = self.wall.shape[2]
        low = np.where(has_wall, self.wall.argmax(axis=2), height)
        high = np.where(has_wall, height - 1 - self.wall[:, :, ::-1].argmax(axis=2), -1)
        z = np.arange(height)
        return (z > low[..., None]) & (z < high[..., None]) & ~self.wall
