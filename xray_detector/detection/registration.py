"""Registration of an empty-vehicle reference image to a scan of the same vehicle model.

Along the vehicle the speed-measurement bias stretches each scan about the vehicle's front, and trigger timing
shifts it; across the vehicle the lateral-position error shifts top-view rows. Pitch, sag and part tolerances
of the individual vehicle remain after registration (`scene.variation`); downstream consumers must tolerate them.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from xray_detector.data.sample import HIGH_ENERGY

ColumnRegistration = tuple[float, int]
"""(stretch about the front edge, column shift)."""


@dataclass(frozen=True, slots=True)
class RegistrationSettings:
    max_stretch: float = 0.02
    """Largest stretch along the vehicle searched (speed-measurement error)."""
    stretch_step: float = 0.0005
    max_shift_px: int = 4
    """Largest column shift searched (trigger timing)."""
    max_row_shift_px: float = 2.0
    """Largest row shift searched (about one top-view row per 5 mm of lateral error left by the reference choice)."""
    row_shift_step_px: float = 0.25
    tolerance_px: float = 0.5
    """Misregistration along the vehicle assumed to remain after registration."""


def edge_profile(image: NDArray) -> NDArray:
    """Per row boundary, the high-energy attenuation step summed along the vehicle."""
    return np.abs(np.diff(image[HIGH_ENERGY], axis=0)).sum(axis=1)


@dataclass(frozen=True, slots=True)
class Registration:
    settings: RegistrationSettings = RegistrationSettings()

    def registered(self, reference: NDArray, scan: NDArray) -> NDArray:
        """Reference resampled to match the scan, along the vehicle and then across it."""
        return self.row_registered(self.column_registered(reference, scan), scan)

    def column_registered(self, reference: NDArray, scan: NDArray) -> NDArray:
        return self.apply_column_registration(reference, self.column_registration(reference, scan))

    def column_registration(self, reference: NDArray, scan: NDArray) -> ColumnRegistration:
        """Stretch and shift that best match the column profiles (total attenuation per column)."""
        s = self.settings
        scan_profile = scan[HIGH_ENERGY].sum(axis=0)
        reference_profile = reference[HIGH_ENERGY].sum(axis=0)
        columns = np.arange(scan.shape[2], dtype=float)
        front = float(columns[-1])
        best, best_error = (1.0, 0), np.inf

        for stretch in np.arange(1.0 - s.max_stretch, 1.0 + s.max_stretch + 1e-9, s.stretch_step):
            stretched = np.interp(front - (front - columns) / stretch, columns, reference_profile)

            for shift in range(-s.max_shift_px, s.max_shift_px + 1):
                error = np.abs(np.roll(stretched, shift) - scan_profile).sum()

                if error < best_error:
                    best, best_error = (stretch, shift), error

        return best

    @staticmethod
    def apply_column_registration(reference: NDArray, registration: ColumnRegistration) -> NDArray:
        stretch, shift = registration
        columns = np.arange(reference.shape[2], dtype=float)
        front = float(columns[-1])
        source = front - (front - (columns - shift)) / stretch
        index = np.clip(np.floor(source).astype(int), 0, len(columns) - 2)
        weight = np.clip(source - index, 0.0, 1.0).astype(np.float32)
        return reference[..., index] * (1.0 - weight) + reference[..., index + 1] * weight

    def row_registered(self, reference: NDArray, scan: NDArray) -> NDArray:
        """Reference shifted across the vehicle (sub-pixel) to match the scan's edge profile."""
        s = self.settings
        shifts = np.arange(-s.max_row_shift_px, s.max_row_shift_px + 1e-9, s.row_shift_step_px)
        shift = float(
            shifts[int(np.argmin([self.row_profile_error(reference, scan=scan, shift_px=t) for t in shifts]))]
        )
        return ndimage.shift(reference, (0.0, shift, 0.0), order=1, mode="nearest") if shift else reference

    @staticmethod
    def row_profile_error(reference: NDArray, scan: NDArray, shift_px: float = 0.0) -> float:
        """L1 distance between the edge profiles of scan and reference across the vehicle.

        Sharp structure (sheet metal seen edge-on, floor, sills) dominates the edge profile, while the smooth
        extra attenuation of occupants and cargo hardly moves it.
        """
        rows = np.arange(scan.shape[1] - 1, dtype=float)
        return float(np.abs(np.interp(rows - shift_px, rows, edge_profile(reference)) - edge_profile(scan)).sum())
