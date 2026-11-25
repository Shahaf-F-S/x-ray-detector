import numpy as np
import pytest

from xray_detector.scanner.geometry import ColumnGrid
from xray_detector.scanner.motion import ColumnResampler, MotionSpec, VehicleMotion, acquire

GRID = ColumnGrid(x_origin_m=0.0025, pitch_m=0.005, n_columns=800)


def test_steady_motion_resamples_positions_exactly():
    motion = VehicleMotion.steady(speed_kmh=8.0)
    acquisition = acquire(motion, line_rate_hz=450.0, grid=GRID)
    resampled = ColumnResampler.create(acquisition, GRID)(acquisition.true_x)
    assert np.allclose(resampled, GRID.centers, atol=1e-9)


def test_lines_are_acquired_front_first_and_cover_the_grid():
    acquisition = acquire(VehicleMotion.steady(), line_rate_hz=450.0, grid=GRID)
    assert np.all(np.diff(acquisition.true_x) < 0)
    assert acquisition.true_x[0] >= GRID.centers[-1] and acquisition.true_x[-1] <= GRID.centers[0] + GRID.pitch_m


def test_speed_measurement_bias_stretches_the_image_about_the_front():
    motion = VehicleMotion(
        mean_speed_mps=2.2, fluctuation=0.0, period_s=1.0, phase_rad=0.0, lateral_offset_m=0.0, speed_bias=0.01
    )
    acquisition = acquire(motion, line_rate_hz=450.0, grid=GRID)
    true_at_columns = ColumnResampler.create(acquisition, GRID)(acquisition.true_x)
    front = GRID.centers[-1] + GRID.pitch_m
    # A point measured at distance d behind the front really is at d / (1 + bias).
    assert np.allclose(front - true_at_columns, (front - GRID.centers) / 1.01, atol=1e-6)


def test_sampled_motion_respects_lane_limits(rng):
    spec = MotionSpec()

    for _ in range(200):
        motion = VehicleMotion.sample(spec, rng)
        assert abs(motion.lateral_offset_m) <= spec.lateral_offset_limit_m
        assert spec.speed_range_kmh[0] / 3.6 - 1e-9 <= motion.mean_speed_mps <= spec.speed_range_kmh[1] / 3.6 + 1e-9


def test_fluctuating_speed_is_corrected_by_measured_positions():
    motion = VehicleMotion(
        mean_speed_mps=2.2, fluctuation=0.08, period_s=2.0, phase_rad=0.3, lateral_offset_m=0.0, speed_bias=0.0
    )
    acquisition = acquire(motion, line_rate_hz=450.0, grid=GRID)
    assert np.allclose(ColumnResampler.create(acquisition, GRID)(acquisition.true_x), GRID.centers, atol=1e-6)
    assert pytest.approx(acquisition.true_x, abs=1e-12) == acquisition.measured_x
