"""Shared fixtures. Tests run on the CPU so they are deterministic and do not compete with training."""

import numpy as np
import pytest
import torch

from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec

PREVIEW_SCALE = 4.0
"""Detector sampling coarsened 4x: same physics, ~16x fewer rays (fast tests)."""


@pytest.fixture(scope="session")
def cpu() -> torch.device:
    return torch.device("cpu")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture(scope="session")
def preview_portal_spec() -> PortalSpec:
    return (
        PortalSpec()
        .with_views(ScanView.TRANSMISSION_TOP, ScanView.TRANSMISSION_SIDE, ScanView.BACKSCATTER_LEFT)
        .scaled(PREVIEW_SCALE)
    )
