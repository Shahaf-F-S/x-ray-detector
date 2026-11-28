"""Shared fixtures. Tests run on the CPU so they are deterministic and do not compete with training.

Scenes are procedural in the tests whatever is downloaded on the machine (the external models folder points to
an empty directory); `real_external` gives the real converted models to the tests about them, which are skipped
where the models are not converted.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec
from xray_detector.scene.assets.real_vehicles import EXTERNAL_ENV, converted_root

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


REAL_EXTERNAL = converted_root().parent
"""The machine's external models folder, captured before the tests redirect it."""
os.environ[EXTERNAL_ENV] = str(Path(tempfile.mkdtemp()) / "no_external_models")
"""Every test, and every fixture of any scope, sees no converted models unless it asks for `real_external`."""


@pytest.fixture
def real_external(monkeypatch) -> Path:
    """The real external models folder (tests skip when the models are not converted)."""

    if not (REAL_EXTERNAL / "converted").exists():
        pytest.skip("real vehicles and anatomy are not converted on this machine")

    monkeypatch.setenv(EXTERNAL_ENV, str(REAL_EXTERNAL))
    return REAL_EXTERNAL
