"""X-ray shielding assets: lead sheets and lead-lined cases used to mask a concealed threat.

Lead is the practical shielding material (cheap, malleable, high Z). A few millimetres stop most of a
160 kV beam, which is exactly what makes it detectable: its dual-energy signature (K-edge at 88 keV)
differs from every regular vehicle material, and thicker lining saturates the detectors.
"""

from typing import Final

import numpy as np

from xray_detector.geometry import AABB, Solid, box
from xray_detector.physics.materials import Material
from xray_detector.scene.assets.catalog import asset_id, variant_rng
from xray_detector.scene.labels import ObjectKind
from xray_detector.scene.objects import AssetTemplate

LEAD_THICKNESS_RANGE_M: Final = (0.001, 0.004)
"""Sheet / lining thickness range: from barely-shielding 1 mm to beam-stopping 4 mm."""
CASE_SHELL_M: Final = 0.003
"""Polymer outer shell of a lead-lined case."""
CONTENT_MARGIN_M: Final = 0.02
"""Clearance between a case's interior and the item it was made for."""


def lead_sheet(size_x: float, size_y: float, thickness: float, identity: str) -> AssetTemplate:
    """A flat lead sheet lying in the local x-y plane."""
    return AssetTemplate(
        kind=ObjectKind.LEAD_SHEET,
        asset_id=identity,
        solids=(box((0, 0, 0), (size_x, size_y, thickness), Material.LEAD),),
    )


def lead_lined_case(interior_size: np.ndarray, lead_thickness: float, identity: str) -> AssetTemplate:
    """Polymer case lined with lead on all six faces; its air cavity is exposed as the interior zone."""
    lined = interior_size + 2 * lead_thickness
    outer = lined + 2 * CASE_SHELL_M
    solids: tuple[Solid, ...] = (
        box((0, 0, 0), outer, Material.POLYPROPYLENE),
        box((0, 0, 0), lined, Material.LEAD, displaced=Material.POLYPROPYLENE),
        box((0, 0, 0), interior_size, Material.AIR, displaced=Material.LEAD),
    )
    half = 0.5 * interior_size
    return AssetTemplate(
        kind=ObjectKind.LEAD_LINED_CASE, asset_id=identity, solids=solids, interior=AABB(-half, half.copy())
    )


def build_lead_sheet(variant: int, rng: np.random.Generator) -> AssetTemplate:
    p = variant_rng(ObjectKind.LEAD_SHEET.value, variant)
    return lead_sheet(
        p.uniform(0.25, 0.60),
        size_y=p.uniform(0.20, 0.45),
        thickness=p.uniform(*LEAD_THICKNESS_RANGE_M),
        identity=asset_id(ObjectKind.LEAD_SHEET.value, variant),
    )


def build_lead_lined_case(variant: int, rng: np.random.Generator) -> AssetTemplate:
    """A stand-alone (empty) case, e.g. a decoy; cases holding a threat use `case_for`."""
    p = variant_rng(ObjectKind.LEAD_LINED_CASE.value, variant)
    interior = np.array([p.uniform(0.25, 0.45), p.uniform(0.18, 0.30), p.uniform(0.08, 0.15)])
    return lead_lined_case(
        interior,
        lead_thickness=p.uniform(*LEAD_THICKNESS_RANGE_M),
        identity=asset_id(ObjectKind.LEAD_LINED_CASE.value, variant),
    )


def case_for(content: AssetTemplate, variant: int) -> AssetTemplate:
    """A lead-lined case made to fit `content` (as built, centred in the cavity)."""
    p = variant_rng(ObjectKind.LEAD_LINED_CASE.value, variant)
    interior = content.bounds.size + 2 * CONTENT_MARGIN_M
    return lead_lined_case(
        interior,
        lead_thickness=p.uniform(*LEAD_THICKNESS_RANGE_M),
        identity=asset_id(ObjectKind.LEAD_LINED_CASE.value, variant),
    )
