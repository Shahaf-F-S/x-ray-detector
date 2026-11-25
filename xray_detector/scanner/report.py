"""Human-readable specification of a portal, with derived quantities (pixel sizes, photons, dose)."""

from dataclasses import dataclass

import numpy as np

from xray_detector.scanner.backscatter import BackscatterViewSpec
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec, ViewSpec, dose_budget
from xray_detector.scanner.transmission import TransmissionViewSpec
from xray_detector.units import MM_PER_M, MPS_PER_KMH

VEHICLE_CENTER_YZ = (0.0, 0.9)
"""Reference point for magnification and object-plane pixel size: vehicle centre line at seat height."""


@dataclass(frozen=True)
class ViewFacts:
    view: ScanView
    image_shape: tuple[int, int, int]
    column_pitch_mm: float
    row_pitch_at_center_mm: float
    magnification_at_center: float
    photons_per_pixel: float
    """Transmission: unattenuated photons per detector element and line. Backscatter: photons per beam spot."""
    worst_case_dose_usv: float


def view_facts(spec: PortalSpec, view: ScanView) -> ViewFacts:
    v: ViewSpec = spec.views[view]
    n_columns = int(round(spec.motion.window_length_m / v.output_pitch_m))
    channels = 2 if isinstance(v, TransmissionViewSpec) else 1
    doses = {d.view: d for d in dose_budget(spec)[0]}
    reference = (
        VEHICLE_CENTER_YZ
        if view.is_top or isinstance(v, TransmissionViewSpec)
        else (np.sign(v.fan.source_yz[0]) * 0.9, 0.9)
    )
    magnification = v.fan.magnification_at(reference) if isinstance(v, TransmissionViewSpec) else 1.0

    if isinstance(v, TransmissionViewSpec):
        row = v.fan.row_through(reference)
        photons = float(
            v.spectrum().photons(v.line_charge_mas, area_m2=v.element_area_m2, distance_m=v.fan.distances_m[row]).sum()
        )
        row_pitch = v.fan.sample_pitch_m / magnification

    else:
        photons = float(v.photons_per_spot().sum())
        row_pitch = v.fan.sample_pitch_m

    return ViewFacts(
        view=view,
        image_shape=(channels, v.fan.n_samples, n_columns),
        column_pitch_mm=v.output_pitch_m * MM_PER_M,
        row_pitch_at_center_mm=row_pitch * MM_PER_M,
        magnification_at_center=magnification,
        photons_per_pixel=photons,
        worst_case_dose_usv=doses[view].effective_dose_usv,
    )


def _describe(v: ViewSpec) -> list[str]:
    tube = v.tube
    filters = " + ".join(f"{f.thickness_mm:g} mm {f.element}" for f in tube.filters)
    lines = [
        f"  source (lane y, z):      {v.fan.source_yz} m",
        f"  tube:                    {tube.peak_kv:g} kV, {tube.current_ma:g} mA, W anode {tube.anode_angle_deg:g} deg, "
        f"focal spot {tube.focal_spot_mm:g} mm, filtration {filters}",
        f"  sample line (y, z):      {' -> '.join(str(p) for p in v.fan.path_yz)} m, pitch {v.fan.pitch_m * MM_PER_M:g} mm, "
        f"{v.fan.n_samples} samples",
        f"  line rate:               {v.line_rate_hz:g} lines/s",
    ]

    if isinstance(v, TransmissionViewSpec):
        d = v.detector
        lines += [
            f"  detector:                dual-energy sandwich: {d.front_thickness_m * MM_PER_M:g} mm CsI(Tl) / "
            f"{d.interlayer_thickness_m * MM_PER_M:g} mm Cu / {d.back_thickness_m * MM_PER_M:g} mm CsI(Tl), "
            f"slice {v.slice_width_m * MM_PER_M:g} mm"
        ]

    elif isinstance(v, BackscatterViewSpec):
        lines += [
            f"  pencil beam:             aperture {v.beam_aperture_rad * 1e3:.2f} mrad, dwell {v.dwell_s * 1e6:.1f} us/pixel, "
            f"mean scatter angle {v.scatter_angle_deg:g} deg",
            f"  detector:                {v.detector.area_m2:g} m^2 plastic scintillator, "
            f"{v.detector.thickness_m * MM_PER_M:g} mm, photon counting",
        ]

    return lines


def portal_report(spec: PortalSpec | None = None) -> str:
    spec = spec or PortalSpec()
    motion = spec.motion
    nominal = motion.nominal_speed_kmh * MPS_PER_KMH
    lines = [
        "DRIVE-THROUGH X-RAY PORTAL - REFERENCE SPECIFICATION",
        f"vehicle speed {motion.nominal_speed_kmh:g} km/h nominal (beam interlock outside "
        f"{motion.speed_range_kmh[0]:g}-{motion.speed_range_kmh[1]:g} km/h), lateral tolerance "
        f"+-{motion.lateral_offset_limit_m:g} m, output window {motion.window_length_m:g} m",
        "",
    ]

    for view, v in spec.views.items():
        facts = view_facts(spec, view)
        lines.append(f"[{view.value}] beam plane at lane x = {spec.lane_positions.get(view, 0.0):g} m")
        lines += _describe(v)
        lines += [
            f"  acquired column pitch:   {nominal / v.line_rate_hz * MM_PER_M:.2f} mm at nominal speed, "
            f"resampled to {facts.column_pitch_mm:g} mm",
            f"  image (C, H, W):         {facts.image_shape}",
            f"  row pitch at vehicle:    {facts.row_pitch_at_center_mm:.1f} mm (magnification "
            f"{facts.magnification_at_center:.2f})",
            f"  photons per pixel:       {facts.photons_per_pixel:,.0f}",
            f"  worst-case dose:         {facts.worst_case_dose_usv:.4f} uSv",
            "",
        ]

    _, total = dose_budget(spec)
    lines.append(
        f"TOTAL worst-case effective dose per scan: {total:.3f} uSv (limit {spec.dose_limit_usv:g} uSv, "
        f"{'OK' if total <= spec.dose_limit_usv else 'EXCEEDED'})"
    )
    return "\n".join(lines)
