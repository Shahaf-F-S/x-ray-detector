# Hardware: the X-ray portal, lane sensors and cameras

The devices the simulator models and the trained detector requires. Every figure comes from the code: `PortalSpec`
and `reference_views` (`scanner/portal.py`), the tube and detector specs (`physics/spectrum.py`,
`scanner/detectors.py`, `scanner/transmission.py`, `scanner/backscatter.py`), `MotionSpec` (`scanner/motion.py`),
`CameraRigSpec` (`cameras/camera.py`) and the simulated add-on sensors. `python -m xray_detector spec` prints the
portal's figures from the code.

The trained detector expects exactly this portal. A lane built differently needs its own `PortalSpec` and training
data generated with it (section 8).

## 1. Layout

Five line-scan views, each in its own beam plane across the lane so that beams and detectors do not interfere; the
vehicle crosses them one after the other.

| Lane x | View | Modality |
|---|---|---|
| 0.0 m | `transmission_top` | dual-energy transmission |
| 1.5 m | `transmission_side` | dual-energy transmission |
| 3.0 m | `backscatter_left` | Compton backscatter |
| 4.0 m | `backscatter_right` | Compton backscatter |
| 5.0 m | `backscatter_top` | Compton backscatter |

Lane frame: x along travel, y to the driver's left, z up from the road; the origin is on the lane centre line, in
the first beam plane.

## 2. Transmission views (fan beam, dual energy)

| | `transmission_top` | `transmission_side` |
|---|---|---|
| **Tube** | 160 kVp, **2.0 mA** | 160 kVp, **1.0 mA** |
| Filtration | 2 mm Al + 1 mm Cu | 2 mm Al + 1 mm Cu |
| Focal spot / anode | 0.8 mm / 12°, tungsten | 0.8 mm / 12°, tungsten |
| Mean beam energy | 87.9 keV | 87.9 keV |
| **Source (y, z)** | (0, 5.00) m, overhead gantry | (2.50, 0.35) m, low on the left |
| **Detector array** | straight, 4.0 m long, in a road trench at z = −0.10 m | L-shaped, 5.41 m: overhead arm at z = 2.60 m, then down the right wall at y = −2.00 m |
| Element pitch / count | 8 mm / 500 | 8 mm / 676 |
| Slice width (along travel) | 8 mm | 8 mm |
| Source to detector | 5.10–5.48 m | 2.79–5.03 m |
| Magnification at the lane centre (z = 1 m) | 1.28: about 6.3 mm per pixel at the object | 1.80: about 4.4 mm per pixel |
| **Line rate** | 450 lines/s (4.9 mm of travel per line at 8 km/h) | 450 lines/s |
| Output image (channels, rows, columns) | (2, 500, 1280): 5 mm columns over a 6.4 m window | (2, 676, 1280) |

**Detector stack** (energy-integrating sandwich): 0.5 mm CsI(Tl) front layer (the low-energy channel), 0.5 mm Cu
interlayer, 4 mm CsI(Tl) back layer (the high-energy channel).

**Electronics and system effects** (`DetectorEffects`, the values of a typical healthy line-scan system):

| Effect | Value |
|---|---|
| ADC | 16 bits; the open beam at 80 % of full scale |
| Electronic noise | 2 × 10⁻⁵ of the open-beam signal (1σ) |
| Gain non-uniformity after flat-field correction | 0.3 % (1σ) |
| Dead elements | up to 0.1 % per scan |
| Afterglow | 0.5 % of a line's signal into the next line |
| Blur | σ 0.6 px along the array, 0.45 px along travel |
| Scatter | 0.5 % of the primary signal, Gaussian kernel of σ 15 cm along the array |

## 3. Backscatter views (rotating-collimator pencil beam)

| | `backscatter_left` | `backscatter_right` | `backscatter_top` |
|---|---|---|---|
| **Tube** | 225 kVp, 6 mA | 225 kVp, 6 mA | 225 kVp, **10 mA** |
| Filtration | 2 mm Al + 0.5 mm Cu | 2 mm Al + 0.5 mm Cu | 2 mm Al + 0.5 mm Cu |
| Focal spot / mean beam energy | 1.0 mm / 94.5 keV | 1.0 mm / 94.5 keV | 1.0 mm / 94.5 keV |
| **Source (y, z)** | (2.30, 1.20) m | (−2.30, 1.20) m | (0, 4.20) m |
| Line on which the beam spots are equally spaced | y = 1.00 m, z 0.10–2.40 m | y = −1.00 m, z 0.10–2.40 m | z = 1.50 m, y −1.20 to 1.20 m |
| Spot pitch / spots per line | 10 mm / 229 | 10 mm / 229 | 10 mm / 240 |
| Beam aperture | 7.69 mrad (a 10 mm spot on that line) | 7.69 mrad | 3.70 mrad |
| Sweep rate / duty cycle / dwell | 220 lines/s / 90 % / 17.9 µs per pixel | 220 lines/s / 90 % / 17.9 µs per pixel | 220 lines/s / 90 % / 17.0 µs per pixel |
| **Detector panels** | 1.2 m² of 25 mm plastic scintillator (vinyltoluene), photon counting | 1.2 m², the same | **2.4 m²**, the same |
| Mean scattering angle / blur | 160° / σ 0.5 px | 160° / σ 0.5 px | 160° / σ 0.5 px |
| Output image | (1, 229, 640): 10 mm columns | (1, 229, 640) | (1, 240, 640) |

**Every tube, every scan:** a high-voltage drift of −1, −0.5, 0, +0.5 or +1 % from the calibration, and an output
drift of 0.5 % (1σ).

## 4. Dose

Worst case per view: a person at the nearest admissible vehicle surface, at the slowest admissible speed (5 km/h).

| View | Nearest distance to the source | Effective dose |
|---|---|---|
| `transmission_side` | 1.30 m | 0.080 µSv |
| `transmission_top` | 2.90 m | 0.062 µSv |
| `backscatter_left`, `backscatter_right` | 1.10 m | 0.033 µSv each |
| `backscatter_top` | 2.10 m | 0.013 µSv |
| **Total per scan** | | **0.221 µSv**, under the ANSI N43.17 general-use limit of 0.25 µSv |

## 5. Motion and lane sensors

| Item | Specification |
|---|---|
| Scan speed | 8 km/h nominal; the beam interlock switches off outside 5–12 km/h. Simulated speeds spread 15 % about 8 km/h, with throttle fluctuations of up to 8 % over 1–4 s. |
| Doppler radar | speed with a 0.5 % bias (1σ); the simulated feed reports at 50 Hz |
| Light curtain | at the first beam plane; sees the front and the rear bumper, which places every line along the vehicle |
| Lateral position sensor (laser scanner) | 1 cm (1σ); guide curbs keep the vehicle within ±20 cm of the centre line (σ 8 cm) |
| Image window | 6.4 m along the vehicle, ending 0.25 m in front of the front bumper |
| Scan duration | about (6.4 m + 5.0 m) / speed: 5.1 s at 8 km/h |
| Calibration | dark and flat field per detector row, taken daily (beam off, open beam, water target) |

## 6. Stop cameras

Near-infrared cameras with an 850 nm illuminator next to each, which see through tinted glazing. Stop frame: the
origin on the road at the stop line, on the lane centre line; x along travel, y to the driver's left, z up.

| Camera | Position | Aimed at | Distance | Field of view (h × v) | Pixels | At the target | Used for |
|---|---|---|---|---|---|---|---|
| Left, at the booth window | (−2.8, 3.2, 1.45) m | (−2.8, 0, 1.05) m | 3.22 m | 70° × 47° | 480 × 300 | 9.4 mm/px | occupants |
| Right, on a pole | (−2.8, −3.2, 1.45) m | (−2.8, 0, 1.05) m | 3.22 m | 70° × 47° | 480 × 300 | 9.4 mm/px | occupants |
| Front, on the stop-line gantry | (1.5, 0, 2.4) m | (−2.6, 0, 1.1) m | 4.30 m | 42° × 27° | 480 × 300 | 6.9 mm/px | occupants; make and model |
| Plate, on a kerb post | (2.6, 0.6, 0.9) m | (−0.3, 0, 0.5) m | 2.99 m | 24° × 15° | 480 × 300 | 2.6 mm/px | license plate |

- **Resolution:** 480 × 300 is what the simulation renders; the person detector's thresholds assume real
  1920 × 1200 sensors. Live frames are resized to the rig's resolution.
- **Image model:** auto-exposure and a sensor noise of 2 % (1σ).
- **Stop pose:** the front bumper stops 0.30 m before the stop line (σ 0.15 m), σ 0.10 m sideways; a laser range
  finder or light curtain measures it to 3 cm.

## 7. Simulated add-on sensors

| Sensor | Operating characteristics |
|---|---|
| Person detector (occupancy add-on) | finds 97 % of people who show at least 60 pixels (about 1,000 on a 1920 × 1200 sensor) and 2 % of their silhouette; 0.02 false detections per frame; box edges within 4 % (1σ) |
| Plate reader | needs at least 1,500 plate pixels (about 130 px of plate width); reads 98 % of those plates, with a 1 % character error rate |

On a real lane they are replaced by the pretrained Keypoint R-CNN person detector and fast-alpr.

## 8. What a real lane must match

| What | Where it is set | Note |
|---|---|---|
| Views, detector rows and channels | `PortalSpec` | the passage assembler rejects lines of any other shape |
| Beam-plane positions | `PortalSpec.lane_positions` | each light curtain in the same lane coordinates |
| Output columns (5 / 10 mm, 6.4 m window) | `scanner.portal.output_grid` | any line rate works: lines are resampled with the measured speed |
| Detector calibration | `LaneCalibration` | daily: beam off, open beam, water target |
| Lateral position and stop pose | `LateralMeasured`, `CamerasCaptured` events | the simulator's signs: positive is to the vehicle's left |
| Camera placement | `CameraRigSpec` | place them as in section 6, or describe yours |
| A different portal | your own `PortalSpec` | generate the training data with it |

**To confirm against vendor data and measurements before relying on the simulation:**
- the detector effects of section 2 (blur, noise, afterglow, gain): from the detectors' MTF, noise power spectrum
  and calibration data;
- the scatter-to-primary ratio (0.5 %), with Geant4 or a measurement: it sets the usable penetration and the
  dual-energy range;
- the backscatter model's single-scatter approximation (multiple scattering and fluorescence are neglected), against
  Geant4 or GATE;
- the dose-conversion coefficients and the dose limit that applies locally.
