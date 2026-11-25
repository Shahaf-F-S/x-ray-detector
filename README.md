# X-ray portal simulator and hidden-threat detector

This project implements `vehicle_xray_hidden_threat_detection.md`. It has six parts:

- **Simulator:** a physics-based simulator of a drive-through X-ray portal.
- **Scenes:** randomized private vehicles with internals, seated occupants, cargo, hidden persons, weapons, explosives and lead shielding.
- **Cameras:** three occupant cameras at the stop, with occupancy reconciliation, and a plate camera.
- **Detector:** a CNN detection pipeline for training and evaluation.
- **Model-aware checks:** vehicle identification verified against the scan, a heavy-metal check, and a check of the model's normally empty spaces.
- **Lane system:** the end-to-end inspection pipeline and a compressed inspection database that keeps every passage's inputs.

## Generalization first

Results in simulation are only worth something if they carry over to real vehicles. The project follows four rules:

1. **Learn rather than hand-tune.** Model awareness is given to the network as input, not encoded as rules. A prior-aware detector receives two extra channels: the residual of the scan against the registered empty reference of the identified model, and the projection of the model's normally empty volumes. It learns from data which differences matter (a filled door, a lead cover) and which do not (a tow bar, a loaded vehicle's stance, misregistration). Performance is improved by more data and larger models (`--architecture faster_rcnn_resnet50_fpn_v2`), not by more rules.
2. **Do not let the simulator flatter reference subtraction.** A scanned vehicle is never identical to its reference (`scene/variation.py`). The differences are:
   - assembly tolerances of every part;
   - suspension sag under the load, ride-height scatter, and pitch and roll;
   - accessories the reference lacks: tow bars, roof rails, floor mats.
   The magnitudes are engineering estimates to be replaced by measurements of repeated scans.
3. **Calibrate on validation, report on held-out test data.** The physics checks keep only a few decision thresholds:
   - **Fill volume:** calibrated on validation passages at a stated false-alarm target.
   - **Verification mismatch:** calibrated at a stated referral target.
   - **Reporting:** results come from test passages, which use held-out vehicle models and threat variants and their own seeds, with 95 % Wilson intervals (`python -m xray_detector evaluate-checks`).

   Caveat: earlier development looked at test-split passages, so the test assets are not perfectly fresh. A final acceptance test needs data the developers never saw, ideally real scans.
4. **Use only what the lane has.** Training inputs and lane inputs are computed the same way. The reference is the stored library entry nearest the lateral-position sensor reading, registered along and across the vehicle; no ground-truth offsets are used. Training withholds the prior at random, so the detector still works for vehicles that could not be identified.

### Scene composition

- **Bodies:** 400 catalogue bodies (270 train, 55 validation, 75 test), 18 % of them children aged about 4 to 12 (0.98–1.55 m).
  - Each adult has its own sex, stature, sitting-height ratio, shoulder and hip breadth, girth and belly.
  - Mean seated heights are 0.86 m for women and 0.92 m for men, as in ANSUR II.
  - The torso is sized so that the upright head top sits exactly at the body's sitting height above the seat.
- **Placement:** every scene seats the driver first, then places hidden persons, then passengers, cargo and threats.
- **Collisions:** rigid objects may not overlap each other's bounding boxes. A person's body segments are tested point by point on a 1 cm grid, so a weapon under an occupied seat is possible. Two people may press 1 cm into each other where they touch (soft tissue), never into a rigid object.
- **Seating:**
  - every passenger sits with a small offset (1.5 / 1.2 / 0.5 cm, 1 sigma) and turn (3°);
  - the trunk leans on the model's backrest (±2.5°) with a sideways lean (3°);
  - the head turns (15°) and tilts (4° ± 7°);
  - each arm takes its own posture: the steering wheel (drivers), the lap, the door armrest or a phone;
  - each leg varies on its own, and the feet rest flat on the footwell floor;
  - the head keeps 1.5 cm below the roof liner; a tall occupant reclines up to 12° further, or the seat stays empty;
  - passengers take the outboard seats first and a middle seat last. On a full three-seat row the outboard passengers slide toward the doors (up to 15 cm) and keep their arms in.
- **Augmentation:** see *3-D detector*.

## 3-D detector

`volumetric/` fuses all five X-ray views in 3-D: top and side transmission, and left, right and top backscatter.

- **View encoders** (2-D): one for transmission views and one for backscatter views, each shared by the views of its modality with a learned per-view bias.
  - Transmission input has 5 channels: high- and low-energy attenuation, a material proxy, the residual against the registered empty reference, and the model's normally empty volumes.
  - The encoders are residual networks with group normalization, down to 1/16 resolution with a top-down path; their output has about 2 cm pixels along the vehicle.
- **Lifting:** a 5 cm voxel grid of the vehicle frame (128 × 44 × 46, 6.4 × 2.2 × 2.3 m).
  - Every voxel is projected into every view with the portal geometry: source, detector path, column grid and the measured lateral position.
  - It samples that view's features there, plus a flag for whether the view covers it. Rays from above and from the side cross at the object.
- **Fusion:** a 3-D U-Net at 5, 10 and 20 cm. Residual blocks work at 10 and 20 cm; at 5 cm only a light stem, merge and head run, where the volume holds most of the memory and time.
- **Heads:** per voxel, a centre heat map per class (occupant, hidden person, weapon, explosive, lead), the centre's offset and the box size (CenterNet in 3-D). Labels are the objects' 3-D boxes, whose centres project into their 2-D boxes in every view.
- **Size:** 2.9 M parameters, against 41 M for the 2-D Faster R-CNN. That is enough to combine five views and the prior, and small enough to generalize from thousands of passages. `--width` scales it.
- **Training:**
  - AdamW (learning rate 1e-3, weight decay 0.05) with warm-up then cosine decay, bf16 mixed precision and gradient clipping;
  - batch 2 with 8 accumulation steps, an effective batch of 16; group normalization makes the batch size irrelevant to the statistics. Batch 2 needs 2.5 GB and trains as fast as larger batches on the 6 GB laptop GPU (about 2.2 passages/s sustained);
  - after every epoch: `epoch_NN.pt` and `report_epoch_NN.json`, `best.pt` and `best_report.json` (the best detection of any threat at a 5 % false-alarm rate on validation), `checkpoint.pt` for `--resume`, and `history.json`.
- **Augmentation:** seeded by (seed, epoch, sample), so every epoch shows a new variant of every sample and an epoch is reproducible.
  - **Geometry:** the grid samples the vehicle rotated (yaw 2°, pitch and roll 1°), scaled (3 %) and shifted (25 / 6 / 4 cm), and the labels move with it. All views stay consistent with each other.
  - **Signal, per view:** gain drift (2.5 %), a low- against high-energy response change (1.5 %, the material colour), detector blur, noise and up to two dead rows.
  - **Model prior:** withheld in 10 % of passages (vehicle not identified).
- **Evaluation** (`evaluate-volume`):
  - **Objects:** 3-D average precision per class; a detection finds an object when its centre is within 0.5 m (persons) or 0.25 m (weapons, explosives, lead).
  - **Passages:** ROC area and detection rate at 1 % and 5 % false alarms per threat class and for any threat, from the highest centre probability of the passage.
  - **Localisation:** median centre error.
- **Cameras** (`volumetric/occupancy.py`):
  - People in the stop-camera frames come from a pretrained Keypoint R-CNN (COCO), whose nose, eye and ear keypoints give a head point (`cameras.person_detection.KeypointPersonDetector`).
  - Each head is a line of sight. Lines of two cameras that nearly meet give a 3-D head; others stay single lines.
  - A person the X-ray found counts as seen when a 3-D head lies in the head region of their 3-D box, or when they are the first person a line of sight enters. A camera does not see a person hidden behind the one it sees.
  - A person whose head is above the window line but whom no camera sees is reported, as is a person the X-ray classes as concealed.
  - The simulator's untextured renders are not photographs, and the pretrained detector finds few people in them. The simulation therefore evaluates the fusion with the simulated person detector, which has realistic misses, false detections and box errors.

## Setup

```powershell
uv venv --python 3.14 .venv
uv pip install --python .venv/Scripts/python.exe -e .[dev] --torch-backend=auto
```

Python 3.14 is the newest release that every requirement supports, the optional `alpr` extra included. Python 3.15 has wheels for everything else, but onnxruntime, which fast-alpr needs, has no 3.15 wheels yet. `--torch-backend=auto` picks the CUDA build of torch that matches the installed driver.

## Physical setup (reference portal)

The authoritative numbers are produced by the code, so documentation and simulator cannot disagree:

```powershell
python -m xray_detector spec
```

| View | Source (lane y, z) | Tube | Detector | Image (C, H, W) | Worst-case dose |
|---|---|---|---|---|---|
| transmission_side | low on the left (2.5, 0.35) m | 160 kV, 1 mA, 2 mm Al + 1 mm Cu | L-shaped dual-energy array, right wall + overhead arm, 8 mm pitch | (2, 676, 1280) | 0.080 µSv |
| transmission_top | overhead (0, 5.0) m | 160 kV, 2 mA | dual-energy array in a road trench, 4 m, 8 mm pitch | (2, 500, 1280) | 0.062 µSv |
| backscatter_left / right | (±2.3, 1.2) m, chopper wheel | 225 kV, 6 mA, 2 mm Al + 0.5 mm Cu | 1.2 m² plastic scintillator panels | (1, 229, 640) | 0.033 µSv each |
| backscatter_top | overhead (0, 4.2) m | 225 kV, 10 mA | 2.4 m² panels | (1, 240, 640) | 0.013 µSv |

- **Dual-energy detector:** a sandwich of 0.5 mm CsI(Tl), 0.5 mm Cu and 4 mm CsI(Tl).
- **Scan speed:** 8 km/h nominal. The beam interlock switches off outside 5–12 km/h.
- **Line rates:** 450 lines/s for transmission and 220 lines/s for backscatter. Images are resampled with radar-measured speed to a 5 mm (transmission) or 10 mm (backscatter) column pitch.
- **Beam planes:** each view has its own plane, at lane x = 0, 1.5, 3, 4 and 5 m.
- **Total dose:** the worst-case effective dose per scan is 0.221 µSv, under the ANSI N43.17 general-use limit of 0.25 µSv. It is evaluated at the slowest admissible speed and the nearest vehicle surface.

The stop cameras are NIR cameras (480×300 in the simulation). The first three look through the glazing at the occupants:

| Camera | Position (stop frame) | Looks at | Field of view | Used for |
|---|---|---|---|---|
| Left (driver side) | (−2.8, 3.2, 1.45) m | vehicle side | 70° | occupants |
| Right (passenger side) | (−2.8, −3.2, 1.45) m | vehicle side | 70° | occupants |
| Front (stop-line gantry) | (1.5, 0, 2.4) m | (−2.6, 0, 1.1) m | 42° | occupants, make / model recognition |
| Plate (kerb post) | (2.6, 0.6, 0.9) m | (−0.3, 0, 0.5) m | 24° | license plate (about 8,000 plate pixels) |

Values marked *(verify)* in the source must be confirmed against vendor datasheets and local regulation: ICRP E/K coefficients, scatter-to-primary ratio, detector MTF, noise and afterglow.

## Data format

Each sample contains one image per view.

**Columns:** they run along the vehicle from rear to front. Column 0 is at `column_origin_m` in the vehicle frame.

**Rows:** they follow the detector or sweep line: top to bottom for side views, and vehicle-left to vehicle-right for top views.

**Channels:**

| Modality | Channels | Meaning |
|---|---|---|
| Transmission | 2 | attenuation A = −ln(I/I₀) of the low- and high-energy layers |
| Backscatter | 1 | counts normalised to a thick water target |

**Boxes:** `(x_min, y_min, x_max, y_max)` in pixel-edge coordinates, computed exactly from object chords. Backscatter boxes only cover the part of an object the beam can reach. Each box carries a visibility value and a `difficult` flag.

**Labels:**

| Value | Class |
|---|---|
| 1 | `OCCUPANT` (not a target) |
| 2 | `HIDDEN_PERSON` |
| 3 | `WEAPON` |
| 4 | `EXPLOSIVE` |
| 5 | `HEAVY_METAL` (lead shielding not part of the vehicle) |

Objects also carry a fine-grained kind (handgun, pipe bomb, …), the concealment zone, the vehicle-frame position and the asset id. The image-level flag is `sample.hidden_flag`.

**On disk:** a `.npz` file per sample with uint16 images, and a `.json` file with annotations and metadata (see `data/storage.py`). Datasets generated with `--model-prior` also store, per transmission view:
- the registered reference of the vehicle's model (`reference/<view>`);
- the projection of the model's normally empty volumes (`cavities/<view>`).

**Visualization:** transmission views use dual-energy pseudo-colour (orange = organic, green = mixed, blue = metal; dark = dense). Backscatter views are greyscale.

## Lead shielding (heavy metal)

Shielding a threat with lead is a known way to defeat X-ray inspection. The simulator models it:
- lead-lined cases built around a weapon or explosive;
- lead sheets laid over an item;
- decoy lead with nothing behind it, so that "lead" never implies "threat" by itself.

All of these carry the label `HEAVY_METAL` (class 5), so the CNN learns to flag them. Regular lead in the vehicle (the lead-acid battery, wheel balance weights) is part of the vehicle and is not labeled.

The learned detector raises the `HEAVY_METAL` alarm. The physics-based `HeavyMetalInspector` (`detection/heavy_metal.py`) adds interpretable evidence: where the lead-like material is and its lead-equivalent thickness. Its opaque regions trigger a `NOT_INSPECTABLE` referral, because nothing behind them can be cleared from the scan. It works in five steps:

1. **Isolate the cargo:** subtract the empty reference scan of the identified vehicle model. Log-attenuation is additive, so what remains is the cargo's own (A_low, A_high). The reference must match the scan geometry closely (see *Reference registration* below).
2. **Correct scatter:** remove the portal's calibrated scatter estimate. Scatter compresses dense regions towards R = 1, which mimics lead.
3. **Compare with calibration curves:** lead's K-edge at 88 keV gives it a distinct dual-energy ratio. The comparison uses background-aware step-wedge curves, i.e. lead and organic material measured behind the steel-equivalent background found in the reference scan.
4. **Report lead-like regions** (`HIGH_Z`) with a lead-equivalent thickness and the vehicle-frame position.
5. **Report opaque regions** (`OPAQUE`): areas with no usable primary signal where the empty vehicle transmits, which covers thick lead. Opaque regions covered by a detected person are explained.

Physical limits, measured with this detector model:
- Lead must be at least about 0.7 mm thick to be separable from organic material.
- Behind about 5–6 mm of steel, the lead and organic curves **cross**: the hardened spectrum reverses lead's K-edge contrast, so there is a band without material information.
- Lead mixed with thick organics in the same ray reads as organic.
- Tungsten looks like steel and is only found once opaque.
- Thick organic cargo seen lengthwise is also opaque.
- Nothing can be inspected behind the engine block.

Held-out results are under *Held-out evaluation of the checks*. The main false alarm is two occupants overlapping along the side view's rays.

See `demos/demo_heavy_metal.py`.

## Vehicle identification and model-aware checks

Knowing the exact vehicle model tells the system where the vehicle should be empty. A filled space that should be empty is suspicious, and it is a possible lead cover when the filling is lead-like or opaque. This knowledge reaches the detector as input channels (*Generalization first*). The rule-based empty-space check below is kept as evidence: it localizes and explains findings ("filled front-left door, lead-like"), but raises no alarm by itself, since its held-out performance at useful false-alarm rates is too low.

**Identification.** Two existing models read the stop cameras:
- **Make / model recognition** (`cameras/vehicle_identification.py`) reads the front camera and proposes ranked candidates. `ImageVehicleIdentifier` is a ResNet-50 fine-tuned on the crossing's fleet. `SimulatedVehicleIdentifier` is its sensor model: 93 % top-1, confusions within the same family.
- **License plate reading** (`cameras/plate_reading.py`) reads the plate camera. `FastAlprPlateReader` wraps the open-source fast-alpr (YOLO plate detector + OCR, `pip install .[alpr]`; its weights download on first use and were not run here). `SimulatedPlateReader` is its sensor model.

**Verification against the scan** (`detection/reference.py`). Each candidate's empty-vehicle reference is registered to the top view and compared (median |ΔA_high| over the vehicle). The best candidate is accepted if its mismatch is below a limit calibrated on validation passages (see *Held-out evaluation of the checks*). If no candidate matches, the model-based checks are skipped and the vehicle is referred (`UNVERIFIED_MODEL`): a wrong reference would read as unexplained material.

**Reference registration** (`detection/material.py`, `detection/heavy_metal.py`):
- **Along the vehicle:** stretch about the front edge plus a column shift (speed-sensor bias, trigger timing).
- **Lateral offset:** estimated from the scan by matching references at 1 cm and then 2 mm steps around the 1 cm-accurate sensor reading. Measured errors are about 1 mm. Sheet metal seen edge-on (door skins in the top view) changes visibly with 2 mm of lateral displacement, and no image shift can fix that.
- **Across the vehicle:** a sub-pixel row shift found on edge profiles, which occupants and cargo hardly move.
- **Registration-error map:** pixels where the reference changes within ±2 mm of lateral displacement, or with half a column, need a larger residual to count as material.

**Empty-space check** (`detection/empty_space.py`):
- **Cavities:** each model's normally empty volumes are door cavities, the roof-liner gap, bumpers, the dashboard void, under the seats and the engine bay's free volume.
- **Back-projection:** each cavity is sampled in 1 cm voxels and every voxel is projected into both transmission views. A voxel is filled if no inspecting view sees its ray empty. It also needs either both views to see material, or one *exclusive* view whose ray crosses none of the occupiable interior (seats, footwells, cargo, up to the roof liner). From above, a door cavity is nearly all its rays cross; a roof liner is not, because the luggage below is on the same rays.
- **Clean-up:** fillings shorter than 3 cm along the vehicle are dropped as registration edges. The largest connected filling must exceed 0.1 L.
- **Classification:** the filling is classified as organic, metal, lead-like or opaque.
- **Blind spots:** rays through regular dense parts or detected persons cannot inspect. The resulting blind spots are reported per passage (`coverage`).

### Held-out evaluation of the checks

`python -m xray_detector evaluate-checks --count 40` writes `runs/checks/report.json`. The setup:
- **Calibration:** thresholds on the validation split (40 passages per scenario, seed 2001).
- **Report:** the test split, with held-out vehicle models and threat variants (40 passages per scenario, seed 1001).
- **Conditions:** vehicle-to-reference variation on; ground-truth person boxes; 95 % Wilson intervals.

| Measure | Validation (calibration) | Test (held out) |
|---|---|---|
| Contraband in normally empty spaces found, all | 51 % (n = 83) | **58 %** [47–68] (n = 80) |
| … in door cavities | 67 % (27) | 63 % [41–81] (19) |
| … in the engine bay | 70 % (23) | 84 % [65–94] (25) |
| … in bumpers | 27 % (11) | 38 % [14–69] (8) |
| … in the dashboard | 31 % (13) | 29 % [8–64] (7) |
| … in the roof liner | 0 % (2) | 44 % [19–73] (9) |
| … under rear seats | 33 % (3) | 57 % [25–84] (7) |
| … under front seats | 0 % (4) | 0 % [0–43] (5) |
| Ordinary vehicles with filled-cavity evidence | 5 % (target) | **5 %** [1–17] (40) |
| Shielded vehicles with heavy-metal evidence | 67 % (36) | **76 %** [59–87] (33) |
| Ordinary vehicles with heavy-metal evidence | 10 % (40) | **7.5 %** [3–20] (40) |
| True model accepted by verification | 97.5 % (target 98 %) | **91 %** [84–95] (120) |
| True model preferred over another of its family | 100 % (120) | 100 % [97–100] (120) |

How to read it:
- **The rules are evidence-grade.** Once vehicles differ from their reference the way real ones do, a fill-volume threshold that keeps false alarms at 5 % finds little more than half of the hidden contraband. This is why these checks no longer raise alarms.
- **One calibration did not transfer.** The verification limit calibrated on validation models refers 9 % of true models on unseen models instead of 2 %. The relative decision (the true model is the best candidate) held in every case. A larger, more varied calibration set, or a relative criterion, is the fix. Changing the limit after seeing these test numbers would not be.
- **Small counts per zone.** The wide intervals make per-zone differences between validation and test inconclusive.

Limitations:
- The reference uses a full fuel tank, so a modified fuel tank is a blind spot.
- The spare-wheel well holds varying equipment and is left to the detector.
- The space under an occupied seat is seen only through the occupant (top view) and the seat frame (side view).

## Inspection record (database)

Every passage is recorded with its complete inputs for later inspection (`system/database.py`). The store is SQLite in WAL mode, one file per lane controller.

**Contents:**
- **`passages` table:** time (UTC), lane, plate and confidence, vehicle model and confidence, verification, alarm flags, and the JSON result. It is indexed by plate and by time.
- **`artifacts` table:** every scan view (uint16), every camera frame, and the acquisition record as self-describing compressed blobs. `load_sample` rebuilds the passage, so it can be re-analysed with newer software.

**Compression** (`system/codec.py`) is lossless:
- **Scan views:** byte shuffle + zlib. The delta filter is not used here because pixel noise makes it counterproductive.
- **Camera frames:** delta + zlib.
- **Measured ratio:** 1.7–1.8× on full passages (20 MB of inputs per 3 passages stored in 11.7 MB; npz gives 1.5×). The low bits of a scan are detector noise, which no lossless coder can shrink.
- **Archiving:** `ArrayCodec(quantum=5)` stores views in steps of 4.8e-4 attenuation, a fraction of the quantum noise. This gives 2.1×.

**Queries:**
- `find_by_plate` takes an edit-distance tolerance for ALPR misreads.
- `passages` filters by time window and alarm reasons.
- `purge_older_than` implements the retention period, since plates and images are personal data.

**Decisions** are combinable flags (`system/alarms.py`):
- **Security alarms** send the vehicle to secondary inspection. They come from learned detection and counting: `THREAT`, `HIDDEN_PERSON`, `HEAVY_METAL` (detector classes) and `OCCUPANCY` (scan persons vs cameras).
- **Referrals** ask the officer for something the system cannot do: `UNVERIFIED_MODEL` (no reference matches), `UNREAD_PLATE`, and `NOT_INSPECTABLE` (opaque where the empty vehicle is transparent).
- **Evidence** comes from the physics checks with hand-set thresholds: `FILLED_CAVITY`, `LEAD_COVER` and `LEAD_LIKE`. It is shown with the detections and stored, but raises no alarm. Once the prior-aware detector is trained, a held-out comparison at a fixed false-alarm rate (detector alone vs detector plus evidence) decides whether evidence earns a place in the decision.

**Pipeline** (`system/pipeline.py`): ALPR → make / model recognition → scan verification → CNN detector (with the verified model's prior when the detector uses one) → heavy-metal and empty-space evidence (CNN person boxes explain bodies) → occupancy → alarms, referrals and evidence → record. Per-stage timings are recorded. Model checks take about 3–5 s per vehicle in the simulation, mostly simulating references on demand; a deployment stores the reference library per model.

See `demos/demo_inspection.py`.

## Usage

```powershell
python -m xray_detector render --id 16 --out renders/sample16.png
```
```powershell
python -m xray_detector generate --out data/xray3d/train --split train --count 700 --model-prior --seed 1 --device cuda
```
```powershell
python -m xray_detector train-volume --train data/xray3d/train --val data/xray3d/validation --out runs/volume
```
```powershell
python -m xray_detector evaluate-volume --weights runs/volume/best.pt --data data/xray3d/test --report runs/volume/test_report.json
```
```powershell
python -m xray_detector view --data data/xray3d
```
```powershell
python -m xray_detector evaluate-checks --count 40 --out runs/checks
```
```powershell
python -m xray_detector inspect --count 10 --db records/inspections.sqlite
```
```powershell
python -m xray_detector records --plate 12-345-67 --max-edits 1
```
```powershell
python -m xray_detector records --alarms --since 2026-11-01 --render 3 --out renders/passage3.png
```

`generate` without `--views` records all five X-ray views and the cameras; `--model-prior` stores the registered empty reference and the normally empty volumes of both transmission views. `--start N` adds samples from id N to an existing dataset; they must use the same split, seed, views and options, and the manifest then covers the whole range. `train-volume --train-count N` trains on the first N passages, so a dataset can grow in place while its smaller sizes stay reproducible. `train` and `evaluate` (2-D, one view) remain for comparison; `inspect` uses them. `evaluate-checks` calibrates the physics checks on validation passages and reports them on test passages (`runs/checks/report.json`). `train` keeps three kinds of checkpoint:
- `best.pt` holds the epoch with the best validation score.
- `epoch_NN.pt` holds the weights of each epoch, so any epoch can be evaluated later.
- `checkpoint.pt` holds the model, optimizer, schedule and history after the last finished epoch. After an interruption, the same command with `--resume` continues from there. `inspect` without `--weights` uses the ground-truth boxes as the detector (an oracle for simulated data only). `records --purge-days 90` applies a retention period.

The demos in `demos/` cover physics, scene, scan, dataset, occupancy, training, heavy metal and the end-to-end inspection. Run the tests with `python -m pytest`.

## Viewer

`python -m xray_detector view --data <dir>` opens a local web viewer (http://127.0.0.1:8765). `<dir>` is one split or a directory of splits (`train/`, `validation/`, `test/`).

- **Samples:**
  - filter by split, content (clean, any threat, each class) and vehicle type;
  - step through the list with the arrow keys;
  - show a scan as dual-energy material colour, high or low kV, or, with model priors, as the registered reference, the residual or the cavity mask;
  - zoom and pan the scan; hover or click a labelled object to highlight it;
  - see the passage's vehicle, options and scan conditions, the stop-camera frames, and a 3-D view of the catalogue vehicle with the labelled objects.
- **Models:** every vehicle model and body of the catalogue in 3-D, with its split.
  - Vehicles show dimensions, seat hip points, the normally empty zones, and the passage options (fuel, spare wheel, false floor).
  - Bodies show each pose and new draws of its joint-angle variation; see-through mode shows lungs and bones.
- **Limits:**
  - The 3-D vehicle is the catalogue model; a passage's own variation (sag, part shifts, accessories) is not shown.
  - The 3-D view loads three.js from cdn.jsdelivr.net; everything else works offline.
  - Datasets generated before a change to the scene code still show their stored scans and labels, but the catalogue model can differ from what was scanned.

## Code style

The style is enforced by `tests/test_style.py`:
- **Layout** (`ruff format`, 120 columns): a call, signature or literal that does not fit on one line opens its bracket at the end of the line, indents its contents by one level, and closes the bracket on its own line at the opening line's level.
- **Imports and target version** (`ruff check --select I,UP`): imports are sorted, and the code uses the idioms of the target Python (3.14). For example, annotations are not quoted, since 3.14 evaluates them lazily, and abstract types come from `collections.abc`.
- **Blank lines** (`tools/block_style.py`): one before and after every block (`if`, `for`, `while`, `try`, `with`, `match`) inside a body, and one between its clauses (`elif`, `else`, `except`, `finally`). Nested functions are not allowed; short lambdas are.
- **Keyword arguments** (`tools/keyword_arguments.py`): a call to a function or class of this repository with three or more positional arguments keeps only its main parameters positional. Dataclasses have none; shape helpers keep their geometry; others keep their first argument. Every other argument is passed by keyword.

```powershell
python -m ruff format xray_detector tests demos tools
```
```powershell
python -m ruff check --select I,UP --fix xray_detector tests demos tools
```
```powershell
python tools/block_style.py xray_detector tests demos tools
```
```powershell
python tools/keyword_arguments.py --fix xray_detector tests demos tools
```

## Package layout

| Module | Contents |
|---|---|
| `physics` | materials, xraylib coefficients, SpekPy spectra, dosimetry |
| `geometry` | analytic solids and transforms |
| `scene` | procedural vehicles, phantoms, threats, clutter, placement, domain randomization, vehicle-to-reference variation, asset splits |
| `scanner` | GPU ray tracer, transmission and backscatter physics, detector effects, motion, portal and report |
| `cameras` | stop and plate cameras, person detection (pretrained Keypoint R-CNN or a sensor model), triangulated seat assignment, scan-camera reconciliation, plate reading, make / model recognition |
| `data` | samples, simulation, storage, generation, visualization |
| `detection` | encoding, augmentation, datasets, torchvision detectors, training, evaluation (mAP, AUC, Pd at Pfa, breakdowns), dual-energy material analysis, reference scans and model verification, registration, model priors (reference and cavity channels), heavy-metal and empty-space checks, calibration and held-out evaluation of the checks |
| `system` | alarm reasons, record codec, inspection database, end-to-end inspection pipeline |
| `volumetric` | 3-D multi-view detector: voxel grid and view projection, consistent augmentation, model, objective, training, evaluation, camera fusion |
| `viewer` | local web viewer: stored samples by split (scan modes, boxes, passage information, 3-D vehicle with the objects) and the catalogue's vehicles and bodies in 3-D |
| `tools` | style checkers (block spacing, keyword arguments) |
