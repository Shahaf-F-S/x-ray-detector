# X-ray Hidden-Threat Detector

Find hidden people, weapons, explosives and lead shielding in vehicles that drive through an X-ray portal.

The project contains everything from physics to the lane:

- **A portal simulator.** Two dual-energy transmission views and three backscatter views of real vehicles, which come from crash-test finite-element models. The people in them are anatomical, and the weapons and explosives are real 3-D models with real materials.
- **A dataset generator** whose scenes you control: vehicles, bodies, threat classes, their rates and kinds, lead covers, and look-alike cargo.
- **A 3-D detector.** It fuses all five views into one vehicle volume and finds and locates every class.
- **A live lane.** It takes raw detector lines and camera frames, assembles each passage the same way the training data was made, and runs the detector and the lane checks in real time.

```
 scene settings ─► generate ─► dataset ─► train-volume ─► best.pt ─► evaluate-volume ─► report
                                  │                                        │
                       info · render · view                  live lane: feed ─► assembler ─► inspector ─► decisions
```

**Contents**
1. [Install](#1-install)
2. [A first run in five commands](#2-a-first-run-in-five-commands)
3. [How it works](#3-how-it-works): plate reading, vehicle recognition, camera passenger detection, 3-D fusion of the X-ray views, hidden people, lead covers
4. [Generate a dataset](#4-generate-a-dataset)
5. [Look at the samples](#5-look-at-the-samples)
6. [Train a model](#6-train-a-model)
7. [Evaluate it and read the report](#7-evaluate-it-and-read-the-report)
8. [Run a live lane](#8-run-a-live-lane)
9. [More tools](#9-more-tools)
10. [Reference and development](#10-reference-and-development): the [design document](docs/design.md) (components, classes, data types, entry points) and the [technical reference](docs/reference.md)

---

## 1. Install

```powershell
uv venv --python 3.14 .venv
```
```powershell
uv pip install --python .venv/Scripts/python.exe -e .[dev] --torch-backend=auto
```

- `--torch-backend=auto` installs the CUDA build of torch that matches your driver.
- An NVIDIA GPU is strongly recommended. Every number in this guide was measured on a 6 GB RTX 4050 laptop GPU.
- Optional extras:
  - `pip install .[alpr]` adds the open-source plate reader (fast-alpr).
  - `pip install .[openclip]` adds the zero-shot vehicle identifier (OpenCLIP; it downloads its 1.7 GB of weights from Hugging Face on first use).
  - `pip install opencv-python` lets the live lane read real cameras.

**Real models (recommended).** Without them, scenes use procedural vehicles and phantoms; the tests run that way. For realistic data, download the crash-test vehicles, the ICRP anatomy and the CC0 weapons pack (about 2.9 GB, no account needed). [Getting the models](docs/reference.md#real-vehicles-and-anatomical-people) lists the sources. Then convert them once, which takes about 20 minutes:

```powershell
python -m xray_detector import-models
```

Check the installation by running the tests, and print the portal the program simulates:

```powershell
python -m pytest
```
```powershell
python -m xray_detector spec
```

---

## 2. A first run in five commands

This makes a tiny dataset, trains briefly, evaluates, and replays the test passages through the live lane. A model this small detects little; the run is a tour of the workflow. Generation takes about 16 s per passage, so it needs about 20 minutes.

```powershell
foreach ($split in "train", "validation", "test") { python -m xray_detector generate --out data/tour/$split --split $split --count 20 --model-prior --seed 1 --device cuda }
```
```powershell
python -m xray_detector info --data data/tour/train
```
```powershell
python -m xray_detector train-volume --train data/tour/train --val data/tour/validation --out runs/tour --epochs 3
```
```powershell
python -m xray_detector evaluate-volume --weights runs/tour/best.pt --data data/tour/test --report runs/tour/test_report.json
```
```powershell
python -m xray_detector live --weights runs/tour/best.pt --report runs/tour/test_report.json --replay data/tour/test --ids 0 1 2
```

**Words used in this guide**

| Term | Meaning |
|---|---|
| passage | One vehicle driving through the portal. A stored passage is a *sample*: five X-ray views, four camera frames, labels and metadata. |
| views | `transmission_side` and `transmission_top`, each with low- and high-energy channels; `backscatter_left`, `backscatter_right` and `backscatter_top`, each with one channel. |
| classes | `OCCUPANT` (seated people; not a target), `HIDDEN_PERSON`, `WEAPON`, `EXPLOSIVE`, `HEAVY_METAL` (lead shielding). |
| splits | `train`, `validation` and `test` draw different bodies, threat variants and held-out threat models, so the test score is measured on things the model never saw. |
| model prior | With `--model-prior`, each passage also stores the empty reference scan of its vehicle model and where that model is normally empty. The detector uses it as two extra input channels. |
| unrecognized vehicle | A passage whose vehicle model the lane cannot identify, or cannot verify against the scan. It has no model prior, and the detector must work without it. |

## 3. How it works

Every passage goes through the same chain, offline in evaluation and online in the live lane. The [design document](docs/design.md) shows the classes behind each step.

```mermaid
flowchart LR
    plate[plate camera] --> lpr[plate reading] --> record[(inspection record)]
    front[front camera] --> mmr[vehicle model recognition] --> verify[verification against<br/>the model's empty scan]
    xray[five X-ray views] --> verify
    verify -- model prior --> det[3-D detector]
    xray --> det
    det --> hidden[hidden people]
    det --> threats[weapons, explosives]
    det --> lead[lead cover]
    cams[three occupant cameras] --> heads[heads and lines of sight] --> occ[occupancy fusion]
    det --> occ
    verify --> physics[physics checks:<br/>heavy metal, empty spaces]
    hidden & threats & lead & occ & physics --> decision[decision:<br/>SECONDARY / REFER / clear] --> record
```

### License plate recognition (LPR)

- **Camera:** a near-infrared camera on a kerb post, low in front of the stop line (`cameras.camera`, position `PLATE`). It is aimed at the front plate with a narrow 24° view, so the plate covers about 8,000 pixels.
- **Reader:** `FastAlprPlateReader` wraps the open-source fast-alpr. A YOLO detector finds the plate, and an OCR network reads its characters together with a confidence.
- **In simulation:** `SimulatedPlateReader` stands in for it. It reads a plate only when enough of it is visible (1,500 pixels), succeeds 98 % of the time, and errs on 1 % of characters.
- **Result:** the plate text and its confidence go into the inspection record. If the plate is unreadable, the vehicle is referred (`UNREAD_PLATE`).
- **Searching records:** a search by plate tolerates misreads (`records --plate ... --max-edits 1`), because an OCR error is one wrong character, not a different vehicle.

### Vehicle model recognition

- **Recognition:** the front camera on the stop-line gantry sees the vehicle through its windshield. An identifier proposes ranked candidate models. There are three, described in *Three identifiers, one set of labels*:
  - a ResNet-50 classifier trained on the library's models (`ImageVehicleIdentifier`);
  - an open-vocabulary OpenCLIP model that can name any car (`ZeroShotVehicleIdentifier`);
  - a simulated sensor model for simulated passages, right 93 % of the time and otherwise confusing models of the same family.
- **Verification against the scan:** a camera guess is not trusted on its own.
  1. For each candidate, the empty-vehicle reference scan of that model is registered to the top transmission view (`detection.reference`).
  2. Registration works along the vehicle (stretch and shift, for speed-sensor error), sideways (a search around the lateral sensor's reading), and across the image (a sub-pixel row shift).
  3. The candidate with the smallest median difference in high-energy attenuation over the vehicle wins. It is *verified* when that difference is below a calibrated limit.
- **Why it matters:** the verified model gives the detector its model prior and is what the physics checks compare against. If no candidate matches, those checks are skipped, the vehicle is referred (`UNVERIFIED_MODEL`), and the detector still runs without the prior.
- **Closed set:** recognition can only name models it was trained on and has a reference for. Any other car is an *unrecognized vehicle*. The prior roughly doubles lead-cover and weapon detection, but hardly changes hidden-person detection (see *Recognized and unrecognized vehicles*). Train for both modes with `--prior-dropout`, and test both modes with `--unrecognized`.

#### Worked example: one passage, step by step

`demos/demo_vehicle_identification.py` runs recognition and verification on one passage and draws every step:

```powershell
python demos/demo_vehicle_identification.py --data data/real_full/test --id 7 --out docs/images/vehicle_identification.png
```

**Input:** the front camera's near-infrared frame. It is 480 × 300 grey pixels in the simulation (any size on a real lane). The classifier sees it resized to 224 × 224 and normalised (`classifier_input`).

**How the decision is made:**
- **The camera's appearance** ranks the candidates. `ImageVehicleIdentifier` is a ResNet-50 with one output class per model id in the library; its softmax scores rank them, and the top three go on. Without a trained checkpoint, the simulated recognizer stands in.
- **The scan's structure** decides. For each candidate:
  1. Its empty reference of the top view is taken at the passage's measured lateral offset.
  2. The reference is registered to the scan.
  3. The two are compared. The mismatch is the median |difference in high-energy attenuation| over the vehicle's silhouette.
- **The verdict:** the lowest mismatch wins, and it is *verified* when it is below the limit (0.18).

**The code** (the same calls the lane pipeline makes):

```python
import numpy as np

from xray_detector.cameras.camera import CameraPosition
from xray_detector.cameras.vehicle_identification import SimulatedVehicleIdentifier, classifier_input
from xray_detector.data.storage import SampleStore
from xray_detector.detection.reference import ReferenceScans, VehicleVerifier
from xray_detector.detection.registration import Registration
from xray_detector.scanner.geometry import ScanView
from xray_detector.scanner.portal import PortalSpec

sample = SampleStore("data/real_full/test").read(7)

# 1. Camera: candidate models from the front frame.
#    A real lane: ImageVehicleIdentifier("models/fleet_resnet50.pt", model_ids=[...]), one class per model id.
identification = SimulatedVehicleIdentifier(np.random.default_rng(7)).identify(sample.cameras)
classifier_input(sample.cameras.frames[CameraPosition.FRONT].image).shape      # (1, 3, 224, 224)

# 2. Scan: each candidate's registered empty reference against the top view.
verifier = VehicleVerifier(
    ReferenceScans(PortalSpec()), view=ScanView.TRANSMISSION_TOP, registration=Registration().registered
)
verification = verifier.verify(sample, [model for model, _ in identification.candidates])
verifier.registered_reference(sample, model_id=verification.model_id)          # what the scan was compared with
```

**Output data**, as the demo prints it for passage 7 (a 2014 Honda Accord):

```
identification (camera):                                  verification (scan, limit 0.18):
{                                                         {
  "model_id": "real_sedan/honda_accord_2014",               "model_id": "real_sedan/honda_accord_2014",
  "confidence": 0.909,                                      "verified": true,
  "candidates": [                                           "mismatch": {
    ["real_sedan/honda_accord_2014", 0.909],                  "real_sedan/honda_accord_2014": 0.178,
    ["real_sedan/toyota_yaris_2010", 0.091],                  "real_sedan/toyota_yaris_2010": 1.493,
    ["real_sedan/dodge_neon_1996", 0.000]                     "real_sedan/dodge_neon_1996": 1.533
  ]                                                         }
}                                                         }
```

![Vehicle model recognition on one passage](docs/images/vehicle_identification.png)

How to read the figure:
- **Top row:** the camera frame, the classifier's input, and the scan's top view.
- **One row per candidate:** its registered empty reference, and the difference from the scan.
- **The true model** cancels the whole vehicle. What remains is what the model does not contain: the driver, and the hidden person lying in the cargo area. This difference image is the residual channel of the model prior that the detector receives.
- **Wrong models** leave the whole body, so their mismatch is about 1.5 instead of 0.18.

`VehicleIdentification` (now with the recognised `label`) and `VehicleVerification` are the data the pipeline records with the passage, under `identification` and `verification` in the inspection database's summary.

#### Three identifiers, one set of labels

Every vehicle model of the library has a **recognition label**: its make, model and year as a camera sees it (`VehicleSource.label`, e.g. "2012 Toyota Camry"). Models with the same exterior share one. The baseline Venza and its two Lotus low-mass variants are all "2009 Toyota Venza", because only the scan can tell them apart. All three identifiers report with these labels (`cameras.vehicle_labels`), so their results compare one to one:

| Identifier (`--identifier`) | What it can name | What it needs | Use |
|---|---|---|---|
| `simulated` (`SimulatedVehicleIdentifier`) | The library's models | The simulation's ground truth | Simulated passages: a sensor model, 93 % top-1, with confusions within the vehicle type |
| `classifier` (`ImageVehicleIdentifier`) | Only the models it was trained on (closed set) | A ResNet-50 trained on front frames (`train-identifier`) | A lane whose fleet is in the library |
| `zero-shot` (`ZeroShotVehicleIdentifier`) | Any vehicle in its vocabulary: the library's labels plus `configs/vehicle_names.txt` (about 160 common models, editable) | OpenCLIP ViT-L/14 weights (`pip install .[openclip]`; 1.7 GB from Hugging Face on first use, no account) | An open world: it also names cars the library has no model of |

- **How the zero-shot identifier decides:**
  1. It compares the front frame, padded to a square so the whole vehicle stays in view, with text prompts for every name (for example "a front view of a 2012 Toyota Camry"), averaged over four phrasings.
  2. Its best name becomes the `label`. If that name is a library label, the matching library models become the candidates the scan verification checks.
  3. If it is a car the library has no model of, `model_id` is `None`. The passage then runs as an *unrecognized vehicle*: the detector works without the prior, and the record still says which car it was.
- **Swapping the model:** `ZeroShotSettings(model=..., pretrained=...)` takes any OpenCLIP model, for example the larger `("ViT-H-14", "laion2b_s32b_b79k")`.

Train the classifier and compare the identifiers on a stored split:

```powershell
python -m xray_detector train-identifier --train data/xray3d/train --val data/xray3d/validation --out runs/identifier
```
```powershell
python -m xray_detector evaluate-identifier --data data/xray3d/test --classifier-run runs/identifier --report runs/identifier/comparison.json
```

`evaluate-identifier` measures each identifier on the same front frames:
- **top-1:** the true model ranked first;
- **top-3:** the true model among the candidates, which is what verification needs;
- **label accuracy:** the recognised label is the true model's;
- **outside the library:** how often it named a car the library has no model of;
- **speed and memory:** milliseconds per frame, load time, parameters and peak GPU memory.

`--identifier zero-shot-library` runs the zero-shot identifier over the library's labels only, which separates the cost of the open vocabulary from the image domain.

From Python:

```python
import numpy as np

from xray_detector.cameras.vehicle_identification import IdentifierKind, IdentifierOptions, make_identifier
from xray_detector.data.storage import SampleStore

identifier = make_identifier(IdentifierKind.ZERO_SHOT, rng=np.random.default_rng(0))   # or CLASSIFIER, SIMULATED
# make_identifier(IdentifierKind.CLASSIFIER, rng=..., options=IdentifierOptions(classifier_run="runs/identifier"))
result = identifier.identify(SampleStore("data/xray3d/test").read_cameras(7))
result.label        # what the camera recognised, e.g. "2014 Honda Accord" (or a car outside the library)
result.model_id     # the library model to verify, or None for a car the library has no model of
result.candidates   # ranked (library model id, score) pairs for the scan verification
```

In the lane: `python -m xray_detector live ... --checks --identifier zero-shot`, or `LiveInspector.create(..., identifier=make_identifier(...))`, or `InspectionPipeline.build(..., identifier=...)`.


### Camera-based passenger detection

- **Cameras:** three near-infrared cameras at the stop line (left, right and front) see the occupants through the glazing.
- **Detection:** a pretrained Keypoint R-CNN (`KeypointPersonDetector`) finds the people in each frame. Their nose, eye and ear keypoints give a head point.
- **Lines of sight:** each head becomes a line of sight in the vehicle frame (`cameras.occupancy.HeadRays`), placed with the stop pose that the laser range finder measured.
- **3-D heads:** lines from two cameras that pass within 20 cm of each other meet at a 3-D head. They are matched one-to-one per camera pair, so the lines of two different people never make a ghost head.
- **What the cameras can and cannot do:** they only see what is visible, so on their own they cannot find a hidden person. Their job is to confirm the people the X-ray finds.

### Fusing the X-ray views in 3-D

- **The views:** the portal takes five images as the vehicle drives through.
  - Two dual-energy transmission views: side and top. Their low- and high-energy channels together give a material signature.
  - Three backscatter views: left, right and top. These see organic material near the surface.
- **The detector** (`volumetric`) does not look at the views one by one; it reconstructs the vehicle:
  1. **Encoding:** one 2-D encoder per modality turns each view into feature maps. A transmission view has five input channels: two energies, a material proxy, the residual against the model's empty scan, and the normally empty volumes.
  2. **Lifting:** a 5 cm voxel grid covers the vehicle (6.4 × 2.2 × 2.3 m). Every voxel is projected into every view with the portal's exact geometry: tube position, detector path, column grid along the vehicle and the measured lateral position. It samples each view's features there. Rays from above and from the side cross at an object, so its 3-D position is determined.
  3. **Fusion:** a 3-D U-Net at 5, 10 and 20 cm combines the five views.
  4. **Output:** for every class, a centre heat map, the centre's offset and the box size (CenterNet in 3-D). Decoding gives 3-D boxes in the vehicle frame, each with a class and a score.
- **Thresholds:** each class's passage score is compared with the threshold that the evaluation report measured for the chosen false-alarm rate.

### Hidden people: the scan against the cameras and the vehicle's empty spaces

A hidden person is found three independent ways, and any one of them raises an alarm:

1. **The detector's own class.** It tells an occupant (seated, upright) from a `HIDDEN_PERSON` (lying, curled or crouched in the cargo area, under a blanket, in a false floor, in the rear seat area, in the engine bay) by posture, place and context.
2. **The cameras against the scan** (`volumetric.occupancy.OccupancyFusion`):
   - *Who should be visible:* the X-ray's persons are placed in the cabin of the identified model. A person whose head is above the window line, in the seat rows, should be visible to the cameras.
   - *Who is seen:* a person counts as seen when a triangulated head lies in the top part of their 3-D box, or when they are the first person a single line of sight enters.
   - *The alarm:* a person who should be visible but whom no camera sees raises `OCCUPANCY`. This catches, for example, someone lying across the rear seats under a cover, whom the cameras do not see but the X-ray does.
3. **The model's empty volumes.** The verified model says where the vehicle is empty by design: door cavities, the roof-liner gap, bumpers, the dashboard void, under the seats, the engine bay's free space.
   - The detector receives these volumes and the residual against the empty reference as input channels, so it learns that a body-sized mass where the model is empty is suspicious.
   - The empty-space check (`detection.empty_space`) also projects every cavity into both transmission views and reports cavities that are filled.

On the 2000-passage test split, the detector alone catches 97 % of hidden people at 5 % false alarms. The evaluation's combined rule (X-ray class or unseen by the cameras) catches 94 % at 11 % false alarms.

### Lead covers

Smugglers wrap a weapon or explosive in lead to make it opaque to X-rays. Lead gives itself away three ways:

1. **The detector's `HEAVY_METAL` class.** It is trained on lead-lined cases, lead sheets laid over items, and lead decoys with nothing behind them, so "lead" is not taken to mean "threat" by itself.
   - Lead's K-edge at 88 keV gives it a dual-energy ratio unlike steel or organic material.
   - The model prior shows dense material where the model's empty scan has none.
2. **The heavy-metal check** (`detection.heavy_metal`):
   1. It subtracts the registered empty reference from the scan. Attenuations add up, so what remains is the cargo's own signal.
   2. It removes the scatter estimate.
   3. It compares the remaining dual-energy pair with calibration curves for lead and organic material, measured behind the same steel the vehicle puts in the way.
   - **Lead-like regions** are reported with their lead-equivalent thickness (`LEAD_LIKE` evidence).
   - **Opaque regions,** where the empty vehicle lets X-rays through but this one does not and no detected person explains it, are referred (`NOT_INSPECTABLE`): nothing behind them can be cleared.
3. **The empty-space check.** A normally empty cavity filled with lead-like or opaque material is reported as a possible lead cover (`LEAD_COVER` evidence).

Physical limits apply:
- lead thinner than about 0.7 mm reads as organic;
- behind 5–6 mm of steel, the lead and organic curves cross;
- tungsten looks like steel.

On the 2000-passage test split, the detector flags 85 % of vehicles carrying lead at 5 % false alarms. The [reference](docs/reference.md#lead-shielding-heavy-metal) has the details.

### Weapons and explosives

- **Weapons:** found mainly by shape and density. Steel is dense, and the side and top views together give its outline in 3-D.
- **Explosives:**
  - Organic explosives (C-4, TNT, ANFO, dynamite, smokeless powder) have the same material signature as food, water and people, so they are found by shape, wiring, detonators and where they are hidden. This is the hardest class: 11 % at 5 % false alarms on the 2000-passage test split.
  - Black and flash powder contain potassium, sulfur and chlorine, and do stand out by material ([separability table](reports/material_separability.md)).
- **Look-alike cargo:** sugar, flour, cheese, honey and fertiliser are part of the training scenes, so the detector cannot learn that every dense organic block is an explosive.

---

## 4. Generate a dataset

### The basic command

```powershell
python -m xray_detector generate --out data/xray3d/train --split train --count 2000 --model-prior --seed 1 --device cuda
```

| Option | What it does |
|---|---|
| `--out` | Folder of the split. Samples go to `samples/`, plus a `manifest.json`. |
| `--split` | `train`, `validation` or `test`. Generate each split into its own folder. |
| `--count`, `--start` | How many passages, and the first id. `--start` adds passages to an existing folder; use the same seed and settings. |
| `--seed` | Base seed. Passage *i* of a seed and split is always the same passage. |
| `--model-prior` | Store the vehicle model's reference and normally empty volumes. The 3-D detector expects this. |
| `--unrecognized SHARE` | Store this share of the passages as unrecognized vehicles, without the prior (default 0). Use it to build a test split with a realistic mix of known and unknown models. The same passages are chosen for a given seed, and a larger share only adds passages. |
| `--settings` | A scene settings file (next section). |
| `--views`, `--no-cameras` | Record fewer views, or no camera frames. |
| `--device` | `cuda` or `cpu`. |

### Choose what goes into the scenes

Scenes are drawn at random from a configuration that you can write down in a settings file.

**Step 1.** Write a settings file with every default:

```powershell
python -m xray_detector settings --out my_scenes.toml
```

**Step 2.** See what you can choose from: vehicle model keys, body numbers per split, threat models and kinds.

```powershell
python -m xray_detector catalog
```
```
Real vehicles (16 converted; every split uses all of them):
  dodge_caravan_1997          real_van/dodge_caravan_1997           van       8 seats  5.05 m  1997 Dodge Grand Caravan
  ford_explorer_2003          real_suv/ford_explorer_2003           suv       5 seats  4.82 m  2003 Ford Explorer
  toyota_camry_2012           real_sedan/toyota_camry_2012          sedan     5 seats  4.81 m  2012 Toyota Camry
  ...
Bodies (400 anatomical (Anny + ICRP); a settings file's `bodies` takes these numbers):
  train       296  0-2, 4-5, 8-11, 13-15, 17-21, 24-25, 28-31, ...
  validation   47  3, 6-7, 22-23, 26-27, 32, 36, 73, ...
  test         57  12, 16, 43, 47, 53, 57, 63, 67, 80, ...
Threat models (18 converted; splits T = train, V = validation, E = test):
  stun_grenade                grenade             --E     0.24 kg  Stun grenade (M84 pattern)
  pipe_bomb_black_powder      pipe_bomb           TVE     1.20 kg  Pipe bomb of black powder (capped 1.5-inch schedule-80 steel pipe with a fuse)
  ...
```

`catalog --bodies` adds every body's sex, age, stature and mass (it builds each body, so it takes a few minutes).

**Step 3.** Edit the file. Delete what you do not change. For example:

```toml
vehicle_models = ["toyota_camry_2012", "ford_explorer_2003", "dodge_caravan_1997"]  # empty: all models of vehicle_types
bodies = [0, 1, 2, 4, 5, 8, 9, 10, 11, 13]       # empty: the split's own bodies
passenger_count = [0.4, 0.3, 0.2, 0.1]           # P(0, 1, 2, 3 passengers besides the driver)

[threats]                  # probability that a passage carries each class
hidden_person = 0.5
weapon = 0.3
explosive = 0.3

[shielding]                # lead covers
given_threat = 0.4         # share of weapons and explosives hidden in lead
case_share = 0.6           # ... of them in a lead-lined case (the rest under a lead sheet)
decoy = 0.05               # passages with lead and nothing behind it

[explosive_kinds]          # relative weights
pipe_bomb = 2
gunpowder = 1
plastic_explosive = 1
```

**Step 4.** Generate each split with the same file:

```powershell
python -m xray_detector generate --settings my_scenes.toml --out data/mine/train --split train --count 1000 --model-prior --seed 1 --device cuda
```

The main settings:

| Setting | Controls |
|---|---|
| `vehicle_models` | Which vehicles, drawn uniformly: converted keys or ids (`toyota_camry_2012`, `real_sedan/toyota_camry_2012`) or procedural ids (`vehicle_suv/007`). |
| `vehicle_types` | Weights of sedan, hatchback, SUV, pickup and van, used when `vehicle_models` is empty. |
| `bodies` | Which people, by catalogue number. Take them from the split you generate (`catalog`), or the test split stops being unseen. A short list repeats bodies, even within one passage. |
| `passenger_count`, `child_passenger` | How many passengers, and how often a rear passenger is a child. |
| `threats.hidden_person`, `.weapon`, `.explosive` | The share of passages carrying at least one of that class (independent draws). `additional_item` and `max_items_per_class` add more items of the same class. Not every hidden person finds room: the default 0.30 gave 31 % of passages with one. |
| `shielding.given_threat`, `.case_share`, `.decoy` | **Lead cover** (`HEAVY_METAL`): the share of weapons and explosives shielded, case or sheet, and lead decoys. |
| `weapon_kinds`, `explosive_kinds` | Relative weights of handgun, rifle, knife, grenade, magazine and ammunition box; of plastic explosive, pipe bomb, ANFO, TNT, dynamite, landmine and gunpowder. |
| `clutter_kinds`, `clutter_mean_count` | Benign cargo, including the **look-alikes** that share the explosives' material signature: sugar, flour, cheese, chocolate, soap, candles, honey and fertiliser. |
| `zone_weights.<class>` | Where each class is hidden: door cavities, under seats, dashboard, spare-wheel well, cargo area, and so on. |
| `real_threat_share` | The share of weapons and explosives drawn from the converted real models (the rest are parametric). |

Unknown names are rejected with a suggestion (`threats.weapn: unknown setting. Did you mean weapon?`). Two ready-made files are in [`configs/scenes/`](configs/scenes):
- `explosives_and_lookalikes.toml`: mostly explosives, more gunpowder, and cargo that is half look-alikes;
- `hidden_people_in_vans.toml`: four vans and SUVs, a fixed list of training bodies, and many hidden people.

### The same from Python

```python
import torch

from xray_detector.data.generation import generate_dataset
from xray_detector.data.simulation import SimulationConfig
from xray_detector.detection.model_prior import ModelPriorProvider
from xray_detector.detection.reference import ReferenceScans
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.settings import load_scene_settings, scene_settings

randomization = load_scene_settings("configs/scenes/hidden_people_in_vans.toml")
# ...or in code, with the same names as the file:
randomization = scene_settings({"threats": {"hidden_person": 0.6}, "vehicle_models": ["ford_explorer_2003"]})

config = SimulationConfig(split=AssetSplit.TRAIN, base_seed=1, randomization=randomization)
priors = ModelPriorProvider(
    ReferenceScans(config.portal, device=torch.device("cuda")),
    unrecognized_share=0.3,      # 30 % of the passages are stored as unrecognized vehicles (no model prior)
    seed=1,
)
generate_dataset(config, root="data/people/train", n_samples=100, device="cuda", prepare=priors.attach)
```

### How long it takes

- **Speed:** about 16 s per passage on a 6 GB laptop GPU, with all five views, the cameras and the model prior. A 2000/500/500 dataset needs about 14 hours.
- **Long runs slow down.** One process keeps every threat model it has drawn on the GPU. After about 250 passages it can outgrow a 6 GB card and slow to about 45 s per passage. Generate in chunks of 200 instead; the passages are identical either way:

```powershell
foreach ($start in 0, 200, 400, 600, 800) { python -m xray_detector generate --out data/mine/train --split train --start $start --count 200 --model-prior --seed 1 --device cuda }
```

- **One GPU job at a time.** Two simulations, or a simulation and a training run, together outgrow a 6 GB card and both slow down many times over.

---

## 5. Look at the samples

**Summarise a dataset:** passages per class, vehicle models, objects by kind, and hiding places.

```powershell
python -m xray_detector info --data data/real_full/test
```
```
data/real_full/test: 500 passages, ids 0-499 (test split, seed 1, views transmission_side, ..., cameras yes, model priors yes)

Passages carrying each class:
  occupant           500  100.0 %
  hidden_person      157   31.4 %
  weapon             178   35.6 %
  explosive          152   30.4 %
  heavy_metal        112   22.4 %
  any threat         346   69.2 %
...
```

**Describe passages:** vehicle, scan conditions, views, and every labelled object with its class, kind, hiding place, asset and 3-D position.

```powershell
python -m xray_detector info --data data/real_full/test --id 7
```
```
Passage 7 (test split, seed 1-2-7)
  vehicle   real_sedan/honda_accord_2014 (sedan, combustion), 4.94 m; fuel 68 %, false floor no, spare wheel yes
  scan      6.86 km/h, lateral offset +0.018 m (sensor +0.027 m), plate 45-205-71
  ...
    #  class         kind                zone              asset                                   centre x, y, z [m]    size [m]            views
    0  OCCUPANT      human               seat_surface      anatomy/326                             2.89, 0.38, 0.73      1.05 x 0.81 x 0.97  5
    1  HIDDEN_PERSON human               cargo_area        anatomy/112                             0.65, 0.07, 0.56      0.93 x 1.03 x 0.53  5
```

**Render a passage** as a PNG of all views with their boxes, plus a second PNG of the camera frames. Transmission views use dual-energy colour (orange organic, green mixed, blue metal; dark means dense), backscatter is grey, and boxes are the labels:

```powershell
python -m xray_detector render --data data/real_full/test --id 7 --out renders/passage7.png
```

**Browse everything** in a local web viewer at http://127.0.0.1:8765. It filters by class and vehicle, zooms into the scans, shows the camera frames, and shows every vehicle and body in 3-D ([details](docs/reference.md#viewer)):

```powershell
python -m xray_detector view --data data/real_full
```

**From Python:**

```python
from xray_detector.data.storage import SampleStore
from xray_detector.data.summary import describe_dataset, describe_sample
from xray_detector.data.visualization import plot_cameras, plot_sample
from xray_detector.scanner.geometry import ScanView

store = SampleStore("data/real_full/test")
sample = store.read(7)
print(describe_sample(sample))
top = sample.views[ScanView.TRANSMISSION_TOP].data     # (2, 500, 1280): low / high-energy attenuation
for obj in sample.objects:                             # labels, kinds, hiding places and 3-D boxes
    print(obj.label.name, obj.kind.value, obj.zone, obj.center_m)
plot_sample(sample, path="renders/passage7.png")
plot_cameras(sample.cameras, path="renders/passage7_cameras.png")
```

---

## 6. Train a model

```powershell
python -m xray_detector train-volume --train data/xray3d/train --val data/xray3d/validation --out runs/volume --epochs 20 --batch-size 2 --accumulation 8
```

**Pick the batch for your GPU.** Keep `batch-size x accumulation` at 16, the effective batch the learning rate is tuned for. The model uses group normalisation, so the batch size does not change what it learns.

| GPU memory | `--batch-size` | `--accumulation` | Note |
|---|---|---|---|
| 6 GB | 2 | 8 | Measured: 2.7 GB in use, 1.7 passages/s. |
| 8–12 GB | 4 | 4 | Estimated from the 6 GB measurement. |
| 16–24 GB | 8 | 2 | Estimated. |

Check memory with `nvidia-smi` during the first epoch and step down if it nears the card's size.

| Option | Use |
|---|---|
| `--epochs` | 20 is a good default. On 2000 passages the validation score levelled off after about 16 epochs. |
| `--workers` | CPU processes that prepare batches (default 6; about the number of CPU cores minus two). |
| `--train-count N` | Train on the first N passages, to compare dataset sizes on one folder. |
| `--resume` | Continue an interrupted run from `checkpoint.pt`, with the same arguments. |
| `--width` | Model size (default 32, 2.9 M parameters). |
| `--prior-dropout SHARE` | The share of passages trained as unrecognized vehicles, with the prior withheld and redrawn every epoch (default 0.1). Raise it when many vehicles at your lane will not be recognized (see *Recognized and unrecognized vehicles*). |
| `--augment NAME=VALUE ...` | Set augmentation modes (see *Augmentation modes*). |
| `--no-augment` | Turn augmentation off. It is on by default: geometry, gain, spectrum, blur, noise, dead rows and withheld priors. |

**Time:** about 22 minutes per epoch for 2000 passages on the 6 GB laptop GPU, so 20 epochs take about 7.3 hours.

**Outputs:** after every epoch the run folder gets:
- `epoch_NN.pt` with that epoch's weights, and `report_epoch_NN.json` with its validation report;
- `best.pt` and `best_report.json`: the best validation detection of any threat at 5 % false alarms;
- `checkpoint.pt`, for `--resume`;
- `history.json`, with the losses and scores per epoch.

Read any validation report with `python -m xray_detector report --report runs/volume/best_report.json`.

### Augmentation modes

Every epoch shows each training passage in a new variant, drawn from (seed, epoch, passage). One passage thus becomes many training inputs, and an epoch can be reproduced exactly. The modes model what differs between scans of the same vehicle on a real lane:

| Mode (`VolumeAugmentation` field) | Default | What it models |
|---|---|---|
| `rotation_deg` | 2°, 1°, 1° | The vehicle's yaw, pitch and roll in the lane. All views and the labels turn together. |
| `scale` | ±3 % | Vehicle size differences and the residual stretch of speed correction. |
| `shift_m` | 25 / 6 / 4 cm | Where the vehicle sits in the grid along, across and up. |
| `gain_sigma` | 2.5 % | Detector gain drift per view. |
| `spectral_sigma` | 1.5 % | The low-energy response drifting against the high-energy one, which changes the material colour. |
| `blur_max_px` | 0.7 px | Detector blur. |
| `noise_max` | 0.03 | Extra detector noise. |
| `dead_rows_max` | 2 | Dead detector elements (a row of the view). |
| `prior_dropout` | 0.1 | Unrecognized vehicles: the model prior is withheld (`--prior-dropout`). |
| `lateral_error_sigma_m` | off | Error of the lateral position sensor. Each view is projected slightly beside where the vehicle was (a laser scanner is accurate to about 0.01 m). |
| `speed_error_sigma` | off | Radar speed bias. The images are stretched along the vehicle against the geometry (about 0.005). |
| `prior_shift_max_px` | off | Residual misregistration of the model prior, in columns (2 columns are 10 mm). |
| `dropped_lines_max` | off | Lost detector read-outs per view. Each repeats the last good column over 1–4 columns. |

The last four, the lane errors, are off by default so that existing runs stay reproducible. They draw from their own random stream, so turning them on leaves every other draw unchanged. To train for a real lane, turn them on at realistic values:

```powershell
python -m xray_detector train-volume --train data/xray3d/train --val data/xray3d/validation --out runs/lane --prior-dropout 0.5 --augment lateral_error_sigma_m=0.01 speed_error_sigma=0.005 prior_shift_max_px=2 dropped_lines_max=2
```

`--augment NAME=VALUE` sets any mode in the table; a tuple is written as comma-separated numbers (`shift_m=0.3,0.06,0.04`). `--no-augment` turns augmentation off. From Python:

```python
from xray_detector.data.storage import StoredSamples
from xray_detector.volumetric.dataset import VolumeAugmentation, VolumeDataset

lane = VolumeAugmentation(
    prior_dropout=0.5,                 # half the passages as unrecognized vehicles
    lateral_error_sigma_m=0.01,        # lateral sensor error
    speed_error_sigma=0.005,           # radar speed bias
    prior_shift_max_px=2,              # prior misregistration
    dropped_lines_max=2,               # lost read-outs
    rotation_deg=(3.0, 1.0, 1.0),      # wider yaw than the default
)
train = VolumeDataset(StoredSamples("data/xray3d/train"), augmentation=lane)
item = train[0]                         # one augmented passage: train.set_epoch(n) draws the variant of epoch n
```

**From Python** (keep the `__main__` guard: the data loader starts worker processes):

```python
from dataclasses import replace

from xray_detector.data.storage import StoredSamples
from xray_detector.volumetric.dataset import VolumeDataset
from xray_detector.volumetric.training import VolumeTrainer, VolumeTrainingConfig

if __name__ == "__main__":
    config = VolumeTrainingConfig(epochs=20, batch_size=2, accumulation=8, num_workers=6, output_dir="runs/volume")
    augmentation = replace(
        config.augmentation,
        prior_dropout=0.5,                 # half the passages as unrecognized vehicles
        lateral_error_sigma_m=0.01,        # lane errors (see Augmentation modes)
        speed_error_sigma=0.005,
        prior_shift_max_px=2,
        dropped_lines_max=2,
    )
    train = VolumeDataset(StoredSamples("data/xray3d/train"), augmentation=augmentation)
    validation = VolumeDataset(StoredSamples("data/xray3d/validation"))
    VolumeTrainer(train, validation_set=validation, config=config).train()
```

---

## 7. Evaluate it and read the report

```powershell
python -m xray_detector evaluate-volume --weights runs/volume/best.pt --data data/xray3d/test --report runs/volume/test_report.json
```

This prints the report in plain language (it takes about 5 minutes for 500 passages) and saves the JSON. `report` prints it again later. Below is the 2000-passage model on its 500 test passages:

```
3-D detector on 500 passages (0.11 s per passage)

Does the vehicle carry it? (per passage; ...)
  class            carrying    AUC    Pd at 1 % FA    Pd at 5 % FA  threshold at 5 %
  hidden_person     157/500   0.99             94%             97%              0.14
  weapon            178/500   0.83             10%             42%              0.45
  explosive         152/500   0.72              0%             11%              0.48
  heavy_metal       112/500   0.98             68%             85%              0.36
  any_threat        346/500   0.94             73%             79%              0.36

Where is it? (per object; a detection finds an object within 0.5 m for people, 0.25 m otherwise)
  class             objects     AP   median centre error
  occupant              883   0.98                3.6 cm
  hidden_person         209   0.93                4.2 cm
  weapon                255   0.41                3.8 cm
  explosive             204   0.20                4.3 cm
  heavy_metal           124   0.85                3.6 cm

Hidden people by occupancy (157 passages with one, 343 without; person score 0.3):
  X-ray classes a person as hidden              Pd  93.6 %   false alarms   0.6 %
  a person in the scan that no camera sees      Pd  41.4 %   false alarms  10.5 %
  either (the lane's OCCUPANCY alarm)           Pd  93.6 %   false alarms  11.1 %
```

**How to read it:**
- **"Does the vehicle carry it?"** is the operational question, answered per vehicle.
  - **AUC** is the chance that a vehicle carrying the class scores higher than one without it: 0.5 is guessing, 1.0 is perfect.
  - **Pd at 5 % FA** is the share of carrying vehicles stopped when the threshold is set so that 5 % of the vehicles without the class are stopped too. In the run above, 42 % of weapon-carrying vehicles are stopped at the cost of 1 clean vehicle in 20.
  - **threshold** is the score that achieves that rate. The live lane uses these thresholds.
- **"Where is it?"** scores the boxes. **AP** (average precision) is high only when detections land on the objects; the centre error is how far off they are.
- **Occupancy** combines the X-ray persons with the heads the stop cameras see. A person in the scan whose head should be visible but is not raises the alarm.
- **Small counts are noisy.** With 150 positive passages, a detection rate is uncertain by about ±4 points.

### Recognized and unrecognized vehicles

The model prior helps only when the lane recognises the vehicle's model and verifies it against the scan. A real lane meets models it has no reference for, so measure both modes. `--unrecognized 1` withholds the prior from every passage; `--unrecognized 0.3` withholds it from a chosen 30 %:

```powershell
python -m xray_detector evaluate-volume --weights runs/volume/best.pt --data data/xray3d/test --report runs/volume/test_report.json
```
```powershell
python -m xray_detector evaluate-volume --weights runs/volume/best.pt --data data/xray3d/test --unrecognized 1 --report runs/volume/test_report_unrecognized.json
```

The 2000-passage model was trained with the prior withheld in 10 % of passages. This is how much it relied on the prior (detection rate at 5 % false alarms, then AUC):

| Class | Recognized | Unrecognized |
|---|---|---|
| Hidden person | 97 %, 0.99 | 94 %, 0.98 |
| Lead cover | 85 %, 0.98 | 38 %, 0.72 |
| Weapon | 42 %, 0.83 | 20 %, 0.63 |
| Explosive | 11 %, 0.72 | 11 %, 0.60 |

Hidden people are found by posture and place, so they barely depend on the prior. Lead covers and weapons depend on it heavily, especially those hidden in the model's normally empty spaces. In that run, lead in empty spaces was found 78 % of the time with the prior and 22 % without.

To make the detector strong in both modes, train with `--prior-dropout 0.5`, and set the live lane's thresholds from the report that matches your lane's mix.

**Scoring a single passage from Python**, at the report's operating point:

```python
from xray_detector.data.storage import SampleStore
from xray_detector.volumetric.inference import VolumeScanDetector

detector = VolumeScanDetector.from_weights("runs/volume/best.pt", report="runs/volume/test_report.json")
result = detector.detect(SampleStore("data/xray3d/test").read(7))
print(result.summary())          # flagged classes, and each detection's class, score, 3-D position and size
result.flagged                   # e.g. [DetectionClass.HIDDEN_PERSON]
detector.view_boxes(SampleStore("data/xray3d/test").read(7), result=result)   # the same boxes in every view
```

---

## 8. Run a live lane

The `realtime` package connects the program to a running lane:

```
lane controller ──events──► PassageAssembler ──passage──► LiveInspector (worker thread) ──► LiveResult
 X-ray lines, speed,         calibration, speed            3-D detector at the report's      decision: SECONDARY /
 light curtains, lateral,    integration, resampling       thresholds; plate, verification,  REFER / clear, with the
 stop-camera frames          onto the program's grid       physics checks, occupancy          detections and reasons
```

The assembler builds each live passage the way the simulator builds a training sample: the same channels, the same column grid along the vehicle and the same vehicle frame. A model trained on simulated data therefore sees live data in the form it learned. Analysis runs in a worker thread, so acquiring the next vehicle never waits for the network.

### Try it

Replay stored passages as if they came from a lane controller, line by line:

```powershell
python -m xray_detector live --weights runs/volume/best.pt --report runs/volume/test_report.json --replay data/xray3d/test --ids 0 1 7 9
```

Or simulate passages on the fly, optionally with a settings file, and add the whole lane pipeline, an inspection database and a capture folder:

```powershell
python -m xray_detector live --weights runs/volume/best.pt --report runs/volume/test_report.json --count 5 --checks --db records/lane1.sqlite --capture data/live/lane1
```

This is a replay with `--checks`, showing passage 7 of the 2000-passage run's test split:

```
passage     7  SECONDARY HIDDEN_PERSON                            4.94 m at 6.9 km/h  (58768 ms)
  plate 45-205-71, model real_sedan/honda_accord_2014 (verified True)
  occupancy: 2 persons in the scan, 1 heads seen, 0 unseen
  flagged: hidden_person (1597 ms)
    hidden_person  score 0.81  at x 0.63 y +0.08 z 0.56 m  size 0.55 x 0.99 x 0.58 m
  truth: hidden_person (human, cargo_area)
```

The time in brackets runs from the end of the passage to the decision. This was the first passage, so it includes about a minute of warm-up for the checks. A replay also delivers passages faster than a real lane, so later ones wait in the queue. Simulated and replayed feeds print the `truth` line; a real lane has none.

| Option | What it does |
|---|---|
| `--weights`, `--report` | The 3-D detector, and its test report, which sets the per-class thresholds. |
| `--false-alarm-rate` | `0.05` (default) or `0.01`: which of the report's operating points to use. |
| `--replay DIR [--ids ...]` | Deliver a stored split. Without it, passages are simulated (`--split`, `--count`, `--seed`, `--settings`). |
| `--checks` | Add plate reading, vehicle verification (which gives the detector the model prior), the physics checks and the occupancy check. The camera networks are the simulated ones. |
| `--db` | Record every passage, inputs and result, in a compressed inspection database (`records` queries it). |
| `--capture DIR` | Keep every live passage as a dataset sample, to review, label and retrain on. |
| `--identifier KIND` | The vehicle model identifier of the lane pipeline: `simulated` (default), `classifier` (with `--classifier-run`), or `zero-shot` (with an optional `--vocabulary`). |

`python demos/demo_realtime.py --weights ... --report ...` runs the same lane. It also prints the events of each passage (the integration contract below) and renders every alarm with its detections drawn in all five views.

### Integrate it with your lane

```python
from xray_detector.realtime import Lane, LaneCalibration, LiveInspector, PassageAssembler

inspector = LiveInspector.create(
    weights="runs/volume/best.pt",
    report="runs/volume/test_report.json",       # operating thresholds (5 % false alarms by default)
    checks=True,                                 # plate, verification, physics checks, occupancy
    database="records/lane1.sqlite",             # record every passage
    capture="data/live/lane1",                   # keep every passage as a sample
)
assembler = PassageAssembler(calibration=LaneCalibration.load("calibration/lane1.npz"))

for result in Lane(MyControllerFeed(), inspector=inspector, assembler=assembler).run():
    print(result.summary())
    if result.decision != "clear":               # "SECONDARY" (security alarm) or "REFER" (the officer decides)
        notify_officer(result)                   # result.detections, result.inspection, result.alarm
```

`LiveInspector` also works without `Lane`. Use `inspector.inspect(sample)` to analyse one passage synchronously, or `submit(sample)`, `results()` and `close()` for the worker thread. The `on_result=` callback is called for every result.

**Write a feed for your controller.** A feed is any object with an `events()` method that yields these events in time order (`xray_detector.realtime.events`):

| Event | When | Fields |
|---|---|---|
| `PassageStarted` | The vehicle approaches and the beams arm. | `time_s`, `passage_id` (optional) |
| `CamerasCaptured` | The vehicle stands at the stop line. | `frames` (one image per camera, any size, grey or colour), `stop_front_x_m`, `stop_lateral_m` |
| `LateralMeasured` | Laser scanner reading. | `offset_m` from the lane centre line |
| `BumperCrossed` | A light curtain sees a bumper. | `time_s`, `lane_x_m` of the curtain, `front` (front or rear) |
| `SpeedMeasured` | Radar reading (about 50 per second). | `time_s`, `speed_mps` |
| `LinesAcquired` | A detector read-out frame of one view. | `view`, `raw` (channels, rows, lines), `times_s` per line |
| `PassageEnded` | The vehicle has left and the beams are off. | `time_s` |

```python
from xray_detector.realtime import BumperCrossed, LinesAcquired, PassageEnded, PassageStarted, SpeedMeasured
from xray_detector.scanner.geometry import ScanView


class MyControllerFeed:
    """Translates the portal vendor's SDK callbacks into lane events."""

    def events(self):
        for message in vendor_sdk.stream():                  # your controller's API
            if message.kind == "start":
                yield PassageStarted(message.time)
            elif message.kind == "lines":
                yield LinesAcquired(ScanView(message.view), raw=message.counts, times_s=message.times)
            elif message.kind == "radar":
                yield SpeedMeasured(message.time, speed_mps=message.speed)
            elif message.kind == "curtain":
                yield BumperCrossed(message.time, lane_x_m=0.0, front=message.front)
            elif message.kind == "end":
                yield PassageEnded(message.time)
```

The stop cameras can be read with OpenCV: USB numbers, RTSP URLs or video files.

```python
from xray_detector.cameras.camera import CameraPosition
from xray_detector.realtime import OpenCvCameras

cameras = OpenCvCameras({CameraPosition.LEFT: 0, CameraPosition.RIGHT: 1, CameraPosition.FRONT: "rtsp://10.0.0.5/stream"})
event = cameras.capture(time_s=t, stop_front_x_m=-0.3, stop_lateral_m=0.02)   # yield it from your feed
```

**Real camera networks.** `--checks` uses simulated plate, vehicle and person recognition. On a real lane, build the pipeline with the real networks:

```python
import numpy as np

from xray_detector.cameras.camera import CameraRig
from xray_detector.cameras.person_detection import KeypointPersonDetector
from xray_detector.cameras.plate_reading import FastAlprPlateReader
from xray_detector.cameras.vehicle_identification import IdentifierKind, make_identifier
from xray_detector.realtime import LiveInspector
from xray_detector.scanner.portal import PortalSpec
from xray_detector.system.database import InspectionDatabase
from xray_detector.system.pipeline import InspectionPipeline
from xray_detector.volumetric.inference import VolumeScanDetector

detector = VolumeScanDetector.from_weights("runs/volume/best.pt", report="runs/volume/test_report.json")
pipeline = InspectionPipeline.build(
    PortalSpec(),
    rig=CameraRig(),
    plate_reader=FastAlprPlateReader(),                                    # pip install .[alpr]
    identifier=make_identifier(IdentifierKind.ZERO_SHOT, rng=np.random.default_rng(0)),  # or ImageVehicleIdentifier.from_run(...)
    person_detector=KeypointPersonDetector(),                              # occupancy: heads in the stop cameras
    detector=detector,
    database=InspectionDatabase("records/lane1.sqlite", worker_thread=True),
)
inspector = LiveInspector(detector, pipeline=pipeline)
```

**Match the program's settings.** The live data must look like the training data:

| What | Where it is set | Check |
|---|---|---|
| Views, detector rows and channels | `PortalSpec` (`python -m xray_detector spec`) | The assembler rejects lines with other shapes and names the expected ones. |
| Beam-plane positions along the lane | `PortalSpec.lane_positions` | Put `lane_x_m` of each light curtain in the same lane coordinates. |
| Output grid (5 / 10 mm columns, 6.4 m window) | `scanner.portal.output_grid` | Applied by the assembler from the measured speed. Any line rate works. |
| Detector calibration | `LaneCalibration` (dark and flat-field per row; `save` / `load`) | Take it daily: beam off, open beam, water target. `LaneCalibration.ideal` is for simulated feeds. |
| Lateral position and stop pose | `LateralMeasured`, `CamerasCaptured` | Same signs as the simulator: positive is to the vehicle's left. |
| Camera placement and resolution | `CameraRigSpec` | Frames are resized to the rig's resolution. Place cameras as specified, or describe yours in a `CameraRigSpec`. |
| A different portal | Your own `PortalSpec` | Generate the training data with the same specification. |

**Performance on the 6 GB laptop GPU:**
- **Detector alone:** about 0.35 s per passage: 0.16 s to prepare the five views on the CPU, the rest the network and the decoding. Inside the live lane it is 0.8–0.9 s, because the next passage is being assembled at the same time.
- **With `--checks`:** about 5–7 s per passage after a one-minute warm-up. Most of that simulates the empty-vehicle references on demand; a deployed lane stores them per vehicle model.
- **Replay accuracy:** a replayed passage scores within 0.02 of the stored one, and 40 of 40 test passages were flagged identically.

**Current limits:**
- **Verification limit.** It is 0.18, set before the real vehicles were converted. The 2000-passage run calibrated 0.38 on its validation passages, and in a six-passage replay three true models were referred (`UNVERIFIED_MODEL`). Those vehicles still get the detector's verdict, but without the model prior.
- **No model prior without `--checks`.** The detector then runs as it does for an unidentified vehicle; it was trained for this case by withholding the prior in 10 % of passages.

---

## 9. More tools

| Command | Purpose |
|---|---|
| `spec` | The portal's physical specification: geometry, tubes, detectors, pixel sizes, photon counts, dose. |
| `separability` | How well the dual-energy and backscatter signatures separate explosives and gunpowder from look-alike goods ([table](reports/material_separability.md)). |
| `evaluate-checks` | Calibrate the physics checks (filled cavities, heavy metal, model verification) on validation passages and report them on test passages. |
| `records` | Query the inspection database by plate (tolerating misreads), time or alarms; render a recorded passage; purge old records. |
| `import-models` | Convert the downloaded vehicles, threat models and anatomy (`--vehicles KEY ...` converts only some vehicles). |
| `train-identifier` | Train the closed-set vehicle classifier on stored front frames. |
| `evaluate-identifier` | Compare the vehicle identifiers: accuracy, speed, memory. |

The demos in `demos/` cover physics, scenes, scans, datasets, the 3-D training, heavy metal, occupancy fusion, vehicle model recognition (`demo_vehicle_identification.py`), the inspection pipeline with its record, and the live lane (`demo_realtime.py`). Without trained weights, the occupancy and inspection demos use the ground-truth oracle (`GroundTruthDetector`), which isolates the rest of the lane.

---

## 10. Reference and development

- **[Design document](docs/design.md)** shows how the code is organised:
  - the components and the flow of data between them;
  - the shared data types and their conventions (vehicle frame, image layout, labels, operating point);
  - the detector's classes, the sequence of one live passage, and every entry point as a command and as Python.
- **[Technical reference](docs/reference.md)** covers how everything works and why:
  - generalisation principles and scene composition;
  - the 3-D detector's design;
  - the real vehicle, anatomy and threat models, and where to get them;
  - the physical portal and the data format;
  - lead shielding and the model-aware checks, with their held-out evaluation;
  - the inspection database, the viewer, the code style and the package layout.
- **Tests:** `python -m pytest`. They run on the CPU with procedural scenes.
- **Code style** is enforced by `tests/test_style.py`. Format and check with:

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
