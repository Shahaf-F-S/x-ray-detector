# X-ray Hidden-Threat Detector

Find hidden people, weapons, explosives and lead shielding in vehicles that drive through an X-ray portal.

The project contains everything from physics to the lane:

- **A portal simulator.** Two dual-energy transmission views and three backscatter views of real vehicles, which come from crash-test finite-element models. The people in them are anatomical, and the weapons and explosives are real 3-D models with real materials.
- **A dataset generator** whose scenes you control: vehicles, bodies, threat classes, their rates and kinds, lead covers, and look-alike cargo.
- **A 3-D detector.** It fuses all five views into one vehicle volume and finds and locates every class.
- **A live lane.** It takes raw detector lines and camera frames, assembles each passage the same way the training data was made, and runs the detector in real time, with optional add-ons: a plate reader and a zero-shot vehicle identifier for the inspection record, and the occupancy fusion with the stop cameras.

The detector reads the scan alone: it needs no make, model or reference of the vehicle. The vehicle library is used only to build the training scenes.

```
 scene settings ─► generate ─► dataset ─► train-volume ─► best.pt ─► evaluate-volume ─► report
                                  │                                        │
                       info · render · view                  live lane: feed ─► assembler ─► inspector ─► decisions
```

**Contents**
1. [Install](#1-install)
2. [A first run in five commands](#2-a-first-run-in-five-commands)
3. [How it works](#3-how-it-works): 3-D fusion of the X-ray views, hidden people, lead covers, and the add-ons: plate reading, vehicle recognition, camera passenger detection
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
- The add-ons' libraries come with the package: the open-source plate reader (fast-alpr), the zero-shot vehicle identifier (OpenCLIP) and OpenCV, which reads real cameras. Their models download on first use; OpenCLIP's are 1.7 GB, from Hugging Face.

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
python -m xray_detector generate-splits --out data/tour --train 20 --validation 20 --test 20 --seed 1 --device cuda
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
| splits | `train`, `validation` and `test` draw different vehicles, bodies, threat variants and held-out threat models, so the test score is measured on things the model never saw. |
| add-on | An optional stage of the lane pipeline: the plate reader or the zero-shot vehicle identifier (both for the inspection record), or the occupancy fusion with the stop cameras. The detector runs without them. |

## 3. How it works

Every passage goes through the same chain, offline in evaluation and online in the live lane:
- **The 3-D detector reads the scan alone.** It needs nothing about the vehicle's make or model, so every vehicle is inspected the same way, whether or not anything recognises it.
- **The rest are optional add-ons:** the plate reader and the zero-shot vehicle identifier, whose results go into the inspection record, and the occupancy fusion of the X-ray's persons with the stop cameras. A lane runs with any of them, or none.
- **The vehicle library** (the converted crash-test models) is used only to build the training scenes: it gives the cabins, seats and hiding places that people and objects are placed in.

The [design document](docs/design.md) shows the classes behind each step.

```mermaid
flowchart LR
    xray[five X-ray views] --> det[3-D detector]
    det --> hidden[hidden people]
    det --> threats[weapons, explosives]
    det --> lead[lead cover]
    subgraph addons [optional add-ons]
        plate[plate camera] --> lpr[plate reader]
        front[front camera] --> mmr[zero-shot vehicle identifier]
        cams[three occupant cameras] --> heads[heads and lines of sight] --> occ[occupancy fusion]
    end
    det --> occ
    xray -- roof height --> occ
    hidden & threats & lead & occ --> decision[decision:<br/>SECONDARY / REFER / clear] --> record[(inspection record)]
    lpr --> record
    mmr --> record
```

### License plate recognition (LPR): an add-on

- **Camera:** a near-infrared camera on a kerb post, low in front of the stop line (`cameras.camera`, position `PLATE`). It is aimed at the front plate with a narrow 24° view, so the plate covers about 8,000 pixels.
- **Reader:** `FastAlprPlateReader` wraps the open-source fast-alpr. A YOLO detector finds the plate, and an OCR network reads its characters together with a confidence.
- **In simulation:** `SimulatedPlateReader` stands in for it. It reads a plate only when enough of it is visible (1,500 pixels), succeeds 98 % of the time, and errs on 1 % of characters.
- **Result:** the plate text and its confidence go into the inspection record. If the reader cannot read the plate, the vehicle is referred (`UNREAD_PLATE`); a lane without a reader refers nobody for it.
- **Searching records:** a search by plate tolerates misreads (`records --plate ... --max-edits 1`), because an OCR error is one wrong character, not a different vehicle.
- **Installing it:** `live --plate-reader fast-alpr` (or `simulated` on simulated passages), or `InspectionPipeline(detector, plate_reader=FastAlprPlateReader())`.

### Vehicle model recognition: an add-on for the record

- **What it is for:** the recognised make and model is recorded with the passage in the inspection database, next to the plate. Use it to search the records ("a grey Toyota Corolla") or to check the vehicle against the plate's registration (a cloned or swapped plate shows as a mismatch). Nothing else uses it: the scan analysis runs the same with or without it.
- **The identifier:** `ZeroShotVehicleIdentifier`, an OpenCLIP ViT-L/14 vision-language model (1.7 GB of weights from Hugging Face on first use, no account). It needs no training: it names any vehicle of its vocabulary.
- **Its vocabulary** (`zero_shot_names`): `configs/vehicle_names.txt`, about 160 common makes and models (edit it for your region), plus the library vehicles' recognition labels, so that simulated passages can be named exactly. A name a library label already contains ("Toyota Camry" for "2012 Toyota Camry") is left out.
- **Output:** `VehicleIdentification(label, confidence, candidates)`. The database records the label and its confidence as `vehicle` and `vehicle_confidence`.
- **Installing it:** `live --identify-vehicles` (with an optional `--vocabulary`), or `InspectionPipeline(detector, identifier=ZeroShotVehicleIdentifier.from_vocabulary())`.

#### Worked example: one passage

`demos/demo_vehicle_identification.py` runs the identifier on one passage and draws what it sees:

```powershell
python demos/demo_vehicle_identification.py --data data/real_full/test --id 7 --out docs/images/vehicle_identification.png
```

- **Input:** the front camera's near-infrared frame: 480 × 300 grey pixels in the simulation, any size on a real lane.
- **What the identifier sees:** the whole frame padded to a square at the model's input size, 224 × 224 (`letterboxed_input`); a centre crop would cut off the sides of the vehicle.
- **How it decides:**
  1. It compares the frame with a text prompt per vehicle name (for example "a front view of a 2012 Toyota Camry"), averaged over four phrasings.
  2. A softmax over the similarities gives every name a score.
  3. The best name is the `label`; the next best are the ranked alternatives.
- **The code** (the same call the lane pipeline makes):

```python
from xray_detector.cameras.vehicle_identification import ZeroShotVehicleIdentifier
from xray_detector.data.storage import SampleStore

capture = SampleStore("data/real_full/test").read_cameras(7)       # the stop cameras' frames only
identifier = ZeroShotVehicleIdentifier.from_vocabulary()            # configs/vehicle_names.txt + library labels
result = identifier.identify(capture)
result.label        # what the camera recognised
result.confidence   # its softmax score
result.candidates   # the ranked alternatives, best first, as (label, score)
```

**Output data**, as the demo prints it for passage 7 (a 2014 Honda Accord; 176 names in the vocabulary):

```
{
  "label": "Toyota Corolla",
  "confidence": 0.049,
  "candidates": [
    ["Toyota Corolla", 0.049],
    ["Fiat Tipo", 0.047],
    ["Kia EV6", 0.042]
  ]
}
```

The answer is wrong, and the confidence shows it: under 5 %, against 1 / 176 = 0.6 % for a blind guess, with the alternatives nearly as likely.

![Vehicle model recognition on one passage](docs/images/vehicle_identification.png)

**On simulated passages** the identifier is close to chance. The simulator's front frames are untextured grey renders, with no paint, badges, grille or lights, and those are what an image-text model recognises cars by. On the 500 test passages of the 2000-passage dataset:
- it named the right vehicle on 1.8 % of passages, and named a car outside the library on 93 %;
- over the library's 16 labels alone, it was right on 9.4 % (chance: 6 %).

This says nothing about real cameras: check it on real front-camera frames before relying on its records. On the 6 GB laptop GPU it takes 122 ms per frame and about 3 GB of GPU memory next to the detector (428 M parameters, 19 s to load). `ZeroShotSettings(model=..., pretrained=...)` swaps in any other OpenCLIP model, for example the larger `("ViT-H-14", "laion2b_s32b_b79k")`.

### Camera-based passenger detection: an add-on

- **Cameras:** three near-infrared cameras at the stop line (left, right and front) see the occupants through the glazing.
- **Detection:** a pretrained Keypoint R-CNN (`KeypointPersonDetector`) finds the people in each frame. Their nose, eye and ear keypoints give a head point.
- **Lines of sight:** each head becomes a line of sight in the vehicle frame (`cameras.occupancy.HeadRays`), placed with the stop pose that the laser range finder measured.
- **3-D heads:** lines from two cameras that pass within 20 cm of each other meet at a 3-D head. They are matched one-to-one per camera pair, so the lines of two different people never make a ghost head.
- **What the cameras can and cannot do:** they only see what is visible, so on their own they cannot find a hidden person. Their job is to confirm the people the X-ray finds (see *Hidden people*).
- **Installing it:** `live --person-detector keypoint` (or `simulated` on simulated passages), or `InspectionPipeline(detector, person_detector=KeypointPersonDetector(), rig=CameraRig())`.

### Fusing the X-ray views in 3-D

- **The views:** the portal takes five images as the vehicle drives through.
  - Two dual-energy transmission views: side and top. Their low- and high-energy channels together give a material signature.
  - Three backscatter views: left, right and top. These see organic material near the surface.
- **The detector** (`volumetric`) does not look at the views one by one; it reconstructs the vehicle:
  1. **Encoding:** one 2-D encoder per modality turns each view into feature maps. A transmission view has three input channels: the two energies and a material proxy. Nothing else goes in: no make, model or reference of the vehicle.
  2. **Lifting:** a 5 cm voxel grid covers the vehicle (6.4 × 2.2 × 2.3 m). Every voxel is projected into every view with the portal's exact geometry: tube position, detector path, column grid along the vehicle and the measured lateral position. It samples each view's features there. Rays from above and from the side cross at an object, so its 3-D position is determined.
  3. **Fusion:** a 3-D U-Net at 5, 10 and 20 cm combines the five views.
  4. **Output:** for every class, a centre heat map, the centre's offset and the box size (CenterNet in 3-D). Decoding gives 3-D boxes in the vehicle frame, each with a class and a score.
- **Thresholds:** each class's passage score is compared with the threshold that the evaluation report measured for the chosen false-alarm rate.

### Hidden people: the scan against the cameras

A hidden person is found two independent ways, and either one raises an alarm:

1. **The detector's own class.** It tells an occupant (seated, upright) from a `HIDDEN_PERSON` (lying, curled or crouched in the cargo area, under a blanket, in a false floor, in the rear seat area, in the engine bay) by posture, place and context.
2. **The cameras against the scan** (the occupancy add-on, `volumetric.occupancy.OccupancyFusion`):
   - *Who should be visible:* a person in the cabin whose head is above the window line. The cabin is where the X-ray finds the occupants, a metre either way. The window line comes from the scan: the roof height read from the side view (`roof_height_m`), times 0.61, because vehicles' windows begin at 55–69 % of the roof height.
   - *Who is seen:* a person counts as seen when a triangulated head lies in the top part of their 3-D box, or when they are the first person a single line of sight enters.
   - *The alarm:* a person who should be visible but whom no camera sees raises `OCCUPANCY`. This catches, for example, someone lying across the rear seats under a cover, whom the cameras do not see but the X-ray does.

The evaluation report measures each way on its own and both together (see *Evaluate it and read the report*). The camera rule is a second, independent line of evidence: it matters most on a real lane, where the detector meets what the simulation lacked.

### Lead covers

Smugglers wrap a weapon or explosive in lead to make it opaque to X-rays. The detector's `HEAVY_METAL` class finds the lead:
- It is trained on lead-lined cases, lead sheets laid over items, and lead decoys with nothing behind them, so "lead" is not taken to mean "threat" by itself.
- Lead's K-edge at 88 keV gives it a dual-energy ratio unlike steel or organic material, and its density shows in both transmission views where the vehicle's own structure is thin.

Physical limits apply:
- lead thinner than about 0.7 mm reads as organic;
- behind 5–6 mm of steel, the lead and organic curves cross;
- tungsten looks like steel.

The [reference](docs/reference.md#lead-shielding-heavy-metal) has the details.

### Weapons and explosives

- **Weapons:** found mainly by shape and density. Steel is dense, and the side and top views together give its outline in 3-D.
- **Explosives:**
  - Organic explosives (C-4, TNT, ANFO, dynamite, smokeless powder) have the same material signature as food, water and people, so they are found by shape, wiring, detonators and where they are hidden. This is the hardest class.
  - Black and flash powder contain potassium, sulfur and chlorine, and do stand out by material ([separability table](reports/material_separability.md)).
- **Look-alike cargo:** sugar, flour, cheese, honey and fertiliser are part of the training scenes, so the detector cannot learn that every dense organic block is an explosive.

---

## 4. Generate a dataset

### The basic command

```powershell
python -m xray_detector generate --out data/xray3d/train --split train --count 2000 --seed 1 --device cuda
```

| Option | What it does |
|---|---|
| `--out` | Folder of the split. Samples go to `samples/`, plus a `manifest.json`. |
| `--split` | `train`, `validation` or `test`. Generate each split into its own folder. |
| `--count`, `--start` | How many passages, and the first id. `--start` adds passages to an existing folder; use the same seed and settings. |
| `--seed` | Base seed. Passage *i* of a seed and split is always the same passage. |
| `--settings` | A scene settings file (next section). |
| `--views`, `--no-cameras` | Record fewer views, or no camera frames. |
| `--device` | `cuda` or `cpu`. |

### All three splits in one command

```powershell
python -m xray_detector generate-splits --out data/xray3d --seed 1 --device cuda
```

This writes `train/` (2000 passages), `validation/` and `test/` (500 each) under `--out`; `--train`, `--validation` and `--test` set other sizes, and the settings and view options are those of `generate`. Validation and test scenes use vehicles that training never sees ([the vehicle splits](docs/reference.md#real-vehicles-and-anatomical-people)). The command runs in chunks of 200 passages (`--chunk`), each in a fresh process, and skips chunks already on disk, so running it again resumes an interrupted run. At the end it lists each split's vehicle models, and stops with an error if validation or test shares one with training.

To keep an earlier dataset's passages, `--reuse data/xray3d_old` copies those whose vehicle already belongs to their split (numbered from 100000 plus their old id, apart from the simulated ones) and simulates only the rest; the manifest's `reused` entry names the source. The reused passages keep the scene settings they were made with.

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
Real vehicles (20 converted; each split draws its own models):
  dodge_caravan_1997          real_van/dodge_caravan_1997           van        train       8 seats  5.05 m  1997 Dodge Grand Caravan
  dodge_neon_1996             real_sedan/dodge_neon_1996            sedan      validation  5 seats  4.36 m  1996 Dodge Neon
  ford_econoline_1999         real_van/ford_econoline_1999          van        test        5 seats  5.52 m  1999 Ford Econoline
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
python -m xray_detector generate --settings my_scenes.toml --out data/mine/train --split train --count 1000 --seed 1 --device cuda
```

The main settings:

| Setting | Controls |
|---|---|
| `vehicle_models` | Which vehicles, drawn uniformly: converted keys or ids (`toyota_camry_2012`, `real_sedan/toyota_camry_2012`) or procedural ids (`vehicle_suv/007`). |
| `vehicle_types` | Weights of sedan, hatchback, SUV, pickup and van, used when `vehicle_models` is empty. |
| `vehicle_split` | `held_out` (default): validation and test use converted vehicles of their own, never seen in training. `shared`: every split uses every model. |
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
from xray_detector.data.generation import generate_dataset
from xray_detector.data.simulation import SimulationConfig
from xray_detector.scene.assets.catalog import AssetSplit
from xray_detector.scene.settings import load_scene_settings, scene_settings

randomization = load_scene_settings("configs/scenes/hidden_people_in_vans.toml")
# ...or in code, with the same names as the file:
randomization = scene_settings({"threats": {"hidden_person": 0.6}, "vehicle_models": ["ford_explorer_2003"]})

config = SimulationConfig(split=AssetSplit.TRAIN, base_seed=1, randomization=randomization)
generate_dataset(config, root="data/people/train", n_samples=100, device="cuda")
```

The vehicle models are the only place the library's geometry is used: a scene is built inside a model's cabin, seats, cargo area and hiding places. The passage stores the model id as ground truth, for the summaries; nothing at inspection time reads it.

### How long it takes

- **Speed:** about 14 s per passage on a 6 GB laptop GPU, with all five views and the cameras (12 passages took 166 s, start-up included). A 2000/500/500 dataset needs about 12 hours.
- **Long runs slow down.** One process keeps every threat model it has drawn on the GPU. After about 250 passages it can outgrow a 6 GB card and slow to about 45 s per passage. `generate-splits` works in chunks of 200 for this reason; with `generate`, run the chunks yourself (the passages are identical either way):

```powershell
foreach ($start in 0, 200, 400, 600, 800) { python -m xray_detector generate --out data/mine/train --split train --start $start --count 200 --seed 1 --device cuda }
```

- **One GPU job at a time.** Two simulations, or a simulation and a training run, together outgrow a 6 GB card and both slow down many times over.

---

## 5. Look at the samples

**Summarise a dataset:** passages per class, vehicle models, objects by kind, and hiding places.

```powershell
python -m xray_detector info --data data/real_full/test
```
```
data/real_full/test: 500 passages, ids 0-499 (test split, seed 1, views transmission_side, ..., cameras yes)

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

**Browse everything** in a local web viewer at http://127.0.0.1:8765. It filters by class and vehicle, zooms into the scans, shows the camera frames, shows every vehicle and body in 3-D, and shows each passage in 3-D as the detector receives it, with the five views projected into its voxel grid ([details](docs/reference.md#viewer)):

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

The project ships no trained weights: this trains the detector on a generated dataset.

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
| `--epochs` | 20 by default; `best.pt` keeps the best validation epoch. |
| `--workers` | CPU processes that prepare batches (default 6; about the number of CPU cores minus two). |
| `--train-count N` | Train on the first N passages, to compare dataset sizes on one folder. |
| `--resume` | Continue an interrupted run from `checkpoint.pt`, with the same arguments. |
| `--width` | Model size (default 32, 2.9 M parameters). |
| `--augment NAME=VALUE ...` | Set augmentation modes (see *Augmentation modes*). |
| `--no-augment` | Turn augmentation off. It is on by default: geometry, gain, spectrum, blur, noise and dead rows. |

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
| `lateral_error_sigma_m` | off | Error of the lateral position sensor. Each view is projected slightly beside where the vehicle was (a laser scanner is accurate to about 0.01 m). |
| `speed_error_sigma` | off | Radar speed bias. The images are stretched along the vehicle against the geometry (about 0.005). |
| `dropped_lines_max` | off | Lost detector read-outs per view. Each repeats the last good column over 1–4 columns. |

The last three, the lane errors, are off by default. They draw from their own random stream, so turning them on leaves every other draw unchanged. To train for a real lane, turn them on at realistic values:

```powershell
python -m xray_detector train-volume --train data/xray3d/train --val data/xray3d/validation --out runs/lane --augment lateral_error_sigma_m=0.01 speed_error_sigma=0.005 dropped_lines_max=2
```

`--augment NAME=VALUE` sets any mode in the table; a tuple is written as comma-separated numbers (`shift_m=0.3,0.06,0.04`). `--no-augment` turns augmentation off. From Python:

```python
from xray_detector.data.storage import StoredSamples
from xray_detector.volumetric.dataset import VolumeAugmentation, VolumeDataset

lane = VolumeAugmentation(
    lateral_error_sigma_m=0.01,        # lateral sensor error
    speed_error_sigma=0.005,           # radar speed bias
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
        lateral_error_sigma_m=0.01,        # lane errors (see Augmentation modes)
        speed_error_sigma=0.005,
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

This prints the report in plain language (it takes about 5 minutes for 500 passages) and saves the JSON. `report` prints it again later. The report has three tables:

| Table | One row per | Columns |
|---|---|---|
| **Does the vehicle carry it?** | threat class, and any threat | passages carrying it, AUC, detection rate (Pd) at 1 % and at 5 % false alarms, the score threshold at 5 % |
| **Where is it?** | class, occupants included | labelled objects, AP, median centre error; then the mean AP of the threat classes |
| **Hidden people by occupancy** (datasets with cameras) | rule | Pd and false alarms of the X-ray's hidden-person class, of the camera rule (a person in the scan whom no camera sees), and of either (the lane's `OCCUPANCY` alarm) |

**How to read it:**
- **"Does the vehicle carry it?"** is the operational question, answered per vehicle.
  - **AUC** is the chance that a vehicle carrying the class scores higher than one without it: 0.5 is guessing, 1.0 is perfect.
  - **Pd at 5 % FA** is the share of carrying vehicles stopped when the threshold is set so that 5 % of the vehicles without the class are stopped too. A Pd of 30 % for weapons would mean 3 weapon-carrying vehicles in 10 are stopped, at the cost of 1 clean vehicle in 20.
  - **threshold** is the score that achieves that rate. The live lane uses these thresholds.
- **"Where is it?"** scores the boxes. A detection finds an object within 0.5 m for people and 0.25 m otherwise. **AP** (average precision) is high only when detections land on the objects; the centre error is how far off they are.
- **Occupancy** combines the X-ray persons with the heads the stop cameras see. A person in the scan whose head should be visible but is not raises the alarm.
- **Small counts are noisy.** With 150 positive passages, a detection rate is uncertain by about ±4 points.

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
 light curtains, lateral,    integration, resampling       thresholds; add-ons: plate and    REFER / clear, with the
 stop-camera frames          onto the program's grid       vehicle for the record, occupancy detections and reasons
```

The assembler builds each live passage the way the simulator builds a training sample: the same channels, the same column grid along the vehicle and the same vehicle frame. A model trained on simulated data therefore sees live data in the form it learned. Nothing in a live passage says which make or model the vehicle is, and nothing in the analysis needs it. Analysis runs in a worker thread, so acquiring the next vehicle never waits for the network.

### Try it

Replay stored passages as if they came from a lane controller, line by line:

```powershell
python -m xray_detector live --weights runs/volume/best.pt --report runs/volume/test_report.json --replay data/xray3d/test --ids 0 1 7 9
```

Or simulate passages on the fly, optionally with a settings file, and add the add-ons, an inspection database and a capture folder:

```powershell
python -m xray_detector live --weights runs/volume/best.pt --report runs/volume/test_report.json --count 5 --plate-reader simulated --identify-vehicles --person-detector simulated --db records/lane1.sqlite --capture data/live/lane1
```

Each passage prints:
- a headline: the passage, the decision (`SECONDARY`, `REFER` or `clear`) and its reasons, the vehicle's length and speed, and the time from the end of the passage to the decision;
- with the add-ons, the plate and the vehicle with their confidences, and the occupancy (persons in the scan, heads seen, persons unseen);
- the flagged classes, and every detection with its class, score, 3-D position and size;
- on simulated and replayed feeds, a `truth` line with what the passage really carries; a real lane has none.

The first passage includes the detector's warm-up. A replay delivers passages faster than a real lane, so later ones wait in the queue.

| Option | What it does |
|---|---|
| `--weights`, `--report` | The 3-D detector, and its test report, which sets the per-class thresholds. |
| `--false-alarm-rate` | `0.05` (default) or `0.01`: which of the report's operating points to use. |
| `--replay DIR [--ids ...]` | Deliver a stored split. Without it, passages are simulated (`--split`, `--count`, `--seed`, `--settings`). |
| `--plate-reader KIND` | Add-on: read the plate for the record. `fast-alpr` (its models download on first use) or `simulated` (simulated and replayed passages only). |
| `--identify-vehicles` | Add-on: name the make and model with the zero-shot identifier, for the record (`--vocabulary FILE` changes its vehicle names). |
| `--person-detector KIND` | Add-on: the occupancy fusion of the scan's persons with the stop cameras' heads. `keypoint` (real frames) or `simulated`. |
| `--db` | Record every passage, inputs and result, in a compressed inspection database (`records` queries it). |
| `--capture DIR` | Keep every live passage as a dataset sample, to review, label and retrain on. |

Without add-ons, the lane runs the detector alone: the decision comes from the scan, and nothing is referred for an unread plate.

`python demos/demo_realtime.py --weights ... --report ...` runs the same lane. It also prints the events of each passage (the integration contract below) and renders every alarm with its detections drawn in all five views.

### Integrate it with your lane

**A complete real-time pipeline.** The threat detector scans every passage. The plate reader and the zero-shot vehicle identifier name the vehicle, and every passage is recorded with its plate, its make and model, the decision and all of its inputs:

```python
from xray_detector.cameras.camera import CameraRig
from xray_detector.cameras.person_detection import KeypointPersonDetector
from xray_detector.cameras.plate_reading import FastAlprPlateReader
from xray_detector.cameras.vehicle_identification import ZeroShotVehicleIdentifier
from xray_detector.realtime import Lane, LaneCalibration, LiveInspector, PassageAssembler
from xray_detector.system.database import InspectionDatabase
from xray_detector.system.pipeline import InspectionPipeline
from xray_detector.volumetric.inference import VolumeScanDetector

# 1. The threat detector: the trained 3-D detector, at the operating point of its test report (5 % false alarms).
detector = VolumeScanDetector.from_weights("runs/volume/best.pt", report="runs/volume/test_report.json")

# 2. The inspection record: one SQLite file per lane, written from the inspector's worker thread.
database = InspectionDatabase("records/lane1.sqlite", worker_thread=True)

# 3. The pipeline: the detector and the add-ons around it.
pipeline = InspectionPipeline(
    detector,
    plate_reader=FastAlprPlateReader(),                       # license plate, recorded
    identifier=ZeroShotVehicleIdentifier.from_vocabulary(),   # make and model, recorded
    person_detector=KeypointPersonDetector(),                 # optional: occupancy fusion with the stop cameras
    rig=CameraRig(),                                          # where the stop cameras are
    database=database,
)

# 4. The lane: the controller's events become passages, which the pipeline analyses in a worker thread.
inspector = LiveInspector(pipeline, capture="data/live/lane1")      # capture: keep every passage as a sample
assembler = PassageAssembler(calibration=LaneCalibration.load("calibration/lane1.npz"))

for result in Lane(MyControllerFeed(), inspector=inspector, assembler=assembler).run():
    print(result.summary())
    inspection = result.inspection                    # None when the analysis failed (result.error says why)

    if inspection is None:
        continue

    inspection.plate.text, inspection.plate.confidence     # the license plate, as recorded
    inspection.vehicle, inspection.identification          # the recognised make and model, with alternatives
    inspection.detections.flagged                          # threat classes above their thresholds
    inspection.detections.class_scores                     # every class's score for the whole vehicle
    for found in inspection.detections.detections:         # the full scan: every object found, as a 3-D box
        found.label, found.score, found.center_m, found.size_m
    inspection.occupancy                                   # persons in the scan against the heads seen
    inspection.passage_id                                  # its row in the inspection database

    if result.decision != "clear":                         # "SECONDARY" (security alarm) or "REFER" (officer)
        notify_officer(result)

database.close()
```

The lane closes the inspector when the feed ends, and finishes the passages still queued. `LiveInspector` also works without `Lane`: `inspector.inspect(sample)` analyses one passage synchronously, and `submit(sample)`, `results()` and `close()` use the worker thread. The `on_result=` callback is called for every result.

**Search the records** afterwards, or from the officer's console while the lane writes:

```python
from xray_detector.system.alarms import SECURITY_ALARMS
from xray_detector.system.database import InspectionDatabase

with InspectionDatabase("records/lane1.sqlite") as records:
    for passage in records.find_by_plate("45-205-71", max_edits=1):   # tolerates one misread character
        print(passage.recorded_at, passage.plate, passage.vehicle, [r.name for r in passage.alarm])
        print(passage.summary["detections"]["flagged"], passage.summary["detections"]["objects"])

    stopped = records.passages(alarm=SECURITY_ALARMS)                 # sent to secondary inspection
    sample = records.load_sample(stopped[0].passage_id)               # the recorded scan and camera frames
    again = pipeline.inspect(sample, record=False)                    # re-analysed, e.g. with newer weights
```

**On simulated or replayed passages**, use `SimulatedPlateReader` and `SimulatedPersonDetector` in place of fast-alpr and the keypoint detector: a simulation has no real plate or occupant photographs.

The same records from the command line, one line per passage (id, time, lane, plate and confidence, vehicle, decision, reasons), then the storage used:

```powershell
python -m xray_detector records --db records/lane1.sqlite
```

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

The stop cameras can be read with OpenCV: USB numbers, RTSP URLs or video files. The plate and front cameras feed the add-ons; the left, right and front cameras feed the occupancy fusion.

```python
from xray_detector.cameras.camera import CameraPosition
from xray_detector.realtime import OpenCvCameras

cameras = OpenCvCameras({
    CameraPosition.PLATE: "rtsp://10.0.0.4/stream",
    CameraPosition.FRONT: "rtsp://10.0.0.5/stream",
    CameraPosition.LEFT: 0,
    CameraPosition.RIGHT: 1,
})
event = cameras.capture(time_s=t, stop_front_x_m=-0.3, stop_lateral_m=0.02)   # yield it from your feed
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
- **Detector alone:** about 0.2 s per passage: 0.15 s to prepare the five views on the CPU, most of it projecting the voxel grid into the views, and 0.035 s for the network and the decoding. Inside the live lane it is 0.23–0.28 s, because the next passage is being assembled at the same time.
- **With every add-on** (the simulated plate reader and person detector, the zero-shot identifier and the occupancy fusion): about 0.25–0.3 s per passage once warm. The detector takes 0.20–0.25 s, the zero-shot identifier 0.03 s (0.2 s for the first passage) and the occupancy fusion 0.004 s. Loading the zero-shot model takes about 20 s when the lane starts. In a four-passage replay, delivered faster than a real lane, the times from passage end to decision were 1.2, 1.4, 1.6 and 1.8 s, queueing included.
- **The laptop's speed varies:** in a slower power or thermal state the same steps took 3–5 times as long. [From 2-D views to 3-D detections](docs/volumetric_detection.md#4-a-passage-in-real-time) breaks the time down by stage.
- **Replay accuracy:** a replayed passage scores within 0.02 of the stored one, and 40 of 40 test passages were flagged identically.

**Current limits:**
- **The window line is estimated.** The occupancy fusion places it at 0.61 of the roof height read from the side view: within 0.20 m of the true one on the test passages (standard deviation 0.10 m). With the labelled persons, the camera rule catches 11.5 % of hidden-person passages this way, against 15.3 % with each vehicle's true window line, at the same 6.1 % false alarms.
- **Opaque regions are not referred.** Lead too thick for the beam is found only by the detector's `HEAVY_METAL` class; the program does not tell an opaque region from a normally dense part such as the engine block.
- **The zero-shot identifier is untested on real frames.** On the simulator's untextured renders it is near chance; judge it on real front-camera frames before relying on its records.

---

## 9. More tools

| Command | Purpose |
|---|---|
| `spec` | The portal's physical specification: geometry, tubes, detectors, pixel sizes, photon counts, dose. |
| `separability` | How well the dual-energy and backscatter signatures separate explosives and gunpowder from look-alike goods ([table](reports/material_separability.md)). |
| `records` | Query the inspection database by plate (tolerating misreads), time or alarms; render a recorded passage; purge old records. |
| `import-models` | Convert the downloaded vehicles, threat models and anatomy (`--vehicles KEY ...` converts only some vehicles). |

The demos in `demos/` cover physics, scenes, scans, datasets, the 3-D training, occupancy fusion, vehicle model recognition (`demo_vehicle_identification.py`), the inspection pipeline with its add-ons and record, and the live lane (`demo_realtime.py`). Without trained weights, the occupancy and inspection demos use the ground-truth oracle (`GroundTruthDetector`), which isolates the rest of the lane.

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
  - lead shielding;
  - the inspection database, the viewer, the code style and the package layout.
- **[Hardware](docs/hardware.md)** specifies every device the simulator models and the detector expects: the five X-ray views' tubes, detectors and geometry, the dose, the lane sensors, the stop cameras, and what a real lane must match.
- **[From 2-D views to 3-D detections](docs/volumetric_detection.md)** explains the 3-D detector in depth:
  - the sample and its shapes, and how the five views are projected into one voxel grid;
  - how long a passage takes to simulate for training, and in a live lane;
  - the network, layer by layer.
- **Tests:** `python -m pytest`. They run on the CPU with procedural scenes.
- **Code style** ([reference](docs/reference.md#code-style)): `tests/test_style.py` checks the layout and the imports. Format and check with:

```powershell
python -m ruff format xray_detector tests demos
```
```powershell
python -m ruff check --select I,UP --fix xray_detector tests demos
```
