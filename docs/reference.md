# Technical reference

How the simulator, the detectors and the lane system work, and why. The [README](../README.md) is the user guide:
installing, generating data, training, evaluating and running a live lane.

## Generalization first

Results in simulation are only worth something if they carry over to real vehicles. The project follows four rules:

1. **Learn rather than hand-tune.** The detector learns from data what matters (a filled door, a lead cover, a body under a blanket) and what does not (a tow bar, a loaded vehicle's stance). Performance is improved by more data and larger models (`train-volume --width`), not by more rules.
2. **Do not let the simulator flatter the vehicles.** No two scanned vehicles of a model are the same (`scene/variation.py`):
   - assembly tolerances of every part;
   - suspension sag under the load, ride-height scatter, and pitch and roll;
   - accessories the model lacks: tow bars, roof rails, floor mats.
   The magnitudes are engineering estimates to be replaced by measurements of repeated scans.
3. **Calibrate on validation, report on held-out test data.** The operating thresholds come from the evaluation report; results come from test passages, which use held-out vehicles, bodies and threat variants and their own seeds.

   Caveat: earlier development looked at test-split passages, so the test assets are not perfectly fresh. A final acceptance test needs data the developers never saw, ideally real scans.
4. **Use only what every lane has.** The detector reads the scan alone: no make, model or reference of the vehicle, which a real lane cannot know for most of its traffic: it sees thousands of models, trims and years, and a library holds a few. Training inputs and lane inputs are computed the same way, with the lateral-position sensor's reading; no ground-truth offsets are used.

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
  - Transmission input has 3 channels: high- and low-energy attenuation and a material proxy. Backscatter input has 1.
  - The encoders are residual networks with group normalization, down to 1/16 resolution with a top-down path; their output has about 2 cm pixels along the vehicle.
- **Lifting:** a 5 cm voxel grid of the vehicle frame (128 × 44 × 46, 6.4 × 2.2 × 2.3 m).
  - Every voxel is projected into every view with the portal geometry: source, detector path, column grid and the measured lateral position.
  - It samples that view's features there, plus a flag for whether the view covers it. Rays from above and from the side cross at the object.
- **Fusion:** a 3-D U-Net at 5, 10 and 20 cm. Residual blocks work at 10 and 20 cm; at 5 cm only a light stem, merge and head run, where the volume holds most of the memory and time.
- **Heads:** per voxel, a centre heat map per class (occupant, hidden person, weapon, explosive, lead), the centre's offset and the box size (CenterNet in 3-D). Labels are the objects' 3-D boxes, whose centres project into their 2-D boxes in every view.
- **Size:** 2.9 M parameters: enough to combine five views, and small enough to generalize from thousands of passages. `--width` scales it.
- **Training:**
  - AdamW (learning rate 1e-3, weight decay 0.05) with warm-up then cosine decay, bf16 mixed precision and gradient clipping;
  - batch 2 with 8 accumulation steps, an effective batch of 16; group normalization makes the batch size irrelevant to the statistics. Batch 2 needs 2.5 GB and trains as fast as larger batches on the 6 GB laptop GPU (about 2.2 passages/s sustained);
  - after every epoch: `epoch_NN.pt` and `report_epoch_NN.json`, `best.pt` and `best_report.json` (the best detection of any threat at a 5 % false-alarm rate on validation), `checkpoint.pt` for `--resume`, and `history.json`.
- **Augmentation:** seeded by (seed, epoch, sample), so every epoch shows a new variant of every sample and an epoch is reproducible.
  - **Geometry:** the grid samples the vehicle rotated (yaw 2°, pitch and roll 1°), scaled (3 %) and shifted (25 / 6 / 4 cm), and the labels move with it. All views stay consistent with each other.
  - **Signal, per view:** gain drift (2.5 %), a low- against high-energy response change (1.5 %, the material colour), detector blur, noise and up to two dead rows.
  - **Lane errors** (off by default, `--augment`): the lateral sensor's error and the radar's speed bias in the projection of every view, and lost detector read-outs. They draw from their own random stream.
- **Evaluation** (`evaluate-volume`):
  - **Objects:** 3-D average precision per class; a detection finds an object when its centre is within 0.5 m (persons) or 0.25 m (weapons, explosives, lead).
  - **Passages:** ROC area and detection rate at 1 % and 5 % false alarms per threat class and for any threat, from the highest centre probability of the passage.
  - **Localisation:** median centre error.
- **Cameras** (`volumetric/occupancy.py`):
  - People in the stop-camera frames come from a pretrained Keypoint R-CNN (COCO), whose nose, eye and ear keypoints give a head point (`cameras.person_detection.KeypointPersonDetector`).
  - Each head is a line of sight. Lines of two cameras that nearly meet give a 3-D head; others stay single lines.
  - A person the X-ray found counts as seen when a 3-D head lies in the head region of their 3-D box, or when they are the first person a line of sight enters. A camera does not see a person hidden behind the one it sees.
  - A person in the cabin whose head is above the window line but whom no camera sees is reported, as is a person the X-ray classes as concealed.
  - The fusion knows nothing of the vehicle's model. The cabin is where the X-ray finds the occupants, a metre either way. The window line is 0.61 of the roof height (the library's vehicles have it at 0.55–0.69), and the roof is read from the side view: the topmost ray of each column that touches the vehicle grazes the roof's near edge, 0.6 m beside the centre line, which places the roof within 0.03 m on average (standard deviation 0.13 m) on the test passages.
  - The simulator's untextured renders are not photographs, and the pretrained detector finds few people in them. The simulation therefore evaluates the fusion with the simulated person detector, which has realistic misses, false detections and box errors.

## Real vehicles and anatomical people

Scenes are made of real vehicles and anatomical people when their converted models are present (`external/converted/`); otherwise, as in the tests, of the procedural vehicles and phantoms. `RandomizationConfig.realism` forces either.

**Vehicles: finite-element models of production vehicles** (crash-simulation models built by tearing down a real vehicle and scanning every part, validated against crash tests):

| Model | Type | Source | Parts | Seats | Converted / reference mass |
|---|---|---|---|---|---|
| 2012 Toyota Camry | sedan | CCSA, George Mason University (FHWA) | 1,057 | 5 | 1,126 / 1,452 kg |
| 2010 Toyota Yaris | sedan | CCSA (FHWA) | 919 | 5 | 866 / 1,078 kg |
| 2015 Toyota Camry | sedan | CCSA (NHTSA) | 1,074 | 5 | 1,148 / 1,452 kg |
| 2014 Honda Accord | sedan | NHTSA | 1,802 | 5 | 1,224 / 1,460 kg |
| 2001 Ford Taurus | sedan | NCAC, George Washington University (NHTSA) | 779 | 5 | 1,366 / 1,515 kg |
| 1996 Dodge Neon | sedan | NCAC (NHTSA) | 502 | 5 | 845 / 1,354 kg |
| Geo Metro hatchback (1995-2001 generation) | hatchback | NCAC (FHWA) | 388 | 5 | 615 / 850 kg |
| 2020 Nissan Rogue | SUV | CCSA (NHTSA) | 1,263 | 5 | 1,393 / 1,609 kg |
| 2003 Ford Explorer | SUV | NCAC (NHTSA) | 914 | 5 | 1,807 / 2,040 kg |
| 1997 Toyota RAV4 | SUV | NCAC (NHTSA) | 630 | 5 | 1,058 / 1,230 kg |
| 2009 Toyota Venza | SUV | NCAC (NHTSA) | 1,267 | 5 | 1,169 / 1,805 kg |
| Toyota Venza, Lotus low-mass design, low option | SUV | Lotus Engineering for CARB, modelled by NCAC (NHTSA) | 1,266 | 5 | 1,037 / 1,503 kg |
| Toyota Venza, Lotus low-mass design, high option (hybrid) | SUV | Lotus Engineering for CARB, modelled by NCAC (NHTSA) | 839 | 5 | 977 / 1,151 kg |
| 2014 Chevrolet Silverado 1500 | pickup | CCSA (FHWA) | 1,413 | 5 | 1,963 / 2,270 kg |
| 2007 Chevrolet Silverado 1500 | pickup | NCAC (NHTSA) | 806 | 5 | 2,093 / 2,270 kg |
| 2018 Ram 1500 Quad Cab | pickup | CCSA (FHWA) | 953 | 5 | 1,999 / 2,337 kg |
| 2006 Ford F-250 Super Duty SuperCab | pickup | NCAC (NHTSA) | 796 | 2 | 2,532 / 2,700 kg |
| 1994 Chevrolet C-1500 Regular Cab | pickup | NCAC (FHWA, NHTSA) | 214 | 2 | 1,642 / 1,814 kg |
| 1997 Dodge Grand Caravan | van | NCAC (NHTSA) | 680 | 8 | 1,701 / 1,880 kg |
| 1999 Ford Econoline | van | NCAC (NHTSA) | 534 | 5 | 1,973 / 2,540 kg |

The reference mass is the test vehicle's from the model's documentation, or the production curb weight where the documentation gives none (Accord, Taurus, F-250, RAV4, C-1500, Metro). The Lotus designs were never built, so their reference is the mass of their finite-element models. All three Venzas share the recognition label "2009 Toyota Venza": a camera cannot tell them apart, only the scan can.

**Splits:** validation and test scenes use vehicles that no training scene uses (`real_vehicles.HELD_OUT_VEHICLES`), so the test score is measured on vehicles the detector has never seen:

| Split | Vehicles |
|---|---|
| train | Camry 2012 and 2015, Yaris, Taurus, Geo Metro, Explorer, the three Venzas, Silverado 2007 and 2014, C-1500, Caravan |
| validation | Neon, RAV4, F-250 |
| test | Accord, Rogue, Ram 1500, Econoline |

Each held-out split has a sedan, an SUV and a pickup; the test split also has a van. Models that look alike from outside stay in one split: both Camrys, both Silverados with the C-1500, and the Venza with its Lotus redesigns. A vehicle converted later is a training vehicle unless it is added to the list. Each split draws a vehicle type by `vehicle_types`, then one of its own models of that type, so a model's share depends on how many others share its type (the Metro is the only hatchback). `vehicle_split = "shared"` in a settings file lets every split use every model; `vehicle_models`, when given, is used as listed in every split.

- **Parts:** every part keeps its geometry (sheet metal as shells of their real gauge, solid elements as closed volumes) and its mass. Its chemistry is recognised from its name, stiffness and density: steels, cast iron, aluminium, glass, polymers, rubber, foam, fabric, and mixtures for tyres (rubber and steel belts), engines (aluminium and iron), transmissions, electric machines, lead-acid batteries and radiators. A component whose mass the model prescribes (the Accord's engine and transmission, drawn by their skins) fills its skin with that mass; a crushable foam or honeycomb denser than any real one (a mass-scaled crash element) keeps a physical density. Brackets, trays and supports are never taken for the component they hold, and tyres are found by name and stiffness (a spare tyre is not a road wheel). The missing mass is fluids, lumped masses and connectors.
- **Seats and interior:** cushions and backs are found from the seat foam (the C-1500's bench seat gives two front places). Foam thinner than 5 cm is a sheet, not a seat: the Lotus high option's floor panels have foam cores, and library cushions are 13 to 21 cm thick. A seat's H-point, backrest angle, footwell floor and knee room come from the surfaces around it. Each scene slides the front seats on their tracks and reclines their backs about the recliner hinge. Structural models lack some of their interior and borrow the Camry's, fitted at their own seat brackets, crossmembers, rear-seat frames or test instrumentation: front seats and rear bench for the 2014 and 2007 Silverado, Explorer, the three Venzas, Caravan, Econoline, Neon, RAV4 and Geo Metro, front seats alone for the F-250 (its SuperCab rear is too short for a bench, so it stays free cabin space), the bench alone for the Accord; the cockpit module (instrument panel, steering column and wheel, radio, airbags) for the 2007 Silverado, the three Venzas, Caravan, Econoline, F-250, Neon, RAV4 and Geo Metro, and only the steering column and wheel for the Explorer, which has its own dashboard. Models without some of their glass are glazed where their cabin would otherwise stay open: the Accord's side windows, the side and rear windows of the baseline Venza and its Lotus low option, and the Lotus high option's side windows get 4 mm glass leaning from the door or tailgate to the roof.
- **Free volumes:** from a 2 cm occupancy grid: the cabin, boot, cargo bay or pickup bed, closed cavities (doors, sills, roof, bumpers, dashboard, spare-wheel well), the space under the seats (down to the underbody, where a structural model's floor leaves it open to the road) and the footwells. Objects settle on the actual floors and never enter the structure; heads keep clear of the measured ceiling.
- **Fuel:** the tank's interior (enclosed by its shells, or between its bottom and top halves where they leave wide openings) is filled to each scene's fuel level (the Caravan, Accord and Neon models have no tank).

**People: Anny bodies carrying the ICRP reference anatomy.**
- **Body:** [Anny](https://github.com/naver/anny) (NAVER LABS, Apache 2.0, MakeHuman assets CC0) samples realistic bodies of any age, sex, height, weight and build (calibrated on WHO data); the catalogue keeps people of four and older. The skin is filled with a muscle-and-fat mixture whose fat share follows the body-fat estimate of the person's BMI, age and sex.
- **Anatomy:** the ICRP Publication 145 adult mesh phantoms (male and female, from CT scans of real people) give the skeleton (cortical bone, spongiosa, marrow cavities), lungs, airways and sinuses, brain, heart, liver, kidneys, spleen, pancreas, stomach and bowel contents, bladder and teeth, each with its own density and calcium content. Anny is fitted to each phantom's skin (10 mm mean distance), every bone moves rigidly with its skeleton bone, and soft organs follow the skin's skinning. Any body in any pose carries them, kept inside its skin.
- **Poses:** seated in the actual seat (trunk on the backrest, thighs on the cushion, knee bend so the feet reach the floor, children's legs hanging; hands on the wheel, lap, door armrest or a phone; head turn and tilt, sideways lean), or hidden (lying, curled up, crouched).

**Weapons and explosives: 3-D models of real items** (a public-domain pack, binary FBX with PBR textures). Each model keeps the item's accurate outer shape part by part; conversion (`importers/threat_models.py`) gives every part a closed volume, its materials and the real item's mass:

- **Size:** framed with its length along x and scaled to the real item's length.
- **Materials by name:** magazines are steel with brass and lead cartridges, pins and levers steel, the M4's receiver aluminium.
- **Metal and non-metal by texture:** where one mesh holds a receiver and its stock, the model's metallic texture splits it, triangle by triangle and then cell by cell. The non-metal regions become wood, polymer, or the explosive of a charge.
- **Casings:** grenades, the pipe bomb and the mines are a casing of a given thickness (steel, or a polymer case) around their fill: Composition B, smoke mix, black powder, TNT, or C-4 with steel balls.
- **Mass:** solid parts keep their natural density. Hollow metal parts (receivers, barrels with their bores, casings drawn thicker than they are) share one density scale so the item weighs what the real one does, up to the metal's own density.

| Model | Kind | Materials | Converted / reference mass |
|---|---|---|---|
| AK-47 assault rifle | rifle | steel; wooden stock, handguards and grip; loaded magazine | 4.30 / 4.30 kg |
| M4A1 carbine | rifle | aluminium receiver; steel barrel and rail; polymer stock and grip; loaded magazine | 3.40 / 3.40 kg |
| Bolt-action rifle with telescopic sight | rifle | steel; aluminium scope; synthetic stock; loaded magazine | 4.87 / 5.00 kg |
| Pump-action shotgun | rifle | steel; wooden stock and fore-end | 3.60 / 3.60 kg |
| Suomi KP/-31 submachine gun, 71-round drum | rifle | steel; wooden stock; loaded drum | 7.00 / 7.00 kg |
| M3 submachine gun | rifle | steel; loaded magazine | 4.60 / 4.60 kg |
| Luger P08 pistol (magazine out) | handgun | steel; wooden grips | 0.80 / 0.80 kg |
| Makarov PM pistol (magazine out) | handgun | steel; polymer grip | 0.63 / 0.66 kg |
| Fragmentation grenade (M26 pattern) | grenade | 3 mm steel around 143 g of Composition B | 0.45 / 0.45 kg |
| Stun grenade (M84 pattern) | grenade | perforated steel body | 0.24 / 0.24 kg |
| Smoke grenade (M18 pattern) | grenade | steel can of smoke mix | 0.54 / 0.54 kg |
| Model 24 stick grenade | grenade | steel head around an ammonium-nitrate filling; wooden handle | 0.59 / 0.60 kg |
| Pipe bomb (three fills) | pipe bomb | 1.5-inch schedule-80 steel pipe and caps around black, smokeless or flash powder | 1.18–1.20 / 1.35 kg |
| C-4 charge with detonator and timer | plastic explosive | C-4 (about two M112 blocks); aluminium detonator | 1.17 / 1.20 kg |
| Anti-tank blast mine (TM-62M pattern) | landmine | steel can around 7.2 kg of TNT | 9.50 / 9.50 kg |
| Directional mine (M18A1 Claymore pattern) | landmine | polymer case around C-4 and steel balls in epoxy | 1.36 / 1.58 kg |

The reference mass is the real item's (a loaded long gun; a pistol without its magazine, which lies beside the gun in the file). The scoped rifle is generic, so its reference is that of a typical scoped bolt-action rifle. Where the converted mass falls short, the model's metal is thinner than the real item's even at full density: the pipe bomb's end caps take the pipe wall's thickness, and the claymore's case is drawn thin.

- **Use in scenes:** in real scenes, 70 % of the weapons and explosives of a kind with models are these models, the rest the parametric builders' variants. Knives, loose magazines, ammunition boxes, ANFO, dynamite and TNT blocks stay parametric.
- **Splits:** kinds with four or more models hold one out for validation and one for test, so the detector is scored on models it never trained on: rifles (scoped rifle, Suomi KP/-31) and grenades (smoke grenade, stun grenade). Handguns, the C-4 charge, the pipe bomb and the mines appear in every split.
- **Landmines:** a kind of explosive (6 % of explosives). Its parametric builder makes a steel can of TNT with a fuze, or a directional mine.
- **Gunpowder:** cartridges are brass cases around smokeless powder (a 9 mm case is 32 % brass and 27 % powder by volume, a 5.56 mm case 26 % and 57 %), and the converted magazines carry smokeless powder. Bulk powder is its own explosive kind (9 % of explosives): 1-lb and 8-lb jugs of smokeless powder and 1-lb flasks of black powder. Pipe bombs are filled with black, smokeless or flash powder; the downloaded pipe bomb is converted once per fill.
- **Look-alikes** (23 % of cargo): sugar and flour (packs or 25 kg sacks), cheese (wax-coated wheels or blocks), chocolate, soap, candles, honey and ammonium-nitrate fertiliser. They share the explosives' material signature, so the detector cannot learn that any dense organic block is an explosive.

**Material signatures** (`python -m xray_detector separability`, from the portal's spectra, detector layers and photon noise; [the table](../reports/material_separability.md)): at 10 g/cm^2 behind 2 mm of steel, C-4, TNT, ANFO, dynamite and smokeless powder have the dual-energy ratio of food, sugar, honey, water and people (effective Z about 7; d' about 0.01 per pixel). No amount of averaging separates them by material alone: they are found by shape, density (top and side views together), wires and detonators, and where they are hidden. Black and flash powder carry potassium, sulfur and chlorine (effective Z about 14): a few pixels set them apart (d' 2.0 and 2.2 per pixel), and they are darker in backscatter (0.8 of water).


**Tracing:** mesh parts are traced on the GPU with NVIDIA Warp (Apache 2.0): each part has its own bounding-volume hierarchy, shared by every scene, and a scene adds a small hierarchy over its placed parts. A shell adds thickness / |cos(incidence)|; the crossings of a closed part pair up into chords; a part may displace the tissue or material it is embedded in. Three converted vehicles stay loaded at once (a large one's hierarchies take about 0.75 GB of GPU memory), so a 6 GB GPU serves all eighteen.

**Getting the models** (about 2.9 GB of downloads; each source's terms apply: CCSA and NHTSA ask to acknowledge them in publications; the ICRP files come with Publication 145; the weapons pack is CC0):
- CCSA models: <https://www.ccsa.gmu.edu/models/> (Camry 2012 detailed v5a, Camry 2015 baseline v1, Yaris 2010 detailed v2j, Rogue 2020 v3, Silverado 2014 detailed v3a, Ram 1500 2018 detailed v3a);
- NHTSA models: <https://www.nhtsa.gov/crash-simulation-vehicle-models> (Dodge Caravan, Ford Econoline, Honda Accord 2014 oblique-impact model with the updated passenger airbag, Ford Explorer 2003, Ford Taurus 2001, Ford F-250 2006, Dodge Neon 1996, Toyota RAV4 1997, Chevrolet Silverado 2007, Toyota Venza 2009 baseline);
- NCAC archive models, from the Internet Archive's copy of the former NCAC vehicle library: the 1994 Chevrolet C-1500, <http://web.archive.org/web/2012id_/http://www.ncac.gwu.edu/vml/archive/ncac/vehicle/C1500D-V04f.zip> (5.9 MB), unpacked into `external/ncac-c1500/`, and the Geo Metro, <http://web.archive.org/web/2012id_/http://www.ncac.gwu.edu/vml/archive/ncac/vehicle/MetroD-V01.zip> (16.2 MB), unpacked into `external/ncac-metro/`;
- NHTSA lightweight Venzas (Lotus Engineering's low-mass designs for CARB, modelled by NCAC): <https://static.nhtsa.gov/nhtsa/downloads/NRD/Research/pre-2026/VenzaLO.tar.gz> (45.7 MB) and <https://static.nhtsa.gov/nhtsa/downloads/NRD/Research/pre-2026/VenzaHO.tar.gz> (44.8 MB), both unpacked into `external/nhtsa-venza-lightweight/`;
- ICRP Publication 145 supplemental material: <https://www.icrp.org/publication.asp?id=ICRP%20Publication%20145>;
- weapons and explosives: 3DModelsCC0's free guns and explosives pack, <https://3dmodelscc0.itch.io/free-cc0-guns-explosives-pack> (no account: "Download Now", then "No thanks, just take me to the downloads"; `Guns&Explosives.rar`, 154 MB). Unpack it into `external/cc0-guns-explosives/` (`tar -xf Guns_Explosives.rar` with Windows' `tar`). The pack's nuclear bomb, Molotov cocktail and flare gun are not used.

Unpack each into its own folder under `external/` (paths in `importers/fe_vehicle.py`), then convert them once (about 20 minutes; `--only vehicles threats anatomy` picks groups):

```powershell
python -m xray_detector import-models
```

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

[Hardware](hardware.md) has the complete specification of the X-ray devices, lane sensors and cameras. Some values must be confirmed against vendor datasheets and local regulation before the simulation is relied on (its last section lists them): the dose-conversion (ICRP E/K) coefficients, the scatter-to-primary ratio, and the detectors' MTF, noise and afterglow.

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

**On disk:** a `.npz` file per sample with uint16 images (`view/<view>`, `camera/<position>`), and a `.json` file with annotations and metadata (see `data/storage.py`). The metadata keeps the library model the scene was built on as ground truth; nothing at inspection time reads it.

**Visualization:** transmission views use dual-energy pseudo-colour (orange = organic, green = mixed, blue = metal; dark = dense). Backscatter views are greyscale.

## Lead shielding (heavy metal)

Shielding a threat with lead is a known way to defeat X-ray inspection. The simulator models it:
- lead-lined cases built around a weapon or explosive;
- lead sheets laid over an item;
- decoy lead with nothing behind it, so that "lead" never implies "threat" by itself.

All of these carry the label `HEAVY_METAL` (class 5), so the 3-D detector learns to flag them, and its `HEAVY_METAL` class raises the alarm. Regular lead in the vehicle (the lead-acid battery, wheel balance weights) is part of the vehicle and is not labeled.

Lead's K-edge at 88 keV gives it a dual-energy ratio unlike steel or organic material. Physical limits, measured with this detector model:
- Lead must be at least about 0.7 mm thick to be separable from organic material.
- Behind about 5–6 mm of steel, the lead and organic curves **cross**: the hardened spectrum reverses lead's K-edge contrast, so there is a band without material information.
- Lead mixed with thick organics in the same ray reads as organic.
- Tungsten looks like steel and is only found once opaque.
- Thick organic cargo seen lengthwise is also opaque.
- Nothing can be inspected behind the engine block.

A region the beam does not get through is not referred on its own: the scan alone cannot tell it from a normally dense part of the vehicle.

## The add-ons: plate reading and vehicle identification

The lane pipeline's add-ons read the stop cameras. Their results are recorded with the passage (plate, recognised vehicle); the scan analysis does not use them.
- **License plate reading** (`cameras/plate_reading.py`) reads the plate camera. `FastAlprPlateReader` wraps the open-source fast-alpr (YOLO plate detector + OCR; its weights download on first use and were not run here). `SimulatedPlateReader` is its sensor model. An unread plate refers the vehicle (`UNREAD_PLATE`).
- **Make / model recognition** (`cameras/vehicle_identification.py`): `ZeroShotVehicleIdentifier`, an OpenCLIP ViT-L/14, reads the front camera and names the vehicle, with ranked alternatives. It compares the frame with text prompts over an open vocabulary (`configs/vehicle_names.txt` plus the library's recognition labels, `cameras/vehicle_labels.py`), so it needs no training and names cars outside the library. The label and its confidence are recorded with the passage.
  - On the 500 simulated test passages it is near chance (1.8 % right; 9.4 % over the library's 16 labels alone, against 6 % chance), at 122 ms per frame and about 3 GB of GPU memory. The simulator's untextured renders lack the paint, badges and grilles it recognises cars by, so only real camera frames can judge it.
- **The occupancy fusion** (`volumetric/occupancy.py`) is the third add-on; see *3-D detector*.

## Inspection record (database)

Every passage is recorded with its complete inputs for later inspection (`system/database.py`). The store is SQLite in WAL mode, one file per lane controller.

**Contents:**
- **`passages` table:** time (UTC), lane, plate and confidence, recognised vehicle and confidence (from the add-ons; empty without them), alarm flags, and the JSON result. It is indexed by plate and by time.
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
- **Referrals** ask the officer for something the system cannot do: `UNREAD_PLATE`, when the lane runs a plate reader.

**Pipeline** (`system/pipeline.py`): 3-D detector → projection of its detections into the views → roof height from the side view → the add-ons: occupancy fusion of the 3-D persons with the stop cameras, plate reader, vehicle identifier → alarms and referrals → record. The live lane (`realtime`) runs it on every passage. Per-stage timings are recorded.

See `demos/demo_inspection.py`.

## Viewer

`python -m xray_detector view --data <dir>` opens a local web viewer (http://127.0.0.1:8765). `<dir>` is one split or a directory of splits (`train/`, `validation/`, `test/`).

- **Samples:**
  - filter by split, content (clean, any threat, each class) and vehicle type;
  - step through the list with the arrow keys;
  - show a scan as dual-energy material colour, or high or low kV;
  - zoom and pan the scan; hover or click a labelled object to highlight it;
  - see the passage's vehicle, options and scan conditions, the stop-camera frames, and a 3-D view of the catalogue vehicle with the labelled objects;
  - see the passage as the 3-D detector receives it: the five views lifted into its 5 cm voxel grid with the network's own projection (`volumetric.input_volume`), shown as voxels above an adjustable threshold, with the labelled boxes.
    - **Top and side transmission:** where both views' rays through a voxel are dense: at the object, or at a ghost crossing of two other objects' rays.
    - **One view alone:** what it shows along its rays, so its dense matter smears along them.
    - **Backscatter:** what lies near the sides and under the roof.
- **Models:** every vehicle model and body of the catalogue in 3-D, with its split.
  - Vehicles show dimensions, seat hip points, the normally empty zones, and the passage options (fuel, spare wheel, false floor).
  - Bodies show each pose and new draws of its joint-angle variation; see-through mode shows lungs and bones.
- **Limits:**
  - The 3-D vehicle is the catalogue model; a passage's own variation (sag, part shifts, accessories) is not shown.
  - The 3-D view loads three.js from cdn.jsdelivr.net; everything else works offline.
  - The detector's 3-D input takes about 1 s per passage to compute. It assumes the reference portal (`DataRoot(path, portal=...)` names another); a passage scanned with another portal shows an error instead.
  - Datasets generated before a change to the scene code still show their stored scans and labels, but the catalogue model can differ from what was scanned.

## Code style

- **Layout** (`ruff format`, 120 columns): a call, signature or literal that does not fit on one line opens its bracket at the end of the line, indents its contents by one level, and closes the bracket on its own line at the opening line's level.
- **Imports and target version** (`ruff check --select I,UP`): imports are sorted, and the code uses the idioms of the target Python (3.14). For example, annotations are not quoted, since 3.14 evaluates them lazily, and abstract types come from `collections.abc`.
- **Blank lines:** one before and after every block (`if`, `for`, `while`, `try`, `with`, `match`) inside a body, and one between its clauses (`elif`, `else`, `except`, `finally`). Nested functions are not allowed; short lambdas are.
- **Keyword arguments:** a call to a function or class of this repository with three or more positional arguments keeps only its main parameters positional. Dataclasses have none; shape helpers keep their geometry; others keep their first argument. Every other argument is passed by keyword.

`tests/test_style.py` checks the layout and the imports:

```powershell
python -m ruff format xray_detector tests demos
```
```powershell
python -m ruff check --select I,UP --fix xray_detector tests demos
```

## Package layout

| Module | Contents |
|---|---|
| `physics` | materials, xraylib coefficients, SpekPy spectra, dosimetry |
| `geometry` | analytic solids, triangle-mesh solids (shells and closed parts) and GPU mesh queries, transforms |
| `importers` | LS-DYNA keyword reader, finite-element parts and vehicles, ICRP tissues, the anatomy rigged to Anny, binary FBX reader, weapon and explosive models |
| `scene` | real vehicles and anatomical people, procedural vehicles and phantoms, threats, clutter, placement, domain randomization, scene settings files, the catalogue listing, vehicle-to-vehicle variation, asset splits |
| `scanner` | GPU ray tracer, transmission and backscatter physics, detector effects, motion, portal and report |
| `cameras` | stop and plate cameras, person detection (pretrained Keypoint R-CNN or a sensor model), head lines of sight and their triangulation, plate reading, make / model recognition, the identifiers' training and evaluation |
| `data` | samples, simulation, storage and stored-sample sources, generation, visualization, plain-text summaries |
| `detection` | view encoding of the network input, material separability |
| `system` | alarm reasons, record codec, inspection database, end-to-end inspection pipeline |
| `realtime` | live lane: controller events, calibration and passage assembly, simulated and replayed feeds, OpenCV stop cameras, the live inspector and lane runner |
| `volumetric` | 3-D multi-view detector: voxel grid and view projection, consistent augmentation, model, objective, training, evaluation and its plain-language reading, single-passage inference, camera fusion with the roof height read from the scan |
| `viewer` | local web viewer: stored samples by split (scan modes, boxes, passage information, 3-D vehicle with the objects) and the catalogue's vehicles and bodies in 3-D |
