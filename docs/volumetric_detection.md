# From 2-D views to 3-D detections

How the 3-D detector reads a passage. This file covers what a sample holds and its shapes, how the five 2-D views are brought into one 3-D grid, how long a passage takes (to simulate for training, and in a live lane), and the network itself. The [technical reference](reference.md#3-d-detector) summarises the same detector, and the [design document](design.md#3-the-detector-and-its-training) shows its classes.

The figures were measured on 2026-11-29 on the development laptop: an RTX 4050 Laptop GPU (6 GB) and an i7-13705H CPU. Shapes and timings use passage 7 of `data/real_full/test`. The network was timed with untrained weights, because its run time does not depend on them. The laptop's speed varies with its power and thermal state: in a slower state earlier the same day, the same steps took 3–5 times as long.

## 1. The sample: one passage

The portal has five line-scan views, each in its own beam plane across the lane, so the vehicle crosses them one after the other:

| View | Lane position | Source (lane y, z) | Sample path (lane y, z) |
|---|---|---|---|
| `transmission_top` | 0.0 m | (0.00, 5.00): overhead gantry | (2.00, −0.10) → (−2.00, −0.10): a straight array in a road trench |
| `transmission_side` | 1.5 m | (2.50, 0.35): low on the left | (0.85, 2.60) → (−2.00, 2.60) → (−2.00, 0.04): an L-shaped array, overhead and then down the right |
| `backscatter_left` | 3.0 m | (2.30, 1.20) | (1.00, 2.40) → (1.00, 0.10): the line on which the pencil beam's spots are equally spaced |
| `backscatter_right` | 4.0 m | (−2.30, 1.20) | (−1.00, 2.40) → (−1.00, 0.10) |
| `backscatter_top` | 5.0 m | (0.00, 4.20) | (1.20, 1.50) → (−1.20, 1.50) |

Every detector read-out is one image column. Columns run along the vehicle, and rows follow the sample path from its first point.

| View | Stored array (channels, rows, columns) | Column pitch | Row pitch (on the path) | float32 size |
|---|---|---|---|---|
| `transmission_top` | (2, 500, 1280) | 5 mm | 8 mm | 5.1 MB |
| `transmission_side` | (2, 676, 1280) | 5 mm | 8 mm | 6.9 MB |
| `backscatter_left` | (1, 229, 640) | 10 mm | 10 mm | 0.6 MB |
| `backscatter_right` | (1, 229, 640) | 10 mm | 10 mm | 0.6 MB |
| `backscatter_top` | (1, 240, 640) | 10 mm | 10 mm | 0.6 MB |

- **Transmission channels:** attenuation `A = −ln(I / I₀)` of the low-energy (front) and high-energy (back) detector layers.
- **Backscatter channel:** counts relative to a thick water target (water = 1).
- **Columns:** a fixed 6.4 m window along the vehicle that ends 0.25 m in front of the front bumper. Column 0 is at the rear. The lines are resampled onto this grid from the measured speed, so a column is a fixed vehicle-frame position (`scanner.portal.output_grid`). Each stored view records where its column 0 is and its pitch.
- **Stop cameras:** four grey `uint8` frames (left, right, front, plate) of 300 rows × 480 columns.
- **JSON part:**
  - `metadata`: the vehicle, its length, speed and radar bias, the true and measured lateral offset, the tube drift and the plate;
  - `objects`: every labelled object's class, kind, zone, 3-D box (`center_m`, `size_m`) and 2-D box in each view;
  - `views`: the column geometry of each view;
  - `cameras`: the true and measured stop pose, and the people and plates in the frames.
- **Size:** 13.8 MB of float32 arrays and 0.6 MB of camera frames per passage, compressed to about 5 MB on disk (`data/real_full`: 3,000 passages in 15 GB).

## 2. From five 2-D views to a 3-D grid

Five views are far too few for a tomographic reconstruction: computed tomography needs hundreds of angles to recover an attenuation volume. The detector therefore does not reconstruct densities. It reconstructs **features**, by learned back-projection:
- every voxel collects what each view shows along the ray through it;
- a 3-D network then learns where the evidence of the views agrees.

### 2.1 The voxel grid

The grid is in the vehicle frame: x forward from the rear bumper, y to the vehicle's left, z up from the road. It spans x −0.30 to 6.10 m, y −1.10 to 1.10 m and z −0.10 to 2.20 m, in 5 cm voxels. That makes **128 × 44 × 46 = 259,072 voxels** (`volumetric.geometry.VolumeSpec`), enough to hold every simulated vehicle with its contents.

### 2.2 Projecting a voxel into a view

For a voxel centre `p = (x, y, z)` and one view of one passage (`ViewProjection.normalised`):

1. **Column.** Every beam lies in a plane across the lane, so x alone fixes the column:
   `c = (x − x₀) / Δx`, where `x₀` is the vehicle-frame x of column 0 and `Δx` the column pitch, both stored with the view.
2. **Row.** In the beam plane the point is at lane position `q = (y + d, z)`, where `d` is the measured lateral offset of the vehicle. The ray from the source `S` through `q` meets the view's sample path, a polyline with vertices `P₀, P₁, …` (`fractional_rows`):
   - for each segment, solve `S + t (q − S) = Pₖ + s (Pₖ₊₁ − Pₖ)`, keeping hits with `t > 0` and `0 ≤ s ≤ 1`;
   - the nearest hit gives the row `r = (arc length to the hit) / pitch − 0.5`.
   - A point whose ray misses the path gets no row.
3. **Sampling coordinates.** `u = (2c + 1) / W − 1` and `v = (2r + 1) / H − 1`, where W and H are the image's columns and rows, put the point in the [−1, 1] range of `grid_sample`. Points outside the image, or with no row, get −2: they sample zeros, and their coverage flag is 0.

The column depends on x only, and the row on (y, z) only: a fan across the lane and a line scan along it.
- The top view fixes one ray through a point in the y–z plane, and the side view fixes another. Where they cross is where the point lies across the vehicle; the column gives x.
- The backscatter views add what lies near the left side, the right side and the roof.

The result per passage is the array of **grids**: (5 views, 128, 44, 46, 2) float32, 10.4 MB.

### 2.3 Lifting the view features into the grid

Each view is first encoded into 16 feature channels at about 2 cm per pixel along the vehicle (section 5).
- Every voxel samples those 16 channels bilinearly at its (u, v) and adds its coverage flag: 17 values per view, **85 channels per voxel** (`VolumeDetector._lift`).
- The lifted volume is (batch, 85, 128, 44, 46).
- The two encoders are shared by the views of their modality; a learned 16-value bias per view tells them which view they are reading.
- **To see it:** `volumetric.input_volume` lifts the encoded views themselves, with the same projection and sampling (`model.lift`). That is what the network has to work with before anything is learned. The viewer's card "What the 3-D detector receives" draws it for any stored passage:
  - **one transmission view alone:** each voxel holds the attenuation along the whole ray through it, so dense matter smears along the rays;
  - **top and side together** (the smaller of the two): bright where both rays are dense, at the object itself or at a ghost crossing of two other objects' rays. Ruling out the ghosts is part of what the network learns, helped by the backscatter views.

### 2.4 The network input: encoded views

`detection.encoding.encode_view` turns the stored arrays into the network's input, clipped to [0, 1]:
- **Transmission (3 channels):**
  - `A_high / 8` and `A_low / 8`;
  - a material proxy `(A_low / A_high − 1.0) / (1.6 − 1.0)`, set to 0 where `A_high ≤ 0.05` (too thin for a meaningful ratio).
- **Backscatter (1 channel):** intensity / 1.5.

| View | Encoded input | Encoder output |
|---|---|---|
| `transmission_top` | (3, 500, 1280) | (16, 125, 320) |
| `transmission_side` | (3, 676, 1280) | (16, 169, 320) |
| `backscatter_left`, `backscatter_right` | (1, 229, 640) | (16, 115, 320) |
| `backscatter_top` | (1, 240, 640) | (16, 120, 320) |

Encoded views and grids together come to about 30 MB per passage.

### 2.5 Training augmentation keeps the views consistent

`VolumeDataset` draws a new variant of every passage each epoch, seeded by (seed, epoch, passage).
- **Geometry:** the grid moves, not the images. It samples the vehicle at `R (s (q − c)) + c + t`, with:
  - yaw up to ±2°, pitch and roll up to ±1°;
  - scale ±3 %;
  - shift up to ±25 / 6 / 4 cm.

  The labels move by the inverse transform. The images are untouched, so the five views stay consistent with each other and with the labels.
- **Signal, per view:**
  - gain drift (2.5 %);
  - a low- against high-energy response change (1.5 %);
  - blur up to 0.7 px;
  - noise up to 0.03;
  - up to two dead rows.
- **Lane errors** (off by default): the lateral sensor's and the radar's errors in the projection, and lost read-outs.

## 3. Making a training sample: the simulation

`SampleSimulator.simulate` (`data/simulation.py`) builds one passage in six steps:

1. **Scene** (CPU): a vehicle from the converted crash-test models, people (Anny bodies carrying the ICRP reference anatomy), and contents (threats, lead shielding, clutter), as the scene settings say.
2. **Motion:** speed 5–12 km/h (nominal 8), a fluctuating throttle, a lateral offset (σ 8 cm, at most ±20 cm) and a 0.5 % radar bias.
3. **Every view on the GPU:**
   - one ray per detector row and acquired line, about 2.0 M rays at 8 km/h (table below);
   - each ray is traced exactly through the analytic solids and the mesh parts, giving its path length in each of 44 materials (`scanner/tracing.py`);
   - **transmission:** polychromatic Beer–Lambert over 39 energy bins of the 160 kVp spectrum, the dual-layer detector response, scatter, blur, quantum and electronic noise, gain, afterglow, ADC, and flat-field plus log;
   - **backscatter:** the single-scatter Compton integral along each pencil beam over 22 energy bins, then Poisson counts;
   - finally, resampling onto the output columns with the measured speed.
4. **Labels:** the objects' 3-D boxes from the scene; their 2-D boxes in each view from the exact chords of their rays.
5. **Stop cameras:** four rendered frames.
6. **Storage:** compressed arrays plus JSON.

| View | Rows | Lines at 8 km/h | Rays | Energy bins |
|---|---|---|---|---|
| `transmission_side` | 676 | 1298 (450 Hz) | 877,448 | 39 |
| `transmission_top` | 500 | 1298 (450 Hz) | 649,000 | 39 |
| `backscatter_left` | 229 | 636 (220 Hz) | 145,644 | 22 |
| `backscatter_right` | 229 | 636 (220 Hz) | 145,644 | 22 |
| `backscatter_top` | 240 | 636 (220 Hz) | 152,640 | 22 |
| **Total** | | | **1,970,376** | |

**Time to simulate a passage**, from the generation logs of `data/real_full`:

| Split | Passages | Wall time | Per passage | Middle 80 % |
|---|---|---|---|---|
| validation | 500 | 2 h 14 min | 16.1 s | 14–19 s |
| test | 500 | 2 h 16 min | 16.4 s | 14–19 s |
| train, in one process | 2000 | 24 h 33 min | 44 s | 19–57 s |

- **About 14–16 s per passage** on the laptop GPU, with all five views and the cameras.
- **Long runs slow down.** One process keeps every threat model it has drawn on the GPU, and after about 250 passages it outgrows the 6 GB card. Generating in chunks of 200 keeps the 16 s; the passages are identical either way. A 2000 / 500 / 500 dataset then takes about 12–13 hours.

**Each training epoch prepares every passage again:**

| Step | Device | Time per passage |
|---|---|---|
| Read from disk and decompress | CPU | 0.04 s |
| Augment, encode and project | CPU | 0.23 s, spread over 6 loader workers |
| Training step (forward and backward, bf16) | GPU | 0.10 s (0.21 s per batch of 2; 2.3 GB peak) |

By these short measurements the GPU alone would manage about 9–10 passages/s, and the six loader workers about 20/s. The earlier training runs sustained only about 2.2 passages/s. With the validation pass after every epoch, an epoch of 2000 passages took about 22 minutes, so 20 epochs took about 7.3 hours. The current model has not been trained yet, so its epoch time has not been measured.

## 4. A passage in real time

A live lane runs no simulation: the scanner delivers the lines. `PassageAssembler` turns them into the same sample format, and the detector reads it as above.

| Stage | Device | Time |
|---|---|---|
| **Scan:** the vehicle drives through the five beam planes, spread over 5 m of the lane | scanner | (6.4 m window + 5.0 m) / speed: 5.1 s at 8 km/h, 3.4 s at 12 km/h, 8.2 s at 5 km/h. The replayed test passages took 4.7–5.8 s at 6.9–8.7 km/h. |
| **Assembly:** calibration, speed integration, resampling onto the output columns, checks | CPU | 0.09 s |
| **Preparation:** encoding (0.02 s) and projecting the grid into the five views (0.12 s) | CPU | 0.15 s |
| **Network and decoding** | GPU | 0.035 s; 0.38 GB peak in bf16 |
| **Add-ons** (optional) | GPU and CPU | zero-shot identifier 0.03 s once warm (0.2 s for the first passage), occupancy fusion 0.004 s, simulated plate reader under 1 ms |

- **Decision time:** on its own, the detector decides about 0.3 s after the vehicle leaves the last beam plane (0.09 s of assembly and 0.18 s of detector).
- **In the live lane:** the detector takes 0.23–0.28 s, because the next passage is being assembled at the same time. In a replay of six test passages, delivered faster than a real lane, results came 0.6–0.7 s after each passage ended, queueing included. With every add-on, the four replayed passages took 1.2–1.8 s.
- **Pipelining:** the live inspector runs the analysis in a worker thread (`realtime/live.py`), so the next vehicle's scan never waits for it.
- **Main cost:** projecting the grid is the largest share of the computing; it runs on the CPU in NumPy.

## 5. The detection model

```mermaid
flowchart LR
    T["2 transmission views<br/>3 x H x W"] --> ET["transmission encoder<br/>2-D, shared, + view bias"]
    B["3 backscatter views<br/>1 x H x W"] --> EB["backscatter encoder<br/>2-D, shared, + view bias"]
    ET --> L["lifting<br/>grid_sample at every voxel<br/>5 x (16 + 1) = 85 channels"]
    EB --> L
    G["grids<br/>5 x 128 x 44 x 46 x 2"] --> L
    L --> F["fusion 3-D U-Net<br/>5 / 10 / 20 cm"]
    F --> H["head<br/>5 heat maps, 3 offsets, 3 log sizes"]
    H --> D["decoding<br/>peaks -> 3-D boxes and passage scores"]
```

`VolumeDetector` (`volumetric/model.py`) has **2,901,227 parameters**: 1.02 M in each encoder, 0.85 M in the fusion network and 7 k in the head. Every normalisation is group normalisation (8 groups), so training does not depend on the batch size. It runs in bf16 on the GPU.

### 5.1 View encoders (2-D)

There is one encoder per modality, shared by that modality's views. Each is a residual network down to 1/16 resolution with a top-down path:

| Stage | Layers | Resolution | Channels |
|---|---|---|---|
| Stem | 3 × 3 conv, stride 2 | 1/2 | 32 |
| 2 | stride-2 conv, 1 residual block | 1/4 | 64 |
| 3 | stride-2 conv, 1 residual block | 1/8 | 96 |
| 4 | stride-2 conv, 2 residual blocks | 1/16 | 128 |
| Top-down | 1 × 1 lateral convs to 16 channels; upsample and add from 1/16 down to the output level; a 3 × 3 smoothing conv | 1/4 (transmission), 1/2 (backscatter) | 16 |

- Both modalities come out at 2 cm per pixel along the vehicle:
  - transmission: 5 mm columns at stride 4;
  - backscatter: 10 mm columns at stride 2.
- A learned bias per view is added to the 16 output channels.

### 5.2 Lifting

Each voxel samples every view's features where it projects (section 2.3), giving (batch, 85, 128, 44, 46).

### 5.3 Fusion: 3-D U-Net

| Level | Layers | Voxel | Grid | Channels |
|---|---|---|---|---|
| Stem | 1 × 1 × 1 conv | 5 cm | 128 × 44 × 46 | 85 → 16 |
| 1 | 3 × 3 × 3 conv, stride 2, 1 residual block | 10 cm | 64 × 22 × 23 | 48 |
| 2 | 3 × 3 × 3 conv, stride 2, 2 residual blocks | 20 cm | 32 × 11 × 12 | 64 |
| Up 1 | trilinear upsampling of level 2, concatenated with level 1 (112), 3 × 3 × 3 conv | 10 cm | 64 × 22 × 23 | 48 |
| Up 0 | upsampling, concatenated with the stem (64), 3 × 3 × 3 conv | 5 cm | 128 × 44 × 46 | 16 |

- **Coarse levels:** residual blocks work only at 10 and 20 cm. They intersect the evidence of the views and add context.
- **Full resolution:** only the stem and the merge run there, because the 5 cm volume holds most of the memory and the time.

### 5.4 Head (CenterNet in 3-D)

- One shared 3 × 3 × 3 conv (16 channels) and ReLU, then a 1 × 1 × 1 conv to 11 channels per voxel:
  - **5 centre heat maps**, one per class: occupant, hidden person, weapon, explosive, heavy metal;
  - **3 centre offsets** within the voxel, in voxels;
  - **3 log sizes** of the box, in metres.
- The heat maps start at a centre probability of 0.01 (the bias of a focal-loss start).
- Outputs: `heatmap` (batch, 5, 128, 44, 46), `offset` (batch, 3, 128, 44, 46) and `size` (batch, 3, 128, 44, 46).

### 5.5 Training objective (`volumetric/objective.py`)

- **Targets:** each labelled object is a Gaussian bump on its class's heat map, equal to 1 at its centre voxel. Its spread is a sixth of the object's size per axis, at least 0.8 voxel, so a person and a pistol each get a peak of their own scale.
- **Loss:**
  - the CenterNet focal loss on the heat maps (α 2, β 4), normalised by the number of objects;
  - plus the L1 loss of the centre offset (weight 1) and of the log size (weight 0.2), at the centre voxels.
- **Optimiser:** AdamW (learning rate 1e-3, weight decay 0.05), 5 % warm-up then cosine decay, gradient clipping at 5, bf16 autocast.
- **Batches:** batch 2 with 8 accumulation steps (an effective batch of 16), 20 epochs.

### 5.6 Decoding and the decision (`decode`, `VolumeScanDetector.detect`)

1. **Peaks:** a sigmoid gives probabilities, and a 3 × 3 × 3 max-pool keeps the local maxima. The best 60 with a score of at least 0.02 remain.
2. **Boxes:** each peak's centre is `(voxel index + 0.5 + offset) × 5 cm + grid minimum`, and its size is `exp(log size)`. Both are in the vehicle frame.
3. **Passage scores:** a class's score is the highest probability anywhere in the grid. A threat class is flagged when its score is above the threshold the evaluation report gives at a 5 % false-alarm rate. Detections above their class's threshold are listed.
4. **Display:** `project_detections` projects each 3-D box's eight corners into every view, as 2-D boxes for plotting.

## 6. Where in the code

| What | Code |
|---|---|
| Portal geometry, views and image convention | `scanner/portal.py`, `scanner/geometry.py` |
| Ray tracing and the view physics | `scanner/tracing.py`, `scanner/transmission.py`, `scanner/backscatter.py`, `scanner/motion.py` |
| Simulating a passage | `data/simulation.py`, `data/generation.py` |
| Assembling a live passage | `realtime/acquisition.py`, `realtime/live.py` |
| View encoding | `detection/encoding.py` |
| Voxel grid and projection | `volumetric/geometry.py` |
| Training items and augmentation | `volumetric/dataset.py` |
| Network | `volumetric/model.py` |
| Targets, loss and decoding | `volumetric/objective.py` |
| Inference and thresholds | `volumetric/inference.py` |
| The detector's input in 3-D, and the viewer's card for it | `volumetric/input_volume.py`, `viewer/browse.py`, `viewer/static/app.js` |
