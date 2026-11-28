# Software design

How the code is organised: the components and their main classes, how data flows between them, the shared data
types every component agrees on, and the entry points. The [README](../README.md) is the user guide;
[reference.md](reference.md) explains the physics and the methods.

Two rules shape the design:
- **The detector reads the scan alone.** Nothing at inspection time knows the vehicle's make or model. The
  vehicle library's 3-D models build the training scenes (cabins, seats, hiding places) and nothing else.
- **Everything around the detector is an optional add-on:** the plate reader, the vehicle identifier and the
  occupancy fusion with the stop cameras. A lane runs with any of them, or none.

## 1. Components and data flow

```mermaid
flowchart LR
    subgraph offline["Offline: data and model"]
        settings["scene settings file<br/>scene.settings"] --> randomizer["SceneRandomizer<br/>scene.randomizer"]
        assets["real vehicles, bodies, threat models<br/>scene.assets, importers"] --> randomizer
        randomizer -- Scene --> simulator["SampleSimulator<br/>data.simulation"]
        simulator -- "Scene to X-ray" --> portal["Portal<br/>scanner"]
        simulator -- "Scene to frames" --> rig["CameraRig<br/>cameras.camera"]
        simulator -- ScanSample --> store[("SampleStore<br/>data.storage")]
        store --> dataset["VolumeDataset<br/>volumetric.dataset"]
        dataset --> trainer["VolumeTrainer<br/>volumetric.training"]
        trainer -- best.pt --> evaluation["predict, evaluate,<br/>describe_report<br/>volumetric.evaluation"]
        evaluation -- "test_report.json<br/>(operating thresholds)" --> detector
        trainer -- best.pt --> detector
    end

    subgraph lane["Online: the lane"]
        feed["LaneFeed<br/>realtime.feeds"] -- LaneEvent --> assembler["PassageAssembler<br/>realtime.acquisition"]
        assembler -- ScanSample --> inspector["LiveInspector<br/>realtime.live"]
        inspector --> pipeline["InspectionPipeline<br/>system.pipeline"]
        pipeline --> detector["VolumeScanDetector<br/>volumetric.inference"]
        subgraph addons["optional add-ons"]
            plate["PlateReader<br/>cameras.plate_reading"]
            mmr["VehicleIdentifier<br/>cameras.vehicle_identification"]
            fusion["OccupancyFusion + PersonDetector<br/>volumetric.occupancy"]
        end
        pipeline --> addons
        pipeline -- InspectionResult --> records[("InspectionDatabase<br/>system.database")]
        inspector -- LiveResult --> officer["decision:<br/>SECONDARY / REFER / clear"]
    end

    store -. "ReplayLaneFeed" .-> feed
    simulator -. "SimulatedLaneFeed" .-> feed
```

| Package | Responsibility | Main classes and functions |
|---|---|---|
| `physics` | Materials, attenuation coefficients, tube spectra, dose | `Material`, `MaterialSpec`, `material_attenuation_table`, `effective_dose_usv` |
| `geometry` | Analytic and triangle-mesh solids, GPU ray queries | `TriangleMesh`, `MeshSolid`, `device_mesh` |
| `importers` | Converting downloaded models | `import_vehicle`, `import_threat`, `rig_anatomy`, `read_meshes` (FBX) |
| `scene` | What a vehicle contains | `SceneRandomizer`, `RandomizationConfig`, `load_scene_settings`, `AssetLibrary`, `Scene`, `SceneObject`, `NORMALLY_EMPTY` |
| `scanner` | The portal's physics | `PortalSpec`, `Portal.scan`, `output_grid`, `TransmissionSimulator`, `BackscatterSimulator`, `VehicleMotion` |
| `cameras` | Stop cameras and the add-ons' networks | `CameraRig`, `CameraCapture`, `PlateReader`, `VehicleIdentifier` (`ZeroShotVehicleIdentifier`, `ImageVehicleIdentifier`, `SimulatedVehicleIdentifier`), `vehicle_label`, `PersonDetector`, `HeadRays` |
| `data` | Passages: simulation, storage, plots, summaries | `ScanSample`, `SampleSimulator`, `generate_dataset`, `SampleStore`, `StoredSamples`, `plot_sample`, `describe_dataset` |
| `detection` | The detector's view encoding; material separability | `encode_view`, `EncodingSpec`, `signatures`, `compare` |
| `volumetric` | The 3-D detector and the occupancy fusion | `VolumeDataset`, `VolumeDetector`, `VolumeTrainer`, `decode`, `evaluate`, `VolumeScanDetector`, `project_detections`, `OccupancyFusion`, `roof_height_m` |
| `system` | The lane decision and its record | `InspectionPipeline`, `InspectionResult`, `AlarmReason`, `InspectionDatabase` |
| `realtime` | Live input | `LaneFeed`, `LaneEvent`, `PassageAssembler`, `LaneCalibration`, `LiveInspector`, `Lane` |
| `viewer` | Local web viewer | `serve`, `DataRoot`, `SplitIndex` |

Dependencies point one way:
`physics` → `geometry` → `scene` → `scanner` → `cameras` → `data` → `detection` → `volumetric` → `system` →
`realtime`, with the command line (`cli.py`) on top.

`importers` sits beside `scene`. It writes the asset formats the scene reads, using the scene's labels, and the
anatomy reuses one of its helpers (`bone_lengths`). The `viewer` reads stored data only.

## 2. The shared data types

Every component reads and writes these types; there is one representation of each.

```mermaid
classDiagram
    class ScanSample {
        metadata: SampleMetadata
        views: dict~ScanView, ViewImage~
        objects: list~ObjectAnnotation~
        cameras: CameraCapture
    }
    class SampleMetadata {
        sample_id, split, seed
        vehicle_model_id: ground truth (simulation)
        vehicle_type, vehicle_length_m
        speed_kmh, measured_lateral_offset_m
    }
    class ViewImage {
        view: ScanView
        data: float32 (channels, rows, columns)
        column_origin_m, column_pitch_m
    }
    class ObjectAnnotation {
        label: DetectionClass
        kind: ObjectKind
        zone: ZoneKind
        center_m, size_m: vehicle frame
        boxes: dict~ScanView, BoxAnnotation~
    }
    class CameraCapture {
        frames: dict~CameraPosition, CameraFrame~
        measured_pose: StopPose
        vehicle_length_m
    }
    class Detections {
        centers_m, sizes_m, scores
        labels: DetectionClass values
        class_scores: dict~DetectionClass, float~
    }
    class PassageDetections {
        detections: list~Detection3D~
        class_scores, thresholds
        decoded: Detections
        flagged() list~DetectionClass~
    }
    class Detection3D {
        label: DetectionClass
        score, center_m, size_m
    }
    class VehicleIdentification {
        label: make, model, year
        confidence
        candidates: ranked (label, score)
    }
    class InspectionResult {
        detections: PassageDetections
        view_boxes: dict~ScanView, ViewBoxes~
        roof_height_m
        occupancy: OccupancyFusionReport (add-on)
        plate: PlateReading (add-on)
        identification: VehicleIdentification (add-on)
        alarm: AlarmReason
    }
    class LiveResult {
        sample: ScanSample
        inspection: InspectionResult
        alarm: AlarmReason
        decision() SECONDARY / REFER / clear
    }
    ScanSample *-- SampleMetadata
    ScanSample *-- ViewImage
    ScanSample *-- ObjectAnnotation
    ScanSample *-- CameraCapture
    PassageDetections *-- Detection3D
    PassageDetections *-- Detections
    InspectionResult *-- PassageDetections
    InspectionResult *-- VehicleIdentification
    LiveResult *-- ScanSample
    LiveResult *-- InspectionResult
```

**Conventions** that all components follow:

| Quantity | Representation |
|---|---|
| Vehicle frame | Metres. x along the vehicle from the rear bumper (the front bumper is at x = length), y to the vehicle's left, z up from the ground. Labels, 3-D detections and the occupancy fusion all use it. |
| Lane frame | x along the lane from the first beam plane (`PortalSpec.lane_positions`), y to the left of the lane centre line. |
| Scan image | `ViewImage.data`, float32 (channels, rows, columns). Transmission has two channels: low- and high-energy attenuation A = −ln(I/I₀). Backscatter has one: counts relative to a thick water target. Columns run rear to front on the view's fixed output grid (`output_grid`); rows follow the detector path. |
| Detector input | The scan alone: three channels per transmission view (both energies and a material proxy) and one per backscatter view (`detection.encoding`). |
| Boxes in a view | `ViewBoxes` = (boxes (N, 4) in pixel-edge coordinates x0, y0, x1, y1; labels as `DetectionClass` values; scores). Ground truth (`ScanSample.targets`) and projected detections (`project_detections`) use it. |
| Vehicle model | Only the simulation knows it: `SampleMetadata.vehicle_model_id` is ground truth, empty for a live passage, and nothing at inspection time reads it. The vehicle identifier add-on names vehicles with recognition labels (`vehicle_label`; look-alikes share one): `VehicleIdentification(label, confidence, candidates)`. |
| Classes | `DetectionClass` everywhere: annotations, training targets, decoded detections, reports, alarms. Only `volumetric.objective` maps classes to heat-map channels (`CHANNEL_OF`). |
| Operating point | A class is flagged when its passage score is above the threshold the evaluation report gives for a false-alarm rate. `evaluate` measures with this rule, and `PassageDetections.flagged` applies it. |
| Decisions | `AlarmReason` flags. Security alarms (`THREAT`, `HIDDEN_PERSON`, `HEAVY_METAL`, `OCCUPANCY`) send the vehicle to secondary inspection; the referral `UNREAD_PLATE` (only with the plate reader add-on) goes to the officer. |
| Time | Seconds on the lane controller's clock (live events), or seconds of wall time (timings). |
| Storage | One `.npz` (uint16 images) plus one `.json` (metadata, annotations) per passage. The inspection database stores the same arrays compressed, plus the plate, the recognised vehicle and the JSON summary of the result. |

## 3. The detector and its training

```mermaid
classDiagram
    class VolumeDataset {
        source: SampleSource
        portal: PortalSpec
        volume: VolumeSpec
        augmentation: VolumeAugmentation
        __getitem__(i) VolumeItem
    }
    class VolumeDetector {
        config: VolumeModelConfig
        forward(images, grids) heatmap, offset, size
    }
    class VolumeTrainer {
        config: VolumeTrainingConfig
        train(resume) history
    }
    class VolumeScanDetector {
        model: VolumeDetector
        thresholds: dict~DetectionClass, float~
        from_weights(weights, report, false_alarm_rate)
        detect(sample) PassageDetections
        view_boxes(sample, result) dict~ScanView, ViewBoxes~
    }
    class GroundTruthDetector {
        detect(sample) PassageDetections
    }
    class PassageDetector {
        <<protocol>>
        detect(sample) PassageDetections
    }
    class OccupancyFusion {
        fuse(detections, camera_detections, capture, roof_height_m) OccupancyFusionReport
    }
    VolumeTrainer --> VolumeDataset
    VolumeTrainer --> VolumeDetector
    VolumeScanDetector --> VolumeDetector
    VolumeScanDetector ..|> PassageDetector
    GroundTruthDetector ..|> PassageDetector
```

- **One passage:** `VolumeDataset([sample])[0]` encodes the five views (`detection.encoding.encode_view`) and projects every voxel into every view.
- **Network:** `VolumeDetector` lifts the views into the voxel grid, fuses them in 3-D and predicts heat maps, offsets and sizes.
- **Decoding:** `decode` turns the outputs into `Detections` in the vehicle frame.
- **Thresholding:** `VolumeScanDetector.detect` applies the report's thresholds and returns `PassageDetections`.
- **Training** uses the same dataset class, with augmentation, so training and inference prepare a passage identically. `VolumeTrainingConfig.initial_weights` starts from trained weights (fine-tuning).
- **Augmentation** (`VolumeAugmentation`, drawn from seed, epoch and passage) has three groups:
  - geometry, applied to all views and the labels together;
  - signal, per view;
  - lane errors: lateral sensor and speed errors in the projection, and lost read-outs. These come from their own random stream.
- **The occupancy fusion** takes the window line from the scan: `roof_height_m` reads the roof from the side view, and the window line is a fixed share of it.

## 4. One live passage

```mermaid
sequenceDiagram
    participant Feed as LaneFeed
    participant Asm as PassageAssembler
    participant Live as LiveInspector (worker thread)
    participant Pipe as InspectionPipeline
    participant Det as VolumeScanDetector
    participant DB as InspectionDatabase

    Feed->>Asm: PassageStarted, CamerasCaptured, LateralMeasured
    loop while the vehicle drives through
        Feed->>Asm: LinesAcquired (each view), SpeedMeasured, BumperCrossed
    end
    Feed->>Asm: PassageEnded
    Asm->>Asm: calibrate, integrate speed, resample onto output_grid, check against PortalSpec
    Asm->>Live: submit(ScanSample)
    Live->>Pipe: inspect(sample)
    Pipe->>Det: detect(sample)
    Det-->>Pipe: PassageDetections
    Pipe->>Pipe: project_detections, roof height
    Pipe->>Pipe: add-ons: occupancy fusion, plate reader, vehicle identifier
    Pipe->>Pipe: alarms
    Pipe->>DB: store inputs + result (with plate and vehicle)
    Pipe-->>Live: InspectionResult
    Live-->>Feed: LiveResult (via Lane.run, in order)
```

## 5. Entry points

| Task | Command | Python |
|---|---|---|
| Choose scene contents | `settings`, `catalog` | `load_scene_settings`, `scene_settings`, `RandomizationConfig` |
| Generate passages | `generate` | `generate_dataset(SimulationConfig(...), root, n_samples)` |
| Look at passages | `info`, `render`, `view` | `SampleStore.read`, `describe_sample`, `describe_dataset`, `plot_sample`, `plot_cameras` |
| Train | `train-volume [--augment NAME=VALUE ...] [--init WEIGHTS]` | `VolumeTrainer(VolumeDataset(StoredSamples(...), augmentation=VolumeAugmentation(...)), ...).train()` |
| Evaluate | `evaluate-volume`, `report` | `predict`, `evaluate`, `evaluate_occupancy`, `describe_report` |
| Choose and compare vehicle identifiers | `train-identifier`, `evaluate-identifier`, `live --identifier` | `make_identifier(IdentifierKind, rng, options)`, `train_image_identifier`, `evaluate_identifier` |
| Recognise the vehicle model | `demos/demo_vehicle_identification.py` | `VehicleIdentifier.identify(capture)` → `VehicleIdentification`; `classifier_input`, `letterboxed_input` |
| Detect in one passage | — | `VolumeScanDetector.from_weights(...).detect(sample)` |
| Inspect a passage (whole lane) | `live [--plate-reader KIND] [--identifier KIND] [--person-detector KIND]` | `InspectionPipeline(detector, plate_reader=..., identifier=..., person_detector=..., rig=...).inspect(sample)` |
| Run a live lane | `live` | `Lane(feed, LiveInspector.create(...)).run()` |
| Query records | `records` | `InspectionDatabase.find_by_plate`, `.passages`, `.load_sample` |
| Material signatures | `separability` | `signatures`, `compare` |
| Portal specification | `spec` | `portal_report(PortalSpec())` |
