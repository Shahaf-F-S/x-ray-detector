"""Live inspection: passages analysed as they are captured, in a worker thread, so capture never waits for the
network.

    inspector = LiveInspector.create(weights="runs/volume/best.pt", report="runs/volume/test_report.json")
    lane = Lane(feed, inspector)                       # feed: any LaneFeed (a real controller, or a simulation)

    for result in lane.run():                          # one result per passage, as soon as it is analysed
        print(result.summary())

Per passage the inspector runs the lane pipeline (`system.pipeline`): the 3-D detector at its report's operating
point and, as optional add-ons, the plate reader, the vehicle identifier and the occupancy fusion of the 3-D
persons with the stop cameras, and the inspection record. It can keep every passage as a dataset sample
(`capture`), to review, label and train on later.
"""

import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Final

import torch

from xray_detector.cameras.camera import CameraRig
from xray_detector.cameras.person_detection import PersonDetector
from xray_detector.cameras.plate_reading import PlateReader
from xray_detector.cameras.vehicle_identification import ZeroShotVehicleIdentifier
from xray_detector.data.sample import LIVE_SPLIT, ScanSample
from xray_detector.data.storage import SampleStore
from xray_detector.realtime.acquisition import PassageAssembler
from xray_detector.realtime.feeds import LaneFeed
from xray_detector.scanner.portal import PortalSpec
from xray_detector.system.alarms import REFERRALS, SECURITY_ALARMS, AlarmReason
from xray_detector.system.database import InspectionDatabase
from xray_detector.system.pipeline import InspectionPipeline, InspectionResult
from xray_detector.volumetric.inference import DEFAULT_FALSE_ALARM_RATE, PassageDetections, VolumeScanDetector

QUEUE_SIZE: Final = 8
"""Passages waiting for analysis before `submit` blocks (back-pressure instead of dropping a passage)."""
SECONDARY: Final = "SECONDARY"
REFER: Final = "REFER"
CLEAR: Final = "clear"
LIVE_MANIFEST: Final = {"split": LIVE_SPLIT, "first_id": None, "count": None, "cameras": True}
_STOP: Final = object()
"""Tells the worker thread to finish."""


@dataclass(frozen=True)
class LiveResult:
    """The analysis of one live passage."""

    sample: ScanSample
    inspection: InspectionResult | None
    """The lane pipeline's result: detections and the add-ons' findings (None when the analysis failed)."""
    alarm: AlarmReason
    latency_s: float
    """From the passage's submission to its result (queueing included)."""
    error: str | None = None
    """Why the analysis failed; such a passage is referred to the officer."""

    @property
    def decision(self) -> str:
        """SECONDARY (security alarm: secondary inspection), REFER (the officer decides) or clear."""

        if self.alarm & SECURITY_ALARMS:
            return SECONDARY

        if self.error or self.alarm & REFERRALS:
            return REFER

        return CLEAR

    @property
    def detections(self) -> PassageDetections | None:
        """What the 3-D detector found (None when the analysis failed)."""
        return self.inspection.detections if self.inspection is not None else None

    def summary(self) -> str:
        md = self.sample.metadata
        reasons = ",".join(r.name for r in self.alarm) or "-"
        lines = [
            f"passage {md.sample_id:>5}  {self.decision:<9} {reasons:<40} {md.vehicle_length_m:.2f} m at "
            f"{md.speed_kmh:.1f} km/h  ({self.latency_s * 1000:.0f} ms)"
        ]

        if self.error:
            lines.append(f"  analysis failed: {self.error}")

        if self.inspection is not None:
            r = self.inspection

            if r.plate is not None:
                lines.append(f"  plate {r.plate.text or '?'} ({r.plate.confidence:.2f})")

            if r.identification is not None:
                lines.append(f"  vehicle {r.vehicle or '?'} ({r.identification.confidence:.2f})")

            if r.occupancy is not None:
                unseen = sum(p.unseen for p in r.occupancy.persons)
                lines.append(
                    f"  occupancy: {len(r.occupancy.persons)} persons in the scan, {len(r.occupancy.heads)} heads "
                    f"seen, {unseen} unseen"
                )

        if self.detections is not None:
            lines += ["  " + line for line in self.detections.summary().splitlines()]

        return "\n".join(lines)


class LiveInspector:
    """Analyses passages: synchronously with `inspect`, or in a worker thread with `submit` and `results`."""

    def __init__(
        self,
        pipeline: InspectionPipeline,
        capture: str | Path | None = None,
        on_result: Callable[[LiveResult], None] | None = None,
        queue_size: int = QUEUE_SIZE,
    ) -> None:
        """`pipeline`: the lane analysis (the 3-D detector and its add-ons). `capture` keeps every passage in that
        dataset folder. `on_result` is called in the worker thread for every result."""
        self.pipeline, self.on_result = pipeline, on_result
        self.store = SampleStore(capture) if capture else None
        self._inbox: queue.Queue = queue.Queue(maxsize=queue_size)
        self._outbox: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._owned: list = []
        """Resources the inspector opened itself (closed with it)."""

        if self.store is not None:
            self.store.write_manifest(LIVE_MANIFEST)

    @classmethod
    def create(
        cls,
        weights: str | Path | None = None,
        report: str | Path | None = None,
        false_alarm_rate: float = DEFAULT_FALSE_ALARM_RATE,
        plate_reader: PlateReader | None = None,
        identifier: ZeroShotVehicleIdentifier | None = None,
        person_detector: PersonDetector | None = None,
        database: str | Path | None = None,
        capture: str | Path | None = None,
        device: torch.device | str | None = None,
        portal: PortalSpec | None = None,
        on_result: Callable[[LiveResult], None] | None = None,
    ) -> LiveInspector:
        """The usual setup: the trained 3-D detector (`weights`, operated at the thresholds of its evaluation
        `report` for `false_alarm_rate`) with the add-ons given: a plate reader, the zero-shot vehicle identifier
        (its make and model go into the record), a camera person detector (the occupancy fusion), and the inspection
        `database`."""
        portal = portal or PortalSpec()
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        detector = VolumeScanDetector.from_weights(
            weights, report=report, false_alarm_rate=false_alarm_rate, device=device, portal=portal
        )
        records = InspectionDatabase(database, worker_thread=True) if database else None
        pipeline = InspectionPipeline(
            detector,
            plate_reader=plate_reader,
            identifier=identifier,
            person_detector=person_detector,
            rig=CameraRig(device=device) if person_detector is not None else None,
            portal=portal,
            database=records,
        )
        inspector = cls(pipeline, capture=capture, on_result=on_result)
        inspector._owned = [records] if records is not None else []
        return inspector

    def inspect(self, sample: ScanSample) -> LiveResult:
        """Analyse one passage now, in this thread."""
        return self._analyse(sample, submitted=perf_counter())

    def start(self) -> None:
        """Start the worker thread (once)."""

        if self._worker is None:
            self._worker = threading.Thread(target=self._work, name="live-inspector", daemon=True)
            self._worker.start()

    def submit(self, sample: ScanSample) -> None:
        """Queue a passage for the worker (blocks while QUEUE_SIZE passages wait)."""
        self.start()
        self._inbox.put((sample, perf_counter()))

    def results(self) -> Iterator[LiveResult]:
        """The results ready now, without waiting."""

        while True:
            try:
                yield self._outbox.get_nowait()

            except queue.Empty:
                return

    def close(self) -> list[LiveResult]:
        """Finish the queued passages, stop the worker and close what the inspector opened; the results not yet
        taken."""

        if self._worker is not None:
            self._inbox.put(_STOP)
            self._worker.join()
            self._worker = None

        for resource in self._owned:
            resource.close()

        self._owned = []
        return list(self.results())

    def __enter__(self) -> LiveInspector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _work(self) -> None:
        while True:
            item = self._inbox.get()

            if item is _STOP:
                return

            sample, submitted = item
            result = self._analyse(sample, submitted=submitted)
            self._outbox.put(result)

            if self.on_result is not None:
                self.on_result(result)

    def _analyse(self, sample: ScanSample, submitted: float) -> LiveResult:
        inspection, alarm, error = None, AlarmReason.NONE, None

        try:
            if self.store is not None:
                self.store.write(sample)

            inspection = self.pipeline.inspect(sample)
            alarm = inspection.alarm

        except Exception as failure:  # A passage that cannot be analysed is referred, and the lane goes on.
            error = f"{type(failure).__name__}: {failure}"

        return LiveResult(
            sample,
            inspection=inspection,
            alarm=alarm,
            latency_s=perf_counter() - submitted,
            error=error,
        )


class Lane:
    """A live lane: a feed's events are assembled into passages, which the inspector analyses as they complete."""

    def __init__(self, feed: LaneFeed, inspector: LiveInspector, assembler: PassageAssembler | None = None) -> None:
        self.feed, self.inspector = feed, inspector
        self.assembler = assembler or PassageAssembler()

    def run(self) -> Iterator[LiveResult]:
        """Results as passages are analysed; when the feed ends, the remaining ones. Stopping early (break)
        finishes the queued passages and closes the inspector."""
        self.inspector.start()
        finished = False

        try:
            for event in self.feed.events():
                sample = self.assembler.handle(event)

                if sample is not None:
                    self.inspector.submit(sample)

                yield from self.inspector.results()

            finished = True

        finally:
            remaining = self.inspector.close()

        if finished:
            yield from remaining
