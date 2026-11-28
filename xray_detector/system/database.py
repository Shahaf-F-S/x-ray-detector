"""Inspection record: every passage with its complete input data, for later review and re-analysis.

SQLite database (one file per lane controller, WAL journal so the operator console can read while the lane
writes). A passage row holds the searchable facts (time, lane, plate, vehicle model, alarm flags) and a JSON
summary of the inspection result; the inputs are stored losslessly as compressed blobs next to it:

    passages(id, recorded_at, lane, plate, plate_key, plate_confidence, model_id, model_confidence,
             model_verified, alarm, evidence, summary)
    artifacts(passage_id, name, data, raw_bytes)     name: 'record' (JSON), 'view/<view>', 'camera/<position>'

Scan views are recorded in the dataset's uint16 encoding (attenuation step 1.9e-4, far below detector noise);
the codec itself is lossless. Records older than the retention period are removed by `purge_older_than`
(data protection: plates and images are personal data).
"""

import json
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from xray_detector.data.sample import ScanSample
from xray_detector.data.storage import sample_arrays, sample_from_record, sample_record, to_jsonable
from xray_detector.system.alarms import AlarmReason, Evidence
from xray_detector.system.codec import ArrayCodec, Filter

SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    lane TEXT NOT NULL,
    plate TEXT,
    plate_key TEXT,
    plate_confidence REAL NOT NULL,
    model_id TEXT,
    model_confidence REAL NOT NULL,
    model_verified INTEGER NOT NULL,
    alarm INTEGER NOT NULL,
    evidence INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_plate ON passages(plate_key);
CREATE INDEX IF NOT EXISTS passages_time ON passages(recorded_at);
CREATE TABLE IF NOT EXISTS artifacts (
    passage_id INTEGER NOT NULL REFERENCES passages(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    data BLOB NOT NULL,
    raw_bytes INTEGER NOT NULL,
    PRIMARY KEY (passage_id, name)
);
"""
RECORD_ARTIFACT: Final = "record"
RECORDED_COLUMNS: Final = (
    "recorded_at, lane, plate, plate_confidence, model_id, model_confidence, model_verified, alarm, evidence, summary"
)
ADDED_COLUMNS: Final = {"evidence": "INTEGER NOT NULL DEFAULT 0"}
"""Columns added after the first schema version (added to older database files when opened)."""
PASSAGE_COLUMNS: Final = "id, " + RECORDED_COLUMNS
DEFAULT_QUERY_LIMIT: Final = 100
SCAN_CODEC: Final = ArrayCodec(Filter.SHUFFLE)
"""Scan views: byte shuffle only (their pixel noise makes the delta filter counterproductive)."""
CAMERA_CODEC: Final = ArrayCodec(Filter.DELTA)
"""Camera frames (uint8): delta along rows."""


def plate_key(text: str | None) -> str | None:
    """Search key of a registration number: upper case letters and digits only."""
    return re.sub(r"[^A-Z0-9]", "", text.upper()) if text else None


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (ALPR misreads are substitutions, drops and insertions of single characters)."""
    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, start=1):
        current = [i]

        for j, char_b in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))

        previous = current

    return previous[-1]


@dataclass(frozen=True)
class PassageRecord:
    """What is recorded for one vehicle passage."""

    sample: ScanSample
    """All inputs: scan views, stop-line camera frames and acquisition metadata."""
    recorded_at: datetime
    lane: str
    plate: str | None
    plate_confidence: float
    model_id: str | None
    model_confidence: float
    model_verified: bool
    alarm: AlarmReason
    summary: dict[str, Any]
    """JSON-able inspection result (findings, occupancy, timings, software versions)."""
    evidence: Evidence = Evidence.NONE


@dataclass(frozen=True)
class PassageSummary:
    passage_id: int
    recorded_at: datetime
    lane: str
    plate: str | None
    plate_confidence: float
    model_id: str | None
    model_confidence: float
    model_verified: bool
    alarm: AlarmReason
    summary: dict[str, Any]
    evidence: Evidence = Evidence.NONE

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> PassageSummary:
        return cls(
            passage_id=row["id"],
            recorded_at=datetime.fromisoformat(row["recorded_at"]),
            lane=row["lane"],
            plate=row["plate"],
            plate_confidence=row["plate_confidence"],
            model_id=row["model_id"],
            model_confidence=row["model_confidence"],
            model_verified=bool(row["model_verified"]),
            alarm=AlarmReason(row["alarm"]),
            summary=json.loads(row["summary"]),
            evidence=Evidence(row["evidence"]),
        )


@dataclass(frozen=True)
class StorageStats:
    passages: int
    raw_bytes: int
    stored_bytes: int

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / max(self.stored_bytes, 1)


class InspectionDatabase:
    def __init__(
        self,
        path: str | Path,
        scan_codec: ArrayCodec = SCAN_CODEC,
        camera_codec: ArrayCodec = CAMERA_CODEC,
        worker_thread: bool = False,
    ) -> None:
        """`worker_thread`: the database is used by another thread than the one opening it (one thread at a
        time, as the live inspector's worker does)."""
        self.path, self.scan_codec, self.camera_codec = Path(path), scan_codec, camera_codec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, check_same_thread=not worker_thread)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.executescript(SCHEMA)
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        existing = {row["name"] for row in self.connection.execute("PRAGMA table_info(passages)")}

        for name, definition in ADDED_COLUMNS.items():
            if name not in existing:
                self.connection.execute(f"ALTER TABLE passages ADD COLUMN {name} {definition}")

    def __enter__(self) -> InspectionDatabase:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def store(self, record: PassageRecord) -> int:
        """Insert a passage with its inputs (one transaction); returns the passage id."""

        with self.connection:
            cursor = self.connection.execute(
                f"INSERT INTO passages ({RECORDED_COLUMNS}, plate_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _timestamp(record.recorded_at),
                    record.lane,
                    record.plate,
                    record.plate_confidence,
                    record.model_id,
                    record.model_confidence,
                    int(record.model_verified),
                    record.alarm.value,
                    record.evidence.value,
                    json.dumps(to_jsonable(record.summary)),
                    plate_key(record.plate),
                ),
            )
            passage_id = int(cursor.lastrowid)
            self.connection.executemany(
                "INSERT INTO artifacts VALUES (?, ?, ?, ?)", self._artifacts(passage_id, record.sample)
            )

        return passage_id

    def _artifacts(self, passage_id: int, sample: ScanSample) -> Iterator[tuple[int, str, bytes, int]]:
        record = to_jsonable(sample_record(sample))
        yield passage_id, RECORD_ARTIFACT, self.scan_codec.encode_json(record), len(json.dumps(record).encode())

        for name, array in sample_arrays(sample).items():
            codec = self.camera_codec if name.startswith("camera/") else self.scan_codec
            yield passage_id, name, codec.encode(array), array.nbytes

    def passage(self, passage_id: int) -> PassageSummary:
        row = self.connection.execute(f"SELECT {PASSAGE_COLUMNS} FROM passages WHERE id = ?", (passage_id,)).fetchone()

        if row is None:
            raise KeyError(passage_id)

        return PassageSummary.from_row(row)

    def load_sample(self, passage_id: int) -> ScanSample:
        """The recorded inputs of a passage, as a sample that the pipeline can analyse again."""
        rows = self.connection.execute("SELECT name, data FROM artifacts WHERE passage_id = ?", (passage_id,))
        blobs = {row["name"]: row["data"] for row in rows}

        if RECORD_ARTIFACT not in blobs:
            raise KeyError(passage_id)

        record = ArrayCodec.decode_json(blobs.pop(RECORD_ARTIFACT))
        return sample_from_record(record, {name: ArrayCodec.decode(blob) for name, blob in blobs.items()})

    def find_by_plate(self, plate: str, max_edits: int = 0) -> list[PassageSummary]:
        """Passages of a registration number, newest first; `max_edits` tolerates ALPR misreads."""
        key = plate_key(plate) or ""
        rows = self.connection.execute(
            f"SELECT {PASSAGE_COLUMNS}, plate_key FROM passages WHERE length(plate_key) BETWEEN ? AND ? "
            "ORDER BY recorded_at DESC",
            (len(key) - max_edits, len(key) + max_edits),
        )
        return [PassageSummary.from_row(row) for row in rows if edit_distance(row["plate_key"], key) <= max_edits]

    def passages(
        self,
        since: datetime | None = None,
        until: datetime | None = None,
        alarm: AlarmReason | None = None,
        evidence: Evidence | None = None,
        limit: int = DEFAULT_QUERY_LIMIT,
    ) -> list[PassageSummary]:
        """Passages in a time window, newest first; `alarm` / `evidence` keep passages with any of those flags."""
        flags = {column: flag.value for column, flag in (("alarm", alarm), ("evidence", evidence)) if flag is not None}
        conditions = "".join(f" AND ({column} & ?) != 0" for column in flags)
        rows = self.connection.execute(
            f"SELECT {PASSAGE_COLUMNS} FROM passages WHERE recorded_at >= ? AND recorded_at <= ?{conditions} "
            "ORDER BY recorded_at DESC LIMIT ?",
            (
                _timestamp(since or datetime.min.replace(tzinfo=UTC)),
                _timestamp(until or datetime.max.replace(tzinfo=UTC)),
                *flags.values(),
                limit,
            ),
        )
        return [PassageSummary.from_row(row) for row in rows]

    def purge_older_than(self, cutoff: datetime) -> int:
        """Delete passages recorded before `cutoff` with their inputs; returns the number deleted."""

        with self.connection:
            cursor = self.connection.execute("DELETE FROM passages WHERE recorded_at < ?", (_timestamp(cutoff),))

        return cursor.rowcount

    def storage(self) -> StorageStats:
        passages = self.connection.execute("SELECT count(*) FROM passages").fetchone()[0]
        raw, stored = self.connection.execute(
            "SELECT coalesce(sum(raw_bytes), 0), coalesce(sum(length(data)), 0) FROM artifacts"
        ).fetchone()
        return StorageStats(passages=int(passages), raw_bytes=int(raw), stored_bytes=int(stored))


def _timestamp(moment: datetime) -> str:
    """UTC ISO 8601 text (sorts chronologically); naive datetimes are taken as UTC."""
    moment = moment if moment.tzinfo else moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat(timespec="microseconds")
