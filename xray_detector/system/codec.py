"""Lossless compression of the recorded input data (scan views, camera frames, JSON records).

Two filters prepare integer images for the entropy coder: byte shuffle groups the high bytes of all pixels
(nearly constant) apart from the low bytes, and delta replaces pixels by differences to their neighbour along
the row (good for smooth camera frames; for scans the doubled noise outweighs the gain). Each blob is
self-describing (header with dtype, shape, filters, quantum and compressor), so records stay readable when the
codec settings change.

Measured on a full-size passage (5 scan views, 4 camera frames, 7.5 MB raw): 1.8x lossless with zlib (npz:
1.5x). The low bits of a transmission view are detector noise, which no lossless coder can shrink. `quantum`
> 1 stores integer arrays in steps of `quantum` units (maximum error quantum / 2) for archiving: quantum 5
(4.8e-4 in attenuation, a fraction of the quantum noise) gives 2.1x on transmission views.

    blob = MAGIC | uint32 header length | JSON header | compressed payload
"""

import json
import lzma
import struct
import zlib
from dataclasses import dataclass
from enum import Enum, Flag, auto
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

MAGIC: Final = b"XRA1"
HEADER_LENGTH: Final = struct.Struct("<I")


class Filter(Flag):
    NONE = 0
    DELTA = auto()
    """Differences along the last axis (integer arrays only: exact with wrap-around arithmetic)."""
    SHUFFLE = auto()
    """Bytes regrouped by significance (multi-byte types only)."""


class Compressor(Enum):
    ZLIB = "zlib"
    """Fast (about 100 MB/s); the default for recording at the lane."""
    LZMA = "lzma"
    """About 20 % smaller and 10x slower: for archiving."""


@dataclass(frozen=True, slots=True)
class ArrayCodec:
    filters: Filter = Filter.DELTA | Filter.SHUFFLE
    compressor: Compressor = Compressor.ZLIB
    level: int = 6
    """Compression level (zlib 1..9, lzma preset 0..9)."""
    quantum: int = 1
    """Storage step of integer arrays in array units (1 = lossless)."""

    def encode(self, array: NDArray, filters: Filter | None = None) -> bytes:
        """Compress an array; `filters` overrides the codec's filters (e.g. Filter.NONE for text)."""
        array = np.ascontiguousarray(array)
        applied = self._applicable(array, self.filters if filters is None else filters)
        quantum = self.quantum if array.dtype.kind in "ui" and applied != Filter.NONE else 1
        payload = _shuffled(_delta(_quantized(array, quantum), applied), applied)
        header = json.dumps(
            {
                "dtype": array.dtype.str,
                "shape": list(array.shape),
                "filters": applied.value,
                "quantum": quantum,
                "compressor": self.compressor.value,
            }
        ).encode()
        return MAGIC + HEADER_LENGTH.pack(len(header)) + header + self._compress(payload)

    @staticmethod
    def decode(blob: bytes) -> NDArray:
        header, payload = _split(blob)
        dtype, shape, filters = np.dtype(header["dtype"]), tuple(header["shape"]), Filter(header["filters"])
        data = _decompress(payload, Compressor(header["compressor"]))
        values = _unshuffled(data, dtype=dtype, filters=filters).reshape(shape)
        values = np.cumsum(values, axis=-1, dtype=dtype) if Filter.DELTA in filters else values
        quantum = header.get("quantum", 1)
        return (
            values if quantum == 1 else (values.astype(np.int64) * quantum).clip(0, np.iinfo(dtype).max).astype(dtype)
        )

    def encode_json(self, value: Any) -> bytes:
        return self.encode(np.frombuffer(json.dumps(value).encode(), dtype=np.uint8), Filter.NONE)

    @staticmethod
    def decode_json(blob: bytes) -> Any:
        return json.loads(ArrayCodec.decode(blob).tobytes().decode())

    @staticmethod
    def _applicable(array: NDArray, filters: Filter) -> Filter:
        if array.dtype.kind not in "ui" or array.ndim == 0:
            filters &= ~Filter.DELTA

        if array.dtype.itemsize == 1:
            filters &= ~Filter.SHUFFLE

        return filters

    def _compress(self, payload: bytes) -> bytes:
        if self.compressor == Compressor.LZMA:
            return lzma.compress(payload, preset=self.level)

        return zlib.compress(payload, self.level)


def _quantized(array: NDArray, quantum: int) -> NDArray:
    if quantum == 1:
        return array

    return np.rint(array / quantum).astype(array.dtype)


def _delta(array: NDArray, filters: Filter) -> NDArray:
    if Filter.DELTA not in filters:
        return array

    return np.diff(array, axis=-1, prepend=np.zeros(array.shape[:-1] + (1,), dtype=array.dtype)).astype(array.dtype)


def _shuffled(array: NDArray, filters: Filter) -> bytes:
    if Filter.SHUFFLE not in filters:
        return array.tobytes()

    return np.ascontiguousarray(array.view(np.uint8).reshape(-1, array.dtype.itemsize).T).tobytes()


def _unshuffled(data: bytes, dtype: np.dtype, filters: Filter) -> NDArray:
    raw = np.frombuffer(data, dtype=np.uint8)

    if Filter.SHUFFLE not in filters:
        return raw.view(dtype).copy()

    return np.ascontiguousarray(raw.reshape(dtype.itemsize, -1).T).view(dtype).ravel()


def _split(blob: bytes) -> tuple[dict[str, Any], bytes]:
    if blob[: len(MAGIC)] != MAGIC:
        raise ValueError("not an encoded array")

    start = len(MAGIC) + HEADER_LENGTH.size
    (length,) = HEADER_LENGTH.unpack(blob[len(MAGIC) : start])
    return json.loads(blob[start : start + length]), blob[start + length :]


def _decompress(payload: bytes, compressor: Compressor) -> bytes:
    return lzma.decompress(payload) if compressor == Compressor.LZMA else zlib.decompress(payload)
