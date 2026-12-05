# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "zstandard>=0.22",
#   "lz4>=4.3",
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "pandas>=2.2,<3",
# ]
# ///
# SPDX-License-Identifier: MIT
"""Pure-Python reader for R ``qs`` (v2/v3) files and Seurat v4/v5 objects.

Implements the ``qs`` binary framing (Zstd block, Zstd stream, LZ4/LZ4HC block,
and uncompressed) with BLOSC byte-unshuffling and streaming deserialization so
multi-gigabyte Seurat objects can be read with bounded RAM and zero R runtime.

High-level entry points:
    * :func:`read_qs` — deserialize an arbitrary ``qs`` file to Python/NumPy
      objects (:class:`RObject` wrappers preserve R attributes/S4 slots).
    * :func:`read_seurat_qs` — extract a structured :class:`SeuratData` bundle
      (``meta_data``, ``counts``, ``data``, ``features``, ``cells``,
      ``reductions``, ``assay_names``, ``active_assay``) with optional layer
      filtering (e.g., ``load_counts=True, load_data=False``) to minimize peak
      memory on multi-GB files.
    * :func:`inspect_seurat_qs` — fast metadata/reductions/layer inventory
      without loading sparse count/data matrices into memory.
"""

from __future__ import annotations

import dataclasses
import io
import json
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

import lz4.block
import numpy as np
import pandas as pd
import scipy.sparse as sp
import zstandard as zstd

# ---------------------------------------------------------------------------
# Constants (qs format v2 / v3)
# ---------------------------------------------------------------------------

_MAGIC = b"\x0b\x0e\x0a\x0c"
_BLOCKSIZE = 524_288
_MIN_SHUFFLE_BYTES = 4
_NA_STRING_LEN = 0xFFFFFFFF
_R_NA_INT = -2147483648

# Compression algorithm codes (upper nibble of reserve_bits[2])
_ALG_ZSTD = 0
_ALG_LZ4 = 1
_ALG_LZ4HC = 2
_ALG_ZSTD_STREAM = 3
_ALG_UNCOMPRESSED = 4

# Primary header opcodes
_NULL_HDR = 0x00
_LIST_8, _LIST_16, _LIST_32, _LIST_64 = 0x01, 0x02, 0x03, 0x04
_NUM_8, _NUM_16, _NUM_32, _NUM_64 = 0x05, 0x06, 0x07, 0x08
_INT_8, _INT_16, _INT_32, _INT_64 = 0x09, 0x0A, 0x0B, 0x0C
_LGL_8, _LGL_16, _LGL_32, _LGL_64 = 0x0D, 0x0E, 0x0F, 0x10
_CHR_8, _CHR_16, _CHR_32, _CHR_64 = 0x11, 0x12, 0x13, 0x14
_CPLX_32, _CPLX_64 = 0x15, 0x16
_RAW_32, _RAW_64 = 0x17, 0x18
_NSTYPE_32, _NSTYPE_64 = 0x19, 0x1A
_EXT_HDR = 0x1C
_SYM_HDR = 0x1D
_ATTR_8, _ATTR_32 = 0x1E, 0x1F

# 5-bit packed header upper masks (bits 7..5)
_LIST_5 = 0x20
_NUM_5 = 0x40
_INT_5 = 0x60
_LGL_5 = 0x80
_CHR_5 = 0xA0
_ATTR_5 = 0xE0

# Extension sub-opcodes (following 0x1C)
_EXT_S4 = 0x01
_EXT_S4FLAG = 0x02
_EXT_PAIRLIST = 0x03
_EXT_LANG = 0x04
_EXT_CLOS = 0x05
_EXT_PROM = 0x06
_EXT_DOT = 0x07
_EXT_UNLOCKED_ENV = 0x08
_EXT_LOCKED_ENV = 0x09
_EXT_REFERENCE = 0x10
_EXT_PAIRLIST_WF = 0x11
_EXT_LANG_WF = 0x12
_EXT_CLOS_WF = 0x13
_EXT_PROM_WF = 0x14
_EXT_DOT_WF = 0x15

# String header constants
_STR_5_BIT = 0x20
_STR_8 = 0x01
_STR_16 = 0x02
_STR_32 = 0x03
_STR_NA = 0x0F

# Internal object type tags
_T_NUMERIC = 0
_T_INTEGER = 1
_T_LOGICAL = 2
_T_CHARACTER = 3
_T_NIL = 4
_T_LIST = 5
_T_COMPLEX = 6
_T_RAW = 7
_T_PAIRLIST = 8
_T_LANG = 9
_T_CLOS = 10
_T_PROM = 11
_T_DOT = 12
_T_SYM = 13
_T_PAIRLIST_WF = 14
_T_LANG_WF = 15
_T_CLOS_WF = 16
_T_PROM_WF = 17
_T_DOT_WF = 18
_T_S4 = 19
_T_S4FLAG = 20
_T_LOCKED_ENV = 21
_T_UNLOCKED_ENV = 22
_T_REFERENCE = 23
_T_ATTRIBUTE = 24
_T_RSERIALIZED = 25


# ---------------------------------------------------------------------------
# Lightweight R object representations
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RObject:
    """Generic container for an R object with optional attributes / S4 slots."""

    rtype: str
    value: Any
    attrs: dict[str, Any] = dataclasses.field(default_factory=dict)
    is_s4: bool = False

    def attr(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)

    @property
    def rclass(self) -> list[str]:
        cls = self.attrs.get("class")
        if cls is None:
            return []
        if isinstance(cls, RObject):
            cls = cls.value
        if isinstance(cls, (list, tuple)):
            return [str(x) for x in cls]
        if isinstance(cls, np.ndarray):
            return [str(x) for x in cls.tolist()]
        return [str(cls)]

    def as_named_dict(self) -> dict[str, Any]:
        """For an R named list, map ``names`` attribute entries to list items."""
        if not isinstance(self.value, list):
            raise TypeError(f"Expected list value, got {type(self.value)}")
        names = _unwrap_str_list(self.attrs.get("names"))
        if names is None:
            return {str(i): v for i, v in enumerate(self.value)}
        return dict(zip(names, self.value))


@dataclasses.dataclass
class RSymbol:
    name: str


@dataclasses.dataclass
class RSerialized:
    raw: bytes


@dataclasses.dataclass
class QsHeader:
    format_version: int
    check_hash: bool
    compress_algorithm: int
    lgl_shuffle: bool
    int_shuffle: bool
    real_shuffle: bool
    cplx_shuffle: bool
    endian: int
    clength: int


# ---------------------------------------------------------------------------
# Streaming block/stream byte reader
# ---------------------------------------------------------------------------


class _QsByteStream:
    """Bounded-memory byte stream over a ``qs`` compressed file."""

    def __init__(self, fp: BinaryIO, hdr: QsHeader) -> None:
        self._fp = fp
        self.hdr = hdr
        self._buf = b""
        self._pos = 0
        self._blocks_read = 0
        self._zstd_dctx = zstd.ZstdDecompressor()
        self._stream_reader: Any = None
        if hdr.compress_algorithm == _ALG_ZSTD_STREAM:
            self._stream_reader = self._zstd_dctx.stream_reader(
                fp, read_size=_BLOCKSIZE, closefd=False
            )

    def _refill_one_block(self) -> None:
        alg = self.hdr.compress_algorithm
        if alg == _ALG_ZSTD_STREAM:
            chunk = self._stream_reader.read(_BLOCKSIZE)
            if not chunk:
                raise EOFError("Unexpected EOF in zstd_stream qs file")
            self._buf = self._buf[self._pos :] + chunk
            self._pos = 0
            return
        if alg == _ALG_UNCOMPRESSED:
            chunk = self._fp.read(_BLOCKSIZE)
            if not chunk:
                raise EOFError("Unexpected EOF in uncompressed qs file")
            self._buf = self._buf[self._pos :] + chunk
            self._pos = 0
            return
        # Block-framed formats: zstd (0), lz4 (1), lz4hc (2)
        size_bytes = self._fp.read(4)
        if len(size_bytes) < 4:
            raise EOFError(
                f"Unexpected EOF reading block {self._blocks_read} size"
            )
        (csize,) = struct.unpack("<I", size_bytes)
        comp = self._fp.read(csize)
        if len(comp) < csize:
            raise EOFError(
                f"Unexpected EOF reading block {self._blocks_read} payload"
            )
        if alg == _ALG_ZSTD:
            raw = self._zstd_dctx.decompress(comp, max_output_size=_BLOCKSIZE)
        elif alg in (_ALG_LZ4, _ALG_LZ4HC):
            raw = lz4.block.decompress(comp, uncompressed_size=_BLOCKSIZE)
        else:
            raise ValueError(f"Unsupported qs compression algorithm: {alg}")
        self._blocks_read += 1
        if self._pos < len(self._buf):
            self._buf = self._buf[self._pos :] + raw
        else:
            self._buf = raw
        self._pos = 0

    def ensure(self, n: int) -> None:
        while len(self._buf) - self._pos < n:
            self._refill_one_block()

    def read_u8(self) -> int:
        if self._pos >= len(self._buf):
            self._refill_one_block()
        b = self._buf[self._pos]
        self._pos += 1
        return b

    def read_bytes(self, n: int) -> bytes:
        if n == 0:
            return b""
        avail = len(self._buf) - self._pos
        if n <= avail:
            out = self._buf[self._pos : self._pos + n]
            self._pos += n
            return out
        chunks = []
        if avail > 0:
            chunks.append(self._buf[self._pos :])
            self._pos = len(self._buf)
        remaining = n - avail
        while remaining > 0:
            self._refill_one_block()
            avail = len(self._buf) - self._pos
            take = min(remaining, avail)
            chunks.append(self._buf[self._pos : self._pos + take])
            self._pos += take
            remaining -= take
        return b"".join(chunks)

    def read_into(self, dst: bytearray | memoryview, n: int) -> None:
        """Read ``n`` bytes directly into a preallocated buffer (zero-copy friendly)."""
        if n == 0:
            return
        mv = memoryview(dst)
        written = 0
        avail = len(self._buf) - self._pos
        if avail > 0:
            take = min(n, avail)
            mv[0:take] = self._buf[self._pos : self._pos + take]
            self._pos += take
            written = take
        while written < n:
            self._refill_one_block()
            avail = len(self._buf) - self._pos
            take = min(n - written, avail)
            mv[written : written + take] = self._buf[
                self._pos : self._pos + take
            ]
            self._pos += take
            written += take

    def skip_bytes(self, n: int) -> None:
        """Discard ``n`` decompressed bytes without accumulating memory."""
        if n == 0:
            return
        avail = len(self._buf) - self._pos
        if n <= avail:
            self._pos += n
            return
        remaining = n - avail
        self._pos = len(self._buf)
        while remaining > 0:
            self._refill_one_block()
            avail = len(self._buf) - self._pos
            take = min(remaining, avail)
            self._pos += take
            remaining -= take


# ---------------------------------------------------------------------------
# Core qs parser
# ---------------------------------------------------------------------------


def _blosc_unshuffle(buf: bytes | bytearray, elem_size: int) -> bytes:
    n_bytes = len(buf)
    if n_bytes < _MIN_SHUFFLE_BYTES:
        return bytes(buf)
    n_elem = n_bytes // elem_size
    arr = np.frombuffer(buf, dtype=np.uint8, count=n_elem * elem_size)
    out = np.ascontiguousarray(arr.reshape(elem_size, n_elem).T)
    rem = n_bytes - n_elem * elem_size
    if rem == 0:
        return out.tobytes()
    return out.tobytes() + bytes(buf[n_elem * elem_size :])


def _unshuffle_to_array(
    buf: bytes | bytearray,
    elem_size: int,
    dtype: np.dtype,
    shuffled: bool,
) -> np.ndarray:
    n_bytes = len(buf)
    if n_bytes == 0:
        return np.empty(0, dtype=dtype)
    if shuffled and n_bytes >= _MIN_SHUFFLE_BYTES:
        n_elem = n_bytes // elem_size
        arr = np.frombuffer(buf, dtype=np.uint8, count=n_elem * elem_size)
        # Transpose byte planes (elem_size, n_elem) -> (n_elem, elem_size)
        out = np.empty((n_elem, elem_size), dtype=np.uint8)
        out[...] = arr.reshape(elem_size, n_elem).T
        return out.view(dtype).reshape(-1)
    return np.frombuffer(buf, dtype=dtype).copy()


def _parse_header(fp: BinaryIO) -> QsHeader:
    magic = fp.read(4)
    if magic != _MAGIC:
        raise ValueError(f"Not a qs file (bad magic: {magic!r})")
    _empty = fp.read(4)
    reserve = fp.read(4)
    if len(reserve) < 4:
        raise EOFError("Truncated qs header")
    fmt_ver = reserve[0]
    check_hash = bool(reserve[1])
    compress_alg = reserve[2] >> 4
    lgl_shuf = bool(reserve[2] & 0x01)
    int_shuf = bool(reserve[2] & 0x02)
    real_shuf = bool(reserve[2] & 0x04)
    cplx_shuf = bool(reserve[2] & 0x08)
    endian = reserve[3]
    if endian != 0:
        raise NotImplementedError("Big-endian qs files are not supported")
    clen_bytes = fp.read(8)
    if len(clen_bytes) < 8:
        raise EOFError("Truncated qs header clength")
    (clength,) = struct.unpack("<Q", clen_bytes)
    return QsHeader(
        format_version=fmt_ver,
        check_hash=check_hash,
        compress_algorithm=compress_alg,
        lgl_shuffle=lgl_shuf,
        int_shuffle=int_shuf,
        real_shuffle=real_shuf,
        cplx_shuffle=cplx_shuf,
        endian=endian,
        clength=clength,
    )


class _QsDeserializer:
    """Recursive deserializer with optional attribute-path skipping."""

    def __init__(
        self,
        stream: _QsByteStream,
        skip_attrs: set[str] | None = None,
    ) -> None:
        self.s = stream
        self.hdr = stream.hdr
        self.env_refs: dict[int, Any] = {}
        self.skip_attrs: set[str] = skip_attrs or set()

    def _read_u16(self) -> int:
        return struct.unpack("<H", self.s.read_bytes(2))[0]

    def _read_u32(self) -> int:
        return struct.unpack("<I", self.s.read_bytes(4))[0]

    def _read_u64(self) -> int:
        return struct.unpack("<Q", self.s.read_bytes(8))[0]

    def _read_obj_header(self) -> tuple[int, int]:
        hd = self.s.read_u8()
        if hd == _EXT_HDR:
            sub = self.s.read_u8()
            if sub == _EXT_S4FLAG:
                return _T_S4FLAG, 0
            if sub == _EXT_S4:
                return _T_S4, 0
            if sub == _EXT_PAIRLIST:
                return _T_PAIRLIST, self._read_u32()
            if sub == _EXT_CLOS:
                return _T_CLOS, 0
            if sub == _EXT_LANG:
                return _T_LANG, 0
            if sub == _EXT_PROM:
                return _T_PROM, 0
            if sub == _EXT_DOT:
                return _T_DOT, 0
            if sub == _EXT_PAIRLIST_WF:
                return _T_PAIRLIST_WF, self._read_u32()
            if sub == _EXT_CLOS_WF:
                return _T_CLOS_WF, self._read_u32()
            if sub == _EXT_LANG_WF:
                return _T_LANG_WF, self._read_u32()
            if sub == _EXT_PROM_WF:
                return _T_PROM_WF, self._read_u32()
            if sub == _EXT_DOT_WF:
                return _T_DOT_WF, self._read_u32()
            if sub == _EXT_UNLOCKED_ENV:
                return _T_UNLOCKED_ENV, self._read_u32()
            if sub == _EXT_LOCKED_ENV:
                return _T_LOCKED_ENV, self._read_u32()
            if sub == _EXT_REFERENCE:
                return _T_REFERENCE, self._read_u32()
            raise ValueError(f"Unknown qs extension sub-header: 0x{sub:02x}")

        if hd == _NULL_HDR:
            return _T_NIL, 0
        if hd == _SYM_HDR:
            return _T_SYM, 0
        if hd == _NUM_8:
            return _T_NUMERIC, self.s.read_u8()
        if hd == _NUM_16:
            return _T_NUMERIC, self._read_u16()
        if hd == _NUM_32:
            return _T_NUMERIC, self._read_u32()
        if hd == _NUM_64:
            return _T_NUMERIC, self._read_u64()
        if hd == _LIST_8:
            return _T_LIST, self.s.read_u8()
        if hd == _LIST_16:
            return _T_LIST, self._read_u16()
        if hd == _LIST_32:
            return _T_LIST, self._read_u32()
        if hd == _LIST_64:
            return _T_LIST, self._read_u64()
        if hd == _INT_8:
            return _T_INTEGER, self.s.read_u8()
        if hd == _INT_16:
            return _T_INTEGER, self._read_u16()
        if hd == _INT_32:
            return _T_INTEGER, self._read_u32()
        if hd == _INT_64:
            return _T_INTEGER, self._read_u64()
        if hd == _LGL_8:
            return _T_LOGICAL, self.s.read_u8()
        if hd == _LGL_16:
            return _T_LOGICAL, self._read_u16()
        if hd == _LGL_32:
            return _T_LOGICAL, self._read_u32()
        if hd == _LGL_64:
            return _T_LOGICAL, self._read_u64()
        if hd == _RAW_32:
            return _T_RAW, self._read_u32()
        if hd == _RAW_64:
            return _T_RAW, self._read_u64()
        if hd == _CHR_8:
            return _T_CHARACTER, self.s.read_u8()
        if hd == _CHR_16:
            return _T_CHARACTER, self._read_u16()
        if hd == _CHR_32:
            return _T_CHARACTER, self._read_u32()
        if hd == _CHR_64:
            return _T_CHARACTER, self._read_u64()
        if hd == _CPLX_32:
            return _T_COMPLEX, self._read_u32()
        if hd == _CPLX_64:
            return _T_COMPLEX, self._read_u64()
        if hd == _ATTR_8:
            return _T_ATTRIBUTE, self.s.read_u8()
        if hd == _ATTR_32:
            return _T_ATTRIBUTE, self._read_u32()
        if hd == _NSTYPE_32:
            return _T_RSERIALIZED, self._read_u32()
        if hd == _NSTYPE_64:
            return _T_RSERIALIZED, self._read_u64()

        h5 = hd & 0xE0
        n5 = hd & 0x1F
        if h5 == _NUM_5:
            return _T_NUMERIC, n5
        if h5 == _LIST_5:
            return _T_LIST, n5
        if h5 == _INT_5:
            return _T_INTEGER, n5
        if h5 == _LGL_5:
            return _T_LOGICAL, n5
        if h5 == _CHR_5:
            return _T_CHARACTER, n5
        if h5 == _ATTR_5:
            return _T_ATTRIBUTE, n5
        raise ValueError(f"Unknown qs object header byte: 0x{hd:02x}")

    def _read_string_header(self) -> tuple[int, int]:
        hd = self.s.read_u8()
        enc = hd & 0xC0
        if (hd & _STR_5_BIT) == _STR_5_BIT:
            return hd & 0x1F, enc
        lo = hd & 0x1F
        if lo == _STR_8:
            return self.s.read_u8(), enc
        if lo == _STR_16:
            return self._read_u16(), enc
        if lo == _STR_32:
            return self._read_u32(), enc
        if lo == _STR_NA:
            return _NA_STRING_LEN, enc
        raise ValueError(f"Unknown qs string header byte: 0x{hd:02x}")

    def _read_string(self, skip: bool = False) -> str | None:
        slen, enc = self._read_string_header()
        if slen == _NA_STRING_LEN:
            return None
        if slen == 0:
            return ""
        if skip:
            self.s.skip_bytes(slen)
            return None
        raw = self.s.read_bytes(slen)
        if enc == 0x80:  # CE_LATIN1
            return raw.decode("latin-1")
        return raw.decode("utf-8", errors="replace")

    def read_object(self, skip: bool = False) -> Any:
        otype, n = self._read_obj_header()
        is_s4 = False
        n_attrs = 0
        if otype == _T_S4FLAG:
            is_s4 = True
            otype, n = self._read_obj_header()
        if otype == _T_ATTRIBUTE:
            n_attrs = n
            otype, n = self._read_obj_header()

        val: Any = None
        rtype = "NIL"

        if otype == _T_REFERENCE:
            return self.env_refs.get(n)
        elif otype == _T_NIL:
            return None
        elif otype == _T_S4:
            rtype = "S4"
            val = None
        elif otype == _T_LIST:
            rtype = "LIST"
            if skip:
                for _ in range(n):
                    self.read_object(skip=True)
            else:
                val = [self.read_object(skip=False) for _ in range(n)]
        elif otype == _T_NUMERIC:
            rtype = "NUMERIC"
            nbytes = n * 8
            if skip:
                self.s.skip_bytes(nbytes)
            else:
                buf = bytearray(nbytes)
                self.s.read_into(buf, nbytes)
                val = _unshuffle_to_array(
                    buf, 8, np.dtype("<f8"), self.hdr.real_shuffle
                )
        elif otype == _T_INTEGER:
            rtype = "INTEGER"
            nbytes = n * 4
            if skip:
                self.s.skip_bytes(nbytes)
            else:
                buf = bytearray(nbytes)
                self.s.read_into(buf, nbytes)
                val = _unshuffle_to_array(
                    buf, 4, np.dtype("<i4"), self.hdr.int_shuffle
                )
        elif otype == _T_LOGICAL:
            rtype = "LOGICAL"
            nbytes = n * 4
            if skip:
                self.s.skip_bytes(nbytes)
            else:
                buf = bytearray(nbytes)
                self.s.read_into(buf, nbytes)
                val = _unshuffle_to_array(
                    buf, 4, np.dtype("<i4"), self.hdr.lgl_shuffle
                )
        elif otype == _T_COMPLEX:
            rtype = "COMPLEX"
            nbytes = n * 16
            if skip:
                self.s.skip_bytes(nbytes)
            else:
                buf = bytearray(nbytes)
                self.s.read_into(buf, nbytes)
                # qs shuffles complex with bytesoftype=8 (doubles)
                raw = _unshuffle_to_array(
                    buf, 8, np.dtype("<f8"), self.hdr.cplx_shuffle
                )
                val = raw.view(np.dtype("<c16"))
        elif otype == _T_RAW:
            rtype = "RAW"
            if skip:
                self.s.skip_bytes(n)
            else:
                val = self.s.read_bytes(n)
        elif otype == _T_CHARACTER:
            rtype = "CHARACTER"
            if skip:
                for _ in range(n):
                    self._read_string(skip=True)
            else:
                val = [self._read_string(skip=False) for _ in range(n)]
        elif otype == _T_SYM:
            rtype = "SYM"
            name = self._read_string(skip=skip)
            val = RSymbol(name or "")
        elif otype == _T_PAIRLIST:
            rtype = "PAIRLIST"
            items = []
            for _ in range(n):
                tag = self._read_string(skip=skip)
                car = self.read_object(skip=skip)
                if not skip:
                    items.append((tag, car))
            val = items
        elif otype == _T_PAIRLIST_WF:
            rtype = "PAIRLIST"
            items = []
            for _ in range(n):
                _flags = self._read_u32()
                tag = self._read_string(skip=skip)
                car = self.read_object(skip=skip)
                if not skip:
                    items.append((tag, car))
            val = items
        elif otype in (
            _T_LANG,
            _T_CLOS,
            _T_PROM,
            _T_DOT,
            _T_LANG_WF,
            _T_CLOS_WF,
            _T_PROM_WF,
            _T_DOT_WF,
        ):
            rtype = "LANG"
            tag = self.read_object(skip=skip)
            car = self.read_object(skip=skip)
            cdr = self.read_object(skip=skip)
            if not skip:
                val = (tag, car, cdr)
        elif otype in (_T_UNLOCKED_ENV, _T_LOCKED_ENV):
            rtype = "ENV"
            env_obj = RObject(rtype="ENV", value={})
            self.env_refs[n] = env_obj
            enclos = self.read_object(skip=skip)
            frame = self.read_object(skip=skip)
            hashtab = self.read_object(skip=skip)
            if not skip:
                env_obj.value = {
                    "enclos": enclos,
                    "frame": frame,
                    "hashtab": hashtab,
                }
            val = env_obj.value
        elif otype == _T_RSERIALIZED:
            # R-serialized objects encode their own attributes inside the blob
            if skip:
                self.s.skip_bytes(n)
                return None
            return RSerialized(raw=self.s.read_bytes(n))
        else:
            raise ValueError(f"Unhandled qs internal type: {otype}")

        attrs: dict[str, Any] = {}
        if n_attrs > 0:
            for _ in range(n_attrs):
                aname = self._read_string(skip=False) or ""
                child_skip = skip or (aname in self.skip_attrs)
                aval = self.read_object(skip=child_skip)
                if not skip and not child_skip:
                    attrs[aname] = aval

        if skip:
            return None
        if n_attrs == 0 and not is_s4 and otype != _T_S4:
            if otype == _T_LOGICAL:
                if not np.any(val == _R_NA_INT):
                    return val.astype(bool)
                return RObject(rtype="LOGICAL", value=val, attrs={}, is_s4=False)
            # Return bare arrays/lists/values when there are no R attributes
            return val
        return RObject(rtype=rtype, value=val, attrs=attrs, is_s4=is_s4)


def read_qs(
    path: str | Path,
    skip_attrs: set[str] | None = None,
) -> Any:
    """Deserialize an R ``qs`` (v2/v3) file into Python/NumPy objects."""
    with open(path, "rb") as fp:
        hdr = _parse_header(fp)
        stream = _QsByteStream(fp, hdr)
        deser = _QsDeserializer(stream, skip_attrs=skip_attrs)
        return deser.read_object(skip=False)


# ---------------------------------------------------------------------------
# R / Seurat v4 & v5 conversion helpers
# ---------------------------------------------------------------------------


def _unwrap_str_list(obj: Any) -> list[str | None] | None:
    if obj is None:
        return None
    if isinstance(obj, RObject):
        obj = obj.value
    if isinstance(obj, list):
        return obj
    return None


def _r_vector_to_series_values(obj: Any) -> Any:
    """Convert an R atomic vector or factor (possibly wrapped in RObject) to Python/NumPy."""
    if obj is None:
        return None
    attrs: dict[str, Any] = {}
    val = obj
    rclass: list[str] = []
    if isinstance(obj, RObject):
        attrs = obj.attrs
        val = obj.value
        rclass = obj.rclass
    if "factor" in rclass:
        levels = _unwrap_str_list(attrs.get("levels")) or []
        codes = np.asarray(val, dtype=np.int32)
        # R factors are 1-based; NA_integer_ (-2147483648) -> -1 in pandas Categorical
        cat_codes = np.where((codes == _R_NA_INT) | (codes < 1), -1, codes - 1)
        return pd.Categorical.from_codes(
            cat_codes,
            categories=levels,
            ordered=("ordered" in rclass),
        )
    if isinstance(val, np.ndarray):
        if val.dtype == np.int32:
            if isinstance(obj, RObject) and obj.rtype == "LOGICAL":
                # Logical stored as int32: 0=False, 1=True, _R_NA_INT=NA
                has_na = bool(np.any(val == _R_NA_INT))
                if not has_na:
                    return val.astype(bool)
                out = pd.array(
                    [None if x == _R_NA_INT else bool(x) for x in val],
                    dtype="boolean",
                )
                return out
            has_na = bool(np.any(val == _R_NA_INT))
            if has_na:
                return pd.array(
                    [pd.NA if x == _R_NA_INT else int(x) for x in val],
                    dtype="Int32",
                )
            return val
        return val
    return val


def r_dataframe_to_pandas(obj: RObject) -> pd.DataFrame:
    """Convert an R ``data.frame`` :class:`RObject` into a :class:`pandas.DataFrame`."""
    if not isinstance(obj, RObject) or "data.frame" not in obj.rclass:
        raise TypeError("Expected an R data.frame RObject")
    cols_dict = obj.as_named_dict()
    data: dict[str, Any] = {}
    n_rows: int | None = None
    for k, v in cols_dict.items():
        # Preserve LOGICAL vs INTEGER distinction even when unwrapped
        if isinstance(v, RObject):
            sval = _r_vector_to_series_values(v)
        else:
            sval = v
            if isinstance(sval, np.ndarray) and sval.dtype == np.int32:
                if np.any(sval == _R_NA_INT):
                    sval = pd.array(
                        [pd.NA if x == _R_NA_INT else int(x) for x in sval],
                        dtype="Int32",
                    )
        data[k] = sval
        if n_rows is None and sval is not None:
            n_rows = len(sval)

    rn = obj.attrs.get("row.names")
    index: Any = None
    if rn is not None:
        rn_val = rn.value if isinstance(rn, RObject) else rn
        if isinstance(rn_val, np.ndarray) and rn_val.dtype == np.int32:
            # Compact R row.names: c(NA_integer_, -n)
            if len(rn_val) == 2 and rn_val[0] == _R_NA_INT:
                index = pd.RangeIndex(abs(int(rn_val[1])))
            else:
                index = pd.Index(rn_val)
        elif isinstance(rn_val, list):
            index = pd.Index(rn_val)
    return pd.DataFrame(data, index=index)


def r_dgcmatrix_to_scipy(obj: RObject) -> tuple[sp.csc_matrix, list[str] | None, list[str] | None]:
    """Convert an R ``dgCMatrix`` S4 object to ``(scipy.sparse.csc_matrix, rownames, colnames)``."""
    if not isinstance(obj, RObject):
        raise TypeError("Expected RObject for dgCMatrix")
    attrs = obj.attrs
    i_arr = attrs["i"]
    p_arr = attrs["p"]
    x_arr = attrs["x"]
    dim_arr = attrs["Dim"]
    if isinstance(i_arr, RObject):
        i_arr = i_arr.value
    if isinstance(p_arr, RObject):
        p_arr = p_arr.value
    if isinstance(x_arr, RObject):
        x_arr = x_arr.value
    if isinstance(dim_arr, RObject):
        dim_arr = dim_arr.value
    nrows, ncols = int(dim_arr[0]), int(dim_arr[1])
    mat = sp.csc_matrix(
        (
            np.asarray(x_arr),
            np.asarray(i_arr, dtype=np.int32),
            np.asarray(p_arr, dtype=np.int32),
        ),
        shape=(nrows, ncols),
    )
    rownames = None
    colnames = None
    dimnames = attrs.get("Dimnames")
    if dimnames is not None:
        dn_val = dimnames.value if isinstance(dimnames, RObject) else dimnames
        if isinstance(dn_val, list) and len(dn_val) == 2:
            rownames = _unwrap_str_list(dn_val[0])
            colnames = _unwrap_str_list(dn_val[1])
    return mat, rownames, colnames


def r_matrix_to_numpy(obj: RObject) -> tuple[np.ndarray, list[str] | None, list[str] | None]:
    """Convert an R dense matrix (column-major) to ``(np.ndarray, rownames, colnames)``."""
    if not isinstance(obj, RObject):
        raise TypeError("Expected RObject for dense matrix")
    dim_arr = obj.attrs.get("dim")
    if isinstance(dim_arr, RObject):
        dim_arr = dim_arr.value
    nrows, ncols = int(dim_arr[0]), int(dim_arr[1])
    arr = np.asarray(obj.value).reshape((nrows, ncols), order="F")
    rownames = None
    colnames = None
    dimnames = obj.attrs.get("dimnames")
    if dimnames is not None:
        dn_val = dimnames.value if isinstance(dimnames, RObject) else dimnames
        if isinstance(dn_val, list) and len(dn_val) == 2:
            rownames = _unwrap_str_list(dn_val[0])
            colnames = _unwrap_str_list(dn_val[1])
    return arr, rownames, colnames


def _extract_logmap_names(logmap: Any) -> tuple[list[str], dict[str, np.ndarray]]:
    """Extract row names and per-layer boolean masks from a Seurat v5 ``LogMap``."""
    if logmap is None or not isinstance(logmap, RObject):
        return [], {}
    arr, rownames, colnames = r_matrix_to_numpy(logmap)
    rnames = [str(x) for x in (rownames or [])]
    cnames = [str(x) for x in (colnames or [])]
    masks: dict[str, np.ndarray] = {}
    for j, cname in enumerate(cnames):
        masks[cname] = arr[:, j].astype(bool)
    return rnames, masks


@dataclasses.dataclass
class SeuratData:
    """Structured Python representation of a Seurat v4/v5 object loaded from ``.qs``."""

    active_assay: str
    assay_names: list[str]
    meta_data: pd.DataFrame
    cells: list[str]
    features: list[str]
    layer_names: list[str]
    counts: sp.csc_matrix | None
    data: sp.csc_matrix | None
    layers: dict[str, sp.csc_matrix]
    reductions: dict[str, tuple[np.ndarray, list[str] | None, list[str] | None]]
    seurat_version: str


def read_seurat_qs(
    path: str | Path,
    assay: str | None = None,
    load_layers: set[str] | None = None,
    load_reductions: bool = True,
    skip_misc: bool = True,
) -> SeuratData:
    """Read a Seurat v4/v5 ``.qs`` file into :class:`SeuratData`.

    Parameters
    ----------
    path:
        Path to the ``.qs`` file.
    assay:
        Assay name to extract (defaults to ``@active.assay``).
    load_layers:
        Optional set of layer names to load (e.g., ``{"counts"}`` or ``set()``
        for metadata-only inspection). ``None`` loads ``counts`` and ``data``.
    load_reductions:
        If ``False``, skips ``@reductions`` entirely.
    skip_misc:
        If ``True`` (default), skips heavy non-essential Seurat slots
        (``graphs``, ``neighbors``, ``commands``, ``tools``, ``images``,
        ``misc``, ``scale.data``).
    """
    skip_attrs: set[str] = set()
    if skip_misc:
        skip_attrs.update(
            {"graphs", "neighbors", "commands", "tools", "images", "misc", "scale.data"}
        )
    if not load_reductions:
        skip_attrs.add("reductions")
    if load_layers is not None and len(load_layers) == 0:
        skip_attrs.add("layers")

    root = read_qs(path, skip_attrs=skip_attrs)
    if not isinstance(root, RObject) or "Seurat" not in root.rclass:
        raise ValueError(
            f"Expected Seurat object, got {type(root)} class={getattr(root, 'rclass', None)}"
        )

    # Active assay
    aa_raw = root.attr("active.assay")
    if isinstance(aa_raw, RObject):
        aa_raw = aa_raw.value
    active_assay = str(aa_raw[0]) if isinstance(aa_raw, list) and aa_raw else "RNA"

    # Version
    ver_raw = root.attr("version")
    ver_str = ""
    if isinstance(ver_raw, RObject) and isinstance(ver_raw.value, list) and ver_raw.value:
        v0 = ver_raw.value[0]
        if isinstance(v0, RObject):
            v0 = v0.value
        if isinstance(v0, np.ndarray):
            ver_str = ".".join(str(int(x)) for x in v0.tolist())

    # Metadata
    md_obj = root.attr("meta.data")
    meta_data = r_dataframe_to_pandas(md_obj)
    cells = [str(c) for c in meta_data.index.tolist()]

    # Assays
    assays_obj = root.attr("assays")
    assays_dict = assays_obj.as_named_dict() if isinstance(assays_obj, RObject) else {}
    assay_names = list(assays_dict.keys())
    target_assay = assay or active_assay
    if target_assay not in assays_dict:
        raise KeyError(f"Assay {target_assay!r} not in {assay_names}")
    aobj = assays_dict[target_assay]
    aclass = aobj.rclass if isinstance(aobj, RObject) else []

    wanted_layers = {"counts", "data"} if load_layers is None else set(load_layers)
    features: list[str] = []
    layer_names: list[str] = []
    layers_out: dict[str, sp.csc_matrix] = {}

    if "Assay5" in aclass:
        feat_names, feat_masks = _extract_logmap_names(aobj.attr("features"))
        cell_names, cell_masks = _extract_logmap_names(aobj.attr("cells"))
        features = feat_names
        if cell_names and not cells:
            cells = cell_names
        layers_raw = aobj.attr("layers")
        if isinstance(layers_raw, RObject):
            ldict = layers_raw.as_named_dict()
            layer_names = list(ldict.keys())
            for lname, lobj in ldict.items():
                if lname not in wanted_layers:
                    continue
                if isinstance(lobj, RObject) and "dgCMatrix" in lobj.rclass:
                    mat, _, _ = r_dgcmatrix_to_scipy(lobj)
                    layers_out[lname] = mat
        else:
            layer_names = list(feat_masks.keys())
    else:
        # Seurat v4 Assay
        for lname in ("counts", "data"):
            lobj = aobj.attr(lname)
            if isinstance(lobj, RObject) and "dgCMatrix" in lobj.rclass:
                layer_names.append(lname)
                if lname in wanted_layers:
                    mat, rn, cn = r_dgcmatrix_to_scipy(lobj)
                    layers_out[lname] = mat
                    if rn and not features:
                        features = [str(x) for x in rn]
                    if cn and not cells:
                        cells = [str(x) for x in cn]

    # Reductions
    reductions_out: dict[str, tuple[np.ndarray, list[str] | None, list[str] | None]] = {}
    if load_reductions:
        reds_obj = root.attr("reductions")
        if isinstance(reds_obj, RObject):
            for rname, robj in reds_obj.as_named_dict().items():
                if isinstance(robj, RObject):
                    emb = robj.attr("cell.embeddings")
                    if isinstance(emb, RObject):
                        reductions_out[rname] = r_matrix_to_numpy(emb)

    return SeuratData(
        active_assay=active_assay,
        assay_names=assay_names,
        meta_data=meta_data,
        cells=cells,
        features=features,
        layer_names=layer_names,
        counts=layers_out.get("counts"),
        data=layers_out.get("data"),
        layers=layers_out,
        reductions=reductions_out,
        seurat_version=ver_str,
    )


def inspect_seurat_qs(path: str | Path) -> dict[str, Any]:
    """Return a JSON-serializable summary of a Seurat ``.qs`` file without loading matrices."""
    sd = read_seurat_qs(path, load_layers=set(), load_reductions=True, skip_misc=True)
    return {
        "file": str(path),
        "seurat_version": sd.seurat_version,
        "active_assay": sd.active_assay,
        "assay_names": sd.assay_names,
        "n_cells": len(sd.cells),
        "n_features": len(sd.features),
        "layer_names": sd.layer_names,
        "meta_columns": list(sd.meta_data.columns),
        "meta_dtypes": {c: str(sd.meta_data[c].dtype) for c in sd.meta_data.columns},
        "reductions": {
            k: list(v[0].shape) for k, v in sd.reductions.items()
        },
    }


def _main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: _qs_reader.py [--full] <file.qs> [file2.qs ...]", file=sys.stderr)
        return 2
    full = False
    paths = []
    for arg in argv[1:]:
        if arg == "--full":
            full = True
        else:
            paths.append(arg)
    for p in paths:
        if full:
            sd = read_seurat_qs(p)
            info = {
                "file": p,
                "seurat_version": sd.seurat_version,
                "active_assay": sd.active_assay,
                "n_cells": len(sd.cells),
                "n_features": len(sd.features),
                "layer_names": sd.layer_names,
                "counts_shape": list(sd.counts.shape) if sd.counts is not None else None,
                "counts_nnz": int(sd.counts.nnz) if sd.counts is not None else None,
                "counts_sum": float(sd.counts.sum()) if sd.counts is not None else None,
                "data_shape": list(sd.data.shape) if sd.data is not None else None,
                "data_nnz": int(sd.data.nnz) if sd.data is not None else None,
                "meta_columns": list(sd.meta_data.columns),
                "reductions": {k: list(v[0].shape) for k, v in sd.reductions.items()},
            }
        else:
            info = inspect_seurat_qs(p)
        print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
