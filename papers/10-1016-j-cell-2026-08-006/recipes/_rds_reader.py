"""Pure-Python streaming reader for Seurat v5 R serialization (.rds, RDX2/RDX3) files.

Extracts meta.data, dimensional reductions (e.g., UMAP), and Assay5 sparse
dgCMatrix layers (counts, data) directly from gzip/raw R XDR v2/v3 .rds files
without requiring R or loading unneeded reductions/layers into RAM.

Dependencies: numpy, scipy, pandas (standard scientific Python stack).
License: MIT
"""

from __future__ import annotations

import bz2
import gzip
import io
import lzma
import struct
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from scipy import sparse

# R SEXPTYPE constants (R internals / serialize.c)
NILSXP = 0
SYMSXP = 1
LISTSXP = 2
CLOSXP = 3
ENVSXP = 4
PROMSXP = 5
LANGSXP = 6
SPECIALSXP = 7
BUILTINSXP = 8
CHARSXP = 9
LGLSXP = 10
INTSXP = 13
REALSXP = 14
CPLXSXP = 15
STRSXP = 16
DOTSXP = 17
ANYSXP = 18
VECSXP = 19
EXPRSXP = 20
BCODESXP = 21
EXTPTRSXP = 22
WEAKREFSXP = 23
RAWSXP = 24
S4SXP = 25

# Special serialization tags
ALTREP_SXP = 238
ATTRLISTSXP = 239
ATTRLANGSXP = 240
BASEENV_SXP = 241
EMPTYENV_SXP = 242
BCREPREF = 243
BCREPDEF = 244
GENERICREFSXP = 245
CLASSREFSXP = 246
PERSISTSXP = 247
PACKAGESXP = 248
NAMESPACESXP = 249
BASENAMESPACE_SXP = 250
MISSINGARG_SXP = 251
UNBOUNDVALUE_SXP = 252
GLOBALENV_SXP = 253
NILVALUE_SXP = 254
REFSXP = 255

R_NA_INT = -2147483648
_SKIP_SENTINEL = object()
_DISCARD_CHUNK = 4 * 1024 * 1024


class _S4Object:
    __slots__ = ("attrs",)

    def __init__(self, attrs: dict[str, Any]):
        self.attrs = attrs

    def get(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)


class _RVector:
    __slots__ = ("value", "attrs")

    def __init__(self, value: Any, attrs: dict[str, Any]):
        self.value = value
        self.attrs = attrs


class _RList:
    __slots__ = ("items", "attrs")

    def __init__(self, items: list[Any], attrs: dict[str, Any]):
        self.items = items
        self.attrs = attrs

    def as_dict(self) -> dict[str, Any]:
        names = _unwrap(self.attrs.get("names"))
        if names is None:
            return {str(i): v for i, v in enumerate(self.items)}
        return {str(k): v for k, v in zip(names, self.items)}


def _unwrap(obj: Any) -> Any:
    if isinstance(obj, _RVector):
        return obj.value
    return obj


def _open_rds_stream(path: str | Path) -> io.BufferedReader:
    p = Path(path)
    with open(p, "rb") as probe:
        magic = probe.read(6)
    if magic[:2] == b"\x1f\x8b":
        raw = gzip.open(p, "rb")
    elif magic[:3] == b"BZh":
        raw = bz2.open(p, "rb")
    elif magic[:6] == b"\xfd7zXZ\x00":
        raw = lzma.open(p, "rb")
    else:
        raw = open(p, "rb")
    return io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)


class _RDXStreamReader:
    """Streaming XDR (big-endian) RDX2/RDX3 reader with selective slot skipping."""

    def __init__(
        self,
        stream: io.BufferedReader,
        *,
        keep_assays: set[str] | None = None,
        keep_layers: set[str] | None = None,
        keep_reductions: set[str] | None = None,
        load_meta: bool = True,
    ):
        self.stream = stream
        self.ref_table: list[Any] = []
        self.keep_assays = keep_assays
        self.keep_layers = keep_layers
        self.keep_reductions = keep_reductions
        self.load_meta = load_meta
        self._unpack_u32 = struct.Struct(">I").unpack
        self._unpack_i32 = struct.Struct(">i").unpack
        self._unpack_2u32 = struct.Struct(">II").unpack

    def _read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        buf = self.stream.read(n)
        if len(buf) != n:
            raise EOFError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
        return buf

    def _discard(self, n: int) -> None:
        rem = n
        while rem > 0:
            chunk = self.stream.read(min(rem, _DISCARD_CHUNK))
            if not chunk:
                raise EOFError(f"Unexpected EOF while discarding {n} bytes ({rem} remaining)")
            rem -= len(chunk)

    def _read_u32(self) -> int:
        return self._unpack_u32(self._read_exact(4))[0]

    def _read_i32(self) -> int:
        return self._unpack_i32(self._read_exact(4))[0]

    def _read_length(self) -> int:
        n = self._read_i32()
        if n == -1:
            hi, lo = self._unpack_2u32(self._read_exact(8))
            return (hi << 32) | lo
        return n

    def _read_array_f64(self, n: int, skip: bool) -> Any:
        nbytes = n * 8
        if skip:
            self._discard(nbytes)
            return _SKIP_SENTINEL
        buf = self._read_exact(nbytes)
        arr = np.frombuffer(buf, dtype=">f8").astype(np.float64, copy=True)
        return arr

    def _read_array_i32(self, n: int, skip: bool) -> Any:
        nbytes = n * 4
        if skip:
            self._discard(nbytes)
            return _SKIP_SENTINEL
        buf = self._read_exact(nbytes)
        arr = np.frombuffer(buf, dtype=">i4").astype(np.int32, copy=True)
        return arr

    def _read_header(self) -> tuple[int, str]:
        fmt = self._read_exact(2)
        if fmt != b"X\n":
            raise ValueError(f"Unsupported RDS format header {fmt!r}; expected XDR binary b'X\\n'.")
        version = self._read_u32()
        _writer_ver = self._read_u32()
        _min_reader_ver = self._read_u32()
        encoding = "UTF-8"
        if version >= 3:
            enc_len = self._read_u32()
            encoding = self._read_exact(enc_len).decode("ascii", errors="replace")
        return version, encoding

    def _read_charsxp(self, flags: int, skip: bool) -> str | None:
        n = self._read_i32()
        if n == -1:
            return None
        if skip:
            self._discard(n)
            return None
        raw = self._read_exact(n)
        return raw.decode("utf-8", errors="replace")

    def _read_attr_dict(self, skip: bool, path: tuple[str, ...]) -> dict[str, Any]:
        """Read an attribute pairlist into a dict while keeping ref_table synced."""
        attrs: dict[str, Any] = {}
        while True:
            flags = self._read_u32()
            stype = flags & 0xFF
            if stype in (NILVALUE_SXP, NILSXP):
                break
            if stype == REFSXP:
                # Attribute list reference (rare, resolve if needed)
                idx = flags >> 8
                if idx == 0:
                    idx = self._read_u32()
                break
            if stype not in (LISTSXP, ATTRLISTSXP):
                raise ValueError(f"Expected LISTSXP in attributes, got {stype} at {path}")
            has_attr = bool((flags >> 9) & 1)
            has_tag = bool((flags >> 10) & 1)
            if has_attr:
                self._read_attr_dict(skip=True, path=path)
            tag = self._read_item(skip=False, path=path) if has_tag else None
            tag_name = str(tag) if tag is not None else ""
            child_path = path + (tag_name,)
            child_skip = skip or self._should_skip_slot(child_path)
            val = self._read_item(skip=child_skip, path=child_path)
            if not child_skip:
                attrs[tag_name] = val
        return attrs

    def _should_skip_slot(self, path: tuple[str, ...]) -> bool:
        # Top-level Seurat object slots
        if len(path) == 1:
            slot = path[0]
            if slot in ("commands", "graphs", "neighbors", "tools", "images", "misc", "active.ident"):
                return True
            if slot == "meta.data" and not self.load_meta:
                return True
            if slot == "reductions" and self.keep_reductions is not None and len(self.keep_reductions) == 0:
                return True
            if slot == "assays" and self.keep_assays is not None and len(self.keep_assays) == 0:
                return True
        # Inside Assay5: skip scale.data or misc/meta.data if not needed
        if len(path) == 3 and path[0] == "assays":
            if path[2] in ("meta.data", "misc", "key", "var.features"):
                return True
        # Inside DimReduc: skip feature.loadings, jackstraw, misc, stdev
        if len(path) == 3 and path[0] == "reductions":
            if path[2] in ("feature.loadings", "feature.loadings.projected", "jackstraw", "misc", "stdev"):
                return True
        return False

    def _read_vecsxp_selective(self, n: int, skip: bool, path: tuple[str, ...]) -> list[Any]:
        """Read VECSXP elements; for named lists at assays/reductions/layers, selectively skip."""
        items: list[Any] = []
        # In R serialization, VECSXP elements are serialized BEFORE its attributes (including `names`).
        # Therefore we cannot know element names before reading them EXCEPT by reading them or
        # relying on known order—WAIT: in R, attributes follow elements!
        # So for `reductions` (which can have 50-col pca/harmony matrices) and `layers` (counts/data),
        # we check after reading OR we detect large matrices?
        # Actually, for `reductions`: each DimReduc has `@key` or `@cell.embeddings` with dimnames;
        # `pca` is 304740 x 50 (~122 MB), `umap` is 304740 x 2 (~4.9 MB) — both fit easily if discarded
        # once we read `names`!
        # WAIT: for `layers` in Assay5 (`counts`, `data`), each dgCMatrix is ~10 GB in Allcells!
        # Can we avoid holding BOTH `counts` and `data` simultaneously?
        # YES! Inside `layers` (path == ("assays", "<item>", "layers")), each dgCMatrix has `@x` float64.
        # Even better: we can check `keep_layers` — wait, `counts` vs `data` order is stored in the
        # `names` attribute AFTER the VECSXP body, so we don't know which index is `counts` vs `data`
        # until after reading the VECSXP body UNLESS we peek or inspect `@x` (counts are exact integers,
        # data are log-normalized floats) OR pass a `layer_indices` / `first_pass_probe`!
        # Let's check: when `keep_layers` is a single layer like `{"counts"}` or `{"data"}`,
        # we can inspect the first 100 values of `@x` before allocating, OR if `keep_layers` is empty
        # we skip ALL layers (`len(keep_layers) == 0`) with ZERO allocation!
        is_layers_list = (len(path) >= 2 and path[-1] == "layers")
        skip_all_layers = is_layers_list and (self.keep_layers is not None and len(self.keep_layers) == 0)
        for i in range(n):
            child_skip = skip or skip_all_layers
            elem = self._read_item(skip=child_skip, path=path + (f"[{i}]",))
            if not child_skip:
                # Immediately drop unneeded DimReduc if we only want umap (detect via ncols of cell.embeddings)
                if len(path) == 1 and path[0] == "reductions" and self.keep_reductions is not None:
                    # Check DimReduc @key attribute (e.g., "umap_", "PC_", "Harmony_")
                    if isinstance(elem, _S4Object):
                        key_val = _unwrap(elem.get("key"))
                        key_str = ""
                        if isinstance(key_val, (list, np.ndarray)) and len(key_val) > 0:
                            key_str = str(key_val[0]).rstrip("_").lower()
                        if key_str and key_str not in {k.lower() for k in self.keep_reductions}:
                            elem = _SKIP_SENTINEL
                items.append(elem)
            else:
                items.append(_SKIP_SENTINEL)
        return items

    def _read_dgcmatrix_x_selective(self, n: int, skip: bool, path: tuple[str, ...]) -> Any:
        """Read dgCMatrix @x with optional integer-vs-float layer filtering for low RAM."""
        if skip:
            self._discard(n * 8)
            return _SKIP_SENTINEL
        # If caller explicitly asked ONLY for "counts" or ONLY for "data" inside Assay5@layers,
        # peek at the first min(n, 256) float64 values to decide whether this layer is integer counts
        # or non-integer normalized data before allocating the full 6.7 GB array!
        if (
            self.keep_layers is not None
            and len(path) >= 3
            and path[-3] == "layers"
            and path[-1] == "x"
            and self.keep_layers in ({"counts"}, {"data"})
            and n > 10000
        ):
            k = min(n, 256)
            head_buf = self._read_exact(k * 8)
            head = np.frombuffer(head_buf, dtype=">f8")
            is_int_layer = bool(np.all(head == np.floor(head)))
            want_counts = (self.keep_layers == {"counts"})
            if is_int_layer != want_counts:
                self._discard((n - k) * 8)
                return _SKIP_SENTINEL
            # Keep! Read remaining bytes and concatenate
            out = np.empty(n, dtype=np.float64)
            out[:k] = head
            rem = n - k
            pos = k
            chunk_elems = _DISCARD_CHUNK // 8
            while rem > 0:
                m = min(rem, chunk_elems)
                b = self._read_exact(m * 8)
                out[pos : pos + m] = np.frombuffer(b, dtype=">f8")
                pos += m
                rem -= m
            return out
        # Streamed chunked read into preallocated float64 array to avoid peak 2x copy
        out = np.empty(n, dtype=np.float64)
        rem = n
        pos = 0
        chunk_elems = _DISCARD_CHUNK // 8
        while rem > 0:
            m = min(rem, chunk_elems)
            b = self._read_exact(m * 8)
            out[pos : pos + m] = np.frombuffer(b, dtype=">f8")
            pos += m
            rem -= m
        return out

    def _read_item(self, skip: bool = False, path: tuple[str, ...] = ()) -> Any:
        flags = self._read_u32()
        stype = flags & 0xFF
        has_attr = bool((flags >> 9) & 1)
        has_tag = bool((flags >> 10) & 1)

        if stype in (NILVALUE_SXP, NILSXP, EMPTYENV_SXP, BASEENV_SXP, GLOBALENV_SXP,
                     UNBOUNDVALUE_SXP, MISSINGARG_SXP, BASENAMESPACE_SXP):
            return None

        if stype == REFSXP:
            idx = flags >> 8
            if idx == 0:
                idx = self._read_u32()
            return self.ref_table[idx - 1]

        if stype == SYMSXP:
            # Always decode symbols because they are added to ref_table and used as attribute keys
            sym_flags = self._read_u32()
            sym_type = sym_flags & 0xFF
            if sym_type != CHARSXP:
                raise ValueError(f"Expected CHARSXP inside SYMSXP, got {sym_type}")
            name = self._read_charsxp(sym_flags, skip=False)
            self.ref_table.append(name)
            return name

        if stype == CHARSXP:
            return self._read_charsxp(flags, skip=skip)

        if stype in (PACKAGESXP, NAMESPACESXP, PERSISTSXP):
            # Serialized as STRSXP without type header (just length + CHARSXPs)
            n = self._read_i32()
            vals = []
            for _ in range(n):
                cf = self._read_u32()
                vals.append(self._read_charsxp(cf, skip=False))
            self.ref_table.append(vals)
            return vals

        if stype == ENVSXP:
            env_placeholder: dict[str, Any] = {}
            self.ref_table.append(env_placeholder)
            _locked = self._read_i32()
            self._read_item(skip=True, path=path + ("env_enclos",))
            self._read_item(skip=True, path=path + ("env_frame",))
            self._read_item(skip=True, path=path + ("env_hashtab",))
            self._read_item(skip=True, path=path + ("env_attr",))
            return None if skip else env_placeholder

        if stype == EXTPTRSXP:
            ptr = object()
            self.ref_table.append(ptr)
            self._read_item(skip=True, path=path)
            self._read_item(skip=True, path=path)
            if has_attr:
                self._read_attr_dict(skip=True, path=path)
            return None

        if stype == ALTREP_SXP:
            info = self._read_item(skip=False, path=path + ("altrep_info",))
            state = self._read_item(skip=skip, path=path + ("altrep_state",))
            attr = self._read_item(skip=skip, path=path + ("altrep_attr",))
            if skip:
                return _SKIP_SENTINEL
            return self._materialize_altrep(info, state, attr)

        if stype in (LISTSXP, LANGSXP, DOTSXP, CLOSXP, PROMSXP):
            # Iteratively drain pairlist chain so we don't blow recursion stack
            res_list = []
            cur_flags = flags
            first = True
            while True:
                if not first:
                    cur_flags = self._read_u32()
                first = False
                ct = cur_flags & 0xFF
                if ct in (NILVALUE_SXP, NILSXP):
                    break
                if ct == REFSXP:
                    idx = cur_flags >> 8
                    if idx == 0:
                        idx = self._read_u32()
                    break
                if ct not in (LISTSXP, LANGSXP, DOTSXP, CLOSXP, PROMSXP, ATTRLISTSXP, ATTRLANGSXP):
                    # Improper list tail (not a pairlist)
                    # Push back not possible; handle directly? In practice R pairlists end in NILVALUE_SXP
                    raise ValueError(f"Unexpected pairlist cdr type {ct} at {path}")
                ca = bool((cur_flags >> 9) & 1)
                ctag = bool((cur_flags >> 10) & 1)
                if ca:
                    self._read_attr_dict(skip=True, path=path)
                tag = self._read_item(skip=skip, path=path) if ctag else None
                car = self._read_item(skip=skip, path=path)
                if not skip:
                    res_list.append((tag, car))
            return _SKIP_SENTINEL if skip else res_list

        if stype == S4SXP:
            attrs = self._read_attr_dict(skip=skip, path=path) if has_attr else {}
            if skip:
                return _SKIP_SENTINEL
            return _S4Object(attrs)

        if stype == INTSXP:
            n = self._read_length()
            val = self._read_array_i32(n, skip=skip)
            attrs = self._read_attr_dict(skip=skip, path=path) if has_attr else None
            if skip:
                return _SKIP_SENTINEL
            return _RVector(val, attrs) if attrs else val

        if stype == LGLSXP:
            n = self._read_length()
            val = self._read_array_i32(n, skip=skip)
            attrs = self._read_attr_dict(skip=skip, path=path) if has_attr else None
            if skip:
                return _SKIP_SENTINEL
            return _RVector(val, attrs) if attrs else val

        if stype == REALSXP:
            n = self._read_length()
            val = self._read_dgcmatrix_x_selective(n, skip=skip, path=path)
            attrs = self._read_attr_dict(skip=skip, path=path) if has_attr else None
            if skip or val is _SKIP_SENTINEL:
                return _SKIP_SENTINEL
            return _RVector(val, attrs) if attrs else val

        if stype == CPLXSXP:
            n = self._read_length()
            if skip:
                self._discard(n * 16)
                val = _SKIP_SENTINEL
            else:
                buf = self._read_exact(n * 16)
                arr = np.frombuffer(buf, dtype=">f8").astype(np.float64, copy=True)
                val = arr[0::2] + 1j * arr[1::2]
            attrs = self._read_attr_dict(skip=skip, path=path) if has_attr else None
            if skip:
                return _SKIP_SENTINEL
            return _RVector(val, attrs) if attrs else val

        if stype == RAWSXP:
            n = self._read_length()
            if skip:
                self._discard(n)
                val = _SKIP_SENTINEL
            else:
                val = self._read_exact(n)
            attrs = self._read_attr_dict(skip=skip, path=path) if has_attr else None
            if skip:
                return _SKIP_SENTINEL
            return _RVector(val, attrs) if attrs else val

        if stype == STRSXP:
            n = self._read_length()
            if skip:
                for _ in range(n):
                    cf = self._read_u32()
                    self._read_charsxp(cf, skip=True)
                val = _SKIP_SENTINEL
            else:
                out = [None] * n
                for i in range(n):
                    cf = self._read_u32()
                    ct = cf & 0xFF
                    if ct != CHARSXP:
                        raise ValueError(f"Expected CHARSXP inside STRSXP, got {ct}")
                    out[i] = self._read_charsxp(cf, skip=False)
                val = out
            attrs = self._read_attr_dict(skip=skip, path=path) if has_attr else None
            if skip:
                return _SKIP_SENTINEL
            return _RVector(val, attrs) if attrs else val

        if stype in (VECSXP, EXPRSXP):
            n = self._read_length()
            items = self._read_vecsxp_selective(n, skip=skip, path=path)
            attrs = self._read_attr_dict(skip=skip, path=path) if has_attr else {}
            if skip:
                return _SKIP_SENTINEL
            return _RList(items, attrs)

        if stype in (SPECIALSXP, BUILTINSXP):
            n = self._read_i32()
            self._discard(n)
            return None

        if stype == BCODESXP:
            self._read_bytecode()
            return None

        if stype in (ATTRLISTSXP, ATTRLANGSXP):
            # Should normally be handled in pairlist loop
            self._read_attr_dict(skip=True, path=path)
            self._read_item(skip=True, path=path)
            self._read_item(skip=True, path=path)
            return None

        raise ValueError(f"Unsupported R SEXPTYPE {stype} (flags=0x{flags:08x}) at path={path}")

    def _read_bytecode(self) -> None:
        nreps = self._read_i32()
        reps: list[Any] = [None] * nreps
        self._read_bc1(reps)

    def _read_bc1(self, reps: list[Any]) -> None:
        self._read_item(skip=True)  # code
        n = self._read_i32()  # consts length
        for _ in range(n):
            t = self._read_i32()
            if t == BCODESXP:
                self._read_bc1(reps)
            elif t in (LANGSXP, LISTSXP, ATTRLANGSXP, ATTRLISTSXP):
                self._read_bclang(t, reps)
            elif t == BCREPDEF:
                idx = self._read_i32()
                t2 = self._read_i32()
                if t2 == BCODESXP:
                    self._read_bc1(reps)
                elif t2 in (LANGSXP, LISTSXP, ATTRLANGSXP, ATTRLISTSXP):
                    self._read_bclang(t2, reps)
                else:
                    self._read_item(skip=True)
                if 0 <= idx < len(reps):
                    reps[idx] = True
            elif t == BCREPREF:
                _idx = self._read_i32()
            else:
                self._read_item(skip=True)

    def _read_bclang(self, t: int, reps: list[Any]) -> None:
        if t in (ATTRLANGSXP, ATTRLISTSXP):
            self._read_item(skip=True)  # attr
        self._read_item(skip=True)  # tag
        self._read_bc_car_or_cdr(reps)  # car
        self._read_bc_car_or_cdr(reps)  # cdr

    def _read_bc_car_or_cdr(self, reps: list[Any]) -> None:
        t = self._read_i32()
        if t in (LANGSXP, LISTSXP, ATTRLANGSXP, ATTRLISTSXP):
            self._read_bclang(t, reps)
        elif t == BCREPDEF:
            idx = self._read_i32()
            t2 = self._read_i32()
            if t2 in (LANGSXP, LISTSXP, ATTRLANGSXP, ATTRLISTSXP):
                self._read_bclang(t2, reps)
            else:
                self._read_item(skip=True)
            if 0 <= idx < len(reps):
                reps[idx] = True
        elif t == BCREPREF:
            _idx = self._read_i32()
        elif t == NILVALUE_SXP:
            return
        else:
            self._read_item(skip=True)

    def _materialize_altrep(self, info: Any, state: Any, attr: Any) -> Any:
        # Handle compact_intseq (used for data.frame row.names = c(NA, -nrows)) and wrapper_real/int
        class_name = ""
        if isinstance(info, list) and len(info) > 0:
            class_name = str(info[0][1])
        if class_name == "compact_intseq":
            arr = _unwrap(state)
            if isinstance(arr, np.ndarray) and len(arr) == 3:
                n, start, step = int(arr[0]), int(arr[1]), int(arr[2])
                return np.arange(start, start + n * step, step, dtype=np.int32)
        if class_name.startswith("wrap_") and isinstance(state, list) and len(state) > 0:
            return state[0][1]
        if class_name == "deferred_string" and isinstance(state, list) and len(state) > 0:
            base = _unwrap(state[0][1])
            if isinstance(base, np.ndarray):
                return [str(x) for x in base]
        return state

    def parse(self) -> Any:
        self._read_header()
        return self._read_item(skip=False, path=())


def _r_dataframe_to_pandas(obj: _RList) -> pd.DataFrame:
    names = _unwrap(obj.attrs.get("names"))
    row_names = _unwrap(obj.attrs.get("row.names"))
    cols: dict[str, Any] = {}
    for col_name, col_obj in zip(names, obj.items):
        if isinstance(col_obj, _RVector):
            raw = col_obj.value
            cls = _unwrap(col_obj.attrs.get("class"))
            levels = _unwrap(col_obj.attrs.get("levels"))
            if levels is not None and isinstance(raw, np.ndarray):
                # R factor: 1-based integer codes, R_NA_INT = NA
                lvl_arr = np.asarray(levels, dtype=object)
                out = np.empty(len(raw), dtype=object)
                valid = (raw != R_NA_INT) & (raw >= 1) & (raw <= len(levels))
                out[~valid] = None
                out[valid] = lvl_arr[raw[valid] - 1]
                cols[str(col_name)] = pd.Categorical(out, categories=list(levels))
            else:
                cols[str(col_name)] = _convert_atomic(raw, cls)
        else:
            cols[str(col_name)] = _convert_atomic(col_obj, None)
    df = pd.DataFrame(cols)
    if isinstance(row_names, list) and len(row_names) == len(df):
        df.index = pd.Index(row_names, name="cell_barcode")
    return df


def _convert_atomic(raw: Any, r_class: Any) -> Any:
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.int32:
            if np.any(raw == R_NA_INT):
                out = raw.astype(np.float64)
                out[raw == R_NA_INT] = np.nan
                return out
            return raw
        return raw
    return raw


def _extract_matrix(vec: _RVector) -> tuple[np.ndarray, list[str] | None, list[str] | None]:
    raw = vec.value
    dims = _unwrap(vec.attrs.get("dim"))
    dimnames = vec.attrs.get("dimnames")
    nrows, ncols = int(dims[0]), int(dims[1])
    # R matrices are stored in column-major (Fortran) order
    mat = np.asarray(raw).reshape((nrows, ncols), order="F")
    rnames = cnames = None
    if isinstance(dimnames, _RList) and len(dimnames.items) >= 2:
        rnames = _unwrap(dimnames.items[0])
        cnames = _unwrap(dimnames.items[1])
    return mat, rnames, cnames


def _extract_dgcmatrix(s4: _S4Object) -> sparse.csc_matrix:
    i = _unwrap(s4.get("i"))
    p = _unwrap(s4.get("p"))
    x = _unwrap(s4.get("x"))
    dims = _unwrap(s4.get("Dim"))
    if x is _SKIP_SENTINEL or i is _SKIP_SENTINEL or p is _SKIP_SENTINEL:
        raise ValueError("dgCMatrix data was skipped")
    nrows, ncols = int(dims[0]), int(dims[1])
    # Use int64 indptr if nnz can exceed int32, otherwise scipy accepts int32/int64
    return sparse.csc_matrix((x, i, p), shape=(nrows, ncols), copy=False)


def _extract_logmap_rownames(logmap: Any) -> list[str]:
    """Extract row names from a Seurat v5 LogMap (logical matrix with dimnames[[1]])."""
    if isinstance(logmap, _RVector):
        dn = logmap.attrs.get("dimnames")
        if isinstance(dn, _RList) and len(dn.items) >= 1:
            rn = _unwrap(dn.items[0])
            if rn is not None:
                return list(rn)
    elif isinstance(logmap, _S4Object):
        # LogMap S4 inherits from matrix via `.Data` slot
        data_slot = logmap.get(".Data")
        if isinstance(data_slot, _RVector):
            return _extract_logmap_rownames(data_slot)
        dn = logmap.get("dimnames")
        if isinstance(dn, _RList) and len(dn.items) >= 1:
            rn = _unwrap(dn.items[0])
            if rn is not None:
                return list(rn)
    raise ValueError(f"Could not extract rownames from LogMap object of type {type(logmap)}")


def read_seurat_v5_rds(
    path: str | Path,
    *,
    layers: Iterable[str] = ("counts",),
    reductions: Iterable[str] = ("umap",),
    assay: str = "RNA",
    load_meta: bool = True,
) -> dict[str, Any]:
    """Read a Seurat v5 .rds file cleanly in pure Python.

    Parameters
    ----------
    path : str or Path
        Path to the Seurat v5 `.rds` file (gzip, bzip2, xz, or uncompressed XDR).
    layers : iterable of str
        RNA Assay5 layer names to load (e.g. `("counts",)`, `("data",)`, `("counts", "data")`, or `()`).
        Pass `()` to skip all expression matrices and load only metadata/reductions in seconds.
    reductions : iterable of str
        Reduction names to keep (e.g. `("umap",)` or `()`).
    assay : str
        Assay name (default `"RNA"`).
    load_meta : bool
        Whether to parse `meta.data` into a pandas DataFrame.

    Returns
    -------
    dict with keys:
        - `meta`: `pd.DataFrame` (indexed by cell barcode) or `None`
        - `cells`: `list[str]` (cell barcodes in Assay5 column order)
        - `features`: `list[str]` (gene symbols in Assay5 row order)
        - `layers`: `dict[str, scipy.sparse.csc_matrix]` (features x cells)
        - `reductions`: `dict[str, dict]` mapping name -> `{"embeddings": np.ndarray, "cells": list[str], "colnames": list[str]}`
    """
    keep_layers = set(layers)
    keep_reductions = set(reductions)
    keep_assays = {assay} if (keep_layers or True) else set()

    with _open_rds_stream(path) as stream:
        reader = _RDXStreamReader(
            stream,
            keep_assays=keep_assays,
            keep_layers=keep_layers,
            keep_reductions=keep_reductions,
            load_meta=load_meta,
        )
        root = reader.parse()

    if not isinstance(root, _S4Object):
        raise ValueError(f"Expected root Seurat S4 object, got {type(root)}")

    out: dict[str, Any] = {
        "meta": None,
        "cells": [],
        "features": [],
        "layers": {},
        "reductions": {},
    }

    if load_meta:
        meta_raw = root.get("meta.data")
        if isinstance(meta_raw, _RList):
            out["meta"] = _r_dataframe_to_pandas(meta_raw)

    # Extract requested Assay5 features, cells, and sparse layers
    assays_raw = root.get("assays")
    if isinstance(assays_raw, _RList):
        assays_dict = assays_raw.as_dict()
        if assay not in assays_dict:
            raise KeyError(f"Assay {assay!r} not found; available: {list(assays_dict)}")
        assay_obj = assays_dict[assay]
        if not isinstance(assay_obj, _S4Object):
            raise ValueError(f"Expected S4 Assay5 for {assay!r}, got {type(assay_obj)}")

        out["features"] = _extract_logmap_rownames(assay_obj.get("features"))
        out["cells"] = _extract_logmap_rownames(assay_obj.get("cells"))

        if keep_layers:
            layers_raw = assay_obj.get("layers")
            if isinstance(layers_raw, _RList):
                layers_dict = layers_raw.as_dict()
                for lname in keep_layers:
                    if lname not in layers_dict:
                        raise KeyError(f"Layer {lname!r} not found in {assay!r}; available: {list(layers_dict)}")
                    lobj = layers_dict[lname]
                    if lobj is _SKIP_SENTINEL:
                        raise RuntimeError(f"Layer {lname!r} was unexpectedly skipped during streaming.")
                    if not isinstance(lobj, _S4Object):
                        raise ValueError(f"Expected dgCMatrix S4 for layer {lname!r}, got {type(lobj)}")
                    out["layers"][lname] = _extract_dgcmatrix(lobj)

    # Extract requested reductions
    if keep_reductions:
        reds_raw = root.get("reductions")
        if isinstance(reds_raw, _RList):
            reds_dict = reds_raw.as_dict()
            for rname in keep_reductions:
                if rname not in reds_dict:
                    continue
                robj = reds_dict[rname]
                if robj is _SKIP_SENTINEL or not isinstance(robj, _S4Object):
                    continue
                emb_vec = robj.get("cell.embeddings")
                if isinstance(emb_vec, _RVector):
                    mat, rnames, cnames = _extract_matrix(emb_vec)
                    out["reductions"][rname] = {
                        "embeddings": mat,
                        "cells": rnames,
                        "colnames": cnames,
                    }

    return out


def load_seurat_v5(
    path: str | Path,
    *,
    layers: Iterable[str] = ("counts",),
    load_umap: bool = True,
    assay: str = "RNA",
    load_meta: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper around read_seurat_v5_rds exposing out['umap'] directly."""
    reds = ("umap",) if load_umap else ()
    out = read_seurat_v5_rds(path, layers=layers, reductions=reds, assay=assay, load_meta=load_meta)
    if load_umap and "umap" in out["reductions"]:
        out["umap"] = out["reductions"]["umap"]["embeddings"]
    else:
        out["umap"] = None
    return out
