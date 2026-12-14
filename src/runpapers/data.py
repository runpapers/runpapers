"""Pack data fetching, local cache management, and checksum verification."""
import concurrent.futures
import contextlib
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import DEFAULT_BASE, ids

UA = f"runpapers/0.2 (+{DEFAULT_BASE})"
SMALL_FILE_MAX_BYTES = 25_000_000
MAX_FETCH_WORKERS = 8
_SLEEP = time.sleep

_AGENTS_RE = re.compile(
    r"(Claude-User|Claude-Code|ChatGPT-User|Perplexity-User|Google-Agent|Gemini-CLI|"
    r"MistralAI-User|DuckAssistBot|codex|antigravity|cursor|runpapers)",
    re.IGNORECASE,
)
_CRAWLERS_RE = re.compile(
    r"(bot\b|bot/|crawler|spider|crawl|slurp|GPTBot|ClaudeBot|Claude-SearchBot|anthropic-ai|"
    r"CCBot|Google-Extended|GoogleOther|OAI-SearchBot|PerplexityBot|Bytespider|Amazonbot|Applebot|"
    r"facebookexternalhit|Meta-External|bingpreview|Diffbot|ImagesiftBot|Timpibot)",
    re.IGNORECASE,
)
_SCRIPTS_RE = re.compile(
    r"^(curl|wget|python-requests|python-urllib|python-httpx|aiohttp|httpx|"
    r"go-http-client|node-fetch|undici|node\b|axios|okhttp|java/|libwww)",
    re.IGNORECASE,
)


def classify_ua(ua):
    if not ua:
        return "script"
    if _AGENTS_RE.search(ua):
        return "agent"
    if _CRAWLERS_RE.search(ua):
        return "crawler"
    if _SCRIPTS_RE.search(ua):
        return "script"
    if "Mozilla/5.0" in ua:
        return "person"
    return "script"


def _env_truthy(val):
    return bool(val and str(val).strip().lower() not in ("0", "false", "no", "off"))


def request_headers(action=None, extra=None, env=None):
    e = os.environ if env is None else env
    headers = {"User-Agent": UA}
    if action:
        headers["X-RunPapers-Action"] = str(action)
    if _env_truthy(e.get("CI")) or _env_truthy(e.get("RUNPAPERS_INTERNAL")):
        headers["X-RunPapers-Internal"] = "1"
    if _env_truthy(e.get("DO_NOT_TRACK")):
        headers["X-RunPapers-NoCount"] = "1"
    if extra:
        headers.update(extra)
    return headers


def cache_root(env=None):
    e = os.environ if env is None else env
    return Path(e.get("RUNPAPERS_CACHE", "~/.cache/runpapers")).expanduser()


MIN_TMP_MB = 64
_DEAD_PID_TMP_RX = re.compile(r"^rp-(?:[a-z0-9-]+-)?(\d+)-")


def _pid_alive(pid):
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def sweep_dead_temp_dirs(base_dir):
    base = Path(base_dir)
    if not base.is_dir():
        return 0
    removed, my_pid = 0, os.getpid()
    for child in list(base.iterdir()):
        m = _DEAD_PID_TMP_RX.match(child.name)
        if m and child.is_dir():
            pid = int(m.group(1))
            if pid != my_pid and not _pid_alive(pid):
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
    return removed


def probe_writable_mb(dir_path, min_mb=MIN_TMP_MB):
    probe_path = None
    chunk = b"\0" * (4 * 1024 * 1024)
    rem = max(1, int(min_mb)) * 1024 * 1024
    try:
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)
        fd, raw = tempfile.mkstemp(prefix=".rp-tmp-probe-", dir=str(d))
        probe_path = Path(raw)
        try:
            while rem > 0:
                step = chunk if rem >= len(chunk) else b"\0" * rem
                os.write(fd, step)
                rem -= len(step)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False
    finally:
        if probe_path is not None:
            with contextlib.suppress(OSError):
                probe_path.unlink()


def _default_tmp_candidate(env=None):
    e = os.environ if env is None else env
    cand_raw = e.get("TMPDIR") or e.get("TEMP") or e.get("TMP")
    if cand_raw:
        return Path(cand_raw)
    if env is None and tempfile.tempdir:
        return Path(tempfile.tempdir)
    if os.name != "nt" and Path("/tmp").is_dir():
        return Path("/tmp")
    return Path(tempfile.gettempdir())


def temp_parent(*, min_mb=MIN_TMP_MB, env=None, force_cache=False):
    if not force_cache:
        cand = _default_tmp_candidate(env)
        if probe_writable_mb(cand, min_mb):
            return cand, False
    fb = (cache_root(env) / "tmp").resolve()
    fb.mkdir(parents=True, exist_ok=True)
    sweep_dead_temp_dirs(fb)
    return fb, True


def mkdtemp(prefix="rp-", *, min_mb=MIN_TMP_MB, env=None, force_cache=False, with_status=False):
    parent, used_fb = temp_parent(min_mb=min_mb, env=env, force_cache=force_cache)
    full_prefix = f"{prefix.rstrip('-')}-{os.getpid()}-" if used_fb else prefix
    created = Path(tempfile.mkdtemp(prefix=full_prefix, dir=str(parent)))
    return (created, used_fb) if with_status else created


def cleanup_temp_dir(path, *, env=None):
    if path is None:
        return
    p = Path(path)
    parent = p.parent
    shutil.rmtree(p, ignore_errors=True)
    e = os.environ if env is None else env
    with contextlib.suppress(OSError):
        fb = (cache_root(e) / "tmp").resolve()
        par_res = parent.resolve()
        if par_res != fb:
            return
        active = {
            Path(v).expanduser().resolve()
            for v in (e.get("TMPDIR"), e.get("TEMP"), e.get("TMP"), tempfile.tempdir if env is None else None)
            if v
        }
        if par_res not in active:
            parent.rmdir()


def _move_path(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError:
        shutil.move(str(src), str(dst))


def _merge_or_replace_dir(legacy_dir, slug_dir):
    if legacy_dir == slug_dir or not legacy_dir.is_dir():
        return
    if not slug_dir.exists():
        _move_path(legacy_dir, slug_dir)
        return
    for item in sorted(legacy_dir.rglob("*")):
        target = slug_dir / item.relative_to(legacy_dir)
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            if not target.exists():
                _move_path(item, target)
            elif target.is_file() and target.stat().st_size == item.stat().st_size:
                item.unlink(missing_ok=True)
    for sub in sorted((p for p in legacy_dir.rglob("*") if p.is_dir()), reverse=True):
        with contextlib.suppress(OSError):
            sub.rmdir()
    with contextlib.suppress(OSError):
        legacy_dir.rmdir()


def migrate_legacy_dir(parent_dir, doi):
    base = Path(parent_dir)
    slug_dir = base / ids.doi_slug(doi)
    legacy_dir = base / ids.doi_relpath(doi)
    if legacy_dir != slug_dir and legacy_dir.is_dir():
        _merge_or_replace_dir(legacy_dir, slug_dir)
        if legacy_dir.parent != base:
            with contextlib.suppress(OSError):
                legacy_dir.parent.rmdir()
    return slug_dir


def migrate_usertest_dir(parent_dir, doi):
    base = Path(parent_dir)
    slug_dir = base / ids.doi_slug(doi)
    rel = ids.doi_relpath(doi)
    for legacy_dir in (base / rel.replace("/", "_"), base / rel):
        if legacy_dir != slug_dir and legacy_dir.is_dir():
            _merge_or_replace_dir(legacy_dir, slug_dir)
            if legacy_dir.parent != base:
                with contextlib.suppress(OSError):
                    legacy_dir.parent.rmdir()
    return slug_dir


def rewrite_legacy_verify_paths(pack):
    from .registry import read_json, write_json

    v_dir = pack.dir / "verify"
    if not v_dir.is_dir():
        return []
    slug, rel = pack.slug, ids.doi_relpath(pack.doi)
    prefixes = ("papers", "build/l1", "build/release", "build/gallery", "refs", "data", "releases", "packs")
    pairs = [*(
        (f"{p}/{rel}", f"{p}/{slug}") for p in prefixes
    ), (f"usertest/{rel.replace('/', '_')}", f"usertest/{slug}"), (f"usertest/{rel}", f"usertest/{slug}")]

    def _transform(val):
        if isinstance(val, str):
            out_s = val
            for old_p, new_p in pairs:
                if old_p != new_p and old_p in out_s:
                    out_s = out_s.replace(old_p, new_p)
            return out_s
        if isinstance(val, list):
            return [_transform(x) for x in val]
        if isinstance(val, dict):
            return {k: (v if k == "pack_hash" else _transform(v)) for k, v in val.items()}
        return val

    updated = []
    for jf in sorted(v_dir.glob("*.json")):
        doc = read_json(jf)
        if doc is None:
            continue
        new_doc = _transform(doc)
        if new_doc != doc:
            write_json(jf, new_doc)
            updated.append(jf.name)
    return updated


def data_dir(doi):
    return migrate_legacy_dir(cache_root() / "data", doi)


def _digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def zip_payload_sha256(path):
    import struct
    import zipfile
    import zlib

    h = hashlib.sha256()
    try:
        with zipfile.ZipFile(path, "r") as zf:
            seen = set()
            reg = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if "\0" in name or name in seen or info.file_size < 0:
                    return ""
                seen.add(name)
                reg.append(info)
            reg.sort(key=lambda i: i.filename)
            for info in reg:
                h.update(info.filename.encode("utf-8") + b"\0" + str(info.file_size).encode("ascii") + b"\0")
                n_read = 0
                with zf.open(info, "r") as mf:
                    while True:
                        chunk = mf.read(1 << 20)
                        if not chunk:
                            break
                        n_read += len(chunk)
                        if n_read > info.file_size:
                            return ""
                        h.update(chunk)
                if n_read != info.file_size:
                    return ""
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, struct.error, EOFError, OSError, RuntimeError, ValueError):
        return ""
    except Exception as ex:
        if type(ex).__name__ == "LZMAError":
            return ""
        raise
    return h.hexdigest()


def verified(path, entry):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != int(entry.get("size", -1)):
        return False
    st = path.stat()
    ok = path.with_name(path.name + ".ok")
    if entry.get("sha256"):
        algo, raw_want = "sha256", entry["sha256"]
    elif entry.get("zip_sha256"):
        algo, raw_want = "zip_sha256", entry["zip_sha256"]
    else:
        algo, raw_want = "md5", entry.get("md5")
    want = raw_want.strip() if isinstance(raw_want, str) else ""
    if not want:
        return False
    try:
        rec = json.loads(ok.read_text())
        if isinstance(rec, dict) and rec.get("mtime") == st.st_mtime and rec.get("size") == st.st_size and rec.get(algo) == want:
            return True
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    actual = zip_payload_sha256(path) if algo == "zip_sha256" else _digest(path, algo)
    if not actual or actual != want.lower():
        return False
    ok.write_text(json.dumps({"mtime": st.st_mtime, "size": st.st_size, algo: want}))
    return True


def filename(entry):
    return entry.get("filename") or entry["url"].rstrip("/").rsplit("/", 1)[-1]


def _download(url, dest, size, quiet=False):
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if size and have > size:
        part.unlink(missing_ok=True)
        have = 0
    elif size and have == size:
        os.replace(part, dest)
        return
    extra = {"Range": f"bytes={have}-"} if have else None
    req = urllib.request.Request(url, headers=request_headers(extra=extra))
    try:
        resp_ctx = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as ex:
        if ex.code == 416:
            part.unlink(missing_ok=True)
        raise
    with resp_ctx as r:
        if have and r.status != 206:  # server ignored the range: start over
            have = 0
        elif have:
            m_cr = re.match(r"bytes\s+(\d+)-", r.headers.get("Content-Range") or "", re.I)
            if m_cr and int(m_cr.group(1)) != have:
                part.unlink(missing_ok=True)
                raise http.client.HTTPException(f"unexpected Content-Range for offset {have}")
        mode = "ab" if have else "wb"
        t0, last = time.time(), 0
        with open(part, mode) as f:
            got = have
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                got += len(b)
                if size and got > size:
                    break
                if not quiet and time.time() - last > 2:
                    last = time.time()
                    rate = (got - have) / max(1e-6, last - t0) / 1e6
                    print(f"  {dest.name}: {got / 1e6:.0f}/{size / 1e6:.0f} MB ({rate:.1f} MB/s)", file=sys.stderr)
    if size and got < size:
        raise http.client.IncompleteRead(b"", size - got)
    if size and got > size:
        part.unlink(missing_ok=True)
        raise http.client.HTTPException(f"download exceeded expected size ({got} > {size})")
    os.replace(part, dest)


def _bad_checksum(eid, dest):
    bad = dest.with_name(dest.name + ".bad")
    if dest.exists():
        os.replace(dest, bad)
    dest.with_name(dest.name + ".part").unlink(missing_ok=True)
    raise SystemExit(f"{eid}: checksum or size mismatch after download (kept as {bad}); "
                     f"the source file may have changed: report it to the pack maintainers")


def _fetch_one(e, dest, quiet=False, cancel=None, log_each=True, clean_part=False):
    dest = Path(dest)
    part, sz, done = dest.with_name(dest.name + ".part"), int(e.get("size") or 0), False
    stop = lambda: bool(cancel and cancel.is_set())
    if stop():
        return
    if clean_part:
        part.unlink(missing_ok=True)
    elif sz and part.is_file() and part.stat().st_size == sz:
        os.replace(part, dest)
        if verified(dest, e):
            return
        dest.unlink(missing_ok=True)
    if not quiet and log_each:
        print(f"fetching {e['id']} ({sz / 1e6:.0f} MB) from {e.get('source', e['url'])}", file=sys.stderr)
    best_have = part.stat().st_size if part.exists() else 0
    if sz and best_have > sz:
        best_have = 0
    stalled = 0
    for total_attempt in range(1, 13):
        if stop():
            break
        try:
            _download(e["url"], dest, sz, quiet or not log_each)
            done = True
            break
        except (OSError, http.client.HTTPException) as ex:
            is_416 = isinstance(ex, urllib.error.HTTPError) and ex.code == 416
            if isinstance(ex, urllib.error.HTTPError):
                ex.close()
            if stop():
                part.unlink(missing_ok=True)
                return
            new_have = part.stat().st_size if part.exists() else 0
            if new_have > best_have:
                best_have = new_have
                stalled = 0
            else:
                if is_416 and not part.exists():
                    best_have = 0
                stalled += 1
            if stalled >= 3 or total_attempt >= 12:
                if clean_part:
                    part.unlink(missing_ok=True)
                raise SystemExit(f"download failed for {e['id']}: {ex}")
            delay = 3 * max(1, min(stalled, 3))
            (cancel.wait if cancel and time.sleep is _SLEEP else time.sleep)(delay)
    if not done:
        part.unlink(missing_ok=True)
        return
    if not verified(dest, e):
        _bad_checksum(e["id"], dest)


def fetch(pack, only=None, quiet=False, dest_dir=None, **_ignored):
    if isinstance(only, str):
        only = None
    dd = Path(dest_dir) if dest_dir else data_dir(pack.doi)
    dd.mkdir(parents=True, exist_ok=True)
    paths, notes, small, large, dups, seen = {}, [], [], [], [], set()
    for e in pack.data:
        if only is not None and e["id"] not in only:
            continue
        if e.get("access") == "controlled":
            notes.append(f"{e['id']}: controlled access. {e.get('access_note', 'Apply to the repository named in source; RunPapers never downloads it.')}")
            continue
        dest = dd / filename(e)
        paths[e["id"]] = str(dest)
        if not verified(dest, e):
            if dest in seen:
                dups.append((e, dest))
            else:
                seen.add(dest)
                (small if int(e.get("size") or 0) <= SMALL_FILE_MAX_BYTES else large).append((e, dest))
    if small:
        workers, log_each = min(MAX_FETCH_WORKERS, len(small)), len(small) <= 25
        if not quiet and not log_each:
            print(f"fetching {len(small)} files ({sum(int(e.get('size') or 0) for e, _ in small) / 1e6:.0f} MB) with {workers} workers...", file=sys.stderr)
        cancel, errs, ok = threading.Event(), {}, False
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        try:
            futs = {pool.submit(_fetch_one, e, d, quiet, cancel, log_each, True): i for i, (e, d) in enumerate(small)}
            for fut in concurrent.futures.as_completed(futs):
                try:
                    fut.result()
                except BaseException as exc:
                    errs[futs[fut]] = exc
                    cancel.set()
            ok = not errs
        finally:
            if not ok:
                cancel.set()
            pool.shutdown(wait=True, cancel_futures=True)
            if not ok:
                for _, d in small:
                    d.with_name(d.name + ".part").unlink(missing_ok=True)
        if errs:
            raise errs[min(errs)]
    for e, dest in large:
        _fetch_one(e, dest, quiet)
    for e, dest in dups:
        if not verified(dest, e):
            _bad_checksum(e["id"], dest)
    return paths, notes
