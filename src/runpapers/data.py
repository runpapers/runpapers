"""Fetching a pack's data from its original repository into a local cache, with resume and checksum checks.
Controlled-access data is never fetched automatically; the user gets the access instructions instead."""
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from . import DEFAULT_BASE, ids

UA = f"runpapers/0.2 (+{DEFAULT_BASE})"

# Keep user-agent classification in exact parity with deploy/cloudflare/worker.js (kindOf).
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
    """Classify an HTTP User-Agent string as 'agent', 'crawler', 'script', or 'person'."""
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
    """Build HTTP headers for RunPapers requests: generic User-Agent plus non-identifying counting flags."""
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
    """Return True iff `dir_path` can allocate and write `min_mb` MiB without hitting quota or space errors."""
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
    """Return `(parent_dir, used_cache_fallback)` with at least `min_mb` MiB writable space."""
    if not force_cache:
        cand = _default_tmp_candidate(env)
        if probe_writable_mb(cand, min_mb):
            return cand, False
    fb = (cache_root(env) / "tmp").resolve()
    fb.mkdir(parents=True, exist_ok=True)
    sweep_dead_temp_dirs(fb)
    return fb, True


def mkdtemp(prefix="rp-", *, min_mb=MIN_TMP_MB, env=None, force_cache=False, with_status=False):
    """Create a quota-safe temporary directory, falling back to `cache_root() / "tmp"` when `/tmp` is constrained."""
    parent, used_fb = temp_parent(min_mb=min_mb, env=env, force_cache=force_cache)
    full_prefix = f"{prefix.rstrip('-')}-{os.getpid()}-" if used_fb else prefix
    created = Path(tempfile.mkdtemp(prefix=full_prefix, dir=str(parent)))
    return (created, used_fb) if with_status else created


def cleanup_temp_dir(path, *, env=None):
    """Remove a temporary directory created by `mkdtemp` and prune an empty `cache_root(env) / "tmp"` parent."""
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


def _merge_or_replace_dir(legacy_dir, slug_dir):
    if legacy_dir == slug_dir or not legacy_dir.is_dir():
        return
    if not slug_dir.exists():
        slug_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(legacy_dir, slug_dir)
        except OSError:
            shutil.move(str(legacy_dir), str(slug_dir))
        return
    for item in sorted(legacy_dir.rglob("*")):
        rel = item.relative_to(legacy_dir)
        target = slug_dir / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(item, target)
                except OSError:
                    shutil.move(str(item), str(target))
            elif target.is_file() and target.stat().st_size == item.stat().st_size:
                item.unlink(missing_ok=True)
    for sub in sorted((p for p in legacy_dir.rglob("*") if p.is_dir()), reverse=True):
        try:
            sub.rmdir()
        except OSError:
            pass
    try:
        legacy_dir.rmdir()
    except OSError:
        pass


def migrate_legacy_dir(parent_dir, doi):
    """Return `parent_dir / ids.doi_slug(doi)`, renaming legacy two-level `ids.doi_relpath(doi)` on first use."""
    base = Path(parent_dir)
    slug_dir = base / ids.doi_slug(doi)
    legacy_dir = base / ids.doi_relpath(doi)
    if legacy_dir != slug_dir and legacy_dir.is_dir():
        _merge_or_replace_dir(legacy_dir, slug_dir)
        legacy_parent = legacy_dir.parent
        if legacy_parent != base:
            try:
                legacy_parent.rmdir()
            except OSError:
                pass
    return slug_dir


def migrate_usertest_dir(parent_dir, doi):
    """Return `parent_dir / ids.doi_slug(doi)`, renaming legacy `usertest/<prefix>_<suffix>` on first use."""
    base = Path(parent_dir)
    slug_dir = base / ids.doi_slug(doi)
    rel = ids.doi_relpath(doi)
    for legacy_dir in (base / rel.replace("/", "_"), base / rel):
        if legacy_dir != slug_dir and legacy_dir.is_dir():
            _merge_or_replace_dir(legacy_dir, slug_dir)
            if legacy_dir.parent != base:
                try:
                    legacy_dir.parent.rmdir()
                except OSError:
                    pass
    return slug_dir


def rewrite_legacy_verify_paths(pack):
    """Rewrite legacy two-level or underscore folder paths inside `pack.dir / 'verify'` JSON records without touching DOIs or hashes."""
    from .registry import read_json, write_json

    v_dir = pack.dir / "verify"
    if not v_dir.is_dir():
        return []
    slug = pack.slug
    rel = ids.doi_relpath(pack.doi)
    flat_rel = rel.replace("/", "_")
    pairs = [
        (f"papers/{rel}", f"papers/{slug}"),
        (f"build/l1/{rel}", f"build/l1/{slug}"),
        (f"build/release/{rel}", f"build/release/{slug}"),
        (f"build/gallery/{rel}", f"build/gallery/{slug}"),
        (f"refs/{rel}", f"refs/{slug}"),
        (f"data/{rel}", f"data/{slug}"),
        (f"releases/{rel}", f"releases/{slug}"),
        (f"packs/{rel}", f"packs/{slug}"),
        (f"usertest/{flat_rel}", f"usertest/{slug}"),
        (f"usertest/{rel}", f"usertest/{slug}"),
    ]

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


def verified(path, entry):
    """True when the file matches the entry's size and checksum (cached in <file>.ok while the file is unchanged)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size != int(entry.get("size", -1)):
        return False
    st = path.stat()
    ok = path.with_name(path.name + ".ok")
    algo, want = ("sha256", entry["sha256"]) if entry.get("sha256") else ("md5", entry.get("md5"))
    try:
        rec = json.loads(ok.read_text())
        if rec.get("mtime") == st.st_mtime and rec.get("size") == st.st_size and rec.get(algo) == want:
            return True
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    if not want or _digest(path, algo) != want.lower():
        return False
    ok.write_text(json.dumps({"mtime": st.st_mtime, "size": st.st_size, algo: want}))
    return True


def filename(entry):
    return entry.get("filename") or entry["url"].rstrip("/").rsplit("/", 1)[-1]


def _download(url, dest, size, quiet=False):
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    extra = {"Range": f"bytes={have}-"} if have else None
    req = urllib.request.Request(url, headers=request_headers(extra=extra))
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:  # server ignored the range: start over
            have = 0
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
                if not quiet and time.time() - last > 2:
                    last = time.time()
                    rate = (got - have) / max(1e-6, last - t0) / 1e6
                    print(f"  {dest.name}: {got / 1e6:.0f}/{size / 1e6:.0f} MB ({rate:.1f} MB/s)", file=sys.stderr)
    os.replace(part, dest)


def fetch(pack, only=None, quiet=False, dest_dir=None, **_ignored):
    """Make requested open data files (or all open files when only is None) present and verified. Returns {id: path} and notes."""
    if isinstance(only, str):
        only = None
    dd = Path(dest_dir) if dest_dir else data_dir(pack.doi)
    dd.mkdir(parents=True, exist_ok=True)
    paths, notes = {}, []
    for e in pack.data:
        if only is not None and e["id"] not in only:
            continue
        if e.get("access") == "controlled":
            notes.append(f"{e['id']}: controlled access. {e.get('access_note', 'Apply to the repository named in source; RunPapers never downloads it.')}")
            continue
        dest = dd / filename(e)
        if not verified(dest, e):
            if not quiet:
                print(f"fetching {e['id']} ({int(e['size']) / 1e6:.0f} MB) from {e.get('source', e['url'])}", file=sys.stderr)
            for attempt in range(3):
                try:
                    _download(e["url"], dest, int(e["size"]), quiet)
                    break
                except OSError as ex:  # network hiccup: resume from the .part file
                    if attempt == 2:
                        raise SystemExit(f"download failed for {e['id']}: {ex}")
                    time.sleep(3 * (attempt + 1))
            if not verified(dest, e):
                bad = dest.with_name(dest.name + ".bad")
                os.replace(dest, bad)
                raise SystemExit(f"{e['id']}: checksum or size mismatch after download (kept as {bad}); "
                                 f"the source file may have changed: report it to the pack maintainers")
        paths[e["id"]] = str(dest)
    return paths, notes
