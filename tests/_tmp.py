"""Shared test-suite temporary directory hygiene and tight-`/tmp`-quota fallback."""
import atexit
import contextlib
import os
import re
import shutil
import tempfile
from pathlib import Path

_ACTIVE_TMPDIR: str | None = None
_PID_DIR_RX = re.compile(r"^rp-(?:testrun|nodetmp)-(\d+)-")


def probe_writable_mb(dir_path: Path, min_mb: int = 32) -> bool:
    """Return True iff `dir_path` can allocate and write `min_mb` MiB without hitting quota/space errors."""
    probe_path: Path | None = None
    chunk = b"\0" * (1024 * 1024)
    try:
        dir_path.mkdir(parents=True, exist_ok=True)
        fd, raw = tempfile.mkstemp(prefix=".rp-tmp-probe-", dir=str(dir_path))
        probe_path = Path(raw)
        try:
            for _ in range(max(1, int(min_mb))):
                os.write(fd, chunk)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False
    finally:
        if probe_path is not None:
            with contextlib.suppress(OSError):
                probe_path.unlink()


def _pid_alive(pid: int) -> bool:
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


def sweep_dead_pid_dirs(base_dir: Path) -> int:
    """Remove any stale `rp-testrun-<pid>-*` or `rp-nodetmp-<pid>-*` directories left by SIGKILLed processes."""
    removed = 0
    if not base_dir.is_dir():
        return 0
    for child in list(base_dir.iterdir()):
        m = _PID_DIR_RX.match(child.name)
        if not m or not child.is_dir():
            continue
        pid = int(m.group(1))
        if pid != os.getpid() and not _pid_alive(pid):
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
    return removed


def _has_repo_marker_ancestor(path: Path) -> bool:
    cur = path.resolve()
    for p in (cur, *cur.parents):
        if (p / "runpapers.toml").exists() or (p / ".git").exists():
            return True
    return False


def _cleanup_proc_tmpdir(proc_dir: Path, base_dir: Path) -> None:
    shutil.rmtree(proc_dir, ignore_errors=True)
    with contextlib.suppress(OSError):
        base_dir.rmdir()


def select_writable_tmpdir(
    *,
    min_mb: int = 32,
    current_tmp: Path | None = None,
    fallback_bases: list[Path] | None = None,
    probe_fn=probe_writable_mb,
) -> tuple[Path, Path | None]:
    """Return `(usable_tmpdir, created_proc_dir_or_None)`.

    If `current_tmp` satisfies `probe_fn(current_tmp, min_mb)`, returns `(current_tmp, None)`.
    Otherwise allocates an isolated per-process directory inside the first writable `fallback_bases` entry.
    """
    if current_tmp is not None:
        cur = Path(current_tmp)
    else:
        cand_raw = os.environ.get("TMPDIR") or os.environ.get("TEMP") or os.environ.get("TMP")
        if cand_raw:
            cur = Path(cand_raw)
        elif tempfile.tempdir:
            cur = Path(tempfile.tempdir)
        elif os.name != "nt" and Path("/tmp").is_dir():
            cur = Path("/tmp")
        else:
            cur = Path(tempfile.gettempdir())
    if probe_fn(cur, min_mb):
        return cur, None

    if fallback_bases is None:
        xdg = os.environ.get("XDG_CACHE_HOME")
        cache_base = Path(xdg) if xdg else (Path.home() / ".cache")
        fallback_bases = [cache_base / "runpapers" / "test-tmp"]

    for base in fallback_bases:
        if _has_repo_marker_ancestor(base):
            continue
        with contextlib.suppress(OSError):
            base.mkdir(parents=True, exist_ok=True)
            sweep_dead_pid_dirs(base)
        if not probe_fn(base, min_mb):
            continue
        proc_dir = Path(tempfile.mkdtemp(prefix=f"rp-testrun-{os.getpid()}-", dir=str(base)))
        return proc_dir, proc_dir

    return cur, None


def ensure_roomy_tmpdir(min_mb: int = 32) -> str:
    """Ensure `TMPDIR` and `tempfile.gettempdir()` point to a directory with >= `min_mb` MiB writable space/quota."""
    global _ACTIVE_TMPDIR
    if _ACTIVE_TMPDIR and Path(_ACTIVE_TMPDIR).is_dir():
        return _ACTIVE_TMPDIR

    chosen, created = select_writable_tmpdir(min_mb=min_mb)
    chosen_str = str(chosen)
    if created is not None:
        base_parent = created.parent
        atexit.register(_cleanup_proc_tmpdir, created, base_parent)
        for env_key in ("TMPDIR", "TEMP", "TMP"):
            os.environ[env_key] = chosen_str
        tempfile.tempdir = chosen_str
    _ACTIVE_TMPDIR = chosen_str
    return chosen_str
