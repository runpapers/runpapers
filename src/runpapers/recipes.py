"""Running a recipe (one published panel), capturing code and environment provenance, and comparing metrics with targets.

A recipe is a script with PEP 723 inline dependencies, run by `uv run --script` in its own throwaway
environment (plain python when uv is missing). It reads data from $RP_DATA_DIR, writes into $RP_OUT_DIR at
least metrics.json ({metric: value}) and its figure(s). Nothing else about the machine is assumed.

Standalone cluster jobs (`sbatch`) can also run via `python3 -m runpapers.recipes exec ...` or stamp provenance
after running via `python3 -m runpapers.recipes provenance <pack_dir_or_doi> <recipe_id> <out_dir>`."""
import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

from .registry import Pack, Registry, find_root, read_json, sha256_file

CI_LIMITS = {"cpus": 4, "mem_gb": 14, "memory_gb": 14, "gpu": False, "max_minutes": 60}
STANDARD_RP_ENV = frozenset({
    "RP_DATA_DIR",
    "RP_OUT_DIR",
    "RP_PACK_DIR",
    "RP_SEED",
    "RP_THREADS",
    "RP_CACHE_DIR",
})
_PLATFORM_SECRET_RP_ENV = frozenset({"RP_INTAKE_SECRET", "RP_APPTAINER_IMAGE"})
_SENSITIVE_ENV_PREFIXES = (
    "AWS_",
    "CLOUDFLARE_",
    "CF_",
    "GITHUB_",
    "GH_",
    "HF_",
    "HUGGING_FACE_",
    "ZENODO_",
    "ANTHROPIC_",
    "OPENAI_",
    "GEMINI_",
    "GOOGLE_",
    "RUNPAPERS_",
    "LAB_",
    "SSH_",
    "GIT_",
)
_SENSITIVE_ENV_EXACT = frozenset({
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
    "RP_INTAKE_SECRET",
    "NETRC",
})
_PEAK = (
    "import resource,subprocess,sys;rc=subprocess.call(sys.argv[2:]);"
    "open(sys.argv[1],'w').write(str(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss));sys.exit(rc)"
)   # a free GitHub Actions runner; "if it runs in CI it runs on a laptop"


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_within(child, parent):
    return child == parent or parent in child.parents


def _resolve_dotted_candidates(search_dir, parts):
    """Return existing `.py` module/package files along `parts` under `search_dir`."""
    if not parts or any(not p or p in (".", "..") for p in parts):
        return []
    hits = []
    cur = search_dir
    for idx, part in enumerate(parts):
        is_last = idx == len(parts) - 1
        pkg_dir = cur / part
        init_py = pkg_dir / "__init__.py"
        if init_py.is_file():
            hits.append(init_py.resolve())
        if is_last:
            mod_py = cur / f"{part}.py"
            if mod_py.is_file():
                hits.append(mod_py.resolve())
        cur = pkg_dir
    return hits


def _imported_local_py_files(py_file, base_dir, helper_roots):
    """Discover local `.py` modules imported by `py_file` within `helper_roots` via `ast`."""
    try:
        source = py_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(py_file))
    except (OSError, SyntaxError, ValueError):
        return []

    candidates = []
    cur_dir = py_file.parent.resolve()

    def accept(path_obj):
        resolved = path_obj.resolve()
        if not _is_within(resolved, base_dir):
            return
        if any(_is_within(resolved, hr) for hr in helper_roots):
            candidates.append(resolved)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = [p for p in alias.name.split(".") if p]
                for sdir in (cur_dir, *helper_roots, base_dir):
                    for hit in _resolve_dotted_candidates(sdir, parts):
                        accept(hit)
        elif isinstance(node, ast.ImportFrom):
            level = int(node.level or 0)
            if level > 0:
                anchor = cur_dir
                valid = True
                for _ in range(level - 1):
                    if anchor == base_dir or not _is_within(anchor.parent, base_dir):
                        valid = False
                        break
                    anchor = anchor.parent
                if not valid or not _is_within(anchor, base_dir):
                    continue
                search_dirs = (anchor,)
            else:
                search_dirs = (cur_dir, *helper_roots, base_dir)

            mod_parts = [p for p in (node.module or "").split(".") if p]
            for sdir in search_dirs:
                if mod_parts:
                    for hit in _resolve_dotted_candidates(sdir, mod_parts):
                        accept(hit)
                for alias in node.names:
                    if not alias.name or alias.name == "*":
                        continue
                    sub_parts = [*mod_parts, *[p for p in alias.name.split(".") if p]]
                    for hit in _resolve_dotted_candidates(sdir, sub_parts):
                        accept(hit)
        elif isinstance(node, ast.Call):
            is_imp_call = (
                (isinstance(node.func, ast.Name) and node.func.id in ("__import__", "import_module"))
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            )
            if is_imp_call and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                raw_mod = node.args[0].value.strip()
                if not raw_mod:
                    continue
                dots = len(raw_mod) - len(raw_mod.lstrip("."))
                rem = [p for p in raw_mod.lstrip(".").split(".") if p]
                if dots > 0:
                    anchor = cur_dir
                    ok_rel = True
                    for _ in range(dots - 1):
                        if anchor == base_dir or not _is_within(anchor.parent, base_dir):
                            ok_rel = False
                            break
                        anchor = anchor.parent
                    if ok_rel and rem:
                        for hit in _resolve_dotted_candidates(anchor, rem):
                            accept(hit)
                elif rem:
                    for sdir in (cur_dir, *helper_roots, base_dir):
                        for hit in _resolve_dotted_candidates(sdir, rem):
                            accept(hit)

    return sorted(set(candidates))


def code_hashes(pack, recipe, pack_dir=None):
    """Map the recipe script (`recipes/figX.py`) and all transitively imported local `recipes/*.py` helper modules
    to their `sha256` hex digests."""
    r = pack.recipe(recipe) if isinstance(recipe, str) else recipe
    base = Path(pack_dir or pack.dir).resolve()
    raw_script = str(r.get("script") or "")
    if not raw_script:
        return {}
    script_rel = Path(raw_script).as_posix()
    script_abs = (base / script_rel).resolve()
    if not _is_within(script_abs, base) or not script_abs.is_file():
        return {script_rel: None}

    recipes_root = (base / "recipes").resolve()
    helper_roots = tuple(dict.fromkeys([p for p in (recipes_root, script_abs.parent.resolve()) if _is_within(p, base)]))

    visited = set()
    by_rel = {}
    queue = deque([script_abs])
    while queue:
        cur = queue.popleft().resolve()
        if cur in visited or not cur.is_file() or not _is_within(cur, base):
            continue
        visited.add(cur)
        rel_posix = cur.relative_to(base).as_posix()
        by_rel[rel_posix] = sha256_file(cur)
        if cur.suffix.lower() == ".py":
            for dep in _imported_local_py_files(cur, base, helper_roots):
                if dep not in visited:
                    queue.append(dep)
    return {k: by_rel[k] for k in sorted(by_rel)}


def _canonical_recipe_data(pack, r):
    by_id = {d.get("id"): d for d in (pack.data or []) if isinstance(d, dict) and d.get("id")}
    if isinstance(r.get("data"), list):
        data_ids = sorted({str(did) for did in r["data"]})
    else:
        data_ids = sorted(by_id)
    rows = []
    for did in data_ids:
        d = by_id.get(did)
        if d is None:
            rows.append([did, None, None])
        else:
            checksum = {"md5": str(d.get("md5") or ""), "sha256": str(d.get("sha256") or "")}
            rows.append([
                did,
                d.get("size"),
                checksum,
                str(d.get("filename") or ""),
                str(d.get("access", "open")),
            ])
    return rows


def _canonical_recipe_targets(pack, rid):
    items = []
    for t in pack.targets_for(rid):
        ct = {
            "metric": t.get("metric", ""),
            "expected": t.get("expected"),
            "tolerance": t.get("tolerance") or {"exact": True},
            "required": bool(t.get("required", True)),
            "kind": t.get("kind", "figure"),
            "source": t.get("source", ""),
        }
        items.append((json.dumps(ct, sort_keys=True, separators=(",", ":")), ct))
    items.sort(key=lambda pair: pair[0])
    return [ct for _, ct in items]


def recipe_hash(pack, recipe, pack_dir=None):
    """Deterministic `sha256` over canonical JSON of `(code_hashes, declared [[data]] checksums, targets_for(rid))`."""
    r = pack.recipe(recipe) if isinstance(recipe, str) else recipe
    rid = r["id"]
    payload = {
        "recipe": rid,
        "code_hashes": code_hashes(pack, r, pack_dir=pack_dir),
        "data": _canonical_recipe_data(pack, r),
        "targets": _canonical_recipe_targets(pack, rid),
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def rp_env_overrides(env=None):
    """Return sorted list of non-standard `RP_*` environment variable names active in `env` (never values)."""
    e = os.environ if env is None else env
    out = []
    for k, v in e.items():
        if not isinstance(k, str) or not k.startswith("RP_"):
            continue
        if k in STANDARD_RP_ENV or k in _PLATFORM_SECRET_RP_ENV:
            continue
        if v is not None and str(v) != "":
            out.append(k)
    return sorted(set(out))


def extract_recorded_overrides(res):
    """Extract sorted non-standard `RP_*` override variable names recorded in a `result.json` or `l1.json` recipe dict."""
    if not isinstance(res, dict):
        return []
    names = set()
    for field in ("rp_env_overrides", "env_overrides", "rp_env"):
        raw = res.get(field)
        if isinstance(raw, dict):
            candidates = [k for k, v in raw.items() if v is not None and str(v) != ""]
        elif isinstance(raw, (list, tuple, set)):
            candidates = list(raw)
        elif isinstance(raw, str) and raw.strip():
            candidates = [raw.strip()]
        else:
            continue
        for item in candidates:
            if isinstance(item, str) and item.startswith("RP_") and item not in STANDARD_RP_ENV and item not in _PLATFORM_SECRET_RP_ENV:
                names.add(item)
    return sorted(names)


def compare(expected, observed, tol):
    """-> (ok, detail). tol: {exact}|{abs: x}|{rel: x}|{range: [lo, hi]}|{set: true}."""
    if observed is None:
        return False, "metric missing from metrics.json"
    tol = tol or {"exact": True}
    try:
        if "range" in tol:
            lo, hi = tol["range"]
            ok = lo <= observed <= hi
            return ok, f"{observed} in [{lo}, {hi}]" if ok else f"{observed} outside [{lo}, {hi}]"
        if "set" in tol:
            a, b = set(map(str, expected)), set(map(str, observed))
            return a == b, "same set" if a == b else f"missing {sorted(a - b)[:5]}, extra {sorted(b - a)[:5]}"
        if "abs" in tol and _num(expected) and _num(observed):
            d = abs(observed - expected)
            return d <= tol["abs"], f"|{observed} - {expected}| = {d:.4g} (allowed {tol['abs']})"
        if "rel" in tol and _num(expected) and _num(observed):
            d = abs(observed - expected) / (abs(expected) or 1.0)
            return d <= tol["rel"], f"relative difference {d:.3%} (allowed {tol['rel']:.1%})"
        if _num(expected) and _num(observed):
            ok = math.isclose(expected, observed, rel_tol=0, abs_tol=0)
        else:
            ok = expected == observed
        return ok, "exact match" if ok else f"{observed!r} != {expected!r}"
    except TypeError as e:
        return False, f"can't compare: {e}"


def format_expected(expected, tol=None):
    """Human-readable Paper/expected target display (shows [lo, hi] for range targets)."""
    if isinstance(tol, dict) and isinstance(tol.get("range"), (list, tuple)) and len(tol["range"]) == 2:
        lo, hi = tol["range"]
        rng = f"[{lo}, {hi}]"
        if expected is None or expected == list(tol["range"]) or str(expected) == rng:
            return rng
        if _num(expected) and _num(lo) and _num(hi) and math.isclose(expected, (lo + hi) / 2, rel_tol=1e-9, abs_tol=1e-9):
            return rng
        return f"{expected} ({rng})"
    return "" if expected is None else str(expected)


def check_tolerance(check, targets=()):
    """Tolerance dict for one check row, falling back to pack targets when reading older result.json files."""
    if isinstance(check.get("tolerance"), dict):
        return check["tolerance"]
    for t in targets:
        if (t.get("metric") == check.get("metric") and t.get("expected") == check.get("expected")
                and t.get("source", "") == check.get("source", "")):
            return t.get("tolerance")
    for t in targets:
        if t.get("metric") == check.get("metric") and t.get("source", "") == check.get("source", ""):
            return t.get("tolerance")
    for t in targets:
        if t.get("metric") == check.get("metric"):
            return t.get("tolerance")
    return None


def command_for(script):
    text = Path(script).read_text(errors="replace")
    if shutil.which("uv") and "# /// script" in text:
        return ["uv", "run", "--quiet", "--script", str(script)]
    return [sys.executable, str(script)]


def capped(cmd, mem_gb, cpus):
    """Run under a memory/CPU cap like a CI runner when systemd user scopes are available."""
    if shutil.which("systemd-run") and os.environ.get("RUNPAPERS_NO_CAP") != "1":
        probe = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "true"], capture_output=True)
        if probe.returncode == 0:
            return ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={mem_gb}G",
                    "-p", f"CPUQuota={int(cpus) * 100}%", *cmd]
    return cmd


def _evaluate_checks(pack, rid, metrics):
    checks = []
    for t in pack.targets_for(rid):
        tol = t.get("tolerance") or {"exact": True}
        obs = metrics.get(t["metric"]) if isinstance(metrics, dict) else None
        ok, detail = compare(t.get("expected"), obs, tol)
        checks.append({
            "metric": t["metric"],
            "expected": t.get("expected"),
            "observed": obs,
            "tolerance": tol,
            "ok": ok,
            "detail": detail,
            "source": t.get("source", ""),
            "kind": t.get("kind", "figure"),
            "required": t.get("required", True),
            "note": t.get("note", ""),
        })
    return checks


def _validate_bind_path(path_obj, label):
    s = str(path_obj)
    if any(ch in s for ch in (":", ",", "\n", "\r", "\x00")):
        raise SystemExit(f"invalid character in sandbox {label} path: {s!r}")
    return s


def verify_code_audit(pack, *, code_audit_ok=False, audit_passed=False, audit_marker=None):
    """Require an explicit passing code-audit flag or verified JSON audit marker before running an external
    recipe inside the cluster sandbox."""
    if audit_marker is not None:
        mpath = Path(audit_marker).expanduser().resolve()
        if not mpath.is_file():
            raise SystemExit(f"code-audit marker file not found: {mpath}")
        marker = read_json(mpath)
        if not isinstance(marker, dict) or marker.get("verdict") != "pass":
            raise SystemExit(f"code-audit marker {mpath} does not record verdict='pass'")
        if marker.get("doi") is not None and marker.get("doi") != pack.doi:
            raise SystemExit(f"code-audit marker {mpath} is for DOI {marker.get('doi')!r}, not {pack.doi!r}")
        mph = marker.get("pack_hash")
        cur_ph = pack.content_hash()
        if not isinstance(mph, str) or not mph.strip() or mph != cur_ph:
            raise SystemExit(
                f"code-audit marker {mpath} must match current pack_hash {cur_ph[:12]} "
                f"(got {str(mph)[:12] if mph else 'missing'})"
            )
        return True
    if code_audit_ok is True or audit_passed is True:
        return True
    raise SystemExit(
        f"refusing to run external recipe for {pack.doi} in sandbox without a passing code audit "
        "(pass code_audit_ok=True / --code-audit-ok or a verified --audit-marker JSON)"
    )


_SAFE_APPTAINER_HOST_ENV = frozenset({
    "APPTAINER_CACHEDIR",
    "APPTAINER_TMPDIR",
    "SINGULARITY_CACHEDIR",
    "SINGULARITY_TMPDIR",
})


def sandbox_host_env(env=None):
    """Strip credentials, SSH agent sockets, cloud tokens, APPTAINERENV_*/APPTAINER_BIND* overrides,
    and internal env vars from the sandbox host environment."""
    src = os.environ if env is None else env
    clean = {}
    for k, v in src.items():
        if not isinstance(k, str) or v is None:
            continue
        uk = k.upper()
        if uk in _SENSITIVE_ENV_EXACT or uk.startswith(_SENSITIVE_ENV_PREFIXES):
            continue
        if uk in ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ") or uk in _SAFE_APPTAINER_HOST_ENV:
            clean[k] = str(v)
    clean.setdefault("PATH", os.defpath)
    return clean


def _check_disjoint_sandbox_out(abs_out, base, abs_data):
    if _is_within(abs_out, base) or _is_within(base, abs_out):
        raise SystemExit(f"sandbox out_dir ({abs_out}) must not overlap pack directory ({base})")
    if _is_within(abs_out, abs_data) or _is_within(abs_data, abs_out):
        raise SystemExit(f"sandbox out_dir ({abs_out}) must not overlap data directory ({abs_data})")


def _reject_symlinks(root_dir, label):
    raw_root = Path(root_dir).expanduser()
    if raw_root.is_symlink():
        raise SystemExit(f"sandbox {label} root must not be a symlink: {raw_root}")
    resolved_root = raw_root.resolve()
    if not resolved_root.exists():
        return
    for cur_root, dirs, files in os.walk(resolved_root, followlinks=False):
        cur_p = Path(cur_root)
        for name in (*dirs, *files):
            entry = cur_p / name
            if entry.is_symlink():
                raise SystemExit(f"symlink forbidden in sandbox {label}: {entry}")
            resolved_entry = entry.resolve()
            if not _is_within(resolved_entry, resolved_root):
                raise SystemExit(f"path escapes sandbox {label} ({resolved_root}): {entry}")


def _apptainer_supports_net_none(apptainer_bin, s_img, host_env):
    try:
        probe = subprocess.run(
            [apptainer_bin, "exec", "--containall", "--cleanenv", "--no-home", "--net", "--network", "none", s_img, "true"],
            env=host_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return probe.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def apptainer_command(
    pack,
    rid,
    *,
    data_dir,
    out_dir,
    scratch_dir,
    apptainer_image=None,
    pack_dir=None,
    apptainer_bin="apptainer",
    python_bin="python3",
    disable_network=True,
    code_audit_ok=False,
    audit_passed=False,
    audit_marker=None,
    env=None,
):
    """Construct the isolated credential-free `apptainer exec` argv for an audited outside recipe."""
    verify_code_audit(
        pack,
        code_audit_ok=code_audit_ok,
        audit_passed=audit_passed,
        audit_marker=audit_marker,
    )
    e = os.environ if env is None else env
    raw_img = apptainer_image or e.get("RP_APPTAINER_IMAGE")
    if not raw_img or not str(raw_img).strip():
        raise SystemExit("Apptainer sandbox requires apptainer_image or $RP_APPTAINER_IMAGE (.sif container path)")

    r = pack.recipe(rid)
    raw_base = pack_dir or pack.dir
    _reject_symlinks(raw_base, "pack_dir")
    base = Path(raw_base).expanduser().resolve()
    abs_data = Path(data_dir).expanduser().resolve()
    abs_out = Path(out_dir).expanduser().resolve()
    _check_disjoint_sandbox_out(abs_out, base, abs_data)
    img_path = Path(str(raw_img)).expanduser().resolve()
    if not img_path.is_file():
        raise SystemExit(f"Apptainer container image not found: {img_path}")

    script_abs = (base / r["script"]).resolve()
    if not _is_within(script_abs, base) or not script_abs.is_file():
        raise SystemExit(f"recipe script {r['script']!r} must exist inside pack directory {base}")
    script_rel = script_abs.relative_to(base).as_posix()

    abs_scratch = Path(scratch_dir).expanduser().resolve()
    work_dir = abs_scratch / "work"
    tmp_dir = abs_scratch / "tmp"
    empty_home = tmp_dir / "empty-home"
    work_dir.mkdir(parents=True, exist_ok=True)
    empty_home.mkdir(parents=True, exist_ok=True)
    os.chmod(work_dir, 0o555)

    s_data = _validate_bind_path(abs_data, "data_dir")
    s_pack = _validate_bind_path(base, "pack_dir")
    s_work = _validate_bind_path(work_dir, "work_dir")
    s_out = _validate_bind_path(abs_out, "out_dir")
    s_tmp = _validate_bind_path(tmp_dir, "tmp_dir")
    s_img = _validate_bind_path(img_path, "apptainer_image")
    needs_gpu = bool(pack.recipe_needs(r).get("gpu", False))
    if disable_network == "auto":
        use_net_none = _apptainer_supports_net_none(apptainer_bin, s_img, sandbox_host_env(e))
    else:
        use_net_none = bool(disable_network)

    container_env = ",".join([
        "RP_DATA_DIR=/data",
        "RP_OUT_DIR=/out",
        "RP_PACK_DIR=/pack",
        "RP_SEED=0",
        "HOME=/tmp/empty-home",
        "TMPDIR=/tmp",
        "PYTHONNOUSERSITE=1",
        "PYTHONHASHSEED=0",
        "MPLBACKEND=Agg",
        "MPLCONFIGDIR=/tmp/mpl",
    ])
    argv = [
        apptainer_bin,
        "exec",
        "--containall",
        "--cleanenv",
        "--no-home",
    ]
    if needs_gpu:
        argv.append("--nv")
    if use_net_none:
        argv.extend(["--net", "--network", "none"])
    argv.extend([
        "--pwd",
        "/work",
        "--bind",
        f"{s_data}:/data:ro",
        "--bind",
        f"{s_pack}:/pack:ro",
        "--bind",
        f"{s_work}:/work:ro",
        "--bind",
        f"{s_out}:/out:rw",
        "--bind",
        f"{s_tmp}:/tmp:rw",
        "--env",
        container_env,
        s_img,
        python_bin,
        f"/pack/{script_rel}",
    ])
    return argv


def _chmod_tree_readonly(root_dir):
    for cur_root, dirs, files in os.walk(root_dir, topdown=False):
        cur_p = Path(cur_root)
        for fname in files:
            fp = cur_p / fname
            if not fp.is_symlink():
                os.chmod(fp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        for dname in dirs:
            dp = cur_p / dname
            if not dp.is_symlink():
                os.chmod(dp, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    os.chmod(root_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def _chmod_tree_writable(root_dir):
    if not Path(root_dir).exists():
        return
    os.chmod(root_dir, stat.S_IRWXU)
    for cur_root, dirs, files in os.walk(root_dir):
        cur_p = Path(cur_root)
        for dname in dirs:
            dp = cur_p / dname
            if not dp.is_symlink():
                os.chmod(dp, stat.S_IRWXU)
        for fname in files:
            fp = cur_p / fname
            if not fp.is_symlink():
                os.chmod(fp, stat.S_IRUSR | stat.S_IWUSR)


def _copy_no_follow(src, dst):
    return shutil.copy2(src, dst, follow_symlinks=False)


def _prepare_local_isolated_sandbox(pack, raw_base, raw_data_dir, abs_out_dir, sb_root):
    """Build an isolated empty-`$HOME`, credential-free, read-only `/pack` + `/data` + `/work` local sandbox for
    CI/unit testing when `apptainer` is unavailable and `allow_local_fallback=True` (or `sandbox='local-isolated'`)."""
    _reject_symlinks(raw_base, "pack_dir")
    _reject_symlinks(raw_data_dir, "data_dir")
    base = Path(raw_base).expanduser().resolve()
    abs_data_dir = Path(raw_data_dir).expanduser().resolve()
    _check_disjoint_sandbox_out(abs_out_dir, base, abs_data_dir)
    ro_pack = sb_root / "pack"
    ro_data = sb_root / "data"
    ro_work = sb_root / "work"
    rw_tmp = sb_root / "tmp"
    empty_home = rw_tmp / "empty-home"
    ro_pack.mkdir(parents=True)
    ro_data.mkdir(parents=True)
    ro_work.mkdir(parents=True)
    empty_home.mkdir(parents=True)
    (rw_tmp / "mpl").mkdir(parents=True)

    for rel in pack.files():
        src_f = base / rel
        if src_f.is_symlink() or not _is_within(src_f.resolve(), base):
            raise SystemExit(f"symlink forbidden in sandbox pack_dir: {src_f}")
        dst_f = ro_pack / rel
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f, follow_symlinks=False)

    if abs_data_dir.is_dir():
        shutil.copytree(abs_data_dir, ro_data, dirs_exist_ok=True, symlinks=False, copy_function=_copy_no_follow)

    _chmod_tree_readonly(ro_pack)
    _chmod_tree_readonly(ro_data)
    _chmod_tree_readonly(ro_work)

    clean_env = {
        "PATH": sandbox_host_env().get("PATH", os.defpath),
        "HOME": str(empty_home),
        "USER": "sandbox",
        "LOGNAME": "sandbox",
        "TMPDIR": str(rw_tmp),
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(rw_tmp / "mpl"),
        "RP_DATA_DIR": str(ro_data),
        "RP_OUT_DIR": str(abs_out_dir),
        "RP_PACK_DIR": str(ro_pack),
        "RP_SEED": "0",
    }
    return ro_pack, ro_work, clean_env


def run(
    pack,
    rid,
    data_dir,
    out_root,
    ci=False,
    pack_dir=None,
    quiet=False,
    env=None,
    *,
    sandbox=None,
    apptainer_image=None,
    code_audit_ok=False,
    audit_passed=False,
    audit_marker=None,
    allow_local_fallback=False,
    disable_network="auto",
):
    """Run recipe `rid`; returns the result dict (also written to <out>/result.json with code/env provenance)."""
    r = pack.recipe(rid)
    raw_base = pack_dir or pack.dir
    base = Path(raw_base).expanduser().resolve()
    script = (base / r["script"]).resolve()
    abs_data_dir = Path(data_dir).expanduser().resolve()
    out = (Path(out_root).expanduser() / rid).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    src_env = os.environ if env is None else env
    raw_env = dict(src_env)
    raw_img = apptainer_image or raw_env.get("RP_APPTAINER_IMAGE")
    for sec_key in _PLATFORM_SECRET_RP_ENV:
        raw_env.pop(sec_key, None)
    overrides = rp_env_overrides(raw_env)
    ch = code_hashes(pack, r, pack_dir=base)
    rh = recipe_hash(pack, r, pack_dir=base)
    script_rel = Path(r["script"]).as_posix()
    script_sha = ch.get(script_rel)

    rn = pack.recipe_needs(r)
    timeout = 60 * float(rn["minutes"] or 30)
    rss_file = out / ".peak_rss"
    log = out / "run.log"
    sb_root = None
    exec_cwd = out
    used_sandbox = sandbox

    try:
        if sandbox in ("apptainer", "local-isolated"):
            verify_code_audit(
                pack,
                code_audit_ok=code_audit_ok,
                audit_passed=audit_passed,
                audit_marker=audit_marker,
            )
            sb_root = Path(tempfile.mkdtemp(prefix="rp-sandbox-")).resolve()
            apptainer_bin = shutil.which("apptainer") if sandbox == "apptainer" else None
            if sandbox == "apptainer" and apptainer_bin:
                inner_cmd = apptainer_command(
                    pack,
                    rid,
                    data_dir=abs_data_dir,
                    out_dir=out,
                    scratch_dir=sb_root,
                    apptainer_image=raw_img,
                    pack_dir=raw_base,
                    apptainer_bin=apptainer_bin,
                    disable_network=disable_network,
                    code_audit_ok=True,
                    env=raw_env,
                )
                child_env = sandbox_host_env(raw_env)
                exec_cwd = sb_root
                used_sandbox = "apptainer"
            elif sandbox == "local-isolated" or (sandbox == "apptainer" and allow_local_fallback):
                ro_pack, ro_work, child_env = _prepare_local_isolated_sandbox(pack, raw_base, data_dir, out, sb_root)
                inner_cmd = command_for(ro_pack / r["script"])
                exec_cwd = ro_work
                used_sandbox = "local-isolated"
            else:
                raise SystemExit(
                    "apptainer binary not found on PATH; refusing to run external sandboxed recipe unsandboxed"
                )
        elif sandbox is not None:
            raise SystemExit(f"unknown sandbox mode {sandbox!r} (expected 'apptainer' or 'local-isolated')")
        else:
            child_env = {
                **raw_env,
                "RP_DATA_DIR": str(abs_data_dir),
                "RP_OUT_DIR": str(out),
                "RP_PACK_DIR": str(base),
                "RP_SEED": "0",
                "PYTHONHASHSEED": "0",
                "MPLBACKEND": "Agg",
            }
            inner_cmd = command_for(script)
            if ci:
                mem = min(float(rn["memory_gb"]), CI_LIMITS["memory_gb"])
                inner_cmd = capped(inner_cmd, int(math.ceil(mem)), CI_LIMITS["cpus"])

        t0 = time.time()
        cmd = [sys.executable, "-c", _PEAK, str(rss_file), *inner_cmd]   # measures this recipe's own peak memory
        status, rc = "ok", None
        with open(log, "w") as lf:
            try:
                p = subprocess.run(cmd, cwd=exec_cwd, env=child_env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
                rc = p.returncode
                if rc != 0:
                    status = "error"
            except subprocess.TimeoutExpired:
                status = "timeout"
        secs = round(time.time() - t0, 1)
    finally:
        if sb_root is not None:
            _chmod_tree_writable(sb_root)
            shutil.rmtree(sb_root, ignore_errors=True)
    try:
        peak_mb = round(int(rss_file.read_text()) / 1024)
        rss_file.unlink()
    except (FileNotFoundError, ValueError):
        peak_mb = None
    try:
        metrics = json.loads((out / "metrics.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        metrics = {}
        if status == "ok":
            status = "no-metrics"
    checks = _evaluate_checks(pack, rid, metrics)
    figures = sorted(p.name for p in out.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".svg", ".pdf", ".jpg"))
    res = {
        "recipe": rid,
        "panel": r.get("panel", ""),
        "pack_hash": pack.content_hash(),
        "script_sha256": script_sha,
        "code_hashes": ch,
        "recipe_hash": rh,
        "rp_env": list(overrides),
        "rp_env_overrides": list(overrides),
        "status": status,
        "returncode": rc,
        "seconds": secs,
        "peak_rss_mb": peak_mb,
        "ci": ci,
        **({"sandbox": used_sandbox} if used_sandbox else {}),
        "checks": checks,
        "pass": (
            status == "ok"
            and any(c["required"] for c in checks)
            and all(c["ok"] for c in checks if c["required"])
        ),
        "figures": figures,
        "log": str(log),
    }
    (out / "result.json").write_text(json.dumps({**res, "log": "run.log"}, indent=1) + "\n")   # no local paths in shared files
    if not quiet:
        mark = "PASS" if res["pass"] else "FAIL"
        print(f"{mark} {rid} ({r.get('panel', '')}) in {secs}s: "
              + (f"{sum(c['ok'] for c in checks if c['required'])}/{sum(c['required'] for c in checks)} required targets met"
                 + (f", {sum(not c['ok'] for c in checks if not c['required'])} known discrepancy(ies)" if any(not c['required'] for c in checks) else "")
                 if checks else status)
              + ("" if status == "ok" else f" [{status}; see {log}]"), file=sys.stderr)
    return res


run_recipe = run


def _load_pack_arg(pack_or_ident):
    if isinstance(pack_or_ident, Pack):
        return pack_or_ident
    cand = Path(str(pack_or_ident)).expanduser()
    if (cand / "pack.toml").is_file():
        return Pack(cand.resolve())
    root = find_root()
    if root is not None:
        return Registry(root).pack(str(pack_or_ident))
    raise SystemExit(f"cannot locate pack {pack_or_ident!r} (pass path to pack directory or run inside registry)")


def write_provenance(pack_or_ident, rid, out_dir, env=None, status=None, returncode=None, seconds=None, peak_rss_mb=None):
    """Stamp `code_hashes`, `script_sha256`, `recipe_hash`, `rp_env`, and `rp_env_overrides` into `<out_dir>/result.json`
    for standalone cluster (`sbatch`) recipe executions."""
    pack = _load_pack_arg(pack_or_ident)
    r = pack.recipe(rid)
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw_existing = read_json(out / "result.json")
    if not isinstance(raw_existing, dict):
        raw_existing = {}
    existing = {
        k: v
        for k, v in raw_existing.items()
        if k not in ("env_overrides", "rp_env_overrides", "rp_env", "checks", "pass", "status")
    }
    ch = code_hashes(pack, r)
    rh = recipe_hash(pack, r)
    script_sha = ch.get(Path(r["script"]).as_posix())
    overrides = rp_env_overrides(env)

    metrics = read_json(out / "metrics.json")
    has_metrics = isinstance(metrics, dict)
    checks = _evaluate_checks(pack, rid, metrics if has_metrics else {})
    if has_metrics:
        use_status = status or raw_existing.get("status") or "ok"
    else:
        cand_status = status or raw_existing.get("status")
        use_status = cand_status if (cand_status and cand_status != "ok") else "no-metrics"
    passed = (
        has_metrics
        and use_status == "ok"
        and bool(checks)
        and any(c["required"] for c in checks)
        and all(c["ok"] for c in checks if c["required"])
    )
    figures = sorted(f.name for f in out.iterdir() if f.is_file() and f.suffix.lower() in (".png", ".svg", ".pdf", ".jpg"))
    res = {
        **existing,
        "recipe": rid,
        "panel": r.get("panel", ""),
        "pack_hash": pack.content_hash(),
        "script_sha256": script_sha,
        "code_hashes": ch,
        "recipe_hash": rh,
        "rp_env": list(overrides),
        "rp_env_overrides": list(overrides),
        "status": use_status,
        "returncode": (
            None
            if (use_status == "timeout" and returncode is None)
            else (existing.get("returncode", 0 if use_status == "ok" else 1) if returncode is None else returncode)
        ),
        "seconds": existing.get("seconds") if seconds is None else seconds,
        "peak_rss_mb": existing.get("peak_rss_mb") if peak_rss_mb is None else peak_rss_mb,
        "ci": bool(existing.get("ci", False)),
        "checks": checks,
        "pass": passed,
        "figures": figures,
        "log": "run.log",
    }
    if overrides:
        res["env_overrides"] = list(overrides)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def exec_standalone(
    pack_or_ident,
    rid,
    out_dir,
    data_dir=None,
    env=None,
    python_exe=None,
    quiet=False,
    *,
    sandbox=None,
    apptainer_image=None,
    code_audit_ok=False,
    audit_passed=False,
    audit_marker=None,
    allow_local_fallback=False,
    disable_network="auto",
    timeout=None,
):
    """Run recipe `rid` directly with `python_exe` (default `sys.executable`, no `uv` required) or inside Apptainer
    (`sandbox='apptainer'`) for standalone HPC `sbatch` jobs, capturing runtime, peak RSS, `code_hashes`, `recipe_hash`,
    and `rp_env_overrides` in `result.json`."""
    pack = _load_pack_arg(pack_or_ident)
    r = pack.recipe(rid)
    raw_base = pack.dir
    base = raw_base.expanduser().resolve()
    script = (base / r["script"]).resolve()
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for stale_name in ("metrics.json", "result.json", ".peak_rss"):
        (out / stale_name).unlink(missing_ok=True)

    raw_env = dict(os.environ if env is None else env)
    raw_img = apptainer_image or raw_env.get("RP_APPTAINER_IMAGE")
    for sec_key in _PLATFORM_SECRET_RP_ENV:
        raw_env.pop(sec_key, None)
    raw_dd = data_dir or raw_env.get("RP_DATA_DIR") or (base / "data")
    abs_dd = Path(raw_dd).expanduser().resolve()
    dd = str(abs_dd)
    overrides = rp_env_overrides(raw_env)
    ch = code_hashes(pack, r, pack_dir=base)
    rh = recipe_hash(pack, r, pack_dir=base)
    script_sha = ch.get(Path(r["script"]).as_posix())
    rn = pack.recipe_needs(r)
    use_timeout = float(timeout) if timeout is not None else (60.0 * float(rn["minutes"] or 30))

    if python_exe:
        py_cand = Path(python_exe).expanduser()
        py = str(py_cand.resolve()) if (os.sep in str(python_exe) or py_cand.exists()) else (shutil.which(python_exe) or python_exe)
    else:
        py = sys.executable

    rss_file = out / ".peak_rss"
    log = out / "run.log"
    sb_root = None
    exec_cwd = out
    used_sandbox = sandbox
    try:
        if sandbox in ("apptainer", "local-isolated"):
            verify_code_audit(
                pack,
                code_audit_ok=code_audit_ok,
                audit_passed=audit_passed,
                audit_marker=audit_marker,
            )
            sb_root = Path(tempfile.mkdtemp(prefix="rp-sandbox-")).resolve()
            apptainer_bin = shutil.which("apptainer") if sandbox == "apptainer" else None
            if sandbox == "apptainer" and apptainer_bin:
                inner_cmd = apptainer_command(
                    pack,
                    rid,
                    data_dir=abs_dd,
                    out_dir=out,
                    scratch_dir=sb_root,
                    apptainer_image=raw_img,
                    pack_dir=raw_base,
                    apptainer_bin=apptainer_bin,
                    python_bin=python_exe or "python3",
                    disable_network=disable_network,
                    code_audit_ok=True,
                    env=raw_env,
                )
                child_env = sandbox_host_env(raw_env)
                exec_cwd = sb_root
                used_sandbox = "apptainer"
            elif sandbox == "local-isolated" or (sandbox == "apptainer" and allow_local_fallback):
                ro_pack, ro_work, child_env = _prepare_local_isolated_sandbox(pack, raw_base, raw_dd, out, sb_root)
                inner_cmd = [py, str((ro_pack / r["script"]).resolve())]
                exec_cwd = ro_work
                used_sandbox = "local-isolated"
            else:
                raise SystemExit(
                    "apptainer binary not found on PATH; refusing to run external sandboxed recipe unsandboxed"
                )
        elif sandbox is not None:
            raise SystemExit(f"unknown sandbox mode {sandbox!r} (expected 'apptainer' or 'local-isolated')")
        else:
            child_env = {
                **raw_env,
                "RP_DATA_DIR": dd,
                "RP_OUT_DIR": str(out),
                "RP_PACK_DIR": str(base),
                "RP_SEED": raw_env.get("RP_SEED", "0") or "0",
                "PYTHONHASHSEED": "0",
                "MPLBACKEND": "Agg",
            }
            inner_cmd = [py, str(script)]

        cmd = [sys.executable, "-c", _PEAK, str(rss_file), *inner_cmd]
        t0 = time.time()
        status, rc = "ok", None
        with open(log, "w") as lf:
            try:
                p = subprocess.run(cmd, cwd=exec_cwd, env=child_env, stdout=lf, stderr=subprocess.STDOUT, timeout=use_timeout)
                rc = p.returncode
                if rc != 0:
                    status = "error"
            except subprocess.TimeoutExpired:
                status = "timeout"
        secs = round(time.time() - t0, 1)
    finally:
        if sb_root is not None:
            _chmod_tree_writable(sb_root)
            shutil.rmtree(sb_root, ignore_errors=True)

    try:
        peak_mb = round(int(rss_file.read_text()) / 1024)
        rss_file.unlink()
    except (FileNotFoundError, ValueError):
        peak_mb = None
    res = write_provenance(
        pack,
        rid,
        out,
        env=raw_env,
        status=status,
        returncode=rc,
        seconds=secs,
        peak_rss_mb=peak_mb,
    )
    res["code_hashes"] = ch
    res["script_sha256"] = script_sha
    res["recipe_hash"] = rh
    res["rp_env"] = list(overrides)
    res["rp_env_overrides"] = list(overrides)
    if used_sandbox:
        res["sandbox"] = used_sandbox
    if overrides:
        res["env_overrides"] = list(overrides)
    else:
        res.pop("env_overrides", None)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    if not quiet:
        print(f"{'PASS' if res['pass'] else 'FAIL'} {rid} ({r.get('panel', '')}) in {secs}s", file=sys.stderr)
    return res


def main(argv=None, env=None, out=None, err=None):
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    p = argparse.ArgumentParser(
        prog="python -m runpapers.recipes",
        description="Standalone recipe execution and provenance recording for cluster (`sbatch`) runs.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s_prov = sub.add_parser("provenance", help="Write code_hashes, recipe_hash, and RP_* overrides into <out_dir>/result.json.")
    s_prov.add_argument("pack", help="Pack directory path or DOI.")
    s_prov.add_argument("recipe", help="Recipe id (e.g. fig2a).")
    s_prov.add_argument("out_dir", help="Recipe output directory holding metrics.json / figures.")
    s_prov.add_argument("--json", action="store_true")

    s_exec = sub.add_parser("exec", help="Execute a recipe script in the current Python environment and write provenance.")
    s_exec.add_argument("pack", help="Pack directory path or DOI.")
    s_exec.add_argument("recipe", help="Recipe id (e.g. fig2a).")
    s_exec.add_argument("out_dir", help="Recipe output directory.")
    s_exec.add_argument("--data-dir", help="Input data directory (defaults to $RP_DATA_DIR or <pack>/data).")
    s_exec.add_argument("--python", dest="python_exe", help="Python interpreter for the recipe script.")
    s_exec.add_argument("--sandbox", choices=("apptainer", "local-isolated"), help="Isolated credential-free sandbox mode.")
    s_exec.add_argument("--apptainer-image", help="Path to .sif container image (or set $RP_APPTAINER_IMAGE).")
    s_exec.add_argument("--code-audit-ok", action="store_true", help="Confirm reviewer code audit passed before sandbox execution.")
    s_exec.add_argument("--audit-marker", help="Path to verified code-audit JSON marker.")
    s_exec.add_argument("--allow-local-fallback", action="store_true", help="Allow local isolated sandbox in tests when apptainer is absent.")
    s_exec.add_argument("--no-net-isolation", action="store_true", help="Skip Apptainer --net --network none on setuid clusters without unprivileged CNI.")
    s_exec.add_argument("--json", action="store_true")

    args = p.parse_args(argv)
    try:
        if args.cmd == "provenance":
            res = write_provenance(args.pack, args.recipe, args.out_dir, env=env)
            if args.json:
                print(json.dumps(res, indent=1), file=out)
            else:
                print(f"provenance written: {Path(args.out_dir) / 'result.json'} (recipe_hash={res['recipe_hash'][:12]})", file=out)
            return 0
        if args.cmd == "exec":
            res = exec_standalone(
                args.pack,
                args.recipe,
                args.out_dir,
                data_dir=args.data_dir,
                env=env,
                python_exe=args.python_exe,
                quiet=args.json,
                sandbox=args.sandbox,
                apptainer_image=args.apptainer_image,
                code_audit_ok=args.code_audit_ok,
                audit_marker=args.audit_marker,
                allow_local_fallback=args.allow_local_fallback,
                disable_network=False if args.no_net_isolation else "auto",
            )
            if args.json:
                print(json.dumps(res, indent=1), file=out)
            return 0 if res["pass"] else 1
        return 1
    except SystemExit as e:
        if isinstance(e.code, int):
            return e.code
        print(str(e), file=err)
        return 1


if __name__ == "__main__":
    sys.exit(main())
