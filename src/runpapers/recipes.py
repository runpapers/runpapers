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
import subprocess
import sys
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
_PLATFORM_SECRET_RP_ENV = frozenset({"RP_INTAKE_SECRET"})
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


def run(pack, rid, data_dir, out_root, ci=False, pack_dir=None, quiet=False, env=None):
    """Run recipe `rid`; returns the result dict (also written to <out>/result.json with code/env provenance)."""
    r = pack.recipe(rid)
    base = Path(pack_dir or pack.dir).expanduser().resolve()
    script = (base / r["script"]).resolve()
    abs_data_dir = Path(data_dir).expanduser().resolve()
    out = (Path(out_root).expanduser() / rid).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    raw_env = dict(os.environ if env is None else env)
    for sec_key in _PLATFORM_SECRET_RP_ENV:
        raw_env.pop(sec_key, None)
    overrides = rp_env_overrides(raw_env)
    ch = code_hashes(pack, r, pack_dir=base)
    rh = recipe_hash(pack, r, pack_dir=base)
    script_rel = Path(r["script"]).as_posix()
    script_sha = ch.get(script_rel)

    child_env = {
        **raw_env,
        "RP_DATA_DIR": str(abs_data_dir),
        "RP_OUT_DIR": str(out),
        "RP_PACK_DIR": str(base),
        "RP_SEED": "0",
        "PYTHONHASHSEED": "0",
        "MPLBACKEND": "Agg",
    }
    cmd = command_for(script)
    rn = pack.recipe_needs(r)
    mem = min(float(rn["memory_gb"]), CI_LIMITS["memory_gb"]) if ci else None
    if ci:
        cmd = capped(cmd, int(math.ceil(mem)), CI_LIMITS["cpus"])
    timeout = 60 * float(rn["minutes"] or 30)
    t0 = time.time()
    rss_file = out / ".peak_rss"
    cmd = [sys.executable, "-c", _PEAK, str(rss_file), *cmd]   # measures this recipe's own peak memory
    log = out / "run.log"
    status, rc = "ok", None
    with open(log, "w") as lf:
        try:
            p = subprocess.run(cmd, cwd=out, env=child_env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
            rc = p.returncode
            if rc != 0:
                status = "error"
        except subprocess.TimeoutExpired:
            status = "timeout"
    secs = round(time.time() - t0, 1)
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
    raw_existing = read_json(out / "result.json") or {}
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
        "returncode": existing.get("returncode", 0 if use_status == "ok" else 1) if returncode is None else returncode,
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


def exec_standalone(pack_or_ident, rid, out_dir, data_dir=None, env=None, python_exe=None, quiet=False):
    """Run recipe `rid` directly with `python_exe` (default `sys.executable`, no `uv` required) for standalone HPC
    `sbatch` jobs, capturing runtime, peak RSS, `code_hashes`, `recipe_hash`, and `rp_env_overrides` in `result.json`."""
    pack = _load_pack_arg(pack_or_ident)
    r = pack.recipe(rid)
    base = pack.dir.expanduser().resolve()
    script = (base / r["script"]).resolve()
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    for stale_name in ("metrics.json", "result.json", ".peak_rss"):
        (out / stale_name).unlink(missing_ok=True)

    raw_env = dict(os.environ if env is None else env)
    for sec_key in _PLATFORM_SECRET_RP_ENV:
        raw_env.pop(sec_key, None)
    raw_dd = data_dir or raw_env.get("RP_DATA_DIR") or (base / "data")
    dd = str(Path(raw_dd).expanduser().resolve())
    overrides = rp_env_overrides(raw_env)
    ch = code_hashes(pack, r, pack_dir=base)
    rh = recipe_hash(pack, r, pack_dir=base)
    script_sha = ch.get(Path(r["script"]).as_posix())

    child_env = {
        **raw_env,
        "RP_DATA_DIR": dd,
        "RP_OUT_DIR": str(out),
        "RP_PACK_DIR": str(base),
        "RP_SEED": raw_env.get("RP_SEED", "0") or "0",
        "PYTHONHASHSEED": "0",
        "MPLBACKEND": "Agg",
    }
    if python_exe:
        py_cand = Path(python_exe).expanduser()
        py = str(py_cand.resolve()) if (os.sep in str(python_exe) or py_cand.exists()) else (shutil.which(python_exe) or python_exe)
    else:
        py = sys.executable
    rss_file = out / ".peak_rss"
    cmd = [sys.executable, "-c", _PEAK, str(rss_file), py, str(script)]
    log = out / "run.log"
    t0 = time.time()
    status, rc = "ok", None
    with open(log, "w") as lf:
        p = subprocess.run(cmd, cwd=out, env=child_env, stdout=lf, stderr=subprocess.STDOUT)
        rc = p.returncode
        if rc != 0:
            status = "error"
    secs = round(time.time() - t0, 1)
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
