"""Verification levels, records and the pipeline stage of each paper.

Badges (each record in papers/<DOI as a name>/verify/ is bound to the pack's content hash; a change makes it 'stale'):
  runs         L1: lint passes and every recipe meets its targets on this content (CI for recipes within CI limits;
               HPC runs recorded with `rp verify --record` for heavier or GPU recipes)
  checked      an independent critic compared every reproduced panel with the published one (agent review)
  reproduces   L2: a named human signed off the paper after the critic's check (the PI, once per paper)
  agent-tested L3: fresh agents from >= 2 families, given only the copy-prompt, reproduced and answered the test questions
  endorsed     an author of the paper approved the pack (ORCID-matched)
"""
import datetime as dt
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path

from . import __version__, data, recipes, spec
from .registry import read_json, write_json

STAGES = ["planned", "building", "ready", "runs", "checked", "reproduces", "agent-tested", "released"]
MIN_FAMILIES = 2
PUBLIC_TARGETS = {"github", "zenodo", "huggingface"}
CI_LIMITS = recipes.CI_LIMITS
code_hashes = recipes.code_hashes
recipe_hash = recipes.recipe_hash


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def vdir(pack):
    return pack.dir / "verify"


def record(pack, name):
    return read_json(vdir(pack) / f"{name}.json")


def _current(rec, h):
    return bool(rec) and rec.get("pack_hash") == h


def fits_ci(pack, r):
    """True when recipe `r` fits the free CI machine (4 CPUs, <= 14 GB RAM, no GPU, < 60 min)."""
    n = pack.recipe_needs(r) if not ("memory_gb" in r and "gpu" in r and "minutes" in r) else r
    return (not bool(n.get("gpu", False))
            and float(n.get("memory_gb", 8)) <= CI_LIMITS["memory_gb"]
            and float(n.get("minutes", 20)) < CI_LIMITS["max_minutes"])


def _measured_mem_gb(rss_mb):
    val = round(rss_mb / 1024, 1) if rss_mb >= 102 else max(0.01, round(rss_mb / 1024, 2))
    return int(val) if isinstance(val, float) and val.is_integer() else val


def _measured_minutes(secs):
    val = round(secs / 60, 1) if secs >= 6 else max(0.01, round(secs / 60, 2))
    return int(val) if isinstance(val, float) and val.is_integer() else val


def needs(pack, out_dirs=()):
    """Per-recipe and total resource needs for `pack`; measured values from completed runs replace estimates."""
    h = pack.content_hash()
    l1 = record(pack, "l1") or {}
    l1_recs = (l1.get("recipes") or {}) if l1.get("pack_hash") == h else {}
    rows = []
    for r in pack.recipes:
        rid = r["id"]
        decl = pack.recipe_needs(r)
        cur_rh = recipes.recipe_hash(pack, r)
        run_rec = None
        for d in out_dirs or ():
            cand = read_json(Path(d) / rid / "result.json")
            if (
                cand
                and (cand.get("pack_hash") in (None, h) or cand.get("recipe_hash") == cur_rh)
                and (cand.get("pass") or cand.get("status") == "ok")
            ):
                run_rec = cand
                break
        if run_rec is None:
            lr = l1_recs.get(rid)
            if isinstance(lr, dict) and lr.get("pack_hash", h) == h and (lr.get("pass") or lr.get("status") == "ok"):
                run_rec = lr
            else:
                prev_lr = (l1.get("recipes") or {}).get(rid)
                if _can_reuse_hpc_entry(pack, r, prev_lr):
                    run_rec = prev_lr
        rss_mb = run_rec.get("peak_rss_mb") if run_rec else None
        secs = run_rec.get("seconds") if run_rec else None
        mem_gb = _measured_mem_gb(rss_mb) if rss_mb is not None else decl["memory_gb"]
        mins = _measured_minutes(secs) if secs is not None else decl["minutes"]
        rows.append({
            "id": rid,
            "panel": r.get("panel", ""),
            "title": r.get("title", ""),
            "data": decl["data"],
            "data_bytes": decl["data_bytes"],
            "memory_gb": mem_gb,
            "gpu": decl["gpu"],
            "minutes": mins,
            "measured": rss_mb is not None or secs is not None,
            "peak_rss_mb": rss_mb,
            "seconds": secs,
        })
    tot_min = round(sum(x["minutes"] for x in rows), 2)
    if isinstance(tot_min, float) and tot_min.is_integer():
        tot_min = int(tot_min)
    return {
        "doi": pack.doi,
        "version": pack.version,
        "recipes": rows,
        "totals": {
            "data": sorted({did for x in rows for did in x["data"]}),
            "data_bytes": pack.data_bytes(),
            "memory_gb": max((x["memory_gb"] for x in rows), default=0),
            "gpu": any(x["gpu"] for x in rows),
            "minutes": tot_min,
        },
    }


def _entry_env_overrides(entry):
    return recipes.extract_recorded_overrides(entry)


def _record_env_override_findings(l1_rec):
    if not isinstance(l1_rec, dict):
        return []
    out = []
    for rid, entry in sorted((l1_rec.get("recipes") or {}).items()):
        ovs = _entry_env_overrides(entry)
        if ovs:
            out.append((
                "error",
                "verify.env_override",
                f"{rid}: recorded with non-standard RP_* environment override(s): {', '.join(ovs)}",
            ))
    return out


def _all_recipes_pass(pack, rec_map, h):
    return bool(pack.recipes) and all(
        isinstance(rec_map.get(r["id"]), dict)
        and rec_map[r["id"]].get("pass")
        and rec_map[r["id"]].get("pack_hash", h) == h
        and not _entry_env_overrides(rec_map[r["id"]])
        for r in pack.recipes
    )


def _can_reuse_hpc_entry(pack, r, old_entry):
    """True when `old_entry` is a passing `where == 'hpc'` record whose `recipe_hash` matches current `r` and has no env overrides."""
    if not isinstance(old_entry, dict):
        return False
    if old_entry.get("where") != "hpc" or not old_entry.get("pass") or old_entry.get("status", "ok") != "ok":
        return False
    if _entry_env_overrides(old_entry):
        return False
    rec_rh = old_entry.get("recipe_hash")
    if not isinstance(rec_rh, str) or not rec_rh:
        return False
    cur_rh = recipes.recipe_hash(pack, r)
    if rec_rh != cur_rh:
        return False
    rec_ch = old_entry.get("code_hashes")
    if rec_ch is not None and rec_ch != recipes.code_hashes(pack, r):
        return False
    return True


def _carry_forward_hpc_entry(pack, r, old_entry, new_pack_hash, keep_out=None):
    rid = r["id"]
    cur_ch = recipes.code_hashes(pack, r)
    cur_rh = recipes.recipe_hash(pack, r)
    carried = {
        **old_entry,
        "pack_hash": new_pack_hash,
        "code_hashes": cur_ch,
        "recipe_hash": cur_rh,
        "rp_env_overrides": [],
    }
    orig_ph = old_entry.get("recorded_pack_hash") or old_entry.get("pack_hash")
    if orig_ph and orig_ph != new_pack_hash:
        carried["recorded_pack_hash"] = orig_ph
    if keep_out is not None:
        rjson = Path(keep_out) / rid / "result.json"
        if rjson.is_file():
            disk = read_json(rjson) or {}
            disk["pack_hash"] = new_pack_hash
            disk["code_hashes"] = cur_ch
            disk["recipe_hash"] = cur_rh
            disk["rp_env_overrides"] = []
            if orig_ph and orig_ph != new_pack_hash:
                disk["recorded_pack_hash"] = orig_ph
            rjson.write_text(json.dumps(disk, indent=1) + "\n")
    return carried


def run_l1(
    pack,
    ci=True,
    quiet=False,
    keep_out=None,
    *,
    sandbox=None,
    apptainer_image=None,
    code_audit_ok=False,
    audit_passed=False,
    audit_marker=None,
    allow_local_fallback=False,
    disable_network="auto",
):
    """L1 on the registry copy of a pack. Runs recipes that fit CI limits (or all recipes when `sandbox` is set on HPC)
    and reuses valid HPC records whose `recipe_hash` matches the current recipe code, helpers, declared data checksums,
    and targets."""
    if sandbox in ("apptainer", "local-isolated"):
        recipes.verify_code_audit(
            pack,
            code_audit_ok=code_audit_ok,
            audit_passed=audit_passed,
            audit_marker=audit_marker,
        )
    h = pack.content_hash()
    findings = list(spec.lint(pack))
    prev = record(pack, "l1") or {}
    same_pack_hash = prev.get("pack_hash") == h
    prev_all_recs = prev.get("recipes") or {}
    rec = {"level": "L1", "pack_hash": h, "version": pack.version, "at": now(), "rp_version": __version__,
           "platform": f"{platform.system()} {platform.machine()} py{platform.python_version()}",
           "lint": [list(x) for x in findings], "recipes": {}, "pass": False, "notes": []}
    if spec.errors(findings):
        rec["notes"].append("lint errors: recipes not run")
        write_json(vdir(pack) / "l1.json", rec)
        return rec
    if not pack.recipes:
        rec["notes"].append("no recipes in pack")
        write_json(vdir(pack) / "l1.json", rec)
        return rec
    temp_out = Path(tempfile.mkdtemp(prefix="rp-l1-")) if keep_out is None else None
    out_root = Path(keep_out) if keep_out is not None else temp_out
    where = "hpc" if sandbox in ("apptainer", "local-isolated") else ("ci" if ci else "local")
    try:
        for r in pack.recipes:
            rid = r["id"]
            if sandbox in ("apptainer", "local-isolated") or fits_ci(pack, r):
                only = set(r["data"]) if "data" in r else None
                _, notes = data.fetch(pack, only=only, quiet=quiet)
                for n in notes:
                    if n not in rec["notes"]:
                        rec["notes"].append(n)
                res = recipes.run(
                    pack,
                    rid,
                    data.data_dir(pack.doi),
                    out_root,
                    ci=ci and not sandbox,
                    quiet=quiet,
                    sandbox=sandbox,
                    apptainer_image=apptainer_image,
                    code_audit_ok=code_audit_ok,
                    audit_passed=audit_passed,
                    audit_marker=audit_marker,
                    allow_local_fallback=allow_local_fallback,
                    disable_network=disable_network,
                )
                ovs = recipes.extract_recorded_overrides(res)
                entry = {
                    **{k: res[k] for k in ("panel", "status", "seconds", "peak_rss_mb", "pass", "checks", "figures")},
                    "code_hashes": res["code_hashes"],
                    "recipe_hash": res["recipe_hash"],
                    "rp_env_overrides": ovs,
                    "where": where,
                    **({"sandbox": res["sandbox"]} if res.get("sandbox") else {}),
                    "pack_hash": h,
                    "at": now(),
                }
                if ovs:
                    entry["env_overrides"] = list(ovs)
                    entry["pass"] = False
                    msg = f"{rid}: non-standard RP_* environment override(s) active during run: {', '.join(ovs)}"
                    rec["lint"].append(["error", "verify.env_override", msg])
                    rec["notes"].append(msg)
                rec["recipes"][rid] = entry
            else:
                old = prev_all_recs.get(rid)
                if same_pack_hash and isinstance(old, dict) and old.get("pack_hash", h) == h and (
                    old.get("code_hashes") in (None, recipes.code_hashes(pack, r))
                ):
                    rec["recipes"][rid] = old
                    ovs = _entry_env_overrides(old)
                    if ovs:
                        msg = f"{rid}: recorded with non-standard RP_* environment override(s): {', '.join(ovs)}"
                        if ["error", "verify.env_override", msg] not in rec["lint"]:
                            rec["lint"].append(["error", "verify.env_override", msg])
                        if msg not in rec["notes"]:
                            rec["notes"].append(msg)
                elif not same_pack_hash and _can_reuse_hpc_entry(pack, r, old):
                    rec["recipes"][rid] = _carry_forward_hpc_entry(pack, r, old, h, keep_out=keep_out)
                else:
                    nd = pack.recipe_needs(r)
                    rec["notes"].append(
                        f"{rid}: exceeds CI limits ({nd['memory_gb']:g} GB RAM, {'GPU' if nd['gpu'] else 'CPU'}, "
                        f"{nd['minutes']:g} min); run on HPC and record with `rp verify {pack.doi} --record <out_dir>`"
                    )
    finally:
        if temp_out is not None:
            shutil.rmtree(temp_out, ignore_errors=True)
    rec["pass"] = not spec.errors([tuple(x) for x in rec["lint"]]) and _all_recipes_pass(pack, rec["recipes"], h)
    write_json(vdir(pack) / "l1.json", rec)
    return rec


def _discover_run_dirs(pack, source_path):
    p = Path(source_path)
    if p.is_file() and p.name in ("result.json", "metrics.json"):
        p = p.parent
    if not p.is_dir():
        raise SystemExit(f"record path not found: {source_path}")
    known = {r["id"] for r in pack.recipes}
    if (p / "result.json").is_file() or (p / "metrics.json").is_file():
        res = read_json(p / "result.json") or {}
        rid = res.get("recipe") or p.name
        if rid not in known:
            raise SystemExit(f"unknown recipe {rid!r} in {p} (have: {', '.join(sorted(known))})")
        return [(rid, p)]
    found = []
    for r in pack.recipes:
        sub = p / r["id"]
        if (sub / "result.json").is_file() or (sub / "metrics.json").is_file():
            found.append((r["id"], sub))
    if not found:
        raise SystemExit(f"no recipe outputs (result.json or metrics.json) found in {source_path}")
    return found


def _verify_record_provenance(pack, r, res, cur_ch, cur_rh, allow_env_override=False, env=None):
    """Require runtime `code_hashes` in `result.json` matching `cur_ch`, plus optional `recipe_hash`/`pack_hash` and `RP_*` checks."""
    rid = r["id"]
    script_rel = Path(r["script"]).as_posix()
    cur_script_sha = cur_ch.get(script_rel)

    if not isinstance(res, dict) or "code_hashes" not in res or res["code_hashes"] is None:
        raise SystemExit(
            f"{rid}: result.json is missing runtime 'code_hashes' (expected SHA-256 for {', '.join(sorted(cur_ch))}); "
            f"run with `rp run` or `python -m runpapers.recipes exec`"
        )
    rec_ch = res["code_hashes"]
    if not isinstance(rec_ch, dict) or not rec_ch:
        raise SystemExit(f"{rid}: malformed 'code_hashes' in result.json; re-run {rid} on current pack")
    diffs = []
    for rel_path in sorted(set(cur_ch) | set(rec_ch)):
        old_sha = rec_ch.get(rel_path)
        new_sha = cur_ch.get(rel_path)
        if not isinstance(old_sha, str) or not old_sha or not new_sha or old_sha != new_sha:
            old_disp = str(old_sha)[:12] if old_sha else "missing"
            new_disp = str(new_sha)[:12] if new_sha else "removed"
            diffs.append(f"{rel_path} (recorded {old_disp}, current {new_disp})")
    if diffs:
        raise SystemExit(
            f"{rid}: code provenance mismatch — script or helper modified after output was produced: "
            f"{'; '.join(diffs)}; re-run {rid} on current pack"
        )
    if res.get("script_sha256") not in (None, cur_script_sha):
        raise SystemExit(
            f"{rid}: script {script_rel} sha256 mismatch (recorded {str(res['script_sha256'])[:12]}, "
            f"current {str(cur_script_sha)[:12]}); re-run {rid} on current pack"
        )

    if "recipe_hash" in res and res["recipe_hash"] is not None:
        if not isinstance(res["recipe_hash"], str) or res["recipe_hash"] != cur_rh:
            raise SystemExit(
                f"{rid}: recipe_hash mismatch (recorded {str(res['recipe_hash'])[:12]}, current {cur_rh[:12]}) — "
                f"recipe code, helper, declared data checksum, or target changed; re-run {rid} on current pack"
            )

    h = pack.content_hash()
    if "pack_hash" in res and res["pack_hash"] is not None:
        if not isinstance(res["pack_hash"], str) or res["pack_hash"] != h:
            raise SystemExit(
                f"{rid}: output was produced on pack_hash {str(res['pack_hash'])[:12]}, "
                f"current pack is {h[:12]}; re-run on current pack"
            )

    overrides = sorted(
        set(recipes.extract_recorded_overrides(res))
        | set(recipes.rp_env_overrides(os.environ if env is None else env))
    )
    if overrides and not allow_env_override:
        raise SystemExit(
            f"{rid}: refusing to record run produced with non-standard RP_* environment override(s): "
            f"{', '.join(overrides)} (re-run cleanly without overrides, or pass allow_env_override=True to flag visibly)"
        )
    return overrides


def record_run(pack, source_path, where="hpc", keep_out=None, allow_env_override=False, env=None):
    """Record external/HPC recipe outputs into verify/l1.json (bound to current pack_hash) and build/l1/<doi>/."""
    h = pack.content_hash()
    findings = list(spec.lint(pack))
    if spec.errors(findings):
        raise SystemExit("cannot record runs while pack has lint errors; run `rp lint` first")
    pairs = _discover_run_dirs(pack, source_path)
    incoming_rids = {rid for rid, _ in pairs}
    prev = record(pack, "l1")
    if prev and prev.get("pack_hash") == h:
        rec = prev
        rec["lint"] = [list(x) for x in findings]
        rec["at"] = now()
        rec["rp_version"] = __version__
    else:
        rec = {"level": "L1", "pack_hash": h, "version": pack.version, "at": now(), "rp_version": __version__,
               "platform": f"{platform.system()} {platform.machine()} py{platform.python_version()}",
               "lint": [list(x) for x in findings], "recipes": {}, "pass": False, "notes": []}
        if prev and isinstance(prev.get("recipes"), dict):
            by_rid = {r["id"]: r for r in pack.recipes}
            for old_rid, old_entry in prev["recipes"].items():
                if old_rid not in incoming_rids and old_rid in by_rid and _can_reuse_hpc_entry(pack, by_rid[old_rid], old_entry):
                    rec["recipes"][old_rid] = _carry_forward_hpc_entry(pack, by_rid[old_rid], old_entry, h, keep_out=keep_out)

    for rid, rdir in pairs:
        r = pack.recipe(rid)
        cur_ch = recipes.code_hashes(pack, r)
        cur_rh = recipes.recipe_hash(pack, r)
        raw_res = read_json(rdir / "result.json")
        if not isinstance(raw_res, dict):
            raise SystemExit(
                f"{rid}: missing result.json with runtime 'code_hashes' in {rdir} "
                f"(expected SHA-256 for {', '.join(sorted(cur_ch))}); run with `rp run` or `python -m runpapers.recipes exec`"
            )
        res = raw_res
        script_sha = cur_ch.get(Path(r["script"]).as_posix())
        overrides = _verify_record_provenance(
            pack,
            r,
            res,
            cur_ch,
            cur_rh,
            allow_env_override=allow_env_override,
            env=env,
        )
        metrics = read_json(rdir / "metrics.json")
        obs_fallback = {c.get("metric"): c.get("observed") for c in (res.get("checks") or []) if "metric" in c}
        checks = []
        for t in pack.targets_for(rid):
            tol = t.get("tolerance") or {"exact": True}
            obs = metrics.get(t["metric"]) if isinstance(metrics, dict) else obs_fallback.get(t["metric"])
            ok, detail = recipes.compare(t.get("expected"), obs, tol)
            checks.append({"metric": t["metric"], "expected": t.get("expected"), "observed": obs,
                           "tolerance": tol, "ok": ok, "detail": detail, "source": t.get("source", ""),
                           "kind": t.get("kind", "figure"), "required": t.get("required", True), "note": t.get("note", "")})
        status_val = res.get("status", "ok" if (metrics is not None or obs_fallback) else "no-metrics")
        checks_ok = (status_val == "ok" and any(c["required"] for c in checks)
                     and all(c["ok"] for c in checks if c["required"]))
        passed = checks_ok and not overrides
        figures = sorted(f.name for f in rdir.iterdir() if f.is_file() and f.suffix.lower() in (".png", ".svg", ".pdf", ".jpg"))
        secs = res.get("seconds")
        peak_mb = res.get("peak_rss_mb")
        if keep_out is not None:
            dst = Path(keep_out) / rid
            if dst.resolve() != rdir.resolve():
                if dst.exists():
                    shutil.rmtree(dst)
                dst.mkdir(parents=True, exist_ok=True)
                for f in sorted(rdir.iterdir()):
                    if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in (".png", ".svg", ".pdf", ".jpg", ".csv", ".json"):
                        shutil.copy2(f, dst / f.name)
            norm_res = {
                "recipe": rid,
                "panel": r.get("panel", ""),
                "pack_hash": h,
                "script_sha256": script_sha,
                "code_hashes": cur_ch,
                "recipe_hash": cur_rh,
                "rp_env": list(overrides),
                "rp_env_overrides": list(overrides),
                "status": status_val,
                "returncode": res.get("returncode", 0 if status_val == "ok" else 1),
                "seconds": secs,
                "peak_rss_mb": peak_mb,
                "ci": False,
                "where": where,
                **({"sandbox": res["sandbox"]} if res.get("sandbox") in ("apptainer", "local-isolated") else {}),
                "checks": checks,
                "pass": passed,
                "figures": figures,
                "log": "run.log",
            }
            if overrides:
                norm_res["env_overrides"] = list(overrides)
            (dst / "result.json").write_text(json.dumps(norm_res, indent=1) + "\n")

        rec_entry = {
            "panel": r.get("panel", ""),
            "status": status_val,
            "seconds": secs,
            "peak_rss_mb": peak_mb,
            "pass": passed,
            "checks": checks,
            "figures": figures,
            "code_hashes": cur_ch,
            "recipe_hash": cur_rh,
            "rp_env_overrides": list(overrides),
            "where": where,
            **({"sandbox": res["sandbox"]} if res.get("sandbox") in ("apptainer", "local-isolated") else {}),
            "pack_hash": h,
            "at": now(),
        }
        if overrides:
            rec_entry["env_overrides"] = list(overrides)
        rec["recipes"][rid] = rec_entry

    # Recompute env-override lint findings across all recorded recipes in `rec`
    ov_findings = _record_env_override_findings(rec)
    rec["lint"] = [list(x) for x in findings] + [list(x) for x in ov_findings]
    active_ov_msgs = {msg for _, _, msg in ov_findings}
    rec["notes"] = [
        n for n in (rec.get("notes") or [])
        if "non-standard RP_* environment override(s)" not in n or n in active_ov_msgs
    ]
    for _, _, msg in ov_findings:
        if msg not in rec["notes"]:
            rec["notes"].append(msg)

    # Prune notes for recipes that have now been recorded cleanly.
    rec["notes"] = [n for n in (rec.get("notes") or [])
                    if not any(n.startswith(f"{rid}: exceeds CI limits") and rec["recipes"].get(rid, {}).get("pass")
                               for rid, _ in pairs)]
    rec["pass"] = not spec.errors([tuple(x) for x in rec["lint"]]) and _all_recipes_pass(pack, rec["recipes"], h)
    write_json(vdir(pack) / "l1.json", rec)
    return rec


def record_review(pack, verdict, by, note="", figs=None):
    """The critic's independent check of every reproduced panel against the published one."""
    if verdict not in ("pass", "revise"):
        raise SystemExit("verdict must be pass or revise")
    l1 = record(pack, "l1")
    h = pack.content_hash()
    if verdict == "pass" and not (_current(l1, h) and l1.get("pass") and not _record_env_override_findings(l1)):
        raise SystemExit("a review can pass only a pack whose current L1 passes (run `rp verify` first)")
    rec = {"pack_hash": h, "version": pack.version, "at": now(), "by": by, "verdict": verdict, "note": note,
           "figures": figs or {}}
    write_json(vdir(pack) / "review.json", rec)
    return rec


def record_signoff(pack, decision, by, note="", rejected=None):
    """The human sign-off that grants 'reproduces' (L2). Needs a current passing critic review."""
    if decision not in ("approve", "reject"):
        raise SystemExit("decision must be approve or reject")
    h = pack.content_hash()
    rv = record(pack, "review")
    if decision == "approve" and not (_current(rv, h) and rv.get("verdict") == "pass"):
        raise SystemExit("sign-off needs the critic's passing review of this exact pack version first")
    rec = {"pack_hash": h, "version": pack.version, "at": now(), "by": by, "decision": decision, "note": note,
           "rejected_figures": rejected or {}}
    write_json(vdir(pack) / "signoff.json", rec)
    return rec


def record_endorsement(pack, by, orcid, note=""):
    rec = {"pack_hash": pack.content_hash(), "version": pack.version, "at": now(), "by": by, "orcid": orcid, "note": note}
    write_json(vdir(pack) / "endorsement.json", rec)
    return rec


def family(agent):
    return {"claude": "anthropic", "agy": "google", "gemini": "google", "codex": "openai"}.get(agent, agent)


def status(pack):
    """Badges, stage, components and the next step for one pack."""
    h = pack.content_hash()
    findings = list(spec.lint(pack))
    l1, rv, so = record(pack, "l1"), record(pack, "review"), record(pack, "signoff")
    if _current(l1, h):
        findings.extend(_record_env_override_findings(l1))
    errs = spec.errors(findings)
    comp = {
        "data": bool(pack.data), "recipes": bool(pack.recipes), "targets": bool(pack.targets),
        "skill": (pack.dir / "SKILL.md").is_file(), "questions": len(pack.evals) >= spec.MIN_QUESTIONS,
    }
    ut, en, rel = record(pack, "usertest") or {}, record(pack, "endorsement"), record(pack, "release")

    def badge(rec, ok):
        if not rec:
            return "none"
        if not _current(rec, h):
            return "stale"
        return "pass" if ok(rec) else "fail"

    runs = [r for r in (ut.get("runs") or []) if r.get("pack_hash") == h]
    fams = sorted({family(r["agent"]) for r in runs if r.get("pass")})
    badges = {
        "runs": badge(l1, lambda r: r.get("pass") and not _record_env_override_findings(r)),
        "checked": badge(rv, lambda r: r.get("verdict") == "pass"),
        "reproduces": badge(so, lambda r: r.get("decision") == "approve"),
        "agent-tested": ("pass" if len(fams) >= MIN_FAMILIES else ("partial" if fams else
                         ("fail" if runs else ("stale" if ut.get("runs") else "none")))),
        "endorsed": badge(en, lambda r: True),
    }
    if errs or not all(comp.values()):
        stage = "building"
    elif badges["runs"] != "pass":
        stage = "ready"
    elif badges["checked"] != "pass":
        stage = "runs"
    elif badges["reproduces"] != "pass":
        stage = "checked"
    elif badges["agent-tested"] != "pass":
        stage = "reproduces"
    elif not any(x.get("pack_hash") == h and set(x.get("published") or {}) & PUBLIC_TARGETS
                 for x in (rel or {}).get("releases", [])):
        stage = "agent-tested"
    else:
        stage = "released"
    nxt = {
        "building": "finish the pack: " + (", ".join(k for k, v in comp.items() if not v) or f"fix {len(errs)} lint error(s)"),
        "ready": "run L1 (`rp verify " + pack.doi + "`)" + (" - last L1 failed" if badges["runs"] == "fail" else "")
                 + (" - last L1 is stale" if badges["runs"] == "stale" else ""),
        "runs": "critic review of every reproduced panel" + (" (revise requested)" if rv and _current(rv, h) and rv.get("verdict") == "revise" else ""),
        "checked": "PI sign-off (once per paper)" + (" - last sign-off rejected" if badges["reproduces"] == "fail" else ""),
        "reproduces": f"naive-user tests: {len(fams)}/{MIN_FAMILIES} agent families passed",
        "agent-tested": "release (version, changelog, archive DOI)",
        "released": "maintain: re-verify when sources change",
    }[stage]
    return {"doi": pack.doi, "title": pack.title, "slug": pack.slug, "version": pack.version, "pack_hash": h[:12],
            "stage": stage, "next": nxt, "badges": badges, "components": comp,
            "lint": {"errors": len(errs), "warnings": len(findings) - len(errs)},
            "l1": {"at": l1.get("at"), "pass": l1.get("pass"),
                   "recipes": {
                       k: {
                           "pass": v.get("pass"),
                           "seconds": v.get("seconds"),
                           "peak_rss_mb": v.get("peak_rss_mb"),
                           "panel": v.get("panel"),
                           "where": v.get("where"),
                           **({"recipe_hash": v["recipe_hash"]} if v.get("recipe_hash") else {}),
                           **({"rp_env_overrides": _entry_env_overrides(v)} if _entry_env_overrides(v) else {}),
                       }
                       for k, v in (l1.get("recipes") or {}).items()
                   }} if l1 else None,
            "review": {k: rv.get(k) for k in ("at", "by", "verdict", "note")} if rv else None,
            "signoff": {k: so.get(k) for k in ("at", "by", "decision", "note")} if so else None,
            "usertest": {"families": fams, "runs": [
                {k: r.get(k) for k in ("agent", "model", "at", "pass", "score", "seconds")}
                | ({"effort": r["effort"]} if r.get("effort") else {})
                for r in runs
            ]},
            "endorsed": {k: en.get(k) for k in ("by", "orcid", "at")} if en else None,
            "releases": [{k: x.get(k) for k in ("version", "built", "published")} | {"current": x.get("pack_hash") == h}
                         for x in (rel or {}).get("releases", [])]}


def tool_available(name):
    return shutil.which(name) is not None


def resources(pack, l1_root=None):
    """What running this pack costs, combining per-recipe needs with measured L1/HPC runs and usertest timings."""
    out_dirs = [Path(l1_root) / pack.slug] if l1_root else []
    nd = needs(pack, out_dirs=out_dirs)
    outputs_bytes = None
    if out_dirs and out_dirs[0].is_dir():
        outputs_bytes = sum(f.stat().st_size for f in out_dirs[0].rglob("*") if f.is_file())
    l1 = record(pack, "l1") or {}
    l1_cur = l1 if l1.get("pack_hash") == pack.content_hash() else {}
    recs = {}
    for r in nd["recipes"]:
        rid = r["id"]
        lr = (l1_cur.get("recipes") or {}).get(rid) or {}
        recs[rid] = {
            "data_bytes": r["data_bytes"],
            "memory_gb": r["memory_gb"],
            "gpu": r["gpu"],
            "minutes": r["minutes"],
            "measured": r["measured"],
            "seconds": r["seconds"],
            "peak_ram_mb": r["peak_rss_mb"],
            "where": lr.get("where"),
        }
    hpc_recipes = [r["id"] for r in nd["recipes"] if not fits_ci(pack, r)]
    ut = [r for r in ((record(pack, "usertest") or {}).get("runs") or [])
          if r.get("pass") and r.get("seconds") and r.get("version") == pack.version]
    agent_min = None
    if ut:
        m = sorted(r["seconds"] for r in ut)
        agent_min = [round(m[0] / 60), round(m[-1] / 60)]
    env_bytes = 300_000_000
    data_bytes = nd["totals"]["data_bytes"]
    return {
        "data_bytes": data_bytes,
        "env_bytes": env_bytes,
        "outputs_bytes": outputs_bytes,
        "disk_bytes": data_bytes + (outputs_bytes or 0) + env_bytes,
        "memory_gb": nd["totals"]["memory_gb"],
        "gpu": nd["totals"]["gpu"],
        "recipe_minutes": nd["totals"]["minutes"],
        "peak_ram_gb": nd["totals"]["memory_gb"] if any(r["measured"] for r in nd["recipes"]) else None,
        "agent_minutes": agent_min,
        "measured_on": l1_cur.get("platform"),
        "hpc_recipes": hpc_recipes,
        "recipes": recs,
    }
