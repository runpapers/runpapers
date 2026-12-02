"""L3 naive-user tests: a fresh agent session, in an empty folder, gets only the paper page's copy-prompt plus
the held-out questions. It must reproduce the first laptop-runnable panel and answer; we grade its answers.json and
the recipe's own target check. Runs the user's real CLIs headless (claude -p, agy -p, codex exec).

Supports external private held-out questions (`extra_evals` TOML outside the public repository): the naive agent is
graded on both public `evals/questions.toml` and private `extra_evals`, while committed `verify/usertest.json` records
only aggregate counts (`score`, `public_evals_passed`, `private_evals_passed`) and redacts private question IDs,
prompts, expected answers, and raw agent answers."""
import argparse
import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

from . import data, site
from .data import cache_root, migrate_usertest_dir
from .recipes import compare
from .registry import Registry, find_root, read_json, write_json
from .verify import family, fits_ci, now, vdir

VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def validate_effort(effort):
    """Validate and return a normalized effort level string from `VALID_EFFORTS`."""
    if effort is None:
        return None
    if not isinstance(effort, str):
        raise SystemExit(f"invalid effort level {effort!r} (expected one of: {', '.join(VALID_EFFORTS)})")
    val = effort.strip()
    if val not in VALID_EFFORTS:
        raise SystemExit(f"invalid effort level {effort!r} (expected one of: {', '.join(VALID_EFFORTS)})")
    return val


def resolve_model_effort(agent, model=None, effort=None):
    """Return `(clean_model, clean_effort)` for `agent`, validating effort levels.

    For `claude`, `model` may carry a `:effort` or `@effort` suffix (e.g. `claude-sonnet-5-5:high` or
    `claude-sonnet-5-5@high`); an explicit `effort` takes precedence when both are provided.
    """
    raw_model = None if model is None else str(model).strip()
    if raw_model == "":
        raw_model = None
    explicit_effort = validate_effort(effort) if effort is not None else None
    if agent != "claude":
        if explicit_effort is not None:
            raise SystemExit(f"effort level is only supported for agent 'claude' (got {agent!r})")
        return raw_model, None
    parsed_effort = None
    clean_model = raw_model
    if raw_model is not None and (":" in raw_model or "@" in raw_model):
        sep_idx = max(raw_model.rfind(":"), raw_model.rfind("@"))
        base = raw_model[:sep_idx].strip()
        suffix = raw_model[sep_idx + 1 :].strip()
        if not base:
            raise SystemExit(f"invalid model spec {model!r}: missing model name before effort suffix")
        parsed_effort = validate_effort(suffix)
        clean_model = base
    return clean_model, (explicit_effort if explicit_effort is not None else parsed_effort)


def parse_kv_flags(items, flag_name):
    """Parse repeatable `agent=value` CLI flags into `{agent: value}`."""
    out = {}
    for raw in items or ():
        if not isinstance(raw, str) or "=" not in raw:
            raise SystemExit(f"{flag_name} expects <agent>=<value>, got {raw!r}")
        k, v = raw.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise SystemExit(f"{flag_name} expects non-empty <agent>=<value>, got {raw!r}")
        out[k] = v
    return out


def _claude_cmd(prompt, model=None, effort=None):
    clean_model, clean_effort = resolve_model_effort("claude", model, effort)
    return (
        ["claude", "-p", prompt, "--dangerously-skip-permissions", "--output-format", "json"]
        + (["--model", clean_model] if clean_model else [])
        + (["--effort", clean_effort] if clean_effort else [])
    )


def _agy_cmd(prompt, model=None, effort=None):
    clean_model, _ = resolve_model_effort("agy", model, effort)
    return (
        ["agy", "-p", prompt, "--dangerously-skip-permissions", "--output-format", "json"]
        + (["--model", clean_model] if clean_model else [])
    )


def _codex_cmd(prompt, model=None, effort=None):
    clean_model, _ = resolve_model_effort("codex", model, effort)
    return (
        ["codex", "exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "-o", "last_message.txt"]
        + (["-m", clean_model] if clean_model else [])
        + [prompt]
    )


AGENTS = {
    "claude": _claude_cmd,
    "agy": _agy_cmd,
    "codex": _codex_cmd,
}


def build_agent_cmd(agent, prompt, models=None, efforts=None):
    """Build the subprocess command list for `agent` given `models` and `efforts` dicts."""
    if agent not in AGENTS:
        raise SystemExit(f"unknown agent {agent} (have {', '.join(AGENTS)})")
    clean_model, clean_effort = resolve_model_effort(agent, (models or {}).get(agent), (efforts or {}).get(agent))
    if clean_effort is not None:
        return AGENTS[agent](prompt, clean_model, clean_effort)
    return AGENTS[agent](prompt, clean_model)


KEEP_RUNS = 40


def _is_within(child, parent):
    return child == parent or parent in child.parents


def load_extra_evals(extra_evals, *, pack=None, reg_root=None, existing_ids=()):
    """Load and validate extra private held-out `[[question]]` entries from a TOML file path or list of dicts."""
    if extra_evals is None:
        return []
    if isinstance(extra_evals, (str, Path)):
        epath = Path(extra_evals).expanduser().resolve()
        if not epath.is_file():
            raise SystemExit(f"extra evals file not found: {epath}")
        if pack is not None and _is_within(epath, pack.dir.resolve()):
            raise SystemExit(f"extra private evals file must live outside the pack directory: {epath}")
        chk_root = Path(reg_root).resolve() if reg_root is not None else (find_root(pack.dir) if pack is not None else None)
        if chk_root is not None and _is_within(epath, chk_root.resolve()):
            raise SystemExit(f"extra private evals file must live outside the public RunPapers repository: {epath}")
        try:
            doc = tomllib.loads(epath.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise SystemExit(f"invalid extra evals TOML {epath}: {exc}") from exc
        raw_list = doc.get("question") or doc.get("questions") or []
    elif isinstance(extra_evals, (list, tuple)):
        raw_list = list(extra_evals)
    else:
        raise SystemExit(f"unsupported extra_evals type: {type(extra_evals).__name__}")

    if not raw_list:
        raise SystemExit("extra_evals contains no [[question]] entries")

    seen = set(existing_ids or ())
    out = []
    for idx, q in enumerate(raw_list):
        if not isinstance(q, dict):
            raise SystemExit(f"extra evals question[{idx}] must be a table/dict")
        qid = str(q.get("id") or "").strip()
        ask = str(q.get("ask") or "").strip()
        kind = str(q.get("kind", "number") or "number").strip()
        if not qid or not ask:
            raise SystemExit(f"extra evals question[{idx}] requires id and ask")
        if kind not in ("number", "text"):
            raise SystemExit(f"extra evals question[{idx}] unsupported kind {kind!r} (expected 'number' or 'text')")
        if kind == "number":
            if "answer" not in q or isinstance(q["answer"], bool) or not isinstance(q["answer"], (int, float)):
                raise SystemExit(f"extra evals question[{idx}] ({qid!r}) requires numeric answer")
        else:
            has_ans = "answer" in q and q["answer"] is not None and str(q["answer"]).strip() != ""
            raw_any = q.get("contains_any")
            if raw_any is not None and (
                not isinstance(raw_any, (list, tuple))
                or not raw_any
                or not all(isinstance(x, str) and x.strip() for x in raw_any)
            ):
                raise SystemExit(f"extra evals question[{idx}] ({qid!r}) contains_any must be a non-empty list of strings")
            has_any = bool(raw_any)
            if not (has_ans or has_any):
                raise SystemExit(f"extra evals question[{idx}] ({qid!r}) requires non-empty answer or contains_any")
        if qid in seen:
            raise SystemExit(f"duplicate question id {qid!r} in extra_evals")
        seen.add(qid)
        out.append(dict(q, id=qid, ask=ask, kind=kind))
    return out


def harness_prompt(card, base, questions):
    qs = "\n".join(f"- {q['id']}: {q['ask']}" for q in questions)
    return (site.copy_prompt(card, base) +
            "\n\n(Test run, so here are my answers in advance: run it here on this computer, in the current folder; "
            "my questions are below. Don't ask me anything; I'm not available.)\n"
            "After reproducing the panel, answer these questions with the paper's data. Write your answers to the file "
            "answers.json in the current folder as a JSON object {\"<question id>\": <answer>}, numbers as plain numbers "
            "(no units, no % sign):\n" + qs + "\n")


def grade(questions, answers):
    out = {}
    for q in questions:
        a = answers.get(q["id"])
        if q.get("kind", "number") == "number":
            try:
                a = float(str(a).replace(",", "").replace("%", "").strip()) if a is not None else None
            except ValueError:
                a = None
            ok, detail = compare(q["answer"], a, q.get("tolerance", {"rel": 0.02}))
        else:
            want = [w.lower() for w in (q.get("contains_any") or [str(q["answer"])])]
            ok = a is not None and any(w in str(a).lower() for w in want)
            detail = "contains expected text" if ok else f"{a!r} lacks {want}"
        out[q["id"]] = {"ok": ok, "answer": a, "detail": detail}
    return out


def _find_result(root, rid):
    hits = sorted(Path(root).rglob(f"out/{rid}/result.json"), key=lambda p: p.stat().st_mtime)
    return read_json(hits[-1]) if hits else None


def agent_env(base_env=None, *, created_dirs=None):
    """Sanitized environment for naive-user agent sessions, marked internal so runs never inflate public counts."""
    src = os.environ if base_env is None else base_env
    env = {
        k: v
        for k, v in src.items()
        if not k.startswith(("LAB_", "RUNPAPERS_HOME")) and k != "RP_INTAKE_SECRET"
    }
    env["RUNPAPERS_INTERNAL"] = "1"
    _, used_fb = data.temp_parent(env=env)
    if used_fb:
        run_tmp = data.mkdtemp(prefix="rp-agent-tmp-", env=env, force_cache=True)
        t = str(run_tmp)
        env["TMPDIR"] = t
        env["TEMP"] = t
        env["TMP"] = t
        if created_dirs is not None:
            created_dirs.append(run_tmp)
        else:
            atexit.register(data.cleanup_temp_dir, run_tmp, env=dict(src))
    return env


def _private_redaction_tokens(priv_questions, raw_answers=None, *, include_numeric=False):
    tokens = []
    for q in priv_questions:
        for val in (q.get("id"), q.get("ask"), *(q.get("contains_any") or [])):
            s = str(val or "").strip()
            if s:
                tokens.append(s)
        ans_v = q.get("answer")
        if isinstance(ans_v, str) and ans_v.strip():
            tokens.append(ans_v.strip())
        elif include_numeric and ans_v is not None and len(str(ans_v).strip()) >= 3:
            tokens.append(str(ans_v).strip())
        if raw_answers and q["id"] in raw_answers and raw_answers[q["id"]] is not None:
            ra = raw_answers[q["id"]]
            if isinstance(ra, str) and ra.strip():
                tokens.append(ra.strip())
            elif include_numeric and len(str(ra).strip()) >= 3:
                tokens.append(str(ra).strip())
    # Scrub longer strings first so substrings do not fragment longer secret prompts
    return sorted(set(tokens), key=len, reverse=True)


def _redact_public_entries(pub_graded, priv_questions):
    """When private held-out questions are active, persist only boolean `ok` flags per public question so raw agent
    free-text answers or failure details can never exfiltrate private prompt phrases or numbers into `usertest.json`."""
    if not priv_questions:
        return dict(pub_graded)
    return {qid: {"ok": bool(entry["ok"])} for qid, entry in pub_graded.items()}


def _scrub_private_traces(box_dir, priv_questions, raw_answers, pub_graded):
    """Scrub private question IDs, prompts, expected answers, and raw agent answers (case-insensitively and including
    JSON-escaped variants) from local `$RUNPAPERS_CACHE` box files."""
    if not box_dir.exists() or not priv_questions:
        return
    base_tokens = _private_redaction_tokens(priv_questions, raw_answers, include_numeric=True)
    expanded = set()
    for tok in base_tokens:
        expanded.add(tok)
        expanded.add(json.dumps(tok, ensure_ascii=False)[1:-1])
        expanded.add(json.dumps(tok, ensure_ascii=True)[1:-1])
    secrets_to_scrub = sorted((t for t in expanded if t), key=len, reverse=True)
    redacted_answers_doc = json.dumps(
        {qid: {"ok": bool(entry["ok"])} for qid, entry in pub_graded.items()},
        indent=1,
    ) + "\n"

    for fp in box_dir.rglob("*"):
        if not fp.is_file() or fp.suffix.lower() in (".png", ".jpg", ".pdf", ".gz", ".zip"):
            continue
        if fp.name == "answers.json":
            try:
                fp.write_text(redacted_answers_doc, encoding="utf-8")
                continue
            except OSError:
                pass
        try:
            txt = fp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        updated = txt
        for tok in secrets_to_scrub:
            updated = re.sub(re.escape(tok), "[REDACTED_PRIVATE_EVAL]", updated, flags=re.IGNORECASE)
        if updated != txt:
            fp.write_text(updated, encoding="utf-8")


def run(
    reg,
    pack,
    agents,
    models=None,
    timeout_min=45,
    record=True,
    quiet=False,
    keep=True,
    *,
    efforts=None,
    extra_evals=None,
    extra_evals_path=None,
):
    """Run each agent once; returns the list of run records (also appended to verify/usertest.json)."""
    models = dict(models or {})
    efforts = dict(efforts or {})
    for agent in agents:
        if agent not in AGENTS:
            raise SystemExit(f"unknown agent {agent} (have {', '.join(AGENTS)})")
    resolved_specs = {}
    for agent in set(agents) | set(models) | set(efforts):
        if agent not in AGENTS:
            raise SystemExit(f"unknown agent {agent} (have {', '.join(AGENTS)})")
        resolved_specs[agent] = resolve_model_effort(agent, models.get(agent), efforts.get(agent))
    pub_questions = list(pack.evals)
    priv_source = extra_evals if extra_evals is not None else extra_evals_path
    priv_questions = load_extra_evals(
        priv_source,
        pack=pack,
        reg_root=reg.root,
        existing_ids={q.get("id") for q in pub_questions if isinstance(q, dict) and q.get("id")},
    )
    all_questions = pub_questions + priv_questions

    if not pack.recipes:
        raise SystemExit("no recipe to test")
    ci_recs = [r for r in pack.recipes if fits_ci(pack, r)]
    rid = (ci_recs or pack.recipes)[0]["id"]
    # Serve a fresh site build on a free local port (including this unreleased pack), pointing install at this source tree.
    tmp = data.mkdtemp(prefix="rp-site-")
    httpd = None
    serving = False
    results = []
    croot = cache_root().resolve()
    try:
        httpd = site.serve(tmp, port=0, quiet=True)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        install = f"uvx --from {reg.root} runpapers"
        site.build(reg, out=tmp, base_url=base, install_cmd=install, include_unreleased=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        serving = True
        card = pack.card()
        prompt = harness_prompt(card, base, all_questions)
        disk_prompt = (
            harness_prompt(card, base, pub_questions)
            + (f"\n# [{len(priv_questions)} private held-out question(s) redacted]\n" if priv_questions else "")
        )
        for agent in agents:
            clean_model, clean_effort = resolved_specs[agent]
            if not shutil.which(agent):
                results.append({"agent": agent, "pass": False, "error": f"{agent} not installed", "at": now()})
                continue
            ut_base = migrate_usertest_dir(croot / "usertest", pack.doi)
            box = (ut_base / f"{agent}-{time.strftime('%Y%m%d-%H%M%S')}").resolve()
            box.mkdir(parents=True, exist_ok=True)
            (box / "PROMPT.txt").write_text(disk_prompt)
            if not quiet:
                print(f"[usertest] {agent}: running in {box} (timeout {timeout_min} min)")
            t0 = time.time()
            agent_tmps = []
            err = None
            cmd_argv = build_agent_cmd(agent, prompt, models, efforts)
            try:
                env = agent_env(created_dirs=agent_tmps)
                with open(box / "transcript.txt", "w") as tf:
                    try:
                        p = subprocess.run(cmd_argv, cwd=box, env=env, stdout=tf,
                                           stderr=subprocess.STDOUT, timeout=60 * timeout_min, stdin=subprocess.DEVNULL)
                        if p.returncode != 0:
                            err = f"exit {p.returncode}"
                    except subprocess.TimeoutExpired:
                        err = "timeout"
            finally:
                for d in agent_tmps:
                    data.cleanup_temp_dir(d)
            secs = round(time.time() - t0)
            ans_files = sorted(box.rglob("answers.json"), key=lambda p: p.stat().st_mtime)
            try:
                answers = json.loads(ans_files[-1].read_text()) if ans_files else {}
            except json.JSONDecodeError:
                answers, err = {}, (err or "answers.json is not valid JSON")
            if not isinstance(answers, dict):
                answers = {}

            pub_graded = grade(pub_questions, answers)
            priv_graded = grade(priv_questions, answers) if priv_questions else {}
            res = _find_result(box, rid)

            pub_ok = sum(1 for g in pub_graded.values() if g["ok"])
            pub_need = max(1, int(round(0.8 * len(pub_questions))))
            pub_pass = pub_ok >= pub_need

            priv_ok = sum(1 for g in priv_graded.values() if g["ok"])
            priv_pass = (priv_ok == len(priv_questions)) if priv_questions else True

            tot_ok = pub_ok + priv_ok
            tot_n = len(all_questions)
            rec_answers = _redact_public_entries(pub_graded, priv_questions)
            if priv_questions:
                for idx, (_, pg) in enumerate(priv_graded.items(), start=1):
                    rec_answers[f"private_{idx}"] = {"ok": bool(pg["ok"]), "private": True}

            rec = {
                "agent": agent,
                "family": family(agent),
                "model": clean_model or "default",
                **({"effort": clean_effort} if clean_effort else {}),
                "at": now(),
                "pack_hash": pack.content_hash(),
                "version": pack.version,
                "recipe": rid,
                "recipe_pass": bool(res and res.get("pass")),
                "answers": rec_answers,
                "score": f"{tot_ok}/{tot_n}",
                "public_evals_passed": f"{pub_ok}/{len(pub_questions)}",
                **({"private_evals_passed": f"{priv_ok}/{len(priv_questions)}", "private": True} if priv_questions else {}),
                "pass": bool(res and res.get("pass")) and pub_pass and priv_pass,
                "seconds": secs,
                "error": err,
                "run_id": str(box.relative_to(croot)),
            }   # transcript: $RUNPAPERS_CACHE/<run_id>/ (local only)
            results.append(rec)
            if not quiet:
                priv_msg = f" (private {rec['private_evals_passed']})" if priv_questions else ""
                print(f"[usertest] {agent}: {'PASS' if rec['pass'] else 'FAIL'} recipe={'ok' if rec['recipe_pass'] else 'no'} "
                      f"answers {rec['score']}{priv_msg} in {secs}s" + (f" ({err})" if err else ""))
            if priv_questions:
                _scrub_private_traces(box, priv_questions, answers, pub_graded)
            if not keep and rec["pass"]:
                shutil.rmtree(box, ignore_errors=True)
    finally:
        if httpd is not None:
            if serving:
                httpd.shutdown()
            if hasattr(httpd, "server_close"):
                httpd.server_close()
        data.cleanup_temp_dir(tmp)
    if record:
        path = vdir(pack) / "usertest.json"
        cur = read_json(path, {"runs": []})
        cur["runs"] = (cur.get("runs") or []) + [r for r in results if "pack_hash" in r]
        cur["runs"] = cur["runs"][-KEEP_RUNS:]
        write_json(path, cur)
    return results


def main(argv=None, out=None, err=None):
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    p = argparse.ArgumentParser(
        prog="python -m runpapers.usertest",
        description="Run clean-room multi-agent user tests (with optional redacted --extra-evals).",
    )
    p.add_argument("id", help="Pack DOI, PMID, or slug.")
    p.add_argument("--agents", default="claude,codex", help="Comma-separated agent CLIs (claude,agy,codex).")
    p.add_argument("--model", action="append", help="Per-agent model as agent=model (or claude=model:effort).")
    p.add_argument("--effort", action="append", help="Per-agent effort level as agent=effort (low, medium, high, xhigh, max).")
    p.add_argument("--extra-evals", help="Path to external private held-out questions TOML (never committed).")
    p.add_argument("--timeout", type=int, default=45, help="Per-agent timeout in minutes.")
    p.add_argument("--no-record", action="store_true", help="Do not append results to verify/usertest.json.")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = p.parse_args(argv)
    try:
        models = parse_kv_flags(args.model, "--model")
        efforts = parse_kv_flags(args.effort, "--effort")
        for ag in set(models) | set(efforts):
            if ag not in AGENTS:
                raise SystemExit(f"unknown agent {ag} (have {', '.join(AGENTS)})")
            resolve_model_effort(ag, models.get(ag), efforts.get(ag))
        root = find_root()
        if root is None:
            raise SystemExit("no RunPapers registry found (set RUNPAPERS_HOME or run inside registry)")
        reg = Registry(root)
        pk = reg.pack(args.id)
        agent_list = [a.strip() for a in args.agents.split(",") if a.strip()]
        res = run(
            reg,
            pk,
            agent_list,
            models=models,
            efforts=efforts,
            timeout_min=args.timeout,
            record=not args.no_record,
            quiet=args.json,
            extra_evals=args.extra_evals,
        )
        if args.json:
            print(json.dumps(res, indent=1), file=out)
        return 0 if (res and all(r.get("pass") for r in res)) else 1
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        print(str(exc), file=err)
        return 1


if __name__ == "__main__":
    sys.exit(main())
