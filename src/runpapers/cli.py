"""rp: the RunPapers command line. The same tool serves scientists' agents (get, run, request) and
maintainers' agents (new, lint, verify, review, signoff, usertest, site, ops). Add --json for machine output."""
import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, data, ids, spec
from .registry import Registry, find_root


def out(obj, as_json, text=None):
    if as_json:
        print(json.dumps(obj, indent=1, default=str))
    elif text is not None:
        print(text)
    else:
        print(json.dumps(obj, indent=1, default=str))


def reg_():
    return Registry()


def pack_or_workspace(ident):
    """In a workspace (rp get folder) with no id: that pack. Otherwise the registry pack."""
    from .workspace import load_workspace
    if not ident:
        ws, pk, meta = load_workspace()
        if not ws:
            raise SystemExit("not inside a RunPapers workspace; give a DOI/PMID or `cd` into the folder `rp get` made")
        return pk, Path(meta["data_dir"]), ws / "out", ws
    reg = reg_()
    pk = reg.pack(ident)
    from .ops import l1_out
    return pk, data.data_dir(pk.doi), l1_out(reg, pk).parent / (l1_out(reg, pk).name + "-manual"), None


# --------------------------------------------------------------------------- user-facing
def c_get(a):
    from .workspace import get
    target, notes = get(
        a.id,
        dest=a.dir,
        source=a.source,
        fetch_data=bool(getattr(a, "fetch_data", False)),
        rp_cmd=a.rp_cmd,
        version=getattr(a, "pack_version", None),
        unreleased=bool(getattr(a, "unreleased", False)),
    )
    out({"workspace": str(target), "notes": notes}, a.json, f"Ready: {target}\nNext: cd {target} and read SKILL.md")


def c_recipes(a):
    pk, *_ = pack_or_workspace(a.id)
    rows = [{"id": r["id"], "panel": r.get("panel"), "title": r.get("title"), **pk.recipe_needs(r)} for r in pk.recipes]
    out(rows, a.json, "\n".join(
        f"{r['id']:14} {(r['panel'] or ''):12} {r['memory_gb']:g}G {'GPU' if r['gpu'] else 'CPU'} {r['minutes']:g}m  {r['title']}"
        for r in rows
    ))


def c_needs(a):
    from . import site, verify
    pk, _, _, ws = pack_or_workspace(a.id)
    if ws is not None:
        out_dirs = [ws / "out"]
    else:
        from .ops import l1_out
        reg = reg_()
        base_l1 = l1_out(reg, pk)
        out_dirs = [base_l1, base_l1.parent / (base_l1.name + "-manual")]
    nd = verify.needs(pk, out_dirs=out_dirs)
    t = nd["totals"]
    lines = [f"{nd['doi']} (v{nd['version']})"]
    for r in nd["recipes"]:
        src = "measured" if r["measured"] else "estimated"
        lines.append(f"  {r['id']:14} {(r['panel'] or ''):12} {site.fmt_bytes(r['data_bytes']):>9}  "
                     f"{r['memory_gb']:g} GB RAM  {'GPU' if r['gpu'] else 'no GPU':6}  {r['minutes']:g} min ({src})")
    lines.append(f"  {'total':14} {'(unique data)':12} {site.fmt_bytes(t['data_bytes']):>9}  "
                 f"{t['memory_gb']:g} GB RAM  {'GPU' if t['gpu'] else 'no GPU':6}  {t['minutes']:g} min")
    out(nd, a.json, "\n".join(lines))


_WS_WRAP = frozenset({".runpapers.json", "out", "analyses", "data", ".rp-incoming", "AGENTS.md", "CLAUDE.md", "GEMINI.md"})


def _stage_ws_sandbox(ws, pk, audit_marker):
    import shutil
    from . import recipes
    from .registry import Pack, read_json, sha256_file

    ws_abs = ws.resolve()
    tmp = data.mkdtemp(prefix="rp-ws-sb-").resolve()
    sp, so = tmp / "pack", tmp / "out"
    sp.mkdir(); so.mkdir()
    try:
        for root_s, dirs, files in os.walk(ws_abs, followlinks=False):
            cur = Path(root_s)
            if cur == ws_abs:
                dirs[:] = [d for d in dirs if d not in _WS_WRAP and not d.startswith(".")]
            for name in (*dirs, *files):
                if cur == ws_abs and (name in _WS_WRAP or name.startswith(".")):
                    continue
                ep = cur / name
                if ep.is_symlink() or not recipes._is_within(ep.resolve(), ws_abs):
                    raise SystemExit(f"symlink forbidden in sandbox pack_dir: {ep}")
                if ep.is_file():
                    dst = sp / ep.relative_to(ws_abs)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ep, dst, follow_symlinks=False)
        run_pk = Pack(sp)
        marker_ok = False
        if audit_marker:
            src_root = (read_json(ws_abs / ".runpapers.json") or {}).get("source")
            src_dir = Path(str(src_root)) if src_root else None
            if not (src_dir and (src_dir / "runpapers.toml").is_file()):
                raise SystemExit("--audit-marker in a standalone workspace requires a local source registry; pass --code-audit-ok")
            reg_pk = Registry(src_dir).pack(pk.doi)
            recipes.verify_code_audit(reg_pk, audit_marker=audit_marker)
            if not all((reg_pk.dir / rel).is_file() and sha256_file(sp / rel) == sha256_file(reg_pk.dir / rel) for rel in run_pk.files()):
                raise SystemExit("workspace pack files differ from audited registry pack; re-audit or pass --code-audit-ok")
            marker_ok = True
        return tmp, sp, so, run_pk, marker_ok
    except BaseException:
        data.cleanup_temp_dir(tmp)
        raise


def c_run(a):
    import shutil
    from . import recipes
    if len(a.args) >= 2:
        ident, rid = a.args[0], a.args[1]
    elif len(a.args) == 1:
        ident, rid = (a.args[0], None) if a.all else (None, a.args[0])
    else:
        ident, rid = None, None
    pk, dd, out_root, ws = pack_or_workspace(ident)
    todo = [r["id"] for r in pk.recipes] if a.all else [rid]
    if not todo or todo == [None]:
        raise SystemExit("which recipe? `rp recipes` lists them")
    use_sandbox = "apptainer" if (getattr(a, "apptainer", False) or getattr(a, "apptainer_image", None)) else None
    disable_net = False if getattr(a, "no_net_isolation", False) else "auto"
    raw_marker = getattr(a, "audit_marker", None)
    audit_ok = bool(getattr(a, "code_audit_ok", False))
    ws_tmp, sp, run_out, run_pk = None, None, out_root, pk
    if ws is not None and use_sandbox:
        ws_tmp, sp, run_out, run_pk, marker_verified = _stage_ws_sandbox(ws, pk, raw_marker)
        if marker_verified:
            audit_ok, raw_marker = True, None
    res = []
    try:
        for r in todo:
            r_obj = run_pk.recipe(r)
            only = set(r_obj["data"]) if "data" in r_obj else None
            data.fetch(run_pk, only=only, quiet=a.json, dest_dir=dd)
            rr = recipes.run(
                run_pk,
                r,
                dd,
                run_out,
                ci=a.ci and not use_sandbox,
                pack_dir=sp,
                quiet=a.json,
                sandbox=use_sandbox,
                apptainer_image=getattr(a, "apptainer_image", None),
                code_audit_ok=audit_ok,
                audit_marker=raw_marker,
                allow_local_fallback=bool(getattr(a, "allow_local_fallback", False)),
                disable_network=disable_net,
            )
            if ws_tmp is not None and (run_out / r).is_dir():
                dst = out_root / r
                shutil.rmtree(dst, ignore_errors=True)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(run_out / r, dst)
                rr["log"] = str(dst / "run.log")
            res.append(rr)
    finally:
        if ws_tmp is not None:
            data.cleanup_temp_dir(ws_tmp)
    out(res if len(res) > 1 else res[0], a.json, None if a.json else "\n".join(f"{r['recipe']}: {'PASS' if r['pass'] else 'FAIL'} -> {Path(r['log']).parent}" for r in res))
    sys.exit(0 if all(r["pass"] for r in res) else 1)


def c_fetch(a):
    pk, dd, *_ = pack_or_workspace(a.id)
    only = set(pk.recipe(a.recipe).get("data", [])) if getattr(a, "recipe", None) else None
    paths, notes = data.fetch(pk, only=only, quiet=a.json, dest_dir=dd)
    out({"files": paths, "notes": notes}, a.json, "\n".join([f"{k}: {v}" for k, v in paths.items()] + notes))


def _public_request(a):
    """Outside the registry (a scientist's computer): give the GitHub link that files the request or votes on it."""
    from . import catalog
    res = catalog.open_catalog(getattr(a, "source", None)).request_paper(a.id, note=getattr(a, "note", "") or "", resolve_online=True)
    how = "add a thumbs-up to the existing request" if res.get("existing_issue") else "send the request (it takes a free GitHub account)"
    out(res, a.json, f"{res['doi']}: open this link to {how}:\n{res['issue_url']}")


def c_request(a):
    from . import requests_log
    from .registry import find_root
    if find_root() is None:
        return _public_request(a)
    reg = reg_()
    res = requests_log.request(reg, a.id, note=a.note or "", by=a.by)
    res["issue_url"] = requests_log.issue_url(reg.config.get("publish", {}).get("github_repo", "runpapers/runpapers"), res["doi"], a.note or "")
    out(res, a.json)


def c_vote(a):
    from . import requests_log
    from .registry import find_root
    if find_root() is None:
        return _public_request(a)
    out(requests_log.vote(reg_(), a.id, by=a.by), a.json)


def c_requests(a):
    from . import requests_log
    if a.sync:
        n = len(requests_log.sync_github(reg_()))
        if not a.json:
            print(f"synced {n} request issue(s) from GitHub")
    if getattr(a, "action", "list") == "inbox-prompts":
        if a.limit < 0:
            raise SystemExit("--limit must be >= 0")
        prompts = requests_log.inbox_prompts(reg_(), limit=a.limit, intake_path=getattr(a, "intake", None))
        lines = []
        if prompts["shortlist"]:
            lines.append(f"Weekly shortlist: {prompts['shortlist']['rec']}")
        for np_item in prompts["not_possible"]:
            lines.append(f"Not possible confirmation ({np_item['doi']}): {np_item['question']}")
        out(prompts, a.json, "\n".join(lines) or "no pending request decisions")
        return
    if getattr(a, "action", "list") == "rank":
        if a.limit < 0:
            raise SystemExit("--limit must be >= 0")
        ranked = requests_log.rank(reg_(), limit=a.limit, intake_path=getattr(a, "intake", None))
        lines = []
        if ranked["needs_triage"]:
            lines.append(f"Needs triage / confirmation ({len(ranked['needs_triage'])}):")
            for item in ranked["needs_triage"]:
                flag = "awaiting Not possible confirmation" if item["needs_not_possible_confirmation"] else item["triage_state"]
                lines.append(f"  {item['votes']:3}  [{flag}]  {item['doi']}  {item['title']}")
        lines.append(f"Ready to pack ({len(ranked['ready'])}, recommending top {ranked['limit']}):")
        for item in ranked["ready"]:
            star = "*" if item["rank"] <= ranked["limit"] else " "
            col = item["collection"] or "-"
            lines.append(
                f" {star}{item['rank']:2}. {item['votes']:3} votes  col={col}  "
                f"panels={item['open_reproducible_panels']}/{item['data_backed_panels']}  "
                f"{item['compute_profile']:7}  {item['doi']}  {item['title']}"
            )
        if not ranked["ready"] and not ranked["needs_triage"]:
            lines = ["no open requests"]
        out(ranked, a.json, "\n".join(lines))
        return
    rows = requests_log.summary(reg_(), intake_path=getattr(a, "intake", None))
    out(rows, a.json, "\n".join(f"{r['votes']:3}  {r['status']:22} {r['doi']}  {r['title'] or ''}" for r in rows) or "no requests")


def c_triage(a):
    from . import triage
    argv = [a.triage_cmd]
    if getattr(a, "doi", None):
        argv.append(a.doi)
    if getattr(a, "all", False):
        argv.append("--all")
    if getattr(a, "root", None):
        argv.extend(["--root", a.root])
    if getattr(a, "json", False):
        argv.append("--json")
    rc = triage.main(argv)
    if rc:
        sys.exit(rc)


# --------------------------------------------------------------------------- identity
def c_resolve(a):
    if a.online:
        from .newpack import resolve_online
        out(resolve_online(a.id), True)
        return
    root = find_root()
    doi = Registry(root).resolve(a.id) if root else None
    if not doi:
        kind, val = ids.parse_id(a.id)
        doi = val if kind == "doi" else None
    slug = ids.doi_slug(doi) if doi else None
    out({"input": a.id, "doi": doi, "path": slug, "name": slug},
        a.json, f"{doi}  (as a name: {slug})" if doi else f"{a.id}: not in this registry; try --online")


def c_list(a):
    from .ops import board
    b = board(reg_())
    out(b["papers"], a.json, "\n".join(f"{r['stage']:13} {(r.get('short') or '')[:28]:28} {r['doi']:32} {(r.get('title') or '')[:60]}" for r in b["papers"]))


def c_show(a):
    from .verify import status
    reg = reg_()
    pk = reg.pack(a.id)
    out({**pk.card(), "status": status(pk), "dir": str(pk.dir)}, True)


def c_search(a):
    from . import catalog, search
    cat = catalog.open_catalog(a.source)
    hits = search.search_entries(
        cat.entries(include_planned=not a.no_planned),
        query=" ".join(a.query or []),
        species=a.species or (),
        tissue_cell=[*(a.tissue_cell or ()), *(a.tissue or ())],
        data_type=[*(a.data_type or ()), *(a.assay or ())],
        disease=a.disease or (),
        cell_types=a.cell_type or (),
        genes=a.gene or (),
        collection=a.collection or (),
        min_stage=a.min_stage,
        include_planned=not a.no_planned,
        sort=a.sort,
        voc=cat.vocab(),
        limit=a.limit,
    )
    rows = [{"score": sc, **{k: e.get(k) for k in ("doi", "pmid", "title", "first_author", "journal", "year", "slug",
                                                   "packed", "status", "status_reason", "votes", "issue_url",
                                                   "stage", "badges", "tags", "profile", "data_terms", "published_at", "usage")}}
            for sc, e in hits]
    txt = "\n".join(
        f"{(r.get('status') or r.get('stage') or 'available'):13} {(r.get('slug') or ''):16} {r['doi']:32} {(r.get('title') or '')[:60]}"
        for r in rows
    ) or "no matches"
    out(rows, a.json, txt)


def c_mcp(a):
    from . import catalog, mcp_server
    cat = catalog.open_catalog(a.source)
    if a.transport == "streamable-http":
        mcp_server.serve_streamable_http(cat, host=a.host, port=a.port)
    else:
        mcp_server.serve_stdio(cat)


SKILL_AGENT_PATHS = {
    "claude": Path(".claude/skills/runpapers/SKILL.md"),
    "codex": Path(".agents/skills/runpapers/SKILL.md"),
    "gemini": Path(".gemini/skills/runpapers/SKILL.md"),
}


def bundled_skill_path():
    repo_root = Path(__file__).resolve().parents[2]
    repo_skill = repo_root / "skills" / "runpapers" / "SKILL.md"
    if (repo_root / "pyproject.toml").is_file() and repo_skill.is_file():
        return repo_skill
    pkg_skill = Path(__file__).resolve().parent / "_skills" / "runpapers" / "SKILL.md"
    if pkg_skill.is_file():
        return pkg_skill
    raise SystemExit("bundled RunPapers SKILL.md not found")


def install_skill(agents=None, dest=None):
    raw_agents = list(agents) if agents else ["all"]
    if "all" in raw_agents:
        selected = list(SKILL_AGENT_PATHS)
    else:
        selected = [k for k in SKILL_AGENT_PATHS if k in raw_agents]
    root = Path(dest).expanduser() if dest is not None else Path.home()
    content = bundled_skill_path().read_text(encoding="utf-8")
    written = []
    for agent in selected:
        target = root / SKILL_AGENT_PATHS[agent]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(str(target))
    return {"skill": "runpapers", "dest": str(root), "agents": selected, "files": written}


def c_skill(a):
    if a.skill_cmd != "install":
        raise SystemExit(f"unknown skill action: {a.skill_cmd}")
    res = install_skill(agents=a.agent, dest=a.dest)
    txt = "\n".join(f"installed {ag}: {fp}" for ag, fp in zip(res["agents"], res["files"]))
    out(res, a.json, txt)


def c_meeting(a):
    import shutil
    from . import meeting
    rp_cmd = a.rp_cmd or os.environ.get("RUNPAPERS_RP_CMD") or ("rp" if shutil.which("rp") else "uvx runpapers")
    target, manifest = meeting.build_meeting(
        a.topic,
        papers=a.papers or (),
        collection=a.collection,
        species=a.species or (),
        tissues=a.tissue or (),
        assays=a.assay or (),
        cell_types=a.cell_type or (),
        genes=a.gene or (),
        max_papers=a.max_papers,
        min_stage=a.min_stage,
        fetch_data=bool(getattr(a, "fetch_data", False)),
        dest=a.dir,
        source=a.source,
        rp_cmd=rp_cmd,
        quiet=a.json,
    )
    txt = (f"Ready: {target} ({len(manifest['packs'])} pack(s): {', '.join(p['slug'] for p in manifest['packs'])})\n"
           f"Next: cd {target} and read MEETING.md")
    out(manifest, a.json, txt)


# --------------------------------------------------------------------------- building and verification
def c_new(a):
    from .newpack import resolve_online, scaffold
    reg = reg_()
    meta = resolve_online(a.id) if a.online else None
    d = scaffold(reg, a.id, meta=meta, collection=a.collection)
    out({"dir": str(d)}, a.json, f"scaffolded {d}\nnext: fill pack.toml [[data]]/[[recipes]], targets.toml, SKILL.md, evals/questions.toml; then `rp lint`")


def _targets(a):
    reg = reg_()
    return reg, (reg.packs() if a.all else [reg.pack(a.id)])


def c_lint(a):
    if getattr(a, "pr", None):
        root = find_root() or Path.cwd()
        findings = spec.lint_pr(root, a.pr)
        rows = [{"severity": s, "code": c, "message": m} for s, c, m in findings]
        bad = len(spec.errors(findings))
        if a.json:
            out(rows, True)
        elif not rows:
            print("pr diff ok")
        else:
            for x in rows:
                stream = sys.stderr if x["severity"] == "error" else sys.stdout
                print(f"{x['severity']:5} {x['code']}: {x['message']}", file=stream)
        sys.exit(1 if bad else 0)
    reg, packs = _targets(a)
    res, bad = {}, 0
    by_slug = {}
    for d in [p.doi for p in reg.packs()] + list(reg.planned()):
        by_slug.setdefault(ids.doi_slug(d), set()).add(d)
    for pk in packs:
        f = spec.lint(pk, expected_dir=reg.pack_dir(pk.doi))
        twins = by_slug.get(pk.slug, set()) - {pk.doi}
        if twins:
            f.append(("error", "slug.collision", f"{pk.slug} is also the name of {', '.join(sorted(twins))}"))
        res.setdefault(pk.doi, []).extend({"severity": s, "code": c, "message": m} for s, c, m in f)
        bad += len(spec.errors(f))
    if a.all:
        for k, cf in spec.lint_collections(reg).items():
            if k == "vocab" and packs:
                continue   # already reported on each pack above
            res[k] = [{"severity": s, "code": c, "message": m} for s, c, m in cf]
            bad += len(spec.errors(cf))
    out(res, a.json, "\n".join(f"{d}: " + ("ok" if not v else "\n  " + "\n  ".join(f"{x['severity']:5} {x['code']}: {x['message']}" for x in v)) for d, v in res.items()))
    sys.exit(1 if bad else 0)


def c_verify(a):
    from .ops import l1_out
    from .verify import record_run, run_l1
    use_sandbox = "apptainer" if (getattr(a, "apptainer", False) or getattr(a, "apptainer_image", None)) else None
    disable_net = False if getattr(a, "no_net_isolation", False) else "auto"
    if a.record:
        if use_sandbox:
            raise SystemExit("--apptainer executes recipes directly; omit --record or record completed outputs separately")
        if a.all:
            raise SystemExit("--record applies to a single paper")
        reg = reg_()
        pk = reg.pack(a.id)
        rec = record_run(pk, a.record, where=a.where, keep_out=l1_out(reg, pk))
        v = {"pass": rec["pass"], "recipes": {k: x["pass"] for k, x in rec["recipes"].items()}, "notes": rec["notes"]}
        out({pk.doi: v}, a.json, f"{'PASS' if v['pass'] else 'RECORDED'} L1 {pk.doi} {v['recipes']}"
            + (("\n  " + "\n  ".join(v["notes"])) if v["notes"] else ""))
        sys.exit(0 if all(x["pass"] for x in rec["recipes"].values()) else 1)
    if a.level == "L0" and use_sandbox:
        raise SystemExit("--apptainer requires --level L1")
    reg, packs = _targets(a)
    res = {}
    for pk in packs:
        if a.level == "L0":
            f = spec.lint(pk, expected_dir=reg.pack_dir(pk.doi))
            res[pk.doi] = {"pass": not spec.errors(f), "errors": len(spec.errors(f))}
        else:
            rec = run_l1(
                pk,
                ci=not a.no_cap and not use_sandbox,
                quiet=a.json,
                keep_out=l1_out(reg, pk),
                sandbox=use_sandbox,
                apptainer_image=getattr(a, "apptainer_image", None),
                code_audit_ok=bool(getattr(a, "code_audit_ok", False)),
                audit_marker=getattr(a, "audit_marker", None),
                allow_local_fallback=bool(getattr(a, "allow_local_fallback", False)),
                disable_network=disable_net,
            )
            res[pk.doi] = {"pass": rec["pass"], "recipes": {k: v["pass"] for k, v in rec["recipes"].items()}, "notes": rec["notes"],
                           "lint_errors": len(spec.errors([tuple(x) for x in rec["lint"]]))}
    out(res, a.json, "\n".join(f"{'PASS' if v['pass'] else 'FAIL'} {a.level} {d} {v.get('recipes', '')}" for d, v in res.items()))
    sys.exit(0 if all(v["pass"] for v in res.values()) else 1)


def c_status(a):
    from .verify import status
    reg, packs = _targets(a)
    rows = [status(pk) for pk in packs]
    out(rows if a.all else rows[0], a.json, "\n".join(
        f"{r['doi']}  [{r['stage']}]  " + " ".join(f"{k}:{v}" for k, v in r["badges"].items()) + f"\n  next: {r['next']}" for r in rows))


def c_review(a):
    from .verify import record_review
    reg = reg_()
    pk = reg.pack(a.id)
    figs = dict(x.split("=", 1) for x in (a.fig or []))
    out(record_review(pk, a.verdict, a.by, a.note or "", figs), a.json, f"review recorded: {a.verdict} by {a.by}")


def c_signoff(a):
    from .verify import record_signoff
    reg = reg_()
    pk = reg.pack(a.id)
    rej = dict(x.split("=", 1) if "=" in x else (x, "") for x in (a.reject_fig or []))
    dec = "approve" if a.approve else "reject"
    out(record_signoff(pk, dec, a.by, a.note or "", rej), a.json, f"sign-off recorded: {dec} by {a.by}")


def c_endorse(a):
    from .verify import record_endorsement
    pk = reg_().pack(a.id)
    out(record_endorsement(pk, a.by, a.orcid, a.note or ""), a.json)


def c_gallery(a):
    from .ops import gallery
    reg = reg_()
    d = gallery(reg, reg.pack(a.id), a.refs)
    out({"dir": str(d), "html": str(d / "index.html")}, a.json, str(d / "index.html"))


def c_figures(a):
    from . import figures
    reg = reg_()
    pk = reg.pack(a.id)
    res = figures.build_pdf(
        reg,
        pk,
        out=a.out,
        review=bool(a.review),
        version=a.pack_version,
        refs_dir=a.refs,
        published_dir=a.published_dir,
    )
    out(
        res,
        a.json,
        f"built {res['mode']} figures PDF ({res['pages']} pages, {res['bytes'] / 1e6:.2f} MB): {res['path']}",
    )


def c_usertest(a):
    from . import usertest
    models = usertest.parse_kv_flags(a.model, "--model")
    efforts = usertest.parse_kv_flags(getattr(a, "effort", None), "--effort")
    for ag in set(models) | set(efforts):
        if ag not in usertest.AGENTS:
            raise SystemExit(f"unknown agent {ag} (have {', '.join(usertest.AGENTS)})")
        usertest.resolve_model_effort(ag, models.get(ag), efforts.get(ag))
    reg = reg_()
    pk = reg.pack(a.id)
    res = usertest.run(
        reg,
        pk,
        [x.strip() for x in a.agents.split(",") if x.strip()],
        models=models,
        efforts=efforts,
        timeout_min=a.timeout,
        record=not a.no_record,
        quiet=a.json,
        extra_evals=getattr(a, "extra_evals", None),
    )
    out(res, a.json, None if not a.json else None)
    sys.exit(0 if (res and all(r.get("pass") for r in res)) else 1)


# --------------------------------------------------------------------------- releases and publishing
def c_release(a):
    from . import release
    if a.action == "hold":
        release.require_maintainer_env("rp release hold")
        reg = reg_()
        pk = reg.pack(a.id)
        res = release.hold(
            pk,
            reason=getattr(a, "reason", None),
            clear=bool(getattr(a, "clear", False)),
            by=getattr(a, "by", None) or "RunPapers",
        )
        h = res["hold"]
        txt = (
            f"{res['doi']}: release hold cleared"
            if not h["active"]
            else f"{res['doi']}: placed on release hold ({h['reason']})"
        )
        out(res, a.json, txt)
        return
    reg = reg_()
    pk = reg.pack(a.id)
    if a.action == "drop-draft":
        res = release.drop_zenodo_draft(pk, sandbox=bool(getattr(a, "sandbox", False)))
        did = res["dropped_draft_id"]
        txt = (
            f"{res['doi']}: dropped recorded {res['kind']} draft {did}"
            if did is not None
            else f"{res['doi']}: no recorded {res['kind']} draft"
        )
        out(res, a.json, txt)
        return
    if a.action == "check":
        r = release.readiness(reg, pk)
        out({k: v for k, v in r.items() if k != "status"} | {"current": release.current(pk)}, a.json,
            "\n".join(f"{'ok ' if ok else 'NO '} {k}" for k, ok in r["checks"].items()) + f"\nready: {r['ready']}")
    else:
        e = release.build(reg, pk, a.version, force=a.force)
        out(
            e,
            a.json,
            f"built v{e['version']}: {e['zip']} ({e['zip_bytes'] / 1e6:.1f} MB) + "
            f"{e['figures_pdf']} ({e['figures_pdf_pages']} pages, {e['figures_pdf_bytes'] / 1e6:.1f} MB)",
        )


def c_publish(a):
    from . import release
    reg = reg_()
    pk = reg.pack(a.id)
    fn = {"zenodo": lambda: release.publish_zenodo(reg, pk, sandbox=a.sandbox, publish=not a.draft),
          "huggingface": lambda: release.publish_hf(reg, pk, private=a.private), "github": lambda: release.publish_github(reg, pk)}[a.target]
    out(fn(), a.json)


# --------------------------------------------------------------------------- site and operations
def c_site(a):
    from . import site
    reg = reg_()
    inc = bool(getattr(a, "include_unreleased", False))
    intake_p = getattr(a, "intake", None)
    if a.action == "build":
        d, n = site.build(reg, out=a.out, base_url=a.base_url, install_cmd=a.install, include_unreleased=inc, intake_path=intake_p)
        out({"dir": str(d), "papers": n}, a.json, f"built {n} paper page(s) into {d}")
    else:
        d = Path(a.out or reg.root / "build" / "site")
        if not d.is_dir() or inc:
            site.build(reg, out=d, base_url=f"http://{a.host}:{a.port}", include_unreleased=inc, intake_path=intake_p)
        httpd = site.serve(d, a.host, a.port)
        print(f"serving {d} at http://{a.host}:{a.port}/  (Ctrl-C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


def c_stats(a):
    from . import stats
    reg = reg_()
    res = stats.pull(
        reg,
        date_str=a.date,
        stats_dir=a.stats_dir,
        out_path=a.out,
        force_backfill=bool(a.force_backfill),
        skip_degraded_daily=bool(getattr(a, "skip_degraded_daily", False)),
        sync_requests=bool(a.sync_requests),
        intake_path=getattr(a, "intake", None),
    )
    annotate_gh = os.environ.get("RP_GITHUB_ANNOTATE", "").strip() == "1"
    for w in res.get("warnings") or ():
        clean_w = " ".join(str(w).split())
        print(f"warning: {clean_w}", file=sys.stderr)
        if annotate_gh:
            esc_w = clean_w.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::warning title=RunPapers usage stats::{esc_w}", file=sys.stderr)
    spikes_note = f"  ({len(res['held_spikes'])} held spike(s))" if res["held_spikes"] else ""
    txt = (
        f"stats {res['date']}: {'wrote' if res['daily_written'] else 'kept'} {res['daily_file']} · "
        f"{res['events_appended']} status transition(s) · {res['stats_file']}{spikes_note}"
    )
    out(res, a.json, txt)


def c_intake(a):
    from . import intake
    try:
        if a.intake_cmd in ("pull", "sync"):
            res = intake.pull_intake(repo=a.repo, base_url=a.base_url, outbox=a.outbox)
            txt = (
                f"intake pull: {len(res['staged_requests'])} staged, {len(res['already_staged'])} already staged, "
                f"{len(res['duplicates'])} duplicate(s), {len(res.get('known') or [])} already planned or available (counted as votes), "
                f"{res['pending_comments']} pending comment(s) (outbox: {res['outbox']})"
            )
        elif a.intake_cmd == "queue":
            res = intake.fetch_queue(base_url=a.base_url)
            txt = (
                f"intake queue: {len(res['pending_requests'])} pending request(s), "
                f"{len(res['pending_comments'])} pending comment(s), {len(res['screened_comments'])} screened comment(s)"
            )
        elif a.intake_cmd == "screen":
            res = intake.screen_comment(a.id, screen_note=a.note or "", base_url=a.base_url)
            txt = f"screened {a.id}: {res.get('status', 'screened')}"
        elif a.intake_cmd == "approve":
            res = intake.approve_comment(a.id, screen_note=a.note, base_url=a.base_url)
            txt = f"approved {a.id}: {res.get('status', 'approved')}"
        elif a.intake_cmd == "reject":
            res = intake.reject_item(item_id=a.id, doi=a.doi, base_url=a.base_url)
            txt = f"rejected {a.id or a.doi}: deleted={res.get('deleted')}"
        elif a.intake_cmd == "problem-issue":
            res = intake.stage_problem_issue(a.id, repo=a.repo, outbox=a.outbox, screen_note=a.note, base_url=a.base_url)
            txt = f"staged pack-problem draft {res['draft_id']} -> {res['draft_path']}"
        elif a.intake_cmd == "mark-opened":
            res = intake.record_sent_issue(
                a.url,
                draft_id=a.draft_id,
                doi=a.doi,
                comment_id=a.comment_id,
                outbox=a.outbox,
                base_url=a.base_url,
            )
            txt = f"recorded issue {res['github_issue_url']}"
        elif a.intake_cmd == "export":
            res = intake.export_public(out_path=a.out, base_url=a.base_url)
            n_comments = sum(len(v) for v in (res.get("approved_comments") or {}).values())
            txt = f"exported {len(res.get('votes') or {})} vote total(s) and {n_comments} approved comment(s)" + (f" -> {a.out}" if a.out else "")
        else:
            raise SystemExit(f"unknown intake action: {a.intake_cmd}")
    except intake.IntakeError as e:
        raise SystemExit(f"intake error: {e}")
    out(res, a.json, txt)


def c_outbox(a):
    from . import intake, outbox
    try:
        cmd_name = a.outbox_cmd
        if cmd_name == "propose":
            slots = outbox._parse_slots_args(a.slots, a.slot)
            res = outbox.propose(
                a.action,
                repo=a.repo,
                number=a.number,
                opener_login=a.opener_login,
                template_id=a.template_id,
                slots=slots,
                title=a.title,
                body=a.body,
                labels=a.labels,
                category=a.category,
                evidence=a.evidence,
                draft_id=a.draft_id,
                outbox=a.outbox,
            )
            txt = f"queued {res['id']} ({res['action']} · {res['category']})"
            exit_code = 0
        elif cmd_name == "validate":
            tgt = a.file_path or a.draft_id or a.target
            if a.file_path:
                tgt = Path(a.file_path)
            res = outbox.validate(tgt, outbox=a.outbox)
            errs = res.get("errors") or []
            txt = "ok" if res["ok"] else "\n".join(f"error: {m}" for m in errs)
            exit_code = 0 if res["ok"] else 1
        elif cmd_name == "list":
            res = outbox.list_drafts(
                status=a.status,
                category=a.category,
                outbox=a.outbox,
                check_github=bool(getattr(a, "check_github", False)),
            )
            txt = "\n".join(
                f"{d['id']}  {d['status']:8}  {d['action']:15}  {d['category']:22}  "
                f"{d.get('issue_url') or d.get('title') or ''}"
                + ("  [STALE: issue already closed]" if d.get("stale_target") else "")
                for d in res
            ) or "no outbox drafts"
            exit_code = 0
        elif cmd_name == "inbox":
            res = outbox.inbox_items(
                category=a.category,
                outbox=a.outbox,
                check_github=bool(getattr(a, "check_github", False)),
            )
            txt = "\n".join(
                f"{d['id']}  [{d['category']}" + (" · STALE: issue closed" if d.get("stale_target") else "") + f"]  "
                f"{d['lab_ask']['question']}  ({d['reject_cmd'] if d.get('stale_target') else d['approve_cmd']})"
                for d in res
            ) or "no pending outbox drafts"
            exit_code = 0
        elif cmd_name == "approve":
            if a.no_send:
                res = outbox.approve(a.id, approved_by=a.by, outbox=a.outbox)
                txt = f"approved {res['id']} (send skipped)"
            else:
                res = outbox.approve_and_send(a.id, approved_by=a.by, outbox=a.outbox)
                txt = f"{res['id']}: {res['note']}"
            exit_code = 0
        elif cmd_name == "edit":
            slots = outbox._parse_slots_args(a.slots, a.slot)
            res = outbox.edit(a.id, title=a.title, body=a.body, slots=slots, outbox=a.outbox)
            if a.send:
                res = outbox.approve_and_send(res["id"], approved_by=a.by, outbox=a.outbox)
                txt = f"edited {res['id']}: {res['note']}"
            else:
                txt = f"edited {res['id']} (status={res['status']}, clean_streak=0)"
            exit_code = 0
        elif cmd_name == "reject":
            res = outbox.reject(a.id, reason=a.reason, post_send_audit=bool(a.post_send_audit), outbox=a.outbox)
            txt = f"rejected {res['id']} (all categories reset to Mode 1 drafts)"
            exit_code = 0
        elif cmd_name == "pause":
            res = outbox.pause(reason=a.reason, outbox=a.outbox)
            txt = "outbox paused: all categories reset to Mode 1 drafts"
            exit_code = 0
        elif cmd_name == "resume":
            res = outbox.resume(outbox=a.outbox)
            txt = "outbox resumed (categories remain in Mode 1 drafts)"
            exit_code = 0
        elif cmd_name == "graduate":
            res = outbox.graduate(a.category, by_pi=bool(a.by_pi), outbox=a.outbox)
            txt = f"graduated {a.category} to auto mode"
            exit_code = 0
        elif cmd_name == "send":
            res = outbox.send(
                draft_id=a.draft_id,
                auto=bool(a.auto),
                outbox=a.outbox,
                check_github=bool(getattr(a, "check_github", False)),
            )
            if res.get("configured") is False:
                txt = res.get("note") or "GitHub App not configured yet; approved draft kept in outbox"
            else:
                txt = f"sent {len(res.get('sent') or [])} outbox item(s)"
            exit_code = 0 if res.get("ok") else 1
        else:
            raise SystemExit(f"unknown outbox action: {cmd_name}")
    except (outbox.OutboxError, intake.IntakeError) as e:
        if a.json:
            print(json.dumps({"ok": False, "error": str(e)}, indent=1))
            sys.exit(1)
        raise SystemExit(f"outbox error: {e}")
    out(res, a.json, txt)
    if exit_code:
        sys.exit(exit_code)


def c_ops(a):
    from . import ops
    if a.action == "cert-check":
        res = ops.cert_check(domain=a.domain, warn_days=a.warn_days, origin_ip=a.origin_ip)
        lines = []
        for c in res["checks"]:
            tag = "OK  " if c["ok"] else "WARN"
            if c["error"]:
                lines.append(f"{tag} {c['label']}: {c['error']}")
            else:
                lines.append(f"{tag} {c['label']}: {c['issuer']}, valid until {c['expires']} ({c['days_left']} days left)")
        if res["fallback"]:
            lines.append(res["fallback"])
        out(res, a.json, "\n".join(lines))
        sys.exit(0 if res["ok"] else 1)
    if a.action == "interaction-limits":
        root = find_root()
        default_repo = (Registry(root).config.get("publish", {}).get("github_repo") if root else None) or "runpapers/runpapers"
        res = ops.interaction_limits(
            repo=a.repo or default_repo,
            limit=a.limit_group,
            expiry=a.expiry,
            clear=bool(a.clear),
        )
        msg = (
            f"{res['repo']}: cleared repository interaction limits"
            if res["action"] == "cleared"
            else f"{res['repo']}: interaction limit set to {res['limit']} ({res['expiry']})"
        )
        out(res, a.json, msg)
        return
    reg = reg_()
    if a.action == "board":
        b = ops.board(
            reg,
            outbox=getattr(a, "outbox", None),
            check_github=bool(getattr(a, "check_github", False)),
        )
        ob = b.get("outbox") or {}
        ob_lines = []
        if ob.get("stale_count"):
            stale_ids = ", ".join(
                f"{s['id']} ({s.get('repo') or 'runpapers/runpapers'}#{s.get('number')} closed)"
                for s in (ob.get("stale_drafts") or [])
            )
            ob_lines.append(f"  WARN outbox: {ob['stale_count']} stale draft(s) targeting already-closed issue(s): {stale_ids}")
        elif ob.get("pending_count") or ob.get("approved_count"):
            ob_lines.append(f"  outbox: {ob.get('pending_count', 0)} pending, {ob.get('approved_count', 0)} approved")
        out(b, a.json, "\n".join([f"RunPapers board  {b['generated']}", "  " + "  ".join(f"{k}:{v}" for k, v in b["counts"].items() if v)] +
                                 [f"  {r['stage']:13} {(r.get('short') or '')[:26]:26} {r['doi']}  -> {r['next']}" if 'next' in r else f"  {r['stage']:13} {(r.get('short') or '')[:26]:26} {r['doi']}  -> " for r in b["papers"]] + ob_lines))
    elif a.action == "outbox":
        from . import outbox as outbox_mod
        ob = outbox_mod.summary(
            reg_root=reg.root,
            outbox=getattr(a, "outbox", None),
            check_github=bool(getattr(a, "check_github", False)),
        )
        if ob.get("stale_count"):
            lines = [f"WARN outbox: {ob['stale_count']} stale draft(s) targeting already-closed GitHub issue(s):"] + [
                f"  {s['id']}  {s['status']}  {s['action']}  {s.get('issue_url') or ''}  -> {s['reject_cmd']}"
                for s in (ob.get("stale_drafts") or [])
            ]
        else:
            lines = [f"OK outbox: {ob.get('pending_count', 0)} pending, {ob.get('approved_count', 0)} approved, 0 stale closed-issue drafts"]
        out(ob, a.json, "\n".join(lines))
    elif a.action == "nightly":
        out(ops.nightly(reg), a.json)
    elif a.action == "targets":
        from . import release
        out(release.targets(reg), True)
    elif a.action == "prepublish":
        from . import release
        f = release.prepublish_scan(reg)
        out([{"severity": s, "where": w, "what": m} for s, w, m in f], a.json,
            "\n".join(f"{s:5} {w}: {m}" for s, w, m in f) or "clean: nothing private found in tracked files or history")
        sys.exit(1 if any(x[0] == "error" for x in f) else 0)
    elif a.action == "fresh-history":
        from . import release
        b = release.fresh_history(reg)
        out({"backup_branch": b}, a.json, f"main is now one commit; the old history is kept locally in branch {b} (never pushed)")
    elif a.action == "github-setup":
        from . import release
        res = release.github_setup(
            reg,
            a.repo or reg.config.get("publish", {}).get("github_repo", "runpapers/runpapers"),
            maintainer_login=a.maintainer,
            governance_only=bool(a.governance_only),
        )
        out(res, True)


def main(argv=None):
    p = argparse.ArgumentParser(prog="rp", description="RunPapers: verified, agent-ready paper packs.")
    p.add_argument("--version", action="version", version=f"runpapers {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def cmd(name, fn, help_):
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.add_argument("--json", action="store_true", help="machine-readable output")
        sp.set_defaults(fn=fn)
        return sp

    s = cmd("get", c_get, "Create a working folder for a paper (pack instructions, recipes and targets; data fetched per recipe).")
    s.add_argument("id", help="DOI, PMID, PMCID or doi.org/PubMed URL (or <doi>@<version>)")
    s.add_argument("--dir"); s.add_argument("--source", help="registry folder or site URL (default: local registry, else https://runpapers.com)")
    s.add_argument("--version", dest="pack_version", help="fetch a specific published pack version (e.g. 0.1.0)")
    s.add_argument("--unreleased", action="store_true", help="in a local registry, use the current working tree instead of the latest published release")
    s.add_argument("--fetch-data", action="store_true", help="also download all open data files now")
    s.add_argument("--no-data", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--rp-cmd", help="how the workspace should call rp")
    s = cmd("recipes", c_recipes, "List a pack's recipes (inside a workspace, or give an id)."); s.add_argument("id", nargs="?")
    s = cmd("needs", c_needs, "Show per-recipe and total resource needs (data size, memory, GPU, minutes)."); s.add_argument("id", nargs="?")
    s = cmd("run", c_run, "Fetch a recipe's data and run it against the paper's numbers: `rp run fig2f` or `rp run <id> <recipe>`.")
    s.add_argument("args", nargs="*"); s.add_argument("--all", action="store_true"); s.add_argument("--ci", action="store_true", help="run under CI memory/CPU limits")
    s.add_argument("--apptainer", action="store_true", help="run audited external recipe inside credential-free Apptainer sandbox")
    s.add_argument("--apptainer-image", metavar="SIF", help="path to Apptainer .sif image (default: $RP_APPTAINER_IMAGE)")
    s.add_argument("--code-audit-ok", action="store_true", help="confirm code audit passed before sandbox execution")
    s.add_argument("--audit-marker", metavar="JSON", help="path to pack_hash-bound code-audit JSON marker")
    s.add_argument("--no-net-isolation", action="store_true", help="skip Apptainer --net --network none on setuid clusters")
    s.add_argument("--allow-local-fallback", action="store_true", help=argparse.SUPPRESS)
    s = cmd("fetch", c_fetch, "Download and verify a pack's open data into the cache."); s.add_argument("id", nargs="?"); s.add_argument("--recipe", help="fetch only one recipe's data")
    s = cmd("request", c_request, "Ask for a paper to be packed (or add your vote): prints the GitHub link that does it.")
    s.add_argument("id"); s.add_argument("--note"); s.add_argument("--by"); s.add_argument("--source", help="site URL (default https://runpapers.com)")
    s = cmd("vote", c_vote, "Vote for a requested paper."); s.add_argument("id"); s.add_argument("--by"); s.add_argument("--source")
    s = cmd("requests", c_requests, "Requested papers by votes, or deterministically rank feasible requests (`rp requests rank`).")
    s.add_argument("action", nargs="?", choices=["list", "rank", "inbox-prompts"], default="list", help="optional action: `list` (default), `rank`, or `inbox-prompts`")
    s.add_argument("--sync", action="store_true", help="first take a fresh snapshot of the request issues on GitHub")
    s.add_argument("--limit", type=int, default=2, help="for `rank`: number of top ready candidates to recommend (default: 2)")
    s.add_argument("--intake", help="path to exported public intake JSON (default: <root>/build/intake.json)")
    s_tr = cmd("triage", c_triage, "Validate librarian request-triage files (`requests/triage/<DOI as a name>.toml`).")
    tr_sub = s_tr.add_subparsers(dest="triage_cmd", required=True)
    sp = tr_sub.add_parser("lint", help="Validate one triage file by DOI or all triage files (--all).")
    sp.add_argument("doi", nargs="?", help="canonical DOI (omit with --all)")
    sp.add_argument("--all", action="store_true", help="validate every requests/triage/*.toml file")
    sp.add_argument("--root", help="optional registry root directory")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    s = cmd("resolve", c_resolve, "Turn a PMID/PMCID/URL/DOI into the canonical DOI."); s.add_argument("id"); s.add_argument("--online", action="store_true")
    cmd("list", c_list, "Every paper in the registry and collections with its pipeline stage.")
    s = cmd("show", c_show, "A pack's card and status."); s.add_argument("id")
    s = cmd("search", c_search, "Search available packs and requested papers by query and five-group tags.")
    s.add_argument("query", nargs="*")
    s.add_argument("--species", action="append")
    s.add_argument("--tissue-cell", dest="tissue_cell", action="append", help="filter by Tissue/cell tag")
    s.add_argument("--data-type", dest="data_type", action="append", help="filter by Data type tag")
    s.add_argument("--disease", action="append", help="filter by Disease tag")
    s.add_argument("--tissue", action="append", help="alias for --tissue-cell")
    s.add_argument("--assay", action="append", help="alias for --data-type")
    s.add_argument("--cell-type", action="append"); s.add_argument("--gene", action="append")
    s.add_argument("--collection", action="append", help="filter by Collection slug or label")
    s.add_argument("--sort", default="most_used", choices=["most_used", "newest", "title"])
    s.add_argument("--min-stage"); s.add_argument("--no-planned", action="store_true")
    s.add_argument("--limit", type=int, default=20); s.add_argument("--source")
    s = cmd("mcp", c_mcp, "Run the local Model Context Protocol (MCP) server (stdio by default, zero extra dependencies).")
    s.add_argument("--source", help="registry folder or site URL")
    s.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http"])
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8766)
    s_sk = cmd("skill", c_skill, "Install the RunPapers Agent Skill (`SKILL.md`) for Claude Code, Codex/Antigravity, and Gemini CLI.")
    sk_sub = s_sk.add_subparsers(dest="skill_cmd", required=True)
    sp = sk_sub.add_parser("install", help="Write `skills/runpapers/SKILL.md` into `.claude/skills/`, `.agents/skills/`, and/or `.gemini/skills/`.")
    sp.add_argument("--agent", action="append", choices=["claude", "codex", "gemini", "all"], help="target agent directory (default: all)")
    sp.add_argument("--dest", help="destination root directory (default: ~)")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    s = cmd("meeting", c_meeting, "Assemble a multi-paper workspace for a topic using pack [profile] metadata.")
    s.add_argument("topic", help="scientific topic or cross-paper question")
    s.add_argument("--papers", action="append", help="explicit DOI/PMID (comma-separated or repeatable)")
    s.add_argument("--collection"); s.add_argument("--species", action="append"); s.add_argument("--tissue", action="append")
    s.add_argument("--assay", action="append"); s.add_argument("--cell-type", action="append"); s.add_argument("--gene", action="append")
    s.add_argument("--max-papers", type=int, default=5); s.add_argument("--min-stage", default="runs")
    s.add_argument("--fetch-data", action="store_true", help="also download all open data files now")
    s.add_argument("--no-data", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--dir"); s.add_argument("--source"); s.add_argument("--rp-cmd")
    s = cmd("new", c_new, "Scaffold a pack for a paper."); s.add_argument("id"); s.add_argument("--online", action="store_true"); s.add_argument("--collection")
    s = cmd("lint", c_lint, "Level-0 checks (format, licenses, completeness, security) and pull-request diff guard.")
    s.add_argument("id", nargs="?"); s.add_argument("--all", action="store_true")
    s.add_argument("--pr", metavar="BASE..HEAD", help="validate pull-request diff against outside-contribution guardrails")
    s = cmd("status", c_status, "Badges, stage and next step.")
    s.add_argument("id", nargs="?"); s.add_argument("--all", action="store_true")
    s = cmd("verify", c_verify, "Run verification (CI-eligible recipes under CI limits, Apptainer cluster sandbox, or --record external/HPC outputs).")
    s.add_argument("id", nargs="?"); s.add_argument("--all", action="store_true"); s.add_argument("--level", default="L1", choices=["L0", "L1"])
    s.add_argument("--no-cap", action="store_true", help="don't apply CI memory/CPU limits")
    s.add_argument("--apptainer", action="store_true", help="run audited external recipes inside credential-free Apptainer sandbox")
    s.add_argument("--apptainer-image", metavar="SIF", help="path to Apptainer .sif image (default: $RP_APPTAINER_IMAGE)")
    s.add_argument("--code-audit-ok", action="store_true", help="confirm code audit passed before sandbox execution")
    s.add_argument("--audit-marker", metavar="JSON", help="path to pack_hash-bound code-audit JSON marker")
    s.add_argument("--no-net-isolation", action="store_true", help="skip Apptainer --net --network none on setuid clusters")
    s.add_argument("--allow-local-fallback", action="store_true", help=argparse.SUPPRESS)
    s.add_argument("--record", help="record completed recipe outputs from an HPC/external run directory")
    s.add_argument("--where", default="hpc", help="where --record outputs ran (default: hpc)")
    s = cmd("review", c_review, "Record the critic's independent check of every reproduced panel.")
    s.add_argument("id"); s.add_argument("--verdict", required=True, choices=["pass", "revise"]); s.add_argument("--by", required=True)
    s.add_argument("--note"); s.add_argument("--fig", action="append", help="recipe=verdict note (repeatable)")
    s = cmd("signoff", c_signoff, "Record the human sign-off that grants 'reproduces'.")
    s.add_argument("id"); g = s.add_mutually_exclusive_group(required=True); g.add_argument("--approve", action="store_true"); g.add_argument("--reject", action="store_true")
    s.add_argument("--by", required=True); s.add_argument("--note"); s.add_argument("--reject-fig", action="append", help="recipe=reason (repeatable)")
    s = cmd("endorse", c_endorse, "Record an author's endorsement."); s.add_argument("id"); s.add_argument("--by", required=True); s.add_argument("--orcid", required=True); s.add_argument("--note")
    s = cmd("gallery", c_gallery, "Build the side-by-side sign-off page (published vs reproduced)."); s.add_argument("id"); s.add_argument("--refs")
    s = cmd("figures", c_figures, "Build the deterministic reproduced-figures PDF (or --review side-by-side copy).")
    s.add_argument("id", help="DOI, PMID, PMCID or URL")
    s.add_argument("--review", action="store_true", help="build private side-by-side review.pdf in build/gallery/<name>/review.pdf")
    s.add_argument("--out", help="custom output PDF path")
    s.add_argument("--version", dest="pack_version", help="pack version label (default: [pack] version)")
    s.add_argument("--refs", help="private refs root directory for --review")
    s.add_argument("--published-dir", help="directory of open-licensed (CC BY / CC0) published whole-figure files")
    s = cmd("usertest", c_usertest, "L3: fresh agents get only the copy-prompt; grade what they produce.")
    s.add_argument("id"); s.add_argument("--agents", default="claude,agy,codex")
    s.add_argument("--model", action="append", help="agent=model (or claude=model:effort)")
    s.add_argument("--effort", action="append", help="agent=effort (low, medium, high, xhigh, max)")
    s.add_argument("--extra-evals", metavar="TOML", help="external private held-out questions TOML (outside the repository)")
    s.add_argument("--timeout", type=int, default=45, help="minutes per agent"); s.add_argument("--no-record", action="store_true")
    s = cmd("site", c_site, "Build or serve the static website."); s.add_argument("action", choices=["build", "serve"])
    s.add_argument("--out"); s.add_argument("--base-url"); s.add_argument("--install")
    s.add_argument("--intake", help="path to exported public intake JSON (default: <root>/build/intake.json)")
    s.add_argument("--include-unreleased", action="store_true", help="include unreleased packs for local preview")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8765)
    s = cmd("release", c_release, "Freeze a verified pack version (zip + archive metadata), check readiness, place/clear a release hold, or drop a recorded Zenodo draft.")
    s.add_argument("action", choices=["check", "build", "hold", "drop-draft"]); s.add_argument("id"); s.add_argument("--version"); s.add_argument("--force", action="store_true")
    s.add_argument("--sandbox", action="store_true", help="Zenodo sandbox draft (for `rp release drop-draft`)")
    s.add_argument("--reason", help="plain-language public notice for `rp release hold`")
    s.add_argument("--clear", action="store_true", help="clear an active release hold on `id`")
    s.add_argument("--by", default="RunPapers", help="maintainer recording `rp release hold` (default: RunPapers)")
    s = cmd("publish", c_publish, "Publish the built release: github (tag + release), zenodo (DOI), huggingface (dataset).")
    s.add_argument("target", choices=["github", "zenodo", "huggingface"]); s.add_argument("id")
    s.add_argument("--sandbox", action="store_true", help="Zenodo sandbox (test DOI)"); s.add_argument("--draft", action="store_true", help="Zenodo: a private draft (DOI reserved), not published")
    s.add_argument("--private", action="store_true", help="Hugging Face: a private dataset (preview)")
    s = cmd("stats", c_stats, "Pull daily usage numbers, archive downloads, and append-only paper status history.")
    s.add_argument("action", choices=["pull"])
    s.add_argument("--date", help="UTC date YYYY-MM-DD (default: today UTC)")
    s.add_argument("--stats-dir", help="directory holding events.jsonl and daily/ (default: <root>/stats)")
    s.add_argument("--out", help="output path for compiled public stats.json (default: <root>/build/stats.json)")
    s.add_argument("--intake", help="path to exported public intake JSON (default: <root>/build/intake.json)")
    s.add_argument("--sync-requests", action="store_true", help="sync GitHub request issues before pulling")
    s.add_argument("--force-backfill", action="store_true", help="overwrite an existing daily snapshot for --date")
    s.add_argument("--skip-degraded-daily", action="store_true", help="skip writing daily/YYYY-MM-DD.json when edge analytics fail")
    s_in = cmd("intake", c_intake, "Website requests, combined votes, and comment moderation (pull, queue, screen, approve, reject, export).")
    in_sub = s_in.add_subparsers(dest="intake_cmd", required=True)
    for in_name in ("pull", "sync"):
        sp = in_sub.add_parser(in_name, help="Deduplicate pending website requests against GitHub and stage outbox drafts.")
        sp.add_argument("--repo"); sp.add_argument("--base-url"); sp.add_argument("--outbox")
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = in_sub.add_parser("queue", help="List pending requests and pending/screened comments.")
    sp.add_argument("--base-url"); sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = in_sub.add_parser("screen", help="Mark a pending comment or problem report as screened.")
    sp.add_argument("id"); sp.add_argument("--note", default=""); sp.add_argument("--base-url")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = in_sub.add_parser("approve", help="Approve a comment for display on the paper page.")
    sp.add_argument("id"); sp.add_argument("--note"); sp.add_argument("--base-url")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = in_sub.add_parser("reject", help="Permanently delete a rejected comment or request from D1.")
    sp.add_argument("id", nargs="?"); sp.add_argument("--doi"); sp.add_argument("--base-url")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = in_sub.add_parser("problem-issue", help="Stage a pack-problem GitHub issue draft in the local outbox.")
    sp.add_argument("id"); sp.add_argument("--repo"); sp.add_argument("--outbox"); sp.add_argument("--note"); sp.add_argument("--base-url")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = in_sub.add_parser("mark-opened", help="Record on the Worker that an approved outbox draft was opened on GitHub.")
    sp.add_argument("--url", required=True); sp.add_argument("--draft-id"); sp.add_argument("--doi")
    sp.add_argument("--comment-id"); sp.add_argument("--outbox"); sp.add_argument("--base-url")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = in_sub.add_parser("export", help="Export public website vote counts and approved comments.")
    sp.add_argument("--out"); sp.add_argument("--base-url")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    from .outbox import ALLOWED_ACTIONS as _OUTBOX_ACTIONS
    s_ob = cmd("outbox", c_outbox, "External public-voice outbox (propose, validate, list, inbox, approve, edit, reject, pause, resume, send, graduate).")
    ob_sub = s_ob.add_subparsers(dest="outbox_cmd", required=True)
    sp = ob_sub.add_parser("propose", help="Validate and queue a new outbox draft in Mode 1 (`drafts`).")
    sp.add_argument("--action", required=True, choices=_OUTBOX_ACTIONS)
    sp.add_argument("--repo"); sp.add_argument("--number", type=int); sp.add_argument("--opener-login")
    sp.add_argument("--template", dest="template_id"); sp.add_argument("--slots"); sp.add_argument("--slot", action="append", default=[])
    sp.add_argument("--title"); sp.add_argument("--body"); sp.add_argument("--label", action="append", dest="labels")
    sp.add_argument("--category"); sp.add_argument("--evidence", action="append", default=[])
    sp.add_argument("--id", dest="draft_id"); sp.add_argument("--outbox")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("validate", help="Validate a draft ID, JSON file, or all queued drafts.")
    sp.add_argument("target", nargs="?"); sp.add_argument("--id", dest="draft_id"); sp.add_argument("--file", dest="file_path")
    sp.add_argument("--outbox"); sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("list", help="List queued outbox drafts enriched with Inbox metadata.")
    sp.add_argument("--status", choices=("pending", "approved", "rejected", "sent"))
    sp.add_argument("--category"); sp.add_argument("--check-github", action="store_true"); sp.add_argument("--outbox")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("inbox", help="List pending outbox drafts with one-click Inbox choice payloads.")
    sp.add_argument("--category"); sp.add_argument("--check-github", action="store_true"); sp.add_argument("--outbox")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("approve", help="Approve a queued draft and send it if GitHub App credentials are configured.")
    sp.add_argument("id"); sp.add_argument("--by", default="maintainer")
    sp.add_argument("--no-send", action="store_true", help="mark approved without attempting immediate send")
    sp.add_argument("--outbox"); sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("edit", help="Edit a queued draft, reset clean_streak to 0, and optionally approve & send (--send).")
    sp.add_argument("id"); sp.add_argument("--title"); sp.add_argument("--body")
    sp.add_argument("--slots"); sp.add_argument("--slot", action="append", default=[])
    sp.add_argument("--send", action="store_true", help="also approve and send immediately")
    sp.add_argument("--by", default="maintainer"); sp.add_argument("--outbox")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("reject", help="Reject a queued draft and reset all categories to Mode 1 (`drafts`).")
    sp.add_argument("id"); sp.add_argument("--reason", default="")
    sp.add_argument("--post-send-audit", action="store_true"); sp.add_argument("--outbox")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("pause", help="Reset all categories to Mode 1 (`drafts`) and pause automatic sends.")
    sp.add_argument("--reason", default=""); sp.add_argument("--outbox")
    sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("resume", help="Clear paused flag while keeping categories in Mode 1 (`drafts`).")
    sp.add_argument("--outbox"); sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("graduate", help="Graduate an eligible category from Mode 1 (`drafts`) to `auto`.")
    sp.add_argument("category"); sp.add_argument("--confirm", "--by-pi", dest="by_pi", action="store_true")
    sp.add_argument("--outbox"); sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    sp = ob_sub.add_parser("send", help="Validate, rate-limit, and send approved (or graduated --auto) outbox items.")
    sp.add_argument("--id", dest="draft_id"); sp.add_argument("--auto", action="store_true")
    sp.add_argument("--check-github", action="store_true")
    sp.add_argument("--outbox"); sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    s = cmd("ops", c_ops, "Maintainer: board, outbox, nightly, targets, prepublish, fresh-history, github-setup, interaction-limits, cert-check.")
    s.add_argument("action", choices=["board", "outbox", "nightly", "targets", "prepublish", "fresh-history", "github-setup", "interaction-limits", "cert-check"])
    s.add_argument("--repo")
    s.add_argument("--outbox", help="optional outbox directory override for board / outbox checks")
    s.add_argument("--check-github", action="store_true", help="query live GitHub issue states when checking outbox drafts")
    s.add_argument("--maintainer", help="GitHub login for @<org>/pi team membership in github-setup (default: authenticated user)")
    s.add_argument("--governance-only", action="store_true", help="configure GitHub team, fork approval, and PR ruleset without pushing git")
    s.add_argument("--limit", dest="limit_group", default="collaborators_only",
                   choices=["existing_users", "contributors_only", "collaborators_only"],
                   help="interaction limit group for interaction-limits (default: collaborators_only)")
    s.add_argument("--expiry", default="one_day",
                   choices=["one_day", "three_days", "one_week", "one_month", "six_months"],
                   help="duration for interaction-limits (default: one_day)")
    s.add_argument("--clear", action="store_true", help="remove active repository interaction limits")
    s.add_argument("--domain", default="runpapers.com", help="domain for cert-check (default: runpapers.com)")
    s.add_argument("--warn-days", type=int, default=14, help="warn when <= N days remain on either TLS certificate (default: 14)")
    s.add_argument("--origin-ip", default="185.199.108.153", help="GitHub Pages origin IP for cert-check")
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (ids.IdError, KeyError) as e:
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    main()
