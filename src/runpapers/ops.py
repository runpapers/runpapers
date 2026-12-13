"""Maintainer operations: the pipeline board (one JSON the Lab panel and agents both read), the sign-off
gallery (published vs reproduced, side by side) and the nightly run."""
import datetime as dt
import html
import json
import os
import socket
import ssl
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__, ids, spec
from .recipes import check_tolerance, format_expected
from .registry import read_json, write_json
from .requests_log import summary as requests_summary
from .verify import STAGES, fits_ci, now, record, run_l1, status

GITHUB_PAGES_IP = "185.199.108.153"
GREY_CLOUD_FALLBACK = (
    "Grey-cloud fallback (docs/setup-usage-counting.md Part 6): switch the 9 DNS records for runpapers.com in "
    "Cloudflare from orange Proxied to grey DNS only until GitHub Pages renews its HTTPS certificate, then switch "
    "them back to Proxied and run usage-selftest."
)


def board(reg, *, outbox=None, check_github=False, issue_states=None, env=None, requester=None):
    from . import outbox as outbox_mod
    from . import triage

    packs = {p.doi: p for p in reg.packs()}
    planned = reg.planned()
    reqs = {r["doi"]: r for r in requests_summary(reg)}
    rows = []
    for doi, pk in packs.items():
        st = status(pk)
        st["collections"] = pk.paper.get("collections", [])
        st["pmid"] = pk.paper.get("pmid")
        st["votes"] = reqs.get(doi, {}).get("votes", 0)
        st["short"] = planned.get(doi, {}).get("short") or pk.slug
        st["triage"] = "packed"
        st["triage_ready"] = True
        rows.append(st)
    for doi, p in planned.items():
        if doi in packs:
            continue
        tst = triage.triage_status(reg.root, doi)
        if tst["ready"]:
            next_step = "scaffold the pack (`rp new " + doi + "`)"
        elif tst["state"] == "not_possible":
            reason = (tst["record"] or {}).get("not_possible_reason") or "not feasible"
            next_step = f"not possible: {reason}"
        elif tst["state"] == "invalid":
            next_step = f"fix triage errors (requests/triage/{ids.doi_slug(doi)}.toml)"
        else:
            next_step = f"triage first (requests/triage/{ids.doi_slug(doi)}.toml required before `rp new`)"
        rows.append({
            "doi": doi,
            "title": p.get("title"),
            "pmid": p.get("pmid"),
            "short": p.get("short"),
            "collections": [p["collection"]],
            "stage": "planned",
            "triage": tst["state"],
            "triage_ready": tst["ready"],
            "next": next_step,
            "badges": {},
            "votes": reqs.get(doi, {}).get("votes", 0),
        })
    order = {s: i for i, s in enumerate(STAGES)}
    rows.sort(key=lambda r: (-order.get(r["stage"], 0), -r.get("votes", 0), r.get("short") or ""))
    counts = {s: sum(1 for r in rows if r["stage"] == s) for s in STAGES}
    signoff = [r for r in rows if r["stage"] == "checked"]
    site_dir = reg.root / "build" / "site"
    nightly = read_json(reg.root / "build" / "nightly.json")
    git = _git(reg.root)
    req_rows = []
    for r in reqs.values():
        if r["doi"] in packs:
            continue
        tst = triage.triage_status(reg.root, r["doi"])
        req_rows.append({**r, "triage": tst["state"], "triage_ready": tst["ready"]})
    ob_sum = outbox_mod.summary(
        reg_root=reg.root,
        outbox=outbox,
        check_github=check_github,
        issue_states=issue_states,
        env=env,
        requester=requester,
    )
    return {"generated": now(), "rp_version": __version__, "repo": str(reg.root), "counts": counts, "papers": rows,
            "signoff_queue": [{"doi": r["doi"], "title": r["title"], "review": r.get("review")} for r in signoff],
            "requests": req_rows[:30],
            "outbox": ob_sum,
            "site": {"built": site_dir.is_dir(), "built_at": _mtime(site_dir / "index.json")},
            "nightly": nightly, "git": git}


def _mtime(p):
    try:
        import datetime as dt
        return dt.datetime.fromtimestamp(Path(p).stat().st_mtime).astimezone().isoformat(timespec="seconds")
    except FileNotFoundError:
        return None


def _git(root):
    try:
        head = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%h %cI %s"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        remote = subprocess.run(["git", "-C", str(root), "remote"], capture_output=True, text=True).stdout.split()
        return {"head": head, "dirty_files": len(dirty.splitlines()) if dirty else 0, "remotes": remote}
    except OSError:
        return None


def l1_out(reg, pack):
    return reg.root / "build" / "l1" / pack.slug


def gallery(reg, pack, refs_dir=None):
    from . import figures as figures_mod
    refs = Path(refs_dir or os.environ.get("RUNPAPERS_REFS", reg.root / "refs")) / pack.slug
    out = reg.root / "build" / "gallery" / pack.slug
    out.mkdir(parents=True, exist_ok=True)
    l1 = record(pack, "l1") or {}
    e = lambda x: html.escape(str(x))
    items, panels = [], []
    l1_cur = l1 if l1.get("pack_hash") == pack.content_hash() else {}
    ordered_recipes = sorted(
        ((figures_mod.parse_recipe_panel(r.get("panel"), fallback_id=r.get("id", ""), index=idx), r) for idx, r in enumerate(pack.recipes)),
        key=lambda pair: (figures_mod.figure_sort_key(pair[0]["figure"]), pair[0]["sort_key"]),
    )
    for p_info, r in ordered_recipes:
        rid = r["id"]
        nd = pack.recipe_needs(r)
        hpc = not fits_ci(pack, r)
        rdir = l1_out(reg, pack) / rid
        res = read_json(rdir / "result.json") or ((l1_cur.get("recipes") or {}).get(rid) or {})
        ours = ([rdir / f for f in res["figures"] if (rdir / f).is_file()] if res.get("figures") and rdir.is_dir()
                else (sorted(rdir.glob("*.png")) if res and rdir.is_dir() else []))
        theirs = figures_mod.match_ref_crops(refs, rid, exts=figures_mod.FIGURE_EXTS_ORDER)
        targets = pack.targets_for(rid)
        if res.get("checks"):
            checks = "".join(
                f"<tr><td>{e(c['metric'])}</td><td>{e(format_expected(c.get('expected'), check_tolerance(c, targets)))}</td><td>{e(c['observed'])}</td>"
                f"<td style='color:{'#1f8a4c' if c['ok'] else ('#b07d0b' if not c.get('required', True) else '#b3261e')}'>{'match' if c['ok'] else ('known discrepancy' if not c.get('required', True) else 'MISMATCH')}</td>"
                f"<td>{e(c['detail'])}</td><td>{e(c['source'])}</td></tr>"
                for c in res["checks"]
            )
        else:
            checks = "".join(
                f"<tr><td>{e(t['metric'])}</td><td>{e(format_expected(t.get('expected'), t.get('tolerance')))}</td><td class='mut'>—</td>"
                f"<td class='mut'>not run yet</td><td class='mut'>{'run on HPC and record with rp verify --record' if hpc else 'run recipe to compare'}</td>"
                f"<td>{e(t.get('source', ''))}</td></tr>"
                for t in targets
            )
        where = res.get("where") or ((l1_cur.get("recipes") or {}).get(rid) or {}).get("where")
        needs_pill = (f"<span class='pill{' hpc' if (hpc or where == 'hpc') else ''}'>"
                      f"{nd['memory_gb']:g} GB · {'GPU' if nd['gpu'] else 'CPU'} · {nd['minutes']:g}m"
                      + (f" · {e(where)}" if where == "hpc" else (" · HPC" if hpc else "")) + "</span>")
        run_state = ("PASS" if res.get("pass") else ("not run yet (HPC)" if not res and hpc
                     else ("not run yet" if not res else "not passing")))
        none_repro = "not run yet (HPC recipe)" if not res and hpc else "none"
        imgs = lambda ps, lab: "".join(f"<figure><figcaption>{lab}: {e(p.name)}</figcaption><img src='file://{e(str(p))}' alt='{e(lab)}: {e(p.name)}'></figure>" for p in ps) \
            or f"<figure><figcaption>{lab}</figcaption><p class='mut'>{'none (published images are kept privately in refs/ until the paper license allows showing them)' if lab == 'Published' else none_repro}</p></figure>"
        panel_lbl = r.get("panel") or p_info["panel_display"]
        items.append(f"<section><h2>{e(panel_lbl)} · <code>{e(rid)}</code> {needs_pill} · {run_state}</h2>"
                     f"<p>{e(r.get('title', ''))}</p><div class='pair'>{imgs(theirs, 'Published')}{imgs(ours, 'Reproduced')}</div>"
                     f"<table><tr><th>Metric</th><th>Paper</th><th>Ours</th><th></th><th>Detail</th><th>Source</th></tr>{checks}</table></section>")
        panels.append({"recipe": rid, "panel": panel_lbl, "needs": nd, "where": where, "pass": res.get("pass"),
                       "ours": [str(p) for p in ours], "published": [str(p) for p in theirs], "checks": res.get("checks", [])})
    page = f"""<!doctype html><meta charset=utf-8><title>Sign-off: {e(pack.title)}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:1200px;margin:20px auto;padding:0 16px;color:#1d2230}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0;border:1px solid #e3e7ef;border-radius:8px;padding:8px}}
img{{width:100%}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 24px}}td,th{{border-bottom:1px solid #e3e7ef;padding:5px;text-align:left}}
.pill{{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:12px;background:#f3f4f6;color:#374151;vertical-align:middle}}
.pill.hpc{{background:#eef2ff;color:#1e3a8a;border:1px solid #c7d2fe}}
.mut{{color:#5b6475}}section{{border-top:2px solid #1d2230;margin-top:20px}}</style>
<h1>{e(pack.title)}</h1><p>DOI {e(pack.doi)} · pack v{e(pack.version)} · hash {pack.content_hash()[:12]} · L1 at {e(l1.get('at', 'never'))}</p>
{''.join(items)}"""
    (out / "index.html").write_text(page)
    write_json(out / "gallery.json", {"doi": pack.doi, "title": pack.title, "version": pack.version,
                                      "pack_hash": pack.content_hash(), "panels": panels})
    return out


def nightly(reg, run_l1_stale=True, quiet=True):
    """Lint every pack; re-run CI-eligible recipes where L1 is missing or stale; rebuild
    the site; write build/nightly.json. Never touches sign-offs or reviews."""
    from . import site
    rep = {"at": now(), "packs": {}, "site": None}
    for pk in reg.packs():
        f = spec.lint(pk)
        st = status(pk)
        entry = {"lint_errors": len(spec.errors(f)), "stage_before": st["stage"]}
        if run_l1_stale and not spec.errors(f) and st["badges"].get("runs") in ("none", "stale"):
            rec = run_l1(pk, ci=True, quiet=quiet, keep_out=l1_out(reg, pk))
            entry["l1"] = "pass" if rec["pass"] else "fail"
        entry["stage_after"] = status(pk)["stage"]
        rep["packs"][pk.doi] = entry
    out, n = site.build(reg)
    rep["site"] = {"dir": str(out), "papers": n}
    write_json(reg.root / "build" / "nightly.json", rep)
    return rep


def _fetch_peer_cert(connect_host, server_hostname, timeout=20):
    ctx = ssl.create_default_context()
    with socket.create_connection((connect_host, 443), timeout=timeout) as sock:
        with ctx.wrap_socket(sock, server_hostname=server_hostname) as tls:
            return tls.getpeercert()


def _now_utc():
    return dt.datetime.now(dt.timezone.utc)


def cert_check(domain="runpapers.com", warn_days=14, origin_ip=GITHUB_PAGES_IP, now_dt=None, inspect_fn=None):
    """Check HTTPS certificate validity and expiry on both Cloudflare edge and GitHub Pages origin (`<= warn_days`)."""
    host = str(domain or "runpapers.com").strip().lower().rstrip("/")
    if "://" in host:
        host = host.split("://", 1)[1].split("/", 1)[0]
    ref = now_dt if now_dt is not None else _now_utc()
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=dt.timezone.utc)
    fetch = inspect_fn or _fetch_peer_cert

    checks = []
    targets = (
        ("edge", f"Cloudflare edge ({host})", host),
        ("origin", f"GitHub Pages origin ({origin_ip})", origin_ip),
    )
    for target_key, label, connect_host in targets:
        try:
            cert = fetch(connect_host, host)
            if not cert or "notAfter" not in cert:
                raise ssl.SSLError("no peer certificate returned")
            end = dt.datetime.strptime(cert["notAfter"], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=dt.timezone.utc)
            issuer_map = {k: v for rdn in cert.get("issuer", ()) for k, v in rdn}
            issuer = issuer_map.get("organizationName") or issuer_map.get("commonName") or "?"
            days_left = (end - ref).days
            ok = days_left > int(warn_days)
            checks.append({
                "target": target_key,
                "label": label,
                "connect_host": connect_host,
                "sni": host,
                "valid": days_left >= 0,
                "ok": ok,
                "warning": not ok,
                "days_left": days_left,
                "expires": end.date().isoformat(),
                "issuer": issuer,
                "error": None,
            })
        except Exception as exc:  # noqa: BLE001
            checks.append({
                "target": target_key,
                "label": label,
                "connect_host": connect_host,
                "sni": host,
                "valid": False,
                "ok": False,
                "warning": True,
                "days_left": None,
                "expires": None,
                "issuer": None,
                "error": f"{type(exc).__name__}: {exc}",
            })

    overall_ok = all(c["ok"] for c in checks)
    return {
        "checked_at": ref.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "domain": host,
        "warn_days": int(warn_days),
        "ok": overall_ok,
        "checks": checks,
        "fallback": None if overall_ok else GREY_CLOUD_FALLBACK,
    }


def _default_json_fetch(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": f"runpapers/{__version__}", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, None
    except (OSError, ValueError):
        return 0, None


def pypi_health(package="runpapers", expected_version=None, fetch_fn=None):
    """Tool-level PyPI publication & install health check for maintainer ops (never added to per-paper pack download counts)."""
    want = str(expected_version or __version__)
    fetcher = fetch_fn or _default_json_fetch
    code, data = fetcher(f"https://pypi.org/pypi/{package}/json")
    if code == 404:
        return {
            "package": package,
            "published": False,
            "latest_version": None,
            "expected_version": want,
            "version_matches": False,
            "releases": [],
            "recent_downloads": None,
            "scope": "tool_only",
            "note": "not yet published on PyPI",
        }
    if code != 200 or not isinstance(data, dict):
        return {
            "package": package,
            "published": None,
            "latest_version": None,
            "expected_version": want,
            "version_matches": False,
            "releases": [],
            "recent_downloads": None,
            "scope": "tool_only",
            "error": f"PyPI lookup returned HTTP {code}",
        }
    latest = str((data.get("info") or {}).get("version") or "") or None
    releases = sorted(k for k, files in (data.get("releases") or {}).items() if files)
    s_code, stats_data = fetcher(f"https://pypistats.org/api/packages/{package}/recent")
    recent = (stats_data.get("data") if isinstance(stats_data, dict) and s_code == 200 else None)
    return {
        "package": package,
        "published": bool(latest),
        "latest_version": latest,
        "expected_version": want,
        "version_matches": latest == want,
        "releases": releases,
        "recent_downloads": recent,
        "scope": "tool_only",
        "error": None,
    }


INTERACTION_LIMIT_GROUPS = ("existing_users", "contributors_only", "collaborators_only")
INTERACTION_LIMIT_EXPIRIES = ("one_day", "three_days", "one_week", "one_month", "six_months")


def interaction_limits(
    repo="runpapers/runpapers",
    *,
    limit="collaborators_only",
    expiry="one_day",
    clear=False,
    api_fn=None,
):
    """Enable or clear GitHub's temporary Repository Interaction Limits emergency flood switch (`PUT` / `DELETE`
    `/repos/{repo}/interaction-limits`). Never invoked automatically during builds or tests."""
    from . import release

    clean_repo = str(repo or "").strip()
    if not release._GH_REPO_RX.fullmatch(clean_repo) or ".." in clean_repo:
        raise SystemExit(f"invalid GitHub repository {repo!r} (expected 'org/name')")
    api = api_fn or release.github_rest_api
    endpoint = f"repos/{clean_repo}/interaction-limits"

    if clear:
        code, body = api("DELETE", endpoint)
        if code not in (200, 204):
            raise SystemExit(f"failed to clear interaction limits on {clean_repo}: HTTP {code} {body!r}")
        return {
            "repo": clean_repo,
            "action": "cleared",
            "limit": None,
            "expiry": None,
            "expires_at": None,
        }

    if limit not in INTERACTION_LIMIT_GROUPS:
        raise SystemExit(f"invalid interaction limit {limit!r} (expected one of {', '.join(INTERACTION_LIMIT_GROUPS)})")
    if expiry not in INTERACTION_LIMIT_EXPIRIES:
        raise SystemExit(f"invalid interaction expiry {expiry!r} (expected one of {', '.join(INTERACTION_LIMIT_EXPIRIES)})")

    code, body = api("PUT", endpoint, {"limit": limit, "expiry": expiry})
    if code not in (200, 201):
        raise SystemExit(f"failed to set interaction limits on {clean_repo}: HTTP {code} {body!r}")
    data = body if isinstance(body, dict) else {}
    return {
        "repo": clean_repo,
        "action": "enabled",
        "limit": data.get("limit", limit),
        "expiry": expiry,
        "origin": data.get("origin", "repository"),
        "expires_at": data.get("expires_at"),
    }
