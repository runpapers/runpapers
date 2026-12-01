"""Desktop intake client and comment moderation module for sign-in-free website submissions (Spec 006 & Spec 008).

Authenticates to the Cloudflare Worker's `/_rp/api/admin/*` endpoints with desktop-only `RP_INTAKE_SECRET` (always
sending `X-RunPapers-Internal: 1`), checks public open/closed GitHub `request` issues (read-only) to deduplicate
already-requested papers, and stages structured issue drafts into the local outbox (`RUNPAPERS_OUTBOX_DIR`, default
`~/.local/share/runpapers/outbox`, outside the public repository) rather than posting unapproved public writes directly.
Standard library only; runnable standalone via `python3 -m runpapers.intake`.
"""
import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import DEFAULT_BASE, data, ids
from .registry import find_root, read_json, write_json
from .verify import now

DEFAULT_REPO = "runpapers/runpapers"
GITHUB_API = "https://api.github.com"
BOT_FOOTER = "\n\n---\n*Automated update from RunPapers · Maintainers read every reply.*"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HTML_TAG_RE = re.compile(r"<[^>]{1,400}>")
_DOI_FIND_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\]>\"'`,;]+)", re.IGNORECASE)
_PMID_FIND_RE = re.compile(
    r"(?:\bpmid[:\s]+|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{1,9})\b",
    re.IGNORECASE,
)
_PMCID_FIND_RE = re.compile(r"\b(PMC\d{4,12})\b", re.IGNORECASE)
_ISSUE_HEADING_RE = re.compile(r"(?m)^###[ \t]+([^\r\n]*?)[ \t]*(?:\r?\n|$)")
_IDENTITY_HEADINGS = frozenset({
    "doi or pmid",
    "doi / pmid",
    "doi",
    "pmid",
    "pmcid",
    "paper doi",
    "paper identifier",
    "identifier",
})
_DRAFT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


class IntakeError(RuntimeError):
    pass


def _validate_draft_id(draft_id):
    s = str(draft_id or "").strip()
    if not s or ".." in s or s.startswith(".") or not _DRAFT_ID_RE.fullmatch(s):
        raise IntakeError(f"Invalid outbox draft id: {draft_id!r}")
    return s


def _clean_secret(val):
    return "".join(str(val or "").split())


def _resolve_base_url(base_url=None, env=None):
    e = os.environ if env is None else env
    if base_url:
        return str(base_url).rstrip("/")
    if e.get("RUNPAPERS_BASE"):
        return str(e["RUNPAPERS_BASE"]).rstrip("/")
    return DEFAULT_BASE.rstrip("/")


def _resolve_repo(repo=None, env=None):
    e = os.environ if env is None else env
    if repo:
        return str(repo).strip()
    if e.get("GITHUB_REPOSITORY"):
        return str(e["GITHUB_REPOSITORY"]).strip()
    root = find_root()
    if root and (root / "runpapers.toml").is_file():
        import tomllib
        cfg = tomllib.loads((root / "runpapers.toml").read_text())
        gh = (cfg.get("publish") or {}).get("github_repo")
        if gh:
            return str(gh).strip()
    return DEFAULT_REPO


def outbox_dir(path=None, env=None):
    """Resolve the local outbox directory (`RUNPAPERS_OUTBOX_DIR` or `RUNPAPERS_OUTBOX`, default
    `~/.local/share/runpapers/outbox`), refusing paths inside the public RunPapers repository."""
    e = os.environ if env is None else env
    raw = path or e.get("RUNPAPERS_OUTBOX_DIR") or e.get("RUNPAPERS_OUTBOX")
    resolved = Path(raw).expanduser().resolve() if raw else (Path.home() / ".local" / "share" / "runpapers" / "outbox").resolve()
    roots = {Path(r).resolve() for r in (find_root(), find_root(Path(__file__).resolve())) if r is not None}
    for root_resolved in roots:
        if resolved == root_resolved or root_resolved in resolved.parents:
            raise IntakeError(f"Refusing outbox path inside repository tree: {resolved}")
    return resolved


def _default_requester(method, url, body_bytes=None, headers=None):
    req = urllib.request.Request(url, data=body_bytes, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except OSError as e:
        raise IntakeError(f"network error calling {method} {url}: {e}") from e


def _worker_call(method, path, payload=None, base_url=None, intake_secret=None, require_auth=True, env=None, requester=None):
    e = os.environ if env is None else env
    req_fn = requester or _default_requester
    secret = _clean_secret(e.get("RP_INTAKE_SECRET") if intake_secret is None else intake_secret)
    if require_auth and not secret:
        raise IntakeError("RP_INTAKE_SECRET is required for Worker admin endpoints.")

    extra = {"X-RunPapers-Internal": "1", "Accept": "application/json"}
    if secret and (require_auth or path.startswith("/_rp/api/admin/")):
        extra["Authorization"] = f"Bearer {secret}"
    body_bytes = None
    if payload is not None:
        body_bytes = json.dumps(payload).encode("utf-8")
        extra["Content-Type"] = "application/json"

    headers = data.request_headers(extra=extra, env=e)
    url = _resolve_base_url(base_url, env=e) + path
    status, text = req_fn(method, url, body_bytes, headers)
    try:
        parsed = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        parsed = {"ok": False, "error": text[:200]}
    if status < 200 or status >= 300:
        err = parsed.get("error") if isinstance(parsed, dict) else text[:200]
        raise IntakeError(f"Worker {method} {path} failed (HTTP {status}): {err}")
    return parsed


def _github_get(path, github_token=None, env=None, requester=None):
    """Read-only GET against the GitHub Issues API (never performs unapproved public writes)."""
    e = os.environ if env is None else env
    req_fn = requester or _default_requester
    tok = _clean_secret(
        (e.get("GITHUB_TOKEN") or e.get("GH_TOKEN")) if github_token is None else github_token
    )
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": data.UA,
    }
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    status, text = req_fn("GET", GITHUB_API + path, None, headers)
    try:
        parsed = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        parsed = {"message": text[:200]}
    if status < 200 or status >= 300:
        msg = parsed.get("message") if isinstance(parsed, dict) else text[:200]
        raise IntakeError(f"GitHub API GET {path} failed (HTTP {status}): {msg}")
    return parsed


def _sanitize_issue_text(text, max_len=1500):
    """Strip control chars, raw HTML tags, email addresses, and @mention triggers before staging an issue draft."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(text))
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = _EMAIL_RE.sub("[email removed]", cleaned)
    cleaned = re.sub(r"(?<!\w)@([A-Za-z0-9_-])", r"at-\1", cleaned)
    cleaned = cleaned.strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _is_selftest_item(item):
    if not isinstance(item, dict):
        return False
    return (
        str(item.get("test_action") or "").startswith("st-")
        or str(item.get("doi") or "").startswith("st-")
        or str(item.get("id") or "").startswith("st-")
    )


def _scan_ids_in_text(text):
    """Return ordered `(pos, kind, normalized_value)` matches in `text`."""
    hits = []
    for m in _DOI_FIND_RE.finditer(text):
        raw_doi = m.group(1).rstrip(".")
        while raw_doi.endswith(")") and raw_doi.count(")") > raw_doi.count("("):
            raw_doi = raw_doi[:-1].rstrip(".")
        try:
            hits.append((m.start(), "doi", ids.normalize_doi(raw_doi)))
        except ids.IdError:
            pass
    for m in _PMID_FIND_RE.finditer(text):
        hits.append((m.start(), "pmid", m.group(1)))
    for m in _PMCID_FIND_RE.finditer(text):
        hits.append((m.start(), "pmcid", m.group(1).upper()))
    hits.sort(key=lambda item: item[0])
    return hits


def _extract_issue_ids_with_pmcid(issue):
    """Extract canonical DOIs, PMIDs, and PMCIDs from the structured identity portion of a GitHub `request` issue
    (`title`, `### DOI or PMID`, and `### Paper` metadata lines — never free-text rationale sections)."""
    dois, pmids, pmcids = set(), set(), set()
    title = str(issue.get("title") or "")
    body = str(issue.get("body") or "")

    def add_id(kind, val):
        if kind == "doi":
            dois.add(val)
        elif kind == "pmid":
            pmids.add(val)
        elif kind == "pmcid":
            pmcids.add(val)

    form_match = re.search(r"###[ \t]*DOI or PMID[ \t]*\r?\n+\s*([^\n]+)", body)
    candidates = [
        form_match.group(1) if form_match else "",
        title.split(":", 1)[-1] if ":" in title else "",
    ]
    for cand in candidates:
        cand = cand.strip().strip("`").strip()
        if not cand or cand == "_No response_":
            continue
        try:
            kind, val = ids.parse_id(cand)
            add_id(kind, val)
        except ids.IdError:
            pass

    matches = list(_ISSUE_HEADING_RE.finditer(body))
    if matches:
        parts = [title]
        for idx, m in enumerate(matches):
            heading = m.group(1).strip().lower().rstrip(":")
            sec = body[m.end() : (matches[idx + 1].start() if idx + 1 < len(matches) else len(body))]
            if heading in _IDENTITY_HEADINGS:
                parts.append(sec)
            elif heading == "paper":
                for ln in sec.splitlines():
                    s = ln.strip()
                    if s.startswith("**") and s.endswith("**") and len(s) >= 4:
                        continue
                    parts.append(ln)
        for _, kind, val in _scan_ids_in_text("\n".join(parts)):
            add_id(kind, val)
        return dois, pmids, pmcids

    for _, kind, val in _scan_ids_in_text(title):
        add_id(kind, val)
    if dois or pmids or pmcids:
        return dois, pmids, pmcids

    stripped_body = body.strip().strip("`").strip()
    if stripped_body:
        try:
            kind, val = ids.parse_id(stripped_body)
            add_id(kind, val)
            return dois, pmids, pmcids
        except ids.IdError:
            pass
    body_hits = _scan_ids_in_text(body)
    if body_hits:
        _, kind, val = body_hits[0]
        add_id(kind, val)
    return dois, pmids, pmcids


def _extract_issue_ids(issue):
    """Extract all canonical DOIs and PMIDs referenced in a GitHub `request` issue (open or closed)."""
    dois, pmids, _ = _extract_issue_ids_with_pmcid(issue)
    return dois, pmids


def _local_alias_maps(env=None):
    """Load `(alias_to_canonical, canonical_to_aliases)` from the local RunPapers registry when present."""
    e = os.environ if env is None else env
    start = Path(e["RUNPAPERS_HOME"]).expanduser() if e.get("RUNPAPERS_HOME") else None
    root = find_root(start)
    if root is None or not (Path(root) / "runpapers.toml").is_file():
        return {}, {}
    from . import registry, requests_log
    reg = registry.Registry(root)
    amap = requests_log.alias_index(reg)
    rev = {}
    for k, canon in amap.items():
        rev.setdefault(canon, set()).add(k)
    return amap, rev


def _local_known_papers(env=None):
    """`{canonical_doi: "available" | "planned"}` for packs and collection papers in the local registry. A website
    request for one of these is a vote (the Worker already counted it), never a new GitHub issue."""
    e = os.environ if env is None else env
    start = Path(e["RUNPAPERS_HOME"]).expanduser() if e.get("RUNPAPERS_HOME") else None
    root = find_root(start)
    if root is None or not (Path(root) / "runpapers.toml").is_file():
        return {}
    from . import registry
    reg = registry.Registry(root)
    known = {d: "planned" for d in reg.planned()}
    known.update({p.doi: "available" for p in reg.packs()})
    return known


def _withdraw_pending_draft(ob_dir, draft_id, reason):
    """Move a still-pending draft the intake staged itself to `<outbox>/withdrawn/`, with the reason. Never touches an
    approved or sent draft, and never counts as the PI's rejection (that resets the drafts-mode streaks)."""
    src = Path(ob_dir) / "queue" / f"{_validate_draft_id(draft_id)}.json"
    if not src.is_file():
        return False
    try:
        draft = json.loads(src.read_text())
    except (OSError, ValueError):
        return False
    if draft.get("status") != "pending" or draft.get("approved_by"):
        return False
    dest_dir = Path(ob_dir) / "withdrawn"
    dest_dir.mkdir(parents=True, exist_ok=True)
    write_json(dest_dir / src.name, {**draft, "status": "withdrawn", "withdrawn_at": now(), "withdrawn_reason": reason})
    src.unlink()
    return True


def _issue_priority(issue):
    state = issue.get("state")
    reason = issue.get("state_reason")
    if state == "open":
        rank = 0
    elif reason not in ("not_planned", "duplicate"):
        rank = 1
    else:
        rank = 2
    return (rank, int(issue.get("number") or 0))


def _collect_github_request_issue_entries(repo=None, github_token=None, env=None, requester=None, max_pages=20):
    target_repo = _resolve_repo(repo, env=env)
    issues = []
    for page in range(1, max_pages + 1):
        query = urllib.parse.urlencode({"labels": "request", "state": "all", "per_page": 100, "page": page})
        batch = _github_get(
            f"/repos/{target_repo}/issues?{query}",
            github_token=github_token,
            env=env,
            requester=requester,
        )
        if not isinstance(batch, list) or not batch:
            break
        issues.extend(i for i in batch if isinstance(i, dict) and "pull_request" not in i)
        if len(batch) < 100:
            break

    issues.sort(key=_issue_priority)
    best_doi, best_pmid, best_pmcid = {}, {}, {}
    for issue in issues:
        url = str(issue.get("html_url") or "")
        if not url:
            continue
        prio = _issue_priority(issue)
        dois, pmids, pmcids = _extract_issue_ids_with_pmcid(issue)
        for d in dois:
            if d not in best_doi or prio < best_doi[d][0]:
                best_doi[d] = (prio, url)
        for p in pmids:
            if p not in best_pmid or prio < best_pmid[p][0]:
                best_pmid[p] = (prio, url)
        for pmc in pmcids:
            if pmc not in best_pmcid or prio < best_pmcid[pmc][0]:
                best_pmcid[pmc] = (prio, url)
    return best_doi, best_pmid, best_pmcid


def _list_github_request_issues_all(repo=None, github_token=None, env=None, requester=None, max_pages=20):
    best_doi, best_pmid, best_pmcid = _collect_github_request_issue_entries(
        repo=repo, github_token=github_token, env=env, requester=requester, max_pages=max_pages
    )
    return (
        {k: u for k, (_, u) in best_doi.items()},
        {k: u for k, (_, u) in best_pmid.items()},
        {k: u for k, (_, u) in best_pmcid.items()},
    )


def list_github_request_issues(repo=None, github_token=None, env=None, requester=None, max_pages=20):
    """Fetch all open and closed `request` issues on GitHub, returning `(by_doi, by_pmid)` URL maps."""
    by_doi, by_pmid, _ = _list_github_request_issues_all(
        repo=repo, github_token=github_token, env=env, requester=requester, max_pages=max_pages
    )
    return by_doi, by_pmid


def fetch_queue(base_url=None, intake_secret=None, test_action="", env=None, requester=None):
    """Fetch pending paper requests and pending/screened comments from `/_rp/api/admin/queue`."""
    q = ("?" + urllib.parse.urlencode({"test_action": test_action})) if test_action else ""
    raw = _worker_call(
        "GET",
        f"/_rp/api/admin/queue{q}",
        base_url=base_url,
        intake_secret=intake_secret,
        require_auth=True,
        env=env,
        requester=requester,
    )
    filt = (lambda rows: list(rows or [])) if test_action else (lambda rows: [r for r in (rows or []) if not _is_selftest_item(r)])
    return {
        "pending_requests": filt(raw.get("pending_requests")),
        "pending_comments": filt(raw.get("pending_comments")),
        "screened_comments": filt(raw.get("screened_comments")),
    }


def moderate_request(doi, verdict, github_issue_url=None, base_url=None, intake_secret=None, env=None, requester=None):
    payload = {"target": "request", "doi": doi, "verdict": verdict}
    if github_issue_url:
        payload["github_issue_url"] = github_issue_url
    return _worker_call(
        "POST",
        "/_rp/api/admin/moderate",
        payload=payload,
        base_url=base_url,
        intake_secret=intake_secret,
        require_auth=True,
        env=env,
        requester=requester,
    )


def format_request_issue(req):
    """Format a verified website paper request as a clean GitHub `request` issue `(title, body, slots)`."""
    doi = ids.normalize_doi(req["doi"])
    pmid = str(req.get("pmid") or "").strip()
    if pmid and not pmid.isdigit():
        pmid = ""
    title = _sanitize_issue_text(req.get("title") or doi, max_len=300)
    first_author = _sanitize_issue_text(req.get("first_author") or "", max_len=120)
    journal = _sanitize_issue_text(req.get("journal") or "", max_len=160)
    year = req.get("year")
    year_int = int(year) if isinstance(year, int) or (isinstance(year, str) and year.isdigit()) else None
    why = _sanitize_issue_text(req.get("why") or "", max_len=1200)

    cite_parts = []
    if first_author:
        cite_parts.append(f"{first_author} et al.")
    if journal:
        cite_parts.append(f"*{journal}*")
    if year_int:
        cite_parts.append(str(year_int))
    cite_line = (", ".join(cite_parts) + "\n") if cite_parts else ""
    pmid_line = f" · PubMed: https://pubmed.ncbi.nlm.nih.gov/{pmid}/ (PMID {pmid})" if pmid else ""

    issue_title = f"Paper request: {doi}"
    issue_body = (
        "Requested on the website.\n\n"
        f"### DOI or PMID\n\n{doi}\n\n"
        f"### Paper\n\n**{title}**\n"
        f"{cite_line}"
        f"DOI: https://doi.org/{doi}{pmid_line}\n\n"
        "### What would you like to do with its data?\n\n"
        f"{why or '_No note provided._'}"
        f"{BOT_FOOTER}\n"
    )
    slots = {
        "doi": doi,
        "pmid": pmid or None,
        "paper_title": title,
        "first_author": first_author or None,
        "journal": journal or None,
        "year": year_int,
        "why": why or None,
    }
    return issue_title, issue_body, slots


def _write_outbox_draft(root_outbox, draft_id, draft_obj):
    """Idempotently stage a draft JSON under `<outbox>/queue/<draft_id>.json`. Returns `(path, created_bool)`."""
    safe_id = _validate_draft_id(draft_id)
    qdir = Path(root_outbox) / "queue"
    qdir.mkdir(parents=True, exist_ok=True)
    target = qdir / f"{safe_id}.json"
    if target.is_file():
        return target, False
    write_json(target, draft_obj)
    return target, True


def pull_intake(repo=None, base_url=None, outbox=None, intake_secret=None, github_token=None, env=None, requester=None):
    """Pull pending website requests from the Worker, mark existing open/closed GitHub `request` issues as `duplicate`
    on the Worker, and stage structured new-issue drafts into the local outbox (`RUNPAPERS_OUTBOX_DIR`) without making
    any unapproved public GitHub writes."""
    target_repo = _resolve_repo(repo, env=env)
    ob_dir = outbox_dir(outbox, env=env)
    queue = fetch_queue(base_url=base_url, intake_secret=intake_secret, env=env, requester=requester)
    raw_pending = queue.get("pending_requests") or []
    best_doi, best_pmid, best_pmcid = _collect_github_request_issue_entries(
        repo=target_repo, github_token=github_token, env=env, requester=requester
    )
    amap, rev_aliases = _local_alias_maps(env=env)
    for canon in sorted(set(amap.values())):
        equiv_keys = {("doi", canon), *rev_aliases.get(canon, ())}
        candidates = []
        for ak_kind, ak_val in equiv_keys:
            hit = (
                best_doi.get(ak_val)
                if ak_kind == "doi"
                else (best_pmid.get(ak_val) if ak_kind == "pmid" else best_pmcid.get(ak_val))
            )
            if hit is not None:
                candidates.append(hit)
        if not candidates:
            continue
        best_hit = min(candidates, key=lambda item: item[0])
        for ak_kind, ak_val in equiv_keys:
            if ak_kind == "doi":
                if ak_val not in best_doi or best_hit[0] < best_doi[ak_val][0]:
                    best_doi[ak_val] = best_hit
            elif ak_kind == "pmid":
                if ak_val not in best_pmid or best_hit[0] < best_pmid[ak_val][0]:
                    best_pmid[ak_val] = best_hit
            elif ak_kind == "pmcid":
                if ak_val not in best_pmcid or best_hit[0] < best_pmcid[ak_val][0]:
                    best_pmcid[ak_val] = best_hit

    by_doi = {k: u for k, (_, u) in best_doi.items()}
    by_pmid = {k: u for k, (_, u) in best_pmid.items()}
    by_pmcid = {k: u for k, (_, u) in best_pmcid.items()}

    staged, already_staged, duplicates, skipped, known = [], [], [], [], []
    known_local = _local_known_papers(env=env)
    seen_batch_dois = set()
    for req in raw_pending:
        if _is_selftest_item(req):
            skipped.append(str(req.get("doi") or ""))
            continue
        try:
            raw_req_doi = ids.normalize_doi(req.get("doi") or "")
        except ids.IdError:
            skipped.append(str(req.get("doi") or ""))
            continue
        pmid = str(req.get("pmid") or "").strip() or None
        pmcid = str(req.get("pmcid") or "").strip().upper() or None
        doi = (
            amap.get(("doi", raw_req_doi))
            or (amap.get(("pmid", pmid)) if pmid else None)
            or (amap.get(("pmcid", pmcid)) if pmcid else None)
            or raw_req_doi
        )

        existing_url = (
            by_doi.get(doi)
            or by_doi.get(raw_req_doi)
            or (by_pmid.get(pmid) if pmid else None)
            or (by_pmcid.get(pmcid) if pmcid else None)
        )
        if existing_url:
            moderate_request(
                raw_req_doi,
                verdict="duplicate",
                github_issue_url=existing_url,
                base_url=base_url,
                intake_secret=intake_secret,
                env=env,
                requester=requester,
            )
            duplicates.append({"doi": doi, "submitted_doi": raw_req_doi, "github_issue_url": existing_url})
            continue

        where = known_local.get(doi)
        if where:
            moderate_request(
                raw_req_doi,
                verdict="duplicate",
                base_url=base_url,
                intake_secret=intake_secret,
                env=env,
                requester=requester,
            )
            reason = (f"{doi} is already {'on the website' if where == 'available' else 'a planned paper'}; "
                      "the website request counted as a vote, so no GitHub issue is needed")
            withdrawn = _withdraw_pending_draft(ob_dir, f"req-{ids.doi_slug(doi)}", reason)
            known.append({"doi": doi, "submitted_doi": raw_req_doi, "where": where, "draft_withdrawn": withdrawn})
            continue

        if doi in seen_batch_dois:
            skipped.append(raw_req_doi)
            continue
        seen_batch_dois.add(doi)

        draft_id = f"req-{ids.doi_slug(doi)}"
        issue_title, issue_body, slots = format_request_issue({**req, "doi": doi, "pmid": pmid})
        draft_obj = {
            "id": draft_id,
            "created_at": now(),
            "repo": target_repo,
            "number": None,
            "opener_login": None,
            "action": "create_issue",
            "category": "website-request-issue",
            "template_id": "website-request-issue",
            "labels": ["request"],
            "title": issue_title,
            "slots": slots,
            "rendered_body": issue_body,
            "intake_source": {
                "target": "request",
                "doi": raw_req_doi,
                "pmid": pmid,
                **({"canonical_doi": doi} if raw_req_doi != doi else {}),
            },
            "draft_mode": "drafts",
            "status": "pending",
            "edited": False,
            "approved_by": None,
            "sent_at": None,
            "github_issue_url": None,
            "evidence": [f"https://doi.org/{doi}"],
        }
        draft_path, is_new = _write_outbox_draft(ob_dir, draft_id, draft_obj)
        entry = {"id": draft_id, "doi": doi, "draft_path": str(draft_path)}
        if is_new:
            staged.append(entry)
        else:
            already_staged.append(entry)

    return {
        "repo": target_repo,
        "outbox": str(ob_dir),
        "staged_requests": staged,
        "already_staged": already_staged,
        "duplicates": duplicates,
        "known": known,
        "pending_comments": len(queue.get("pending_comments") or []),
        "screened_comments": len(queue.get("screened_comments") or []),
        "skipped": skipped,
    }


# Alias retained for callers using either name.
sync_requests = pull_intake


def stage_problem_issue(comment, repo=None, outbox=None, screen_note=None, base_url=None, intake_secret=None, env=None, requester=None):
    """Stage a `pack-problem` GitHub issue draft in the local outbox (`RUNPAPERS_OUTBOX_DIR`) for maintainer approval,
    and mark the Worker item `screened` while awaiting approval."""
    target_repo = _resolve_repo(repo, env=env)
    ob_dir = outbox_dir(outbox, env=env)
    if isinstance(comment, str):
        cid = comment.strip()
        q = fetch_queue(base_url=base_url, intake_secret=intake_secret, env=env, requester=requester)
        all_rows = [*(q.get("pending_comments") or []), *(q.get("screened_comments") or [])]
        found = next((r for r in all_rows if r.get("id") == cid), None)
        if not found:
            raise IntakeError(f"Comment {cid!r} not found in pending or screened queue.")
        comment = found

    if _is_selftest_item(comment):
        raise IntakeError("Refusing to stage a GitHub issue draft for a self-test item.")

    cid = str(comment.get("id") or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cid):
        raise IntakeError(f"Invalid comment id: {cid!r}")
    doi = ids.normalize_doi(comment.get("doi") or "")
    created_date = _sanitize_issue_text(comment.get("created_date") or "", max_len=16) or "website"
    author_name = _sanitize_issue_text(comment.get("author_name") or comment.get("name") or "", max_len=80)
    body_text = _sanitize_issue_text(comment.get("body") or "", max_len=2000)
    if not body_text:
        raise IntakeError("Problem report requires a non-empty body.")

    by_line = f" by **{author_name}**" if author_name else ""
    issue_title = f"Problem: {doi}"
    issue_body = (
        f"Reported on the website ({created_date}){by_line}.\n\n"
        f"### Paper DOI\n\n{doi}\n\n"
        f"### What happened?\n\n{body_text}"
        f"{BOT_FOOTER}\n"
    )
    draft_id = f"prob-{cid}"
    draft_obj = {
        "id": draft_id,
        "created_at": now(),
        "repo": target_repo,
        "number": None,
        "opener_login": None,
        "action": "create_issue",
        "category": "website-problem-issue",
        "template_id": "website-problem-issue",
        "labels": ["pack-problem"],
        "title": issue_title,
        "slots": {
            "doi": doi,
            "created_date": created_date,
            "author_name": author_name or None,
            "what": body_text,
        },
        "rendered_body": issue_body,
        "intake_source": {"target": "comment", "comment_id": cid, "id": cid, "doi": doi},
        "draft_mode": "drafts",
        "status": "pending",
        "edited": False,
        "approved_by": None,
        "sent_at": None,
        "github_issue_url": None,
        "evidence": [f"https://doi.org/{doi}"],
    }
    draft_path, is_new = _write_outbox_draft(ob_dir, draft_id, draft_obj)
    if comment.get("status") != "screened":
        screen_comment(
            cid,
            screen_note=screen_note or f"staged outbox draft {draft_id}",
            base_url=base_url,
            intake_secret=intake_secret,
            env=env,
            requester=requester,
        )
    return {"id": cid, "draft_id": draft_id, "doi": doi, "created": is_new, "draft_path": str(draft_path)}


open_problem_issue = stage_problem_issue


def record_sent_issue(github_issue_url, draft_id=None, doi=None, comment_id=None, outbox=None, base_url=None, intake_secret=None, env=None, requester=None):
    """Record on the Cloudflare Worker (and local outbox file if `draft_id` is given) that an approved outbox issue
    draft was sent to GitHub (`verdict='issue_opened'`, `github_issue_url`)."""
    url = str(github_issue_url or "").strip()
    if not url.startswith("https://github.com/"):
        raise IntakeError(f"Expected https://github.com/... issue URL, got {url!r}")

    draft_path = None
    if draft_id:
        safe_id = _validate_draft_id(draft_id)
        ob_dir = outbox_dir(outbox, env=env)
        cand = ob_dir / "queue" / f"{safe_id}.json"
        if cand.is_file():
            draft_path = cand
            draft_data = read_json(cand) or {}
            ref = draft_data.get("intake_source") or draft_data.get("intake_ref") or {}
            if ref.get("target") == "request" and not doi:
                doi = ref.get("doi")
            elif (ref.get("target") == "comment" or ref.get("comment_id")) and not comment_id:
                comment_id = ref.get("comment_id") or ref.get("id")

    if comment_id:
        res = _worker_call(
            "POST",
            "/_rp/api/admin/moderate",
            payload={"id": str(comment_id).strip(), "verdict": "issue_opened", "github_issue_url": url},
            base_url=base_url,
            intake_secret=intake_secret,
            require_auth=True,
            env=env,
            requester=requester,
        )
    elif doi:
        res = moderate_request(
            ids.normalize_doi(doi),
            verdict="issue_opened",
            github_issue_url=url,
            base_url=base_url,
            intake_secret=intake_secret,
            env=env,
            requester=requester,
        )
    else:
        raise IntakeError("Provide draft_id, doi, or comment_id to record_sent_issue.")

    if draft_path is not None:
        cur = read_json(draft_path) or {}
        cur["status"] = "sent"
        cur["sent_at"] = now()
        cur["github_issue_url"] = url
        write_json(draft_path, cur)
    return {**res, "github_issue_url": url}


mark_issue_opened = record_sent_issue


def screen_comment(comment_id, screen_note="", base_url=None, intake_secret=None, env=None, requester=None):
    """Mark a pending comment or problem report as `screened` after daily spam/PII screening."""
    return _worker_call(
        "POST",
        "/_rp/api/admin/moderate",
        payload={"id": str(comment_id).strip(), "verdict": "screened", "screen_note": _sanitize_issue_text(screen_note, 500)},
        base_url=base_url,
        intake_secret=intake_secret,
        require_auth=True,
        env=env,
        requester=requester,
    )


def approve_comment(comment_id, screen_note=None, base_url=None, intake_secret=None, env=None, requester=None):
    """Approve a comment so it appears on the paper page at the next site build."""
    payload = {"id": str(comment_id).strip(), "verdict": "approve"}
    if screen_note is not None:
        payload["screen_note"] = _sanitize_issue_text(screen_note, 500)
    return _worker_call(
        "POST",
        "/_rp/api/admin/moderate",
        payload=payload,
        base_url=base_url,
        intake_secret=intake_secret,
        require_auth=True,
        env=env,
        requester=requester,
    )


def reject_item(item_id=None, doi=None, base_url=None, intake_secret=None, env=None, requester=None):
    """Permanently delete a rejected spam/personal-data comment (`item_id`) or request (`doi`) from D1."""
    if item_id:
        payload = {"id": str(item_id).strip(), "verdict": "reject"}
    elif doi:
        payload = {"target": "request", "doi": ids.normalize_doi(doi), "verdict": "reject"}
    else:
        raise IntakeError("Provide either item_id or doi to reject.")
    return _worker_call(
        "POST",
        "/_rp/api/admin/moderate",
        payload=payload,
        base_url=base_url,
        intake_secret=intake_secret,
        require_auth=True,
        env=env,
        requester=requester,
    )


def fetch_public_snapshot(base_url=None, intake_secret=None, env=None, requester=None):
    """Fetch and strictly sanitize the public snapshot of website votes and approved comments."""
    e = os.environ if env is None else env
    secret = _clean_secret(e.get("RP_INTAKE_SECRET") if intake_secret is None else intake_secret)
    path = "/_rp/api/admin/public-snapshot" if secret else "/_rp/api/public-counts"
    raw = _worker_call(
        "GET",
        path,
        base_url=base_url,
        intake_secret=secret or None,
        require_auth=bool(secret),
        env=e,
        requester=requester,
    )

    votes = {}
    for raw_doi, count in (raw.get("votes") or {}).items():
        if str(raw_doi).startswith("st-"):
            continue
        try:
            doi = ids.normalize_doi(raw_doi)
        except ids.IdError:
            continue
        n = int(count or 0)
        if n > 0:
            votes[doi] = n

    approved_comments = {}
    for raw_doi, items in (raw.get("approved_comments") or {}).items():
        if str(raw_doi).startswith("st-") or not isinstance(items, list):
            continue
        try:
            doi = ids.normalize_doi(raw_doi)
        except ids.IdError:
            continue
        clean_items = []
        for item in items:
            if not isinstance(item, dict) or _is_selftest_item(item):
                continue
            if item.get("status") not in (None, "approved"):
                continue
            if item.get("kind") not in (None, "comment"):
                continue
            date_val = str(item.get("created_date") or item.get("date") or "").strip()[:10]
            body_val = str(item.get("body") or "").strip()
            if not date_val or not body_val:
                continue
            raw_name = item.get("name") if "name" in item else item.get("author_name")
            name_val = str(raw_name).strip() if raw_name else None
            clean_items.append({
                "id": str(item.get("id") or ""),
                "name": name_val or None,
                "date": date_val,
                "created_date": date_val,
                "body": body_val,
            })
        if clean_items:
            approved_comments[doi] = clean_items

    return {
        "turnstile_sitekey": str(raw.get("turnstile_sitekey") or ""),
        "votes": votes,
        "approved_comments": approved_comments,
    }


def export_public(out_path=None, base_url=None, intake_secret=None, env=None, requester=None):
    """Export `{turnstile_sitekey, votes, approved_comments}` (and optionally write to `out_path`)."""
    snap = fetch_public_snapshot(base_url=base_url, intake_secret=intake_secret, env=env, requester=requester)
    if out_path is not None:
        write_json(Path(out_path), snap)
    return snap


def main(argv=None, env=None, requester=None, out=None, err=None):
    env = os.environ if env is None else env
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err

    p = argparse.ArgumentParser(prog="python -m runpapers.intake", description="Desktop website intake pull, outbox staging, and comment moderation.")
    sub = p.add_subparsers(dest="cmd", required=True)

    for cmd_name in ("pull", "sync"):
        s_pull = sub.add_parser(cmd_name, help="Deduplicate pending website requests against GitHub and stage outbox drafts.")
        s_pull.add_argument("--repo")
        s_pull.add_argument("--base-url")
        s_pull.add_argument("--outbox")
        s_pull.add_argument("--json", action="store_true")

    s_queue = sub.add_parser("queue", help="List pending requests and pending/screened comments.")
    s_queue.add_argument("--base-url")
    s_queue.add_argument("--json", action="store_true")

    s_screen = sub.add_parser("screen", help="Mark a pending comment or problem report as screened.")
    s_screen.add_argument("id")
    s_screen.add_argument("--note", default="")
    s_screen.add_argument("--base-url")
    s_screen.add_argument("--json", action="store_true")

    s_approve = sub.add_parser("approve", help="Approve a comment for display on the paper page.")
    s_approve.add_argument("id")
    s_approve.add_argument("--note")
    s_approve.add_argument("--base-url")
    s_approve.add_argument("--json", action="store_true")

    s_reject = sub.add_parser("reject", help="Permanently delete a rejected comment or request from D1.")
    s_reject.add_argument("id", nargs="?")
    s_reject.add_argument("--doi")
    s_reject.add_argument("--base-url")
    s_reject.add_argument("--json", action="store_true")

    s_prob = sub.add_parser("problem-issue", help="Stage a `pack-problem` GitHub issue draft in the local outbox.")
    s_prob.add_argument("id")
    s_prob.add_argument("--repo")
    s_prob.add_argument("--outbox")
    s_prob.add_argument("--note")
    s_prob.add_argument("--base-url")
    s_prob.add_argument("--json", action="store_true")

    s_sent = sub.add_parser("mark-opened", help="Record on the Worker that an approved outbox draft was opened on GitHub.")
    s_sent.add_argument("--url", required=True)
    s_sent.add_argument("--draft-id")
    s_sent.add_argument("--doi")
    s_sent.add_argument("--comment-id")
    s_sent.add_argument("--outbox")
    s_sent.add_argument("--base-url")
    s_sent.add_argument("--json", action="store_true")

    s_exp = sub.add_parser("export", help="Export public vote counts and approved comments.")
    s_exp.add_argument("--out")
    s_exp.add_argument("--base-url")
    s_exp.add_argument("--json", action="store_true")

    args = p.parse_args(argv)
    try:
        if args.cmd in ("pull", "sync"):
            res = pull_intake(repo=args.repo, base_url=args.base_url, outbox=args.outbox, env=env, requester=requester)
        elif args.cmd == "queue":
            res = fetch_queue(base_url=args.base_url, env=env, requester=requester)
        elif args.cmd == "screen":
            res = screen_comment(args.id, screen_note=args.note, base_url=args.base_url, env=env, requester=requester)
        elif args.cmd == "approve":
            res = approve_comment(args.id, screen_note=args.note, base_url=args.base_url, env=env, requester=requester)
        elif args.cmd == "reject":
            res = reject_item(item_id=args.id, doi=args.doi, base_url=args.base_url, env=env, requester=requester)
        elif args.cmd == "problem-issue":
            res = stage_problem_issue(args.id, repo=args.repo, outbox=args.outbox, screen_note=args.note, base_url=args.base_url, env=env, requester=requester)
        elif args.cmd == "mark-opened":
            res = record_sent_issue(
                args.url,
                draft_id=args.draft_id,
                doi=args.doi,
                comment_id=args.comment_id,
                outbox=args.outbox,
                base_url=args.base_url,
                env=env,
                requester=requester,
            )
        elif args.cmd == "export":
            res = export_public(out_path=args.out, base_url=args.base_url, env=env, requester=requester)
        else:
            raise IntakeError(f"Unknown command: {args.cmd}")
    except IntakeError as e:
        print(f"intake error: {e}", file=err, flush=True)
        return 1

    print(json.dumps(res, indent=2, sort_keys=True), file=out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
