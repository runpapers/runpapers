"""Paper requests and votes. The public channel is the GitHub repository: one issue per paper (the "Request a
paper" form, label `request`), and a vote is a thumbs-up on that issue. `rp requests --sync` takes a snapshot of those
issues (requests/github.json, not tracked; the website build makes a fresh one). Maintainers can also log requests
locally (requests/requests.jsonl). Both are counted together, deduplicated across canonical DOIs, PMIDs, PMCIDs, and
preprint DOIs."""
import getpass
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

from . import ids, triage
from .registry import read_json, write_json
from .verify import now

GITHUB_FILE = "github.json"
META_FILE = "meta.json"   # paper details for requested papers, written by `rp requests --sync` (not in git)
# One format for every row on /requests/, the same fields the collection entries carry
META_KEYS = ("title", "first_author", "senior_author", "journal", "year", "pmid", "pmcid")
ISSUE_FORM = "request-paper.yml"
PUBLIC_STATUS_KEYS = ("requested", "in_progress", "available", "not_possible")


def normalize_public_status_key(raw):
    """Collapse any internal stage or status token into one of the four public status keys."""
    s = str(raw or "").strip().lower()
    if s in ("available", "live", "released"):
        return "available"
    if s == "not_possible":
        return "not_possible"
    if s in (
        "in_progress",
        "in-progress",
        "building",
        "ready",
        "runs",
        "checked",
        "reproduces",
        "agent-tested",
        "checking",
        "checking_data",
    ) or s.startswith("building"):
        return "in_progress"
    return "requested"

_DOI_IN_TEXT_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\]>\"'`,;]+)", re.IGNORECASE)
_PMID_IN_TEXT_RE = re.compile(
    r"(?:\bpmid[:\s]+|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{1,9})\b",
    re.IGNORECASE,
)
_PMCID_IN_TEXT_RE = re.compile(r"\b(PMC\d{4,12})\b", re.IGNORECASE)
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


def issue_url(repo, doi="", note=""):
    """Link to the pre-filled "Request a paper" form on GitHub."""
    q = {"template": ISSUE_FORM, "labels": "request", "title": f"Paper request: {doi}".strip()}
    if doi:
        q["doi"] = doi
    if note:
        q["why"] = note
    return f"https://github.com/{repo}/issues/new?" + urllib.parse.urlencode(q)


def _issue_ident(issue):
    """The DOI/PMID/PMCID a request issue is about: the form's "DOI or PMID" field, else the title after "Paper request:"."""
    body = issue.get("body") or ""
    m = re.search(r"###[ \t]*DOI or PMID[ \t]*\r?\n+\s*([^\n]+)", body)
    for cand in ((m.group(1) if m else ""), (issue.get("title") or "").split(":", 1)[-1]):
        cand = cand.strip().strip("`").strip()
        if cand and cand != "_No response_":
            return cand
    return None


def _scan_ids_in_text(text):
    """Return ordered `(pos, kind, normalized_value)` matches in `text`."""
    hits = []
    for m in _DOI_IN_TEXT_RE.finditer(text):
        raw_doi = m.group(1).rstrip(".")
        while raw_doi.endswith(")") and raw_doi.count(")") > raw_doi.count("("):
            raw_doi = raw_doi[:-1].rstrip(".")
        try:
            hits.append((m.start(), "doi", ids.normalize_doi(raw_doi)))
        except ids.IdError:
            pass
    for m in _PMID_IN_TEXT_RE.finditer(text):
        hits.append((m.start(), "pmid", m.group(1)))
    for m in _PMCID_IN_TEXT_RE.finditer(text):
        hits.append((m.start(), "pmcid", m.group(1).upper()))
    hits.sort(key=lambda item: item[0])
    return hits


def _extract_issue_aliases(issue):
    """Extract `(kind, normalized_value)` pairs from the structured identity portion of a GitHub `request` issue
    (`title`, `### DOI or PMID`, and `### Paper` metadata lines — never free-text rationale sections)."""
    found = set()
    title = str(issue.get("title") or "")
    body = str(issue.get("body") or "")

    ident = _issue_ident(issue)
    if ident:
        try:
            found.add(ids.parse_id(ident))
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
            found.add((kind, val))
        return found

    for _, kind, val in _scan_ids_in_text(title):
        found.add((kind, val))
    if found:
        return found

    # Unstructured issue with no ID in `title`: fall back to the first ID in `body` without sweeping comparison text
    stripped_body = body.strip().strip("`").strip()
    if stripped_body:
        try:
            found.add(ids.parse_id(stripped_body))
            return found
        except ids.IdError:
            pass
    body_hits = _scan_ids_in_text(body)
    if body_hits:
        _, kind, val = body_hits[0]
        found.add((kind, val))
    return found


def log_path(reg):
    return reg.root / "requests" / "requests.jsonl"


def events(reg):
    p = log_path(reg)
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def append(reg, ev):
    p = log_path(reg)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(ev, sort_keys=True) + "\n")


def _register_entry_aliases(amap, canonical_doi, entry, *, overwrite=False):
    if not isinstance(entry, dict):
        return

    def put(key):
        if overwrite or key not in amap:
            amap[key] = canonical_doi

    put(("doi", canonical_doi))
    raw_pmid = entry.get("pmid")
    if isinstance(raw_pmid, (str, int)) and not isinstance(raw_pmid, bool):
        pmid = str(raw_pmid).strip()
        if pmid and pmid.isdigit():
            put(("pmid", pmid))
    raw_pmcid = entry.get("pmcid")
    if isinstance(raw_pmcid, str):
        pmcid = raw_pmcid.strip().upper()
        if pmcid.startswith("PMC") and pmcid[3:].isdigit():
            put(("pmcid", pmcid))
    raw_other = entry.get("other_dois")
    other_list = raw_other if isinstance(raw_other, (list, tuple)) else ()
    for pre in [entry.get("preprint_doi"), *other_list]:
        if isinstance(pre, str) and pre.strip():
            try:
                put(("doi", ids.normalize_doi(pre)))
            except ids.IdError:
                pass
    raw_aliases = entry.get("aliases")
    alias_list = raw_aliases if isinstance(raw_aliases, (list, tuple)) else ()
    for al in alias_list:
        if isinstance(al, str) and al.strip():
            try:
                put(ids.parse_id(al))
            except ids.IdError:
                pass


def alias_index(reg):
    """Unified `(kind, normalized_value) -> canonical_doi` map across packs, collections, triage files, and request logs."""
    amap = {}
    # 1. Existing request events & synced GitHub issues (lowest precedence; overridden by triage/collections/packs)
    gh = read_json(reg.root / "requests" / GITHUB_FILE, {}) or {}
    for row in sorted(gh.get("issues") or [], key=lambda x: x.get("number") or 0):
        if not isinstance(row, dict):
            continue
        raw_d = row.get("doi")
        if not isinstance(raw_d, str) or not raw_d.strip():
            continue
        try:
            d = ids.normalize_doi(raw_d)
        except ids.IdError:
            continue
        _register_entry_aliases(amap, d, row, overwrite=False)
        if isinstance(row.get("ident"), str) and row["ident"].strip():
            try:
                amap.setdefault(ids.parse_id(row["ident"]), d)
            except ids.IdError:
                pass

    for ev in events(reg):
        if not isinstance(ev, dict):
            continue
        raw_d = ev.get("doi")
        if not isinstance(raw_d, str) or not raw_d.strip():
            continue
        try:
            d = ids.normalize_doi(raw_d)
        except ids.IdError:
            continue
        _register_entry_aliases(amap, d, ev, overwrite=False)

    # 2. Librarian triage records (`requests/triage/*.toml`)
    for k, target_doi in triage.alias_map(reg.root).items():
        amap[k] = target_doi

    # 3. Planned collection entries (`collections/*.toml`)
    for d, p in reg.planned().items():
        _register_entry_aliases(amap, d, p, overwrite=True)

    # 4. Built packs (`papers/*/pack.toml`, highest precedence)
    for pk in reg.packs():
        for k in pk.aliases():
            amap[k] = pk.doi

    return amap


def resolve_request_id(reg, ident, alias_map=None):
    """Resolve any DOI, PMID, PMCID, preprint DOI, or URL to its canonical lowercase DOI if known offline."""
    if not ident or not str(ident).strip():
        return None
    try:
        kind, val = ids.parse_id(str(ident))
    except ids.IdError:
        return None
    amap = alias_map if alias_map is not None else alias_index(reg)
    if (kind, val) in amap:
        return amap[(kind, val)]
    return val if kind == "doi" else None


def _get_json(url, token=None):
    h = {"Accept": "application/vnd.github+json", "User-Agent": "runpapers"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
        return json.loads(r.read())


def sync_github(reg, repo=None, token=None, fetch=None, resolve_online=True):
    """Snapshot the public request issues (open and closed) with their thumbs-up counts into requests/github.json,
    deduplicating PMID, PMCID, and preprint DOI aliases onto the canonical open issue."""
    repo = repo or reg.config.get("publish", {}).get("github_repo", "runpapers/runpapers")
    token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    fetch = fetch or _get_json
    issues = []
    for page in range(1, 11):
        batch = fetch(f"https://api.github.com/repos/{repo}/issues?labels=request&state=all&per_page=100&page={page}", token)
        issues += [i for i in batch or [] if "pull_request" not in i]
        if not batch or len(batch) < 100:
            break

    amap = alias_index(reg)
    canonical_by_doi = {}
    resolved_by_num = {}

    def _sync_rank(item):
        if item.get("state") == "open":
            return 0
        if item.get("state_reason") not in ("not_planned", "duplicate"):
            return 1
        return 2

    # Process open issues first, then completed/closed non-duplicates, then not_planned/duplicate issues.
    ordered = sorted(issues, key=lambda item: (_sync_rank(item), int(item.get("number") or 0)))
    for i in ordered:
        ident = _issue_ident(i)
        issue_aliases = _extract_issue_aliases(i)
        doi = resolve_request_id(reg, ident, alias_map=amap) if ident else None
        ident_kind = None
        if ident:
            try:
                ident_kind, _ = ids.parse_id(ident)
            except ids.IdError:
                ident_kind = None

        # When `ident` already parsed as an unknown DOI, only remap via structured PMID/PMCID identity aliases,
        # never via another DOI token. When `doi` is still None, check `issue_aliases` against `amap` or single DOI.
        if doi is not None and ident_kind == "doi" and ("doi", doi) not in amap:
            for ak in sorted(issue_aliases):
                if ak[0] in ("pmid", "pmcid") and ak in amap:
                    doi = amap[ak]
                    break
        elif doi is None:
            for ak in sorted(issue_aliases):
                if ak in amap:
                    doi = amap[ak]
                    break
            if doi is None:
                alias_dois = sorted(val for kind, val in issue_aliases if kind == "doi")
                if len(alias_dois) == 1:
                    doi = alias_dois[0]

        online_info = {}
        if ident and not doi and resolve_online:
            try:
                from .newpack import resolve_online as online
                online_info = online(ident) or {}
                for cand_id in (online_info.get("doi"), online_info.get("pmid"), online_info.get("pmcid")):
                    if cand_id:
                        mapped = resolve_request_id(reg, str(cand_id), alias_map=amap)
                        if mapped:
                            doi = mapped
                            break
                if not doi and online_info.get("doi"):
                    doi = ids.normalize_doi(online_info["doi"])
            except Exception:  # offline or unknown id: kept, shown as "needs a DOI"
                doi = None

        dup_of = None
        dup_num = None
        verified_pmids = sorted(val for kind, val in issue_aliases if kind == "pmid")
        verified_pmcids = sorted(val for kind, val in issue_aliases if kind == "pmcid")
        if doi:
            # Register verified structured identity aliases onto the canonical DOI so later alias issues deduplicate cleanly
            amap.setdefault(("doi", doi), doi)
            for ak in issue_aliases:
                if ak[0] in ("pmid", "pmcid") or ak[1] == doi or ident_kind != "doi":
                    amap.setdefault(ak, doi)
            for k_name, bucket in (("pmid", verified_pmids), ("pmcid", verified_pmcids)):
                if online_info.get(k_name):
                    try:
                        parsed_ak = ids.parse_id(str(online_info[k_name]))
                        amap.setdefault(parsed_ak, doi)
                        if parsed_ak[0] == k_name and parsed_ak[1] not in bucket:
                            bucket.append(parsed_ak[1])
                    except ids.IdError:
                        pass

            existing = canonical_by_doi.get(doi)
            if existing and existing["number"] != i["number"]:
                dup_of = existing["url"]
                dup_num = existing["number"]
            elif not existing and _sync_rank(i) in (0, 1):
                canonical_by_doi[doi] = {"number": i["number"], "url": i["html_url"]}

        raw_labels = i.get("labels") or []
        label_names = []
        for lb in raw_labels:
            lname = lb.get("name") if isinstance(lb, dict) else (lb if isinstance(lb, str) else "")
            lname = str(lname or "").strip().lower()
            if lname and lname not in label_names:
                label_names.append(lname)

        row = {
            "number": i["number"],
            "url": i["html_url"],
            "ident": ident,
            "doi": doi,
            "state": i.get("state"),
            "state_reason": i.get("state_reason"),
            "opened": i.get("created_at"),
            "votes": 1 + int((i.get("reactions") or {}).get("+1", 0)),
        }
        if label_names:
            row["labels"] = label_names
        if "in-progress" in label_names or "in_progress" in label_names:
            row["in_progress"] = True
        opener_raw = str(((i.get("user") or {}).get("login") if isinstance(i.get("user"), dict) else "") or "").strip()
        if opener_raw and not opener_raw.lower().endswith("[bot]") and re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?", opener_raw):
            row["opener_login"] = opener_raw
        if doi and len(verified_pmids) == 1:
            row["pmid"] = verified_pmids[0]
        if doi and len(verified_pmcids) == 1:
            row["pmcid"] = verified_pmcids[0]
        if dup_of:
            row["duplicate_of"] = dup_of
            row["duplicate_of_number"] = dup_num
        resolved_by_num[i["number"]] = row

    rows = [resolved_by_num[i["number"]] for i in issues]
    write_json(reg.root / "requests" / GITHUB_FILE, {"repo": repo, "synced": now(), "issues": rows})
    if resolve_online:
        known = {p.doi for p in reg.packs()} | {d for d, p in reg.planned().items() if p.get("title")}
        wanted = {r["doi"] for r in rows if r.get("doi")} | set(intake_votes(reg))
        write_json(reg.root / "requests" / META_FILE, resolve_meta(wanted - known))
    return rows


def _meta_cache_path():
    root = os.environ.get("RUNPAPERS_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "runpapers")
    return Path(root) / "request-meta.json"


def _online_meta(doi):
    """Crossref (title, authors, journal, year) and NCBI (PMID, PMCID) for one DOI."""
    import time
    from .newpack import crossref, idconv, pubmed_pmid
    out = {k: v for k, v in crossref(doi).items() if v}
    time.sleep(0.4)   # NCBI allows 3 requests a second without a key
    out.update({k: v for k, v in idconv(doi).items() if k in ("pmid", "pmcid") and v})
    if not out.get("pmid"):
        time.sleep(0.4)
        pm = pubmed_pmid(doi)
        if pm:
            out["pmid"] = pm
    return out


def _online_tags(pmid, title):
    from . import autotag
    return autotag.tags_for(pmid=pmid, title=title)


def resolve_meta(dois, lookup=None, cache_path=None, tagger=None):
    """Paper details for requested DOIs in the collection entries' format (META_KEYS, plus `tags`): from the cache,
    else looked up online and cached once complete (title and PMID). A paper that can't be looked up now is tried
    again next time. Tags come from the paper's PubMed record matched against the vocabulary (autotag), once per
    paper with a PMID; curated collection tags replace them wherever a paper has both."""
    lookup = lookup or _online_meta
    tagger = tagger or _online_tags
    cp = Path(cache_path) if cache_path else _meta_cache_path()
    cache = read_json(cp, {}) or {}
    out, changed = {}, False
    for d in sorted({x for x in dois if x}):
        m = dict(cache.get(d) or {})
        if not (m.get("title") and m.get("pmid")):
            try:
                found = lookup(d) or {}
            except Exception:  # offline or rate-limited: keep what the cache had
                found = {}
            m.update({k: (str(found[k]) if k in ("pmid", "pmcid") else found[k]) for k in META_KEYS if found.get(k)})
            if m.get("title") and m != cache.get(d):
                cache[d] = m
                changed = True
        if m.get("pmid") and "tags" not in m:
            try:
                m["tags"] = {g: list(v) for g, v in (tagger(m["pmid"], m.get("title") or "") or {}).items() if v}
            except Exception:  # offline: tag next time
                m.pop("tags", None)
            if "tags" in m:
                cache[d] = m
                changed = True
        tags = m.get("tags") or {}
        m = {k: m[k] for k in META_KEYS if m.get(k)}
        if tags:
            m["tags"] = tags
        if m:
            out[d] = m
    if changed:
        cp.parent.mkdir(parents=True, exist_ok=True)
        write_json(cp, cache)
    return out


def request_meta(reg):
    return read_json(reg.root / "requests" / META_FILE, {}) or {}


def who(by=None):
    return by or f"local:{getpass.getuser()}"


def open_request_issue(reg, doi, alias_map=None):
    """Find the open canonical GitHub `request` issue matching `doi` (including PMID, PMCID, and preprint DOI aliases)."""
    amap = alias_map if alias_map is not None else alias_index(reg)
    norm_doi = resolve_request_id(reg, doi, alias_map=amap) or ids.normalize_doi(doi)
    gh = read_json(reg.root / "requests" / GITHUB_FILE, {}) or {}
    for r in sorted(gh.get("issues") or [], key=lambda x: int(x.get("number") or 0)):
        if r.get("state") != "open" or r.get("state_reason") in ("not_planned", "duplicate"):
            continue
        if r.get("duplicate_of"):
            continue
        for cand in (r.get("doi"), r.get("ident"), r.get("pmid"), r.get("pmcid")):
            if cand and resolve_request_id(reg, cand, alias_map=amap) == norm_doi:
                return r
    return None


def _open_github_issue_for_doi(reg, doi, alias_map=None):
    return open_request_issue(reg, doi, alias_map=alias_map)


def request(reg, ident, note="", by=None, title=None, pmid=None, pmcid=None, preprint_doi=None):
    amap = alias_index(reg)
    doi = resolve_request_id(reg, ident, alias_map=amap)
    if not doi:
        raise SystemExit(f"{ident}: can't turn this into a DOI offline; give the DOI (or run `rp resolve {ident} --online`)")
    by = who(by)
    existing_gh = _open_github_issue_for_doi(reg, doi, alias_map=amap)
    has_local_req = any(
        resolve_request_id(reg, e.get("doi"), alias_map=amap) == doi and e.get("type") == "request"
        for e in events(reg)
    )
    if has_local_req or existing_gh:
        v = vote(reg, doi, by)
        res = {**v, "duplicate": True}
        if existing_gh and existing_gh.get("url"):
            res["duplicate_of"] = existing_gh["url"]
        return res

    ev = {
        "type": "request",
        "doi": doi,
        "by": by,
        "at": now(),
        "note": note,
        "title": title or reg.planned().get(doi, {}).get("title"),
    }
    aliases = []
    try:
        kind, val = ids.parse_id(str(ident))
        if not (kind == "doi" and val == doi):
            aliases.append(val)
    except ids.IdError:
        pass
    if pmid:
        ev["pmid"] = str(pmid).strip()
    if pmcid:
        ev["pmcid"] = str(pmcid).strip().upper()
    if preprint_doi:
        ev["preprint_doi"] = ids.normalize_doi(preprint_doi)
    if aliases:
        ev["aliases"] = aliases
    append(reg, ev)
    return {"doi": doi, "new": True, "duplicate": False}


def vote(reg, ident, by=None):
    amap = alias_index(reg)
    doi = resolve_request_id(reg, ident, alias_map=amap) or ids.normalize_doi(ident)
    by = who(by)
    if any(resolve_request_id(reg, e.get("doi"), alias_map=amap) == doi and e.get("by") == by for e in events(reg)):
        return {"doi": doi, "new": False, "note": "already counted"}
    append(reg, {"type": "vote", "doi": doi, "by": by, "at": now()})
    return {"doi": doi, "new": True}


def normalize_votes_map(raw_votes, reg=None, alias_map=None):
    """Normalize a `{doi: count}` mapping (merging preprint/alias keys onto canonical DOIs when `reg` is given)."""
    votes = {}
    amap = alias_map if alias_map is not None else (alias_index(reg) if reg is not None else None)
    for raw_doi, count in (raw_votes or {}).items():
        if not raw_doi or str(raw_doi).startswith("st-"):
            continue
        try:
            d = ids.normalize_doi(str(raw_doi))
        except ids.IdError:
            continue
        if amap is not None and ("doi", d) in amap:
            d = amap[("doi", d)]
        try:
            n = int(count or 0)
        except (TypeError, ValueError):
            continue
        if n > 0:
            votes[d] = votes.get(d, 0) + n
    return votes


def in_progress_github_issues(reg):
    """Return `{doi: row}` for canonical DOIs that have an open GitHub `request` issue labelled `in-progress`."""
    amap = alias_index(reg)
    gh = read_json(reg.root / "requests" / GITHUB_FILE, {}) or {}
    out = {}
    for r in sorted(gh.get("issues") or [], key=lambda x: int(x.get("number") or 0)):
        if not isinstance(r, dict) or r.get("state") != "open" or r.get("state_reason") in ("not_planned", "duplicate"):
            continue
        if r.get("duplicate_of"):
            continue
        labels = {
            (lb.get("name") if isinstance(lb, dict) else str(lb)).strip().lower()
            for lb in (r.get("labels") or [])
            if (isinstance(lb, dict) and lb.get("name")) or (isinstance(lb, str) and lb.strip())
        }
        if not (r.get("in_progress") or "in-progress" in labels or "in_progress" in labels):
            continue
        d = resolve_request_id(reg, r.get("doi") or r.get("ident"), alias_map=amap)
        if d:
            out.setdefault(d, r)
    return out


def closed_not_planned_issues(reg):
    """Return `{doi: {url, votes, reason, note, opened}}` for DOIs closed as `not_planned` with no open or completed
    canonical `request` issue."""
    amap = alias_index(reg)
    triage_docs = triage.load_all_triage(reg.root)
    gh = read_json(reg.root / "requests" / GITHUB_FILE, {}) or {}
    active_or_completed_dois = set()
    closed = {}
    for r in sorted(gh.get("issues") or [], key=lambda x: x.get("number") or 0):
        raw_doi = r.get("doi")
        if not raw_doi:
            continue
        d = resolve_request_id(reg, raw_doi, alias_map=amap)
        if not d:
            continue
        if r.get("state") == "open":
            active_or_completed_dois.add(d)
        elif r.get("state") == "closed" and r.get("state_reason") not in ("not_planned", "duplicate"):
            active_or_completed_dois.add(d)
        elif r.get("state_reason") == "not_planned" and not r.get("duplicate_of"):
            tdoc = triage_docs.get(d) or {}
            t_reason = (
                str(tdoc.get("not_possible_reason") or "").strip()
                if tdoc.get("feasible") is False and isinstance(tdoc.get("not_possible_reason"), str)
                else ""
            )
            cur = closed.setdefault(
                d,
                {
                    "doi": d,
                    "url": r.get("url"),
                    "votes": 0,
                    "reason": r.get("reason") or (t_reason or None),
                    "note": r.get("note"),
                    "title": r.get("title") or tdoc.get("title"),
                    "opened": r.get("opened"),
                },
            )
            cur["votes"] += int(r.get("votes") or 0)
            if r.get("url") and not cur.get("url"):
                cur["url"] = r["url"]
            if r.get("reason"):
                cur["reason"] = r["reason"]
            elif not cur.get("reason") and t_reason:
                cur["reason"] = t_reason
            if r.get("note"):
                cur["note"] = r["note"]
    return {d: info for d, info in closed.items() if d not in active_or_completed_dois}


def intake_votes(reg, intake_path=None):
    """Read website vote totals `{doi: count}` from an exported public intake snapshot (never overwriting GitHub votes)."""
    if intake_path is not None:
        p = Path(intake_path)
    else:
        env_p = os.environ.get("RUNPAPERS_INTAKE", "").strip()
        p = Path(env_p) if env_p else (reg.root / "build" / "intake.json")
    if not p.is_file():
        return {}
    raw = read_json(p, {}) or {}
    return normalize_votes_map(raw.get("votes"), reg=reg)


def summary(reg, website_votes=None, intake_path=None):
    from .verify import status  # local import: verify imports nothing from here

    amap = alias_index(reg)
    triage_docs = triage.load_all_triage(reg.root)
    packs = {p.doi: p for p in reg.packs()}
    planned = reg.planned()
    web_map = (
        normalize_votes_map(website_votes, reg=reg, alias_map=amap)
        if website_votes is not None
        else intake_votes(reg, intake_path=intake_path)
    )
    closed_np = closed_not_planned_issues(reg)
    meta = request_meta(reg)
    agg = {}
    for e in events(reg):
        d = resolve_request_id(reg, e.get("doi"), alias_map=amap)
        if not d:
            continue
        a = agg.setdefault(d, {"doi": d, "title": None, "voters": set(), "first": e["at"], "notes": [], "duplicate_issues": []})
        a["voters"].add(e["by"])
        if e.get("title"):
            a["title"] = e["title"]
        if e.get("note"):
            a["notes"].append(e["note"])
    gh = read_json(reg.root / "requests" / GITHUB_FILE, {}) or {}
    sorted_gh = sorted(
        gh.get("issues", []),
        key=lambda r: (
            0 if r.get("state") == "open" else 1,
            1 if r.get("duplicate_of") else 0,
            int(r.get("number") or 0),
        ),
    )
    for r in sorted_gh:
        if not r.get("doi"):
            continue
        d = resolve_request_id(reg, r["doi"], alias_map=amap)
        if not d:
            continue
        if r.get("state_reason") in ("not_planned", "duplicate") and (d in closed_np and not r.get("duplicate_of")):
            continue
        a = agg.setdefault(
            d,
            {"doi": d, "title": None, "voters": set(), "first": r.get("opened") or now(), "notes": [], "duplicate_issues": []},
        )
        a["gh_votes"] = a.get("gh_votes", 0) + r["votes"]
        if r.get("duplicate_of"):
            a["duplicate_issues"].append(r["url"])
            a.setdefault("issue", r["duplicate_of"])
        else:
            a.setdefault("issue", r["url"])
        a["first"] = min(a["first"], r.get("opened") or a["first"])
    for d, wv in web_map.items():
        if wv > 0 and (d not in closed_np or d in packs):
            agg.setdefault(d, {"doi": d, "title": None, "voters": set(), "first": now(), "notes": [], "duplicate_issues": []})
    out = []
    for d, a in agg.items():
        if d in packs:
            st = status(packs[d])["stage"]
            state = "live" if st in ("reproduces", "agent-tested", "released") else f"building ({st})"
        elif d in planned:
            state = "planned"
        else:
            state = "requested"
        gh_v = len(a["voters"]) + a.get("gh_votes", 0)
        web_v = max(0, int(web_map.get(d, 0) or 0))
        fallback_title = (
            packs[d].title
            if d in packs
            else (planned.get(d, {}).get("title") or (triage_docs.get(d) or {}).get("title"))
        )
        details = {**meta.get(d, {}), **{k: v for k, v in (planned.get(d) or {}).items() if k in META_KEYS and v}}
        if d in packs:
            details.update({k: v for k, v in packs[d].paper.items() if k in META_KEYS and v})
            details["title"] = packs[d].title
        row_out = {
            **{k: details[k] for k in META_KEYS if details.get(k) and k != "title"},
            **({"tags": details["tags"]} if details.get("tags") and d not in planned and d not in packs else {}),
            "doi": d,
            "title": a["title"] or fallback_title or details.get("title"),
            "website_votes": web_v,
            "github_votes": gh_v,
            "votes": web_v + gh_v,
            "first": a["first"],
            "status": state,
            "notes": a["notes"][-3:],
            "issue": a.get("issue"),
        }
        if a["duplicate_issues"]:
            row_out["duplicate_issues"] = list(a["duplicate_issues"])
        out.append(row_out)
    return sorted(out, key=lambda r: (-r["votes"], r["first"]))


def rank(
    reg,
    *,
    limit=2,
    website_votes=None,
    intake_path=None,
    active_collections=("bican-2026",),
):
    """Deterministically rank open paper requests (`rp requests rank`).

    Excludes any paper whose public status is `Available`, `In progress`, or `Not possible`.
    Splits remaining `Requested` papers into:
      - `needs_triage`: missing/invalid `requests/triage/<slug>.toml`, or `feasible == False` awaiting
        `Not possible` confirmation (`needs_not_possible_confirmation == True`).
      - `ready`: lint-clean `feasible == True` triage records ordered by:
          1. `votes` (`website_votes + github_votes`, descending),
          2. `collection_priority` (`1` if in `active_collections`, else `0`, descending),
          3. `open_panel_ratio` (open reproducible panels / data-backed panels, descending),
          4. `compute_simplicity` (`2` laptop, `1` CPU cluster only, `0` GPU required, descending),
          5. `first_requested_at`, then canonical `doi` (ascending).
    """
    from . import release

    limit_n = max(0, int(limit))
    active_set = {str(c).strip().lower() for c in (active_collections or ()) if str(c).strip()}
    packs = {p.doi: p for p in reg.packs()}
    planned = reg.planned()
    closed_np = closed_not_planned_issues(reg)
    gh_in_progress = in_progress_github_issues(reg)
    rows = summary(reg, website_votes=website_votes, intake_path=intake_path)
    lint_all = triage.lint_triage(reg.root)
    lint_by_doi = lint_all.get("results") or {}

    def _public_key_for(d):
        if d in packs:
            return "available" if release.latest_published(packs[d]) is not None else "in_progress"
        p_st = normalize_public_status_key((planned.get(d) or {}).get("status"))
        if p_st == "not_possible" or (d in closed_np and d not in gh_in_progress):
            return "not_possible"
        if d in gh_in_progress or p_st == "in_progress":
            return "in_progress"
        return "requested"

    excluded_counts = {"available": 0, "in_progress": 0, "not_possible": 0}
    seen_universe = (
        set(packs)
        | {r["doi"] for r in rows}
        | set(closed_np)
        | set(gh_in_progress)
        | {d for d, p in planned.items() if normalize_public_status_key(p.get("status")) in ("in_progress", "not_possible")}
    )
    for d in seen_universe:
        pk_st = _public_key_for(d)
        if pk_st in excluded_counts:
            excluded_counts[pk_st] += 1

    needs_triage = []
    ready_raw = []
    for r in rows:
        d = r["doi"]
        if _public_key_for(d) != "requested":
            continue
        tp = triage.triage_path(reg.root, d)
        lres = lint_by_doi.get(d) if tp.is_file() else None
        if tp.is_file() and lres is None:
            lres = triage.lint_triage(reg.root, doi=d)["results"].get(d)

        base_item = {
            "doi": d,
            "title": r.get("title") or d,
            "status": "Requested",
            "issue": r.get("issue"),
            "website_votes": int(r.get("website_votes") or 0),
            "github_votes": int(r.get("github_votes") or 0),
            "votes": int(r.get("votes") or 0),
            "first_requested_at": r.get("first"),
        }

        if not tp.is_file():
            needs_triage.append({
                **base_item,
                "triage_state": "missing",
                "feasible": None,
                "needs_not_possible_confirmation": False,
                "not_possible_reason": None,
                "triage_errors": [f"missing {tp.name}"],
            })
            continue

        if not lres or not lres.get("ok"):
            needs_triage.append({
                **base_item,
                "triage_state": "invalid",
                "feasible": (lres or {}).get("feasible"),
                "needs_not_possible_confirmation": False,
                "not_possible_reason": None,
                "triage_errors": list((lres or {}).get("errors") or [f"invalid {tp.name}"]),
            })
            continue

        rec = lres.get("record") or {}
        if lres.get("feasible") is False:
            needs_triage.append({
                **base_item,
                "title": rec.get("title") or base_item["title"],
                "triage_state": "awaiting_not_possible_confirmation",
                "feasible": False,
                "needs_not_possible_confirmation": True,
                "not_possible_reason": str(rec.get("not_possible_reason") or "").strip(),
                "triage_errors": [],
            })
            continue

        p_info = planned.get(d) or {}
        cand_cols = [rec.get("collection"), p_info.get("collection"), *(p_info.get("collections") or [])]
        clean_cols = [str(c).strip() for c in cand_cols if isinstance(c, str) and c.strip()]
        col_slug = next((c for c in clean_cols if c.lower() in active_set), clean_cols[0] if clean_cols else None)
        col_prio = 1 if any(c.lower() in active_set for c in clean_cols) else 0

        panels = [p for p in (rec.get("panels") or []) if isinstance(p, dict)]
        data_backed = [p for p in panels if p.get("needs") != "not_reproducible"]
        open_repro = [p for p in data_backed if p.get("access") == "open" and p.get("reproducible") is True]
        exact_ratio = (len(open_repro) / len(data_backed)) if data_backed else 0.0
        open_ratio = round(exact_ratio, 6)

        req_gpu = bool(rec.get("needs_gpu")) or any(p.get("needs") == "gpu" for p in open_repro)
        req_cluster = bool(rec.get("needs_cluster")) or req_gpu or any(p.get("needs") in ("cluster", "gpu") for p in open_repro)
        comp_simplicity = 0 if req_gpu else (1 if req_cluster else 2)
        comp_profile = "gpu" if req_gpu else ("cluster" if req_cluster else "laptop")

        sources = [s for s in (rec.get("sources") or []) if isinstance(s, dict)]
        src_terms = [str(s["terms"]).strip() for s in sources if isinstance(s.get("terms"), str) and s["terms"].strip()]

        ready_raw.append({
            **base_item,
            "title": rec.get("title") or base_item["title"],
            "collection": col_slug,
            "collection_priority": col_prio,
            "open_panel_ratio": open_ratio,
            "open_reproducible_panels": len(open_repro),
            "data_backed_panels": len(data_backed),
            "compute_simplicity": comp_simplicity,
            "compute_profile": comp_profile,
            "needs_cluster": req_cluster,
            "needs_gpu": req_gpu,
            "estimated_open_bytes": int(rec.get("estimated_open_bytes") or 0),
            "source_terms": src_terms,
            "_exact_ratio": exact_ratio,
        })

    needs_triage.sort(key=lambda x: (-x["votes"], str(x.get("first_requested_at") or ""), x["doi"]))
    ready_raw.sort(
        key=lambda r: (
            -r["votes"],
            -r["collection_priority"],
            -r["_exact_ratio"],
            -r["compute_simplicity"],
            str(r.get("first_requested_at") or ""),
            r["doi"],
        )
    )
    ready = []
    for idx, item in enumerate(ready_raw, start=1):
        clean_item = {k: v for k, v in item.items() if k != "_exact_ratio"}
        ready.append({"rank": idx, **clean_item})

    not_possible_pending = [x for x in needs_triage if x["needs_not_possible_confirmation"]]
    recommended = ready[:limit_n]
    ranked = {
        "generated": now(),
        "limit": limit_n,
        "needs_triage": needs_triage,
        "needs_not_possible_confirmation": not_possible_pending,
        "ready": ready,
        "recommended": recommended,
        "excluded_counts": excluded_counts,
    }
    ranked["inbox_prompts"] = {
        "shortlist": build_shortlist_inbox_prompt(ranked),
        "not_possible": build_not_possible_inbox_prompts(ranked),
    }
    return ranked


def _prose_title(raw_title, fallback="Requested paper", max_len=85):
    from . import outbox

    return outbox.sanitize_inbox_prose(raw_title, max_len=max_len, fallback=fallback, end_sentence=False)


def _prose_sentence(raw_text, max_len=200):
    from . import outbox

    return outbox.sanitize_inbox_prose(
        raw_text,
        max_len=max_len,
        fallback="No main-figure panels have openly accessible primary data.",
        end_sentence=True,
    )


def build_shortlist_inbox_prompt(ranked):
    """Format a scientist-prose one-click Inbox choice payload (< 1,200 chars, zero code tokens) for the weekly shortlist."""
    rec_items = list((ranked or {}).get("recommended") or [])
    ready_items = list((ranked or {}).get("ready") or [])
    if not rec_items:
        return None

    if len(rec_items) >= 2:
        first, second = rec_items[0], rec_items[1]
        t1 = _prose_title(first.get("title"), fallback="top ranked request", max_len=72)
        t2 = _prose_title(second.get("title"), fallback="second ranked request", max_len=72)
        v1 = int(first.get("votes") or 0)
        v2 = int(second.get("votes") or 0)
        v1_word = "1 combined vote" if v1 == 1 else f"{v1} combined votes"
        v2_word = "1 combined vote" if v2 == 1 else f"{v2} combined votes"
        rec_opt = f"Start packs for {t1} and {t2}"
        if len(ready_items) >= 3:
            third = ready_items[2]
            t3 = _prose_title(third.get("title"), fallback="alternate ranked request", max_len=72)
            alt_opt = f"Start {t1} and {t3} instead"
            alt_dois = [first["doi"], third["doi"]]
        else:
            alt_opt = f"Start only {t1} first"
            alt_dois = [first["doi"]]
        hold_opt = "Hold new pack starts this week"
        options = [rec_opt, alt_opt, hold_opt]
        context = (
            f"We audited the open paper requests for public data access, reuse terms, and figure reproducibility. "
            f"The two highest-priority ready candidates are {t1} ({v1_word}) and {t2} ({v2_word}), both with verified open datasets."
        )
        rec_dois = [first["doi"], second["doi"]]
    else:
        only = rec_items[0]
        t1 = _prose_title(only.get("title"), fallback="top ranked request", max_len=80)
        v1 = int(only.get("votes") or 0)
        v1_word = "1 combined vote" if v1 == 1 else f"{v1} combined votes"
        rec_opt = f"Start a pack for {t1}"
        hold_opt = "Hold new pack starts this week"
        options = [rec_opt, hold_opt]
        context = (
            f"We audited the open paper requests for public data access, reuse terms, and figure reproducibility. "
            f"One feasible candidate is ready now: {t1} ({v1_word}), with verified open main-figure datasets."
        )
        rec_dois = [only["doi"]]
        alt_dois = []

    return {
        "kind": "weekly_shortlist",
        "recommended_dois": rec_dois,
        "alternate_dois": alt_dois,
        "question": "Which requested papers should enter pack building next?",
        "context": context,
        "options": options,
        "options_str": "|".join(options),
        "rec": options[0],
        "why": "They lead the audited request queue on combined community votes, collection priority, and open main-figure data.",
        "meanwhile": "Continuing daily request audits and verification checks on active packs while waiting for your choice.",
    }


def build_not_possible_inbox_prompts(ranked):
    """Format scientist-prose one-click Inbox choice payloads (< 1,200 chars, zero code tokens) for `feasible = false` requests."""
    pending = list((ranked or {}).get("needs_not_possible_confirmation") or [])
    prompts = []
    for item in pending:
        title_txt = _prose_title(item.get("title"), fallback="this requested paper", max_len=80)
        votes = int(item.get("votes") or 0)
        votes_phrase = "1 combined vote" if votes == 1 else f"{votes} combined votes"
        reason_sentence = _prose_sentence(
            item.get("not_possible_reason") or "No main-figure panels have openly accessible primary data.",
            max_len=210,
        )
        options = [
            "Confirm Not possible and queue explanation",
            "Keep open in Requested and re-check sources",
        ]
        prompts.append({
            "kind": "not_possible_confirmation",
            "doi": item["doi"],
            "issue": item.get("issue"),
            "not_possible_reason": item.get("not_possible_reason"),
            "question": "Should we mark this paper request as Not possible?",
            "context": (
                f"Our data audit checked every main figure of {title_txt} ({votes_phrase}). "
                f"{reason_sentence} "
                "Confirming records that explanation on the requests page and queues a closing note on the request thread."
            ),
            "options": options,
            "options_str": "|".join(options),
            "rec": options[0],
            "why": "No main-figure panels have openly accessible primary data that an agent can reproduce right now.",
            "meanwhile": "Keeping the paper listed as Requested until you confirm.",
        })
    return prompts


def inbox_prompts(
    reg,
    *,
    limit=2,
    website_votes=None,
    intake_path=None,
    active_collections=("bican-2026",),
):
    """Return ready-to-send one-click Inbox prompts (`shortlist` and `not_possible`) for the request queue."""
    ranked = rank(
        reg,
        limit=limit,
        website_votes=website_votes,
        intake_path=intake_path,
        active_collections=active_collections,
    )
    return ranked["inbox_prompts"]
