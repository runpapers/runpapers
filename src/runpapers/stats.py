"""Usage counting, public status history, 10x spike holdout, and immutable daily snapshots (`rp stats pull`).

Reads daily visitor/agent/download counts from Cloudflare Workers Analytics Engine (`runpapers_hits`, excluding all
`st-*` self-test rows), cumulative archive downloads from Zenodo, Hugging Face, and GitHub Releases, and maps every
known paper to one of four public statuses (`Requested`, `In progress`, `Available`, `Not possible`) without exposing
internal verification stages or crawler counts publicly."""
import datetime as dt
import http.client
import json
import os
import re
import statistics
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import data as data_mod
from . import ids, release, requests_log, verify
from .registry import read_json, write_json

PUBLIC_STATUSES = ("Requested", "In progress", "Available", "Not possible")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ZENODO_ID_RE = re.compile(r"(?:zenodo\.org/records/|10\.5281/zenodo\.)(\d+)")
HF_DATASET_RE = re.compile(r"huggingface\.co/datasets/([^/?#]+/[^/?#]+)")
_RELEASE_REASON_VER_RE = re.compile(r"\breleased v(\d+\.\d+\.\d+)\b")


def _clean_secret(val):
    return "".join(str(val or "").split())


def _redact_secrets(text, *secrets):
    cleaned = " ".join(str(text or "").split())
    candidates = []
    for secret in secrets:
        raw_s = " ".join(str(secret or "").split())
        s = _clean_secret(secret)
        for cand in (raw_s, s):
            if cand and cand not in candidates:
                candidates.append(cand)
        for part in re.findall(r"[A-Za-z0-9_-]{6,}", s):
            if part not in candidates:
                candidates.append(part)
    for cand in sorted(candidates, key=len, reverse=True):
        cleaned = cleaned.replace(cand, "[redacted]")
    return cleaned


def _summarize_wae_error(body, *secrets, limit=240):
    raw = str(body or "").strip()
    if not raw:
        return "empty response body"
    try:
        obj = json.loads(raw)
    except ValueError:
        obj = None
    extracted = raw
    if isinstance(obj, dict):
        errs = obj.get("errors")
        if isinstance(errs, list) and errs:
            parts = []
            for item in errs:
                if isinstance(item, dict):
                    code = item.get("code")
                    msg = str(item.get("message") or "").strip()
                    if code is not None and msg:
                        parts.append(f"[{code}] {msg}")
                    elif msg:
                        parts.append(msg)
                elif item:
                    parts.append(str(item))
            if parts:
                extracted = "; ".join(parts)
        elif isinstance(obj.get("error"), str) and obj["error"].strip():
            extracted = obj["error"].strip()
    return _redact_secrets(extracted, *secrets)[:limit]


def default_http(url, *, method="GET", headers=None, body=None, timeout=60):
    hdrs = {"User-Agent": data_mod.UA, **(headers or {})}
    payload = body.encode("utf-8") if isinstance(body, str) else body
    req = urllib.request.Request(url, data=payload, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, exc.read().decode("utf-8", errors="replace")


def build_wae_sql(date_str):
    if not DATE_RE.fullmatch(str(date_str or "")):
        raise ValueError(f"invalid UTC date {date_str!r}; expected YYYY-MM-DD")
    day = dt.date.fromisoformat(date_str)
    next_day = (day + dt.timedelta(days=1)).isoformat()
    return (
        "SELECT blob1 AS kind, blob2 AS type, blob3 AS paper, blob4 AS action, SUM(_sample_interval) AS n "
        "FROM runpapers_hits "
        f"WHERE timestamp >= toDateTime('{day.isoformat()} 00:00:00') "
        f"AND timestamp < toDateTime('{next_day} 00:00:00') "
        "AND blob3 != '' "
        "AND blob4 NOT LIKE 'st-%' "
        "GROUP BY kind, type, paper, action "
        "FORMAT JSON"
    )


def classify_wae_rows(rows, slug_to_doi):
    out = {}
    for r in rows or ():
        if not isinstance(r, dict):
            continue
        kind = str(r.get("kind", r.get("blob1", "")) or "").strip().lower()
        typ = str(r.get("type", r.get("blob2", "")) or "").strip().lower()
        paper_slug = str(r.get("paper", r.get("blob3", "")) or "").strip()
        action = str(r.get("action", r.get("blob4", "")) or "").strip()
        if action.lower().startswith("st-") or paper_slug.lower().startswith("st-"):
            continue
        doi = slug_to_doi.get(paper_slug)
        if not doi:
            continue
        try:
            n = int(round(float(r.get("n", r.get("count", 0)) or 0)))
        except (TypeError, ValueError):
            continue
        if n <= 0:
            continue
        rec = out.setdefault(doi, {"people_views": 0, "agent_views": 0, "crawlers": 0, "rp_get": 0})
        if kind == "crawler":
            rec["crawlers"] += n
        elif typ == "pack" and action == "get":
            rec["rp_get"] += n
        elif kind == "person" and typ == "html":
            rec["people_views"] += n
        elif kind in ("agent", "script") and typ in ("agent", "md"):
            rec["agent_views"] += n
    return out


_WAE_UNCONFIGURED_NOTE = "cloudflare analytics credentials not set; daily edge counts defaulted to 0"


def fetch_wae_counts(date_str, slug_to_doi, *, env=None, http_fn=None):
    use_http = http_fn or default_http
    e = os.environ if env is None else env
    token = _clean_secret(e.get("CLOUDFLARE_API_TOKEN", ""))
    account = _clean_secret(e.get("CLOUDFLARE_ACCOUNT_ID", ""))
    if not token or not account:
        return {}, [_WAE_UNCONFIGURED_NOTE]
    sql = build_wae_sql(date_str)
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/analytics_engine/sql"
    try:
        code, body = use_http(url, method="POST", headers={"Authorization": f"Bearer {token}"}, body=sql)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
        detail = _redact_secrets(exc, token, account)[:240]
        return {}, [f"Cloudflare Analytics Engine request failed for {date_str}: {detail}; daily edge counts defaulted to 0"]
    if code != 200:
        detail = _summarize_wae_error(body, token, account)
        return {}, [f"Cloudflare Analytics Engine query failed for {date_str} (HTTP {code}): {detail}; daily edge counts defaulted to 0"]
    try:
        payload = json.loads(body) if str(body or "").strip() else {}
    except ValueError as exc:
        redacted_exc = _redact_secrets(exc, token, account)
        redacted_body = _redact_secrets(body, token, account)[:160]
        detail = f"{redacted_exc}: {redacted_body}" if redacted_body else redacted_exc
        return {}, [f"Cloudflare Analytics Engine returned invalid JSON for {date_str}: {detail}; daily edge counts defaulted to 0"]
    if not isinstance(payload, dict) or (payload.get("success") is False and "data" not in payload):
        detail = _summarize_wae_error(body, token, account)
        return {}, [f"Cloudflare Analytics Engine returned unexpected payload for {date_str}: {detail}; daily edge counts defaulted to 0"]
    rows = payload.get("data")
    if rows is not None and not isinstance(rows, list):
        return {}, [f"Cloudflare Analytics Engine returned non-list data for {date_str}; daily edge counts defaulted to 0"]
    return classify_wae_rows(rows, slug_to_doi), []


def _zenodo_record_id(pk, rel):
    if not rel:
        return None
    for candidate in (rel.get("zenodo"), rel.get("doi")):
        m = ZENODO_ID_RE.search(str(candidate or ""))
        if m:
            return m.group(1)
    rec = verify.record(pk, "release") or {}
    rel_pub = rel.get("published") if isinstance(rel.get("published"), dict) else None
    cur = {"published": rel_pub} if rel_pub is not None else (release.current(pk) or {})
    z = (cur.get("published") or {}).get("zenodo") or {}
    if z.get("deposition_id"):
        return str(z["deposition_id"])
    for cand in (z.get("url"), z.get("doi"), ((rec.get("zenodo") or {}).get("zenodo") or {}).get("deposition_id")):
        if cand is None:
            continue
        m = ZENODO_ID_RE.search(str(cand))
        if m:
            return m.group(1)
        if str(cand).isdigit():
            return str(cand)
    return None


def _hf_repo_id(reg, pk, rel):
    rel_pub = (rel or {}).get("published") if isinstance((rel or {}).get("published"), dict) else None
    cur = {"published": rel_pub} if rel_pub is not None else (release.current(pk) or {})
    hf_pub = (cur.get("published") or {}).get("huggingface") or {}
    if hf_pub.get("repo"):
        return str(hf_pub["repo"]).strip()
    if rel and rel.get("huggingface"):
        m = HF_DATASET_RE.search(str(rel["huggingface"]))
        if m:
            return m.group(1)
    if rel:
        org = reg.config.get("publish", {}).get("hf_org", "RunPapers")
        return f"{org}/{pk.slug}"
    return None


def fetch_archive_downloads(reg, available_packs, *, prior_snapshots=(), env=None, http_fn=None):
    use_http = http_fn or default_http
    e = os.environ if env is None else env
    repo = reg.config.get("publish", {}).get("github_repo", "runpapers/runpapers")
    gh_token = _clean_secret(e.get("GITHUB_TOKEN") or e.get("GH_TOKEN") or "")
    gh_headers = {"Accept": "application/vnd.github+json"}
    if gh_token:
        gh_headers["Authorization"] = f"Bearer {gh_token}"

    gh_by_slug = {}
    notes = []
    if available_packs and repo:
        try:
            page = 1
            while page <= 10:
                gh_url = (
                    f"https://api.github.com/repos/{repo}/releases?per_page=100"
                    if page == 1
                    else f"https://api.github.com/repos/{repo}/releases?per_page=100&page={page}"
                )
                code, text = use_http(gh_url, headers=gh_headers)
                if code == 200 and text.strip():
                    releases_data = json.loads(text)
                    if not isinstance(releases_data, list):
                        break
                    for rel_obj in releases_data:
                        if not isinstance(rel_obj, dict) or rel_obj.get("draft"):
                            continue
                        tag = str(rel_obj.get("tag_name") or "")
                        if not tag.startswith("pack/") or "/v" not in tag:
                            continue
                        slug = tag[len("pack/"):].split("/v", 1)[0]
                        dl = sum(
                            int(a.get("download_count") or 0)
                            for a in (rel_obj.get("assets") or [])
                            if isinstance(a, dict) and str(a.get("name") or "").endswith(".zip")
                        )
                        gh_by_slug[slug] = gh_by_slug.get(slug, 0) + dl
                    if len(releases_data) < 100:
                        break
                    page += 1
                else:
                    if code not in (200, 404):
                        notes.append(f"GitHub releases HTTP {code}")
                    break
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            notes.append(f"GitHub releases error: {_redact_secrets(exc, gh_token)[:240]}")

    totals = {}
    for pk, rel in available_packs:
        z_total = 0
        zid = _zenodo_record_id(pk, rel)
        if zid:
            try:
                z_code, z_txt = use_http(f"https://zenodo.org/api/records/{zid}", headers={"Accept": "application/json"})
                if z_code == 200 and z_txt.strip():
                    z_obj = json.loads(z_txt)
                    z_stats = (z_obj.get("stats") or {}) if isinstance(z_obj, dict) else {}
                    z_total = int(z_stats.get("unique_downloads", z_stats.get("downloads", 0)) or 0)
                elif z_code not in (200, 404):
                    notes.append(f"Zenodo {zid} HTTP {z_code}")
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
                notes.append(f"Zenodo {zid} error: {_redact_secrets(exc, gh_token)[:240]}")

        hf_org = reg.config.get("publish", {}).get("hf_org", "RunPapers")
        primary_hf_repo = _hf_repo_id(reg, pk, rel)

        def _query_hf_repo(repo_name, *, report_errors=True):
            hf_q = f"https://huggingface.co/api/datasets/{urllib.parse.quote(repo_name, safe='/')}?expand[]=downloadsAllTime&expand[]=downloads"
            try:
                h_code, h_txt = use_http(hf_q, headers={"Accept": "application/json"})
                if h_code == 200 and h_txt.strip():
                    h_obj = json.loads(h_txt)
                    if isinstance(h_obj, dict):
                        return int(h_obj.get("downloadsAllTime", h_obj.get("downloads", 0)) or 0)
                elif h_code not in (200, 404) and report_errors:
                    notes.append(f"Hugging Face {repo_name} HTTP {h_code}")
            except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
                if report_errors:
                    notes.append(f"Hugging Face {repo_name} error: {_redact_secrets(exc, gh_token)[:240]}")
            return 0

        hf_primary = _query_hf_repo(primary_hf_repo, report_errors=True) if primary_hf_repo else 0
        seen_hf_repos = {primary_hf_repo.lower()} if primary_hf_repo else set()
        hf_alias_sum = 0
        for ad in pk.alias_dois():
            alias_repo = f"{hf_org}/{ids.doi_slug(ad)}"
            live_alias_hf = 0
            if alias_repo.lower() not in seen_hf_repos:
                seen_hf_repos.add(alias_repo.lower())
                live_alias_hf = _query_hf_repo(alias_repo, report_errors=False)
            hist_alias_hf = max(
                (
                    int((((snap.get("papers") or {}).get(ad) or {}).get("downloads") or {}).get("huggingface_total") or 0)
                    for _, snap in (prior_snapshots or ())
                    if isinstance((snap.get("papers") or {}).get(ad), dict)
                ),
                default=0,
            )
            hf_alias_sum += max(live_alias_hf, hist_alias_hf)
        hf_total = hf_primary + hf_alias_sum

        gh_primary = gh_by_slug.get(pk.slug, 0)
        seen_gh_slugs = {pk.slug}
        gh_alias_sum = 0
        for ad in pk.alias_dois():
            aslug = ids.doi_slug(ad)
            live_alias_gh = 0
            if aslug not in seen_gh_slugs:
                seen_gh_slugs.add(aslug)
                live_alias_gh = gh_by_slug.get(aslug, 0)
            hist_alias_gh = max(
                (
                    int((((snap.get("papers") or {}).get(ad) or {}).get("downloads") or {}).get("github_total") or 0)
                    for _, snap in (prior_snapshots or ())
                    if isinstance((snap.get("papers") or {}).get(ad), dict)
                ),
                default=0,
            )
            gh_alias_sum += max(live_alias_gh, hist_alias_gh)
        gh_total = gh_primary + gh_alias_sum

        totals[pk.doi] = {
            "zenodo_total": max(0, z_total),
            "huggingface_total": max(0, hf_total),
            "github_total": max(0, gh_total),
            "includes_aliases": bool(pk.alias_dois()),
        }
    return totals, notes


def doi_alias_map(reg):
    packs = reg.packs()
    canonical_pack_dois = {pk.doi for pk in packs}
    alias_to_canonical = {}
    canonical_to_aliases = {}
    for pk in packs:
        for ad in pk.alias_dois():
            if ad != pk.doi and ad not in canonical_pack_dois and ad not in alias_to_canonical:
                alias_to_canonical[ad] = pk.doi
                canonical_to_aliases.setdefault(pk.doi, []).append(ad)
    for d, p in reg.planned().items():
        if d in alias_to_canonical or d in canonical_pack_dois:
            continue
        _, _, p_aliases = ids.extract_doi_aliases(p, canonical_doi=d)
        for ad in p_aliases:
            if ad != d and ad not in canonical_pack_dois and ad not in alias_to_canonical:
                alias_to_canonical[ad] = d
                canonical_to_aliases.setdefault(d, []).append(ad)
    return alias_to_canonical, canonical_to_aliases


def collect_public_statuses(reg, website_votes=None, intake_path=None):
    alias_to_canonical, _ = doi_alias_map(reg)
    amap = requests_log.alias_index(reg)
    for ad, canon_d in alias_to_canonical.items():
        amap.setdefault(("doi", ad), canon_d)

    web_votes = (
        requests_log.normalize_votes_map(website_votes, reg=reg, alias_map=amap)
        if website_votes is not None
        else requests_log.intake_votes(reg, intake_path=intake_path)
    )
    packs = {pk.doi: pk for pk in reg.packs()}
    planned = {d: p for d, p in reg.planned().items() if d not in alias_to_canonical}
    req_rows = {}
    for r in requests_log.summary(reg, website_votes=web_votes):
        canon_d = alias_to_canonical.get(r["doi"], r["doi"])
        if canon_d not in req_rows:
            req_rows[canon_d] = {**r, "doi": canon_d}
        else:
            prev_r = req_rows[canon_d]
            prev_r["github_votes"] = int(prev_r.get("github_votes", 0)) + int(r.get("github_votes", 0))
            prev_r["votes"] = int(prev_r.get("website_votes", 0)) + prev_r["github_votes"]
            if not prev_r.get("issue") and r.get("issue"):
                prev_r["issue"] = r["issue"]

    gh_raw = read_json(reg.root / "requests" / requests_log.GITHUB_FILE, {}) or {}
    closed_not_planned = {
        alias_to_canonical.get(d, d): info
        for d, info in requests_log.closed_not_planned_issues(reg).items()
    }
    gh_in_progress = {
        alias_to_canonical.get(d, d): info
        for d, info in requests_log.in_progress_github_issues(reg).items()
    }
    open_gh_issues = {}
    for issue in sorted(gh_raw.get("issues") or [], key=lambda x: x.get("number") or 0):
        if issue.get("duplicate_of"):
            continue
        raw_doi = issue.get("doi") or issue.get("ident")
        if not raw_doi:
            continue
        d = requests_log.resolve_request_id(reg, raw_doi, alias_map=amap)
        if not d:
            continue
        d = alias_to_canonical.get(d, d)
        if issue.get("state") == "open":
            open_gh_issues.setdefault(d, issue)

    all_dois = sorted(
        (set(packs) | set(planned) | set(req_rows) | set(closed_not_planned) | set(gh_in_progress) | set(web_votes))
        - set(alias_to_canonical)
    )
    out = {}
    for doi in all_dois:
        req = req_rows.get(doi)
        closed = closed_not_planned.get(doi)
        ip_issue = gh_in_progress.get(doi)
        req_gv = int(req.get("github_votes", req.get("votes", 0))) if req else 0
        closed_gv = int(closed.get("votes") or 0) if (closed and doi not in open_gh_issues) else 0
        gh_v = req_gv + closed_gv
        web_v = max(0, int(web_votes.get(doi, 0) or 0))
        votes = web_v + gh_v
        issue_url = (
            (req or {}).get("issue")
            or (ip_issue or {}).get("url")
            or (open_gh_issues.get(doi) or {}).get("url")
            or (closed or {}).get("url")
        )

        ver_str = None
        if doi in packs:
            pk = packs[doi]
            rel = release.latest_published(pk)
            if rel is not None:
                st = "Available"
                ver_str = str(rel["version"])
                reason = f"released v{ver_str}"
            else:
                h_info = release.active_hold(pk)
                st = "In progress"
                reason = f"temporarily held: {h_info['reason']}" if (h_info and h_info.get("reason")) else "pack in registry"
        else:
            p_entry = planned.get(doi) or {}
            p_st = requests_log.normalize_public_status_key(p_entry.get("status"))
            if p_st == "not_possible":
                st = "Not possible"
                reason = str(p_entry.get("status_reason") or "data or terms prevent building a pack").strip()
            elif closed and doi not in open_gh_issues:
                st = "Not possible"
                reason = str(closed.get("reason") or closed.get("note") or "request closed as not planned").strip()
            elif ip_issue is not None:
                st = "In progress"
                reason = "issue labelled in-progress"
            elif p_st == "in_progress":
                st = "In progress"
                reason = str(p_entry.get("status_reason") or "pack queued for building").strip()
            else:
                st = "Requested"
                reason = "open paper request" if (req or doi in open_gh_issues or web_v > 0) else "listed in collection"

        row_out = {
            "status": st,
            "reason": reason,
            "issue": issue_url,
            "website_votes": web_v,
            "github_votes": gh_v,
            "votes": votes,
        }
        if ver_str is not None:
            row_out["version"] = ver_str
        out[doi] = row_out
    return out


def read_events(events_path):
    p = Path(events_path)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_event_version(ev):
    v = ev.get("version")
    if v:
        return str(v)
    m = _RELEASE_REASON_VER_RE.search(str(ev.get("reason") or ""))
    return m.group(1) if m else None


def append_status_events(events_path, date_str, status_map, alias_to_canonical=None):
    p = Path(events_path)
    existing = read_events(p)
    amap = alias_to_canonical or {}
    last_to = {}
    last_avail_ver = {}
    for ev in existing:
        if isinstance(ev, dict) and ev.get("doi"):
            canon_d = amap.get(ev["doi"], ev["doi"])
            last_to[canon_d] = ev.get("to")
            if ev.get("to") == "Available":
                ev_ver = _extract_event_version(ev)
                if ev_ver:
                    last_avail_ver[canon_d] = ev_ver

    appended = []
    for doi in sorted(status_map):
        info = status_map[doi]
        cur = info["status"]
        prev = last_to.get(doi)
        cur_ver = info.get("version")
        if not cur_ver and cur == "Available":
            m_ver = _RELEASE_REASON_VER_RE.search(str(info.get("reason") or ""))
            if m_ver:
                cur_ver = m_ver.group(1)
        if prev != cur:
            ev = {
                "date": date_str,
                "doi": doi,
                "from": prev,
                "to": cur,
                "reason": info["reason"],
                "issue": info.get("issue"),
            }
            if cur == "Available" and cur_ver:
                ev["version"] = str(cur_ver)
            appended.append(ev)
        elif cur == "Available" and cur_ver:
            prev_ver = last_avail_ver.get(doi)
            if (prev_ver is not None and str(cur_ver) != prev_ver) or (prev_ver is None and str(cur_ver) != "0.1.0"):
                ev = {
                    "date": date_str,
                    "doi": doi,
                    "from": "Available",
                    "to": "Available",
                    "version": str(cur_ver),
                    "previous_version": prev_ver,
                    "reason": info["reason"],
                    "issue": info.get("issue"),
                }
                appended.append(ev)

    if appended:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as fh:
            for ev in appended:
                fh.write(json.dumps(ev) + "\n")
    return existing + appended, appended


def load_daily_snapshots(daily_dir, *, before_date=None, up_to_date=None):
    dpath = Path(daily_dir)
    if not dpath.is_dir():
        return []
    snaps = []
    for f in sorted(dpath.glob("*.json")):
        d = f.stem
        if not DATE_RE.fullmatch(d):
            continue
        if before_date and d >= before_date:
            continue
        if up_to_date and d > up_to_date:
            continue
        obj = read_json(f)
        if isinstance(obj, dict):
            snaps.append((d, obj))
    return snaps


def evaluate_spike_holdout(doi, today_counts, prior_snapshots, alias_dois=()):
    keys = list(dict.fromkeys([doi, *(alias_dois or ())]))
    non_held_days = []
    for _, snap in prior_snapshots:
        if snap.get("wae_degraded"):
            continue
        papers_map = snap.get("papers") or {}
        day_entries = [papers_map.get(k) for k in keys if isinstance(papers_map.get(k), dict)]
        if not day_entries or any(p.get("held") for p in day_entries):
            continue
        pv = sum(int(p.get("people_views") or 0) for p in day_entries)
        av = sum(int(p.get("agent_views") or 0) for p in day_entries)
        rg = sum(int((p.get("downloads") or {}).get("rp_get") or 0) for p in day_entries)
        non_held_days.append({"people_views": pv, "agent_views": av, "rp_get": rg})

    window = non_held_days[-28:]
    active_days = [d for d in window if (d["people_views"] + d["agent_views"] + d["rp_get"]) > 0]
    if len(active_days) < 3:
        return False, None

    reasons = []
    for key, label in (("people_views", "people_views"), ("agent_views", "agent_views"), ("rp_get", "downloads.rp_get")):
        series = [d[key] for d in window]
        nonzero = [v for v in series if v > 0]
        med = float(statistics.median(nonzero if len(nonzero) >= 3 else series))
        baseline = max(20.0, med)
        val = int(today_counts.get(key) or 0)
        if val > 10.0 * baseline:
            reasons.append(f"{label}={val} exceeds 10x trailing baseline ({baseline:g})")

    if reasons:
        return True, "; ".join(reasons)
    return False, None


def first_released_date(doi, pk, all_events):
    match_dois = {doi, *(pk.alias_dois() if pk is not None else ())}
    dates = [
        ev["date"]
        for ev in all_events
        if isinstance(ev, dict) and ev.get("doi") in match_dois and ev.get("to") == "Available" and DATE_RE.fullmatch(str(ev.get("date") or ""))
    ]
    if dates:
        return min(dates)
    if pk is not None:
        rel_rec = verify.record(pk, "release") or {}
        pub_dates = []
        for entry in rel_rec.get("releases") or []:
            pub = entry.get("published") or {}
            for target in release.PUBLIC_TARGETS:
                at = str((pub.get(target) or {}).get("at") or "")[:10]
                if DATE_RE.fullmatch(at):
                    pub_dates.append(at)
        if pub_dates:
            return min(pub_dates)
    return None


def is_new_on(first_released, as_of_date):
    if not first_released or not DATE_RE.fullmatch(str(first_released)) or not DATE_RE.fullmatch(str(as_of_date)):
        return False
    delta = (dt.date.fromisoformat(as_of_date) - dt.date.fromisoformat(first_released)).days
    return 0 <= delta <= 7


def public_usage(raw_usage=None, *, is_new=None, first_released=None, as_of=None):
    u = raw_usage if isinstance(raw_usage, dict) else {}
    people = int(u.get("people_views", u.get("human_views", 0)) or 0)
    agents = int(u.get("agent_views", 0) or 0)
    bd_raw = u.get("downloads_breakdown") if isinstance(u.get("downloads_breakdown"), dict) else {}
    rp_get = int(bd_raw.get("rp_get", 0) or 0)
    zenodo = int(bd_raw.get("zenodo", 0) or 0)
    hf = int(bd_raw.get("huggingface", 0) or 0)
    gh = int(bd_raw.get("github", 0) or 0)
    downloads = int(u["downloads"] or 0) if ("downloads" in u and u.get("downloads") is not None) else (rp_get + zenodo + hf + gh)
    total_all = people + agents + downloads
    if isinstance(u.get("used_30d"), (int, float)) and not isinstance(u.get("used_30d"), bool):
        used_30d = int(u["used_30d"])
    elif isinstance(u.get("total_30d"), (int, float)) and not isinstance(u.get("total_30d"), bool):
        used_30d = int(u["total_30d"])
    elif isinstance(u.get("score_30d"), (int, float)) and not isinstance(u.get("score_30d"), bool):
        used_30d = int(u["score_30d"])
    else:
        used_30d = total_all
    flag_new = bool(is_new) if is_new is not None else bool(u.get("is_new", False))
    out = {
        "people_views": people,
        "human_views": people,
        "agent_views": agents,
        "downloads": downloads,
        "downloads_breakdown": {
            "rp_get": rp_get,
            "zenodo": zenodo,
            "huggingface": hf,
            "github": gh,
        },
        "used_30d": used_30d,
        "total_30d": used_30d,
        "is_new": flag_new,
    }
    fr = first_released or u.get("first_released")
    if fr:
        out["first_released"] = str(fr)[:10]
    ao = as_of or u.get("as_of")
    if ao:
        out["as_of"] = str(ao)[:10]
    return out


def load_stats_papers(reg, stats_path=None):
    if stats_path is not None:
        sp = Path(stats_path)
    else:
        env_sp = os.environ.get("RUNPAPERS_STATS", "").strip()
        sp = Path(env_sp) if env_sp else (reg.root / "build" / "stats.json")
    stats_data = read_json(sp) if sp.is_file() else None
    raw_stats_papers = (stats_data.get("papers") or {}) if isinstance(stats_data, dict) else {}
    alias_to_canon, _ = doi_alias_map(reg)
    stats_papers = {}
    for raw_k, s_obj in raw_stats_papers.items():
        if not isinstance(s_obj, dict):
            continue
        ck = alias_to_canon.get(raw_k, raw_k)
        if ck not in stats_papers:
            stats_papers[ck] = json.loads(json.dumps(s_obj))
        else:
            prev_s = stats_papers[ck]
            prev_bd = prev_s.get("downloads_breakdown") or {}
            cur_bd = s_obj.get("downloads_breakdown") or {}
            pv = int(prev_s.get("people_views", prev_s.get("human_views", 0)) or 0) + int(s_obj.get("people_views", s_obj.get("human_views", 0)) or 0)
            av = int(prev_s.get("agent_views", 0) or 0) + int(s_obj.get("agent_views", 0) or 0)
            rg = int(prev_bd.get("rp_get", 0) or 0) + int(cur_bd.get("rp_get", 0) or 0)
            zen = max(int(prev_bd.get("zenodo", 0) or 0), int(cur_bd.get("zenodo", 0) or 0))
            hf = int(prev_bd.get("huggingface", 0) or 0) + int(cur_bd.get("huggingface", 0) or 0)
            gh = int(prev_bd.get("github", 0) or 0) + int(cur_bd.get("github", 0) or 0)
            frs = [str(x)[:10] for x in (prev_s.get("first_released"), s_obj.get("first_released")) if x and DATE_RE.fullmatch(str(x)[:10])]
            prev_s.update({
                "people_views": pv,
                "human_views": pv,
                "agent_views": av,
                "downloads": rg + zen + hf + gh,
                "downloads_breakdown": {"rp_get": rg, "zenodo": zen, "huggingface": hf, "github": gh},
                "used_30d": int(prev_s.get("used_30d", 0) or 0) + int(s_obj.get("used_30d", 0) or 0),
                "website_votes": int(prev_s.get("website_votes", 0) or 0) + int(s_obj.get("website_votes", 0) or 0),
                "github_votes": int(prev_s.get("github_votes", 0) or 0) + int(s_obj.get("github_votes", 0) or 0),
                "first_released": min(frs) if frs else prev_s.get("first_released"),
            })
            prev_s["votes"] = prev_s["website_votes"] + prev_s["github_votes"]
    return stats_data, stats_papers, alias_to_canon


def pack_public_usage(pk, pub_at, stats_papers, use_as_of):
    raw_u = stats_papers.get(pk.doi) if isinstance(stats_papers, dict) else None
    first_rel = (
        (raw_u.get("first_released") if isinstance(raw_u, dict) else None)
        or first_released_date(pk.doi, pk, ())
        or (str(pub_at)[:10] if pub_at else None)
    )
    is_new = is_new_on(first_rel, use_as_of) if first_rel else False
    return public_usage(raw_u, is_new=is_new, first_released=first_rel, as_of=use_as_of)


def load_catalog_state(reg, *, stats_path=None, intake_path=None):
    if intake_path is not None:
        inp = Path(intake_path)
    else:
        env_inp = os.environ.get("RUNPAPERS_INTAKE", "").strip()
        inp = Path(env_inp) if env_inp else (reg.root / "build" / "intake.json")
    intake_data = read_json(inp) if inp.is_file() else None
    stats_data, stats_papers, alias_to_canon = load_stats_papers(reg, stats_path=stats_path)
    if isinstance(intake_data, dict):
        web_votes_map = requests_log.normalize_votes_map(intake_data.get("votes"), reg=reg)
    else:
        web_votes_map = requests_log.normalize_votes_map(
            {d: s.get("website_votes") for d, s in stats_papers.items() if isinstance(s, dict) and int(s.get("website_votes") or 0) > 0},
            reg=reg,
        )
    closed_np = requests_log.closed_not_planned_issues(reg)
    gh_in_progress = requests_log.in_progress_github_issues(reg)
    raw_reqs = requests_log.summary(reg, website_votes=web_votes_map)
    req_web_votes = {r["doi"]: int(r.get("website_votes") or 0) for r in raw_reqs}
    req_gh_votes = {r["doi"]: int(r.get("github_votes") or 0) for r in raw_reqs}
    req_issues = {r["doi"]: r.get("issue") for r in raw_reqs if r.get("issue")}
    for d, r_ip in gh_in_progress.items():
        if r_ip.get("url"):
            req_issues.setdefault(d, r_ip["url"])
    for d, cinfo in closed_np.items():
        if cinfo.get("url"):
            req_issues.setdefault(d, cinfo["url"])

    def split_votes_for(doi):
        s_obj = stats_papers.get(doi) if isinstance(stats_papers, dict) else None
        wv = web_votes_map.get(doi, req_web_votes.get(doi, int((s_obj or {}).get("website_votes") or 0)))
        closed_gv = int((closed_np.get(doi) or {}).get("votes") or 0)
        gv = (req_gh_votes.get(doi, 0) + closed_gv) if (doi in req_gh_votes or closed_gv > 0) else int((s_obj or {}).get("github_votes") or 0)
        return wv, gv, wv + gv

    return {
        "intake_data": intake_data,
        "stats_data": stats_data,
        "stats_papers": stats_papers,
        "alias_to_canon": alias_to_canon,
        "web_votes_map": web_votes_map,
        "closed_np": closed_np,
        "gh_in_progress": gh_in_progress,
        "req_rows": raw_reqs,
        "req_issues": req_issues,
        "split_votes_for": split_votes_for,
        "use_as_of": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
    }


def compile_public_stats(reg, stats_dir, as_of_date, status_map=None, all_events=None):
    sdir = Path(stats_dir)
    alias_to_canonical, canonical_to_aliases = doi_alias_map(reg)
    if status_map is None:
        status_map = collect_public_statuses(reg)
    if all_events is None:
        all_events = read_events(sdir / "events.jsonl")

    snaps = load_daily_snapshots(sdir / "daily", up_to_date=as_of_date)
    packs_by_doi = {pk.doi: pk for pk in reg.packs()}
    as_of_dt = dt.date.fromisoformat(as_of_date)
    cutoff_30d = (as_of_dt - dt.timedelta(days=29)).isoformat()

    papers_out = {}
    held_spikes = []

    snap_canonical_dois = {
        alias_to_canonical.get(d, d)
        for _, s in snaps
        for d in (s.get("papers") or {})
    }
    all_dois = sorted((set(status_map) | snap_canonical_dois) - set(alias_to_canonical))
    for doi in all_dois:
        st_info = status_map.get(doi)
        pub_status = st_info["status"] if st_info else None
        group_keys = list(dict.fromkeys([doi, *canonical_to_aliases.get(doi, ())]))
        people_sum = 0
        agent_sum = 0
        rp_get_sum = 0
        wae_30d = 0
        zen_by_key = {k: 0 for k in group_keys}
        hf_by_key = {k: 0 for k in group_keys}
        gh_by_key = {k: 0 for k in group_keys}
        canon_includes_aliases = False
        latest_zenodo = 0
        latest_hf = 0
        latest_gh = 0
        baseline_archive_before_30d = None

        for snap_date, snap in snaps:
            papers_map = snap.get("papers") or {}
            day_pairs = [(k, papers_map.get(k)) for k in group_keys if isinstance(papers_map.get(k), dict)]
            if not day_pairs:
                continue
            for k, p in day_pairs:
                if pub_status is None:
                    snap_key = requests_log.normalize_public_status_key(p.get("status"))
                    pub_status = {
                        "available": "Available",
                        "in_progress": "In progress",
                        "not_possible": "Not possible",
                        "requested": "Requested",
                    }[snap_key]
                dl_obj = p.get("downloads") or {}
                if k == doi and dl_obj.get("includes_aliases"):
                    canon_includes_aliases = True
                zen_by_key[k] = max(zen_by_key[k], int(dl_obj.get("zenodo_total") or 0))
                hf_by_key[k] = max(hf_by_key[k], int(dl_obj.get("huggingface_total") or 0))
                gh_by_key[k] = max(gh_by_key[k], int(dl_obj.get("github_total") or 0))
            latest_zenodo = max(zen_by_key.values()) if zen_by_key else 0
            latest_hf = (max(hf_by_key.values()) if canon_includes_aliases else sum(hf_by_key.values())) if hf_by_key else 0
            latest_gh = (max(gh_by_key.values()) if canon_includes_aliases else sum(gh_by_key.values())) if gh_by_key else 0
            if snap_date < cutoff_30d:
                baseline_archive_before_30d = latest_zenodo + latest_hf + latest_gh

            for _, p in day_pairs:
                dl_obj = p.get("downloads") or {}
                if p.get("held"):
                    held_spikes.append({
                        "date": snap_date,
                        "doi": doi,
                        "people_views": int(p.get("people_views") or 0),
                        "agent_views": int(p.get("agent_views") or 0),
                        "rp_get": int(dl_obj.get("rp_get") or 0),
                        "reason": p.get("hold_reason") or "exceeded 10x baseline",
                    })
                    continue

                pv = int(p.get("people_views") or 0)
                av = int(p.get("agent_views") or 0)
                rg = int(dl_obj.get("rp_get") or 0)
                people_sum += pv
                agent_sum += av
                rp_get_sum += rg
                if snap_date >= cutoff_30d:
                    wae_30d += pv + av + rg

        archive_now = latest_zenodo + latest_hf + latest_gh
        archive_30d = max(0, archive_now - baseline_archive_before_30d) if baseline_archive_before_30d is not None else archive_now
        downloads_total = rp_get_sum + archive_now
        used_30d = wae_30d + archive_30d

        pk = packs_by_doi.get(doi)
        first_rel = first_released_date(doi, pk, all_events) if pub_status == "Available" else None
        new_flag = is_new_on(first_rel, as_of_date) if pub_status == "Available" else False
        wv = int((st_info or {}).get("website_votes") or 0)
        gv = int((st_info or {}).get("github_votes") or 0)
        tot_votes = int((st_info or {}).get("votes") if st_info and "votes" in st_info else (wv + gv))

        papers_out[doi] = {
            "status": pub_status or "Requested",
            "website_votes": wv,
            "github_votes": gv,
            "votes": tot_votes,
            "first_released": first_rel,
            "is_new": new_flag,
            "people_views": people_sum,
            "human_views": people_sum,
            "agent_views": agent_sum,
            "downloads": downloads_total,
            "downloads_breakdown": {
                "rp_get": rp_get_sum,
                "zenodo": latest_zenodo,
                "huggingface": latest_hf,
                "github": latest_gh,
            },
            "used_30d": used_30d,
        }

    return {
        "as_of": as_of_date,
        "papers": papers_out,
        "held_spikes": held_spikes,
    }


def pull(
    reg,
    *,
    date_str=None,
    stats_dir=None,
    out_path=None,
    force_backfill=False,
    skip_degraded_daily=False,
    sync_requests=False,
    website_votes=None,
    intake_path=None,
    env=None,
    http_fn=None,
):
    use_date = date_str or dt.datetime.now(dt.timezone.utc).date().isoformat()
    if not DATE_RE.fullmatch(use_date):
        raise ValueError(f"invalid UTC date {use_date!r}; expected YYYY-MM-DD")

    sdir = Path(stats_dir or (reg.root / "stats"))
    out_file = Path(out_path or (reg.root / "build" / "stats.json"))
    daily_file = sdir / "daily" / f"{use_date}.json"
    events_file = sdir / "events.jsonl"

    if sync_requests:
        requests_log.sync_github(reg)

    alias_to_canonical, canonical_to_aliases = doi_alias_map(reg)
    status_map = collect_public_statuses(reg, website_votes=website_votes, intake_path=intake_path)
    all_events, appended_events = append_status_events(events_file, use_date, status_map, alias_to_canonical=alias_to_canonical)

    notes = []
    warnings = []
    wae_ok = None
    if daily_file.is_file() and not force_backfill:
        daily_written = False
        notes.append(f"daily snapshot {daily_file.name} already exists; preserved unchanged")
    else:
        packs = reg.packs()
        slug_to_doi = {pk.slug: pk.doi for pk in packs}
        for pk in packs:
            for ad in pk.alias_dois():
                slug_to_doi.setdefault(ids.doi_slug(ad), pk.doi)
        for d in status_map:
            slug_to_doi.setdefault(ids.doi_slug(d), d)

        wae_by_doi, wae_notes = fetch_wae_counts(use_date, slug_to_doi, env=env, http_fn=http_fn)
        notes.extend(wae_notes)
        if not wae_notes:
            wae_ok = True
        elif wae_notes != [_WAE_UNCONFIGURED_NOTE]:
            wae_ok = False
            warnings.extend(w for w in wae_notes if w != _WAE_UNCONFIGURED_NOTE)

        if skip_degraded_daily and wae_ok is False:
            daily_written = False
            notes.append(f"daily snapshot {daily_file.name} skipped because edge analytics failed")
        else:
            prior_snaps = load_daily_snapshots(sdir / "daily", before_date=use_date)
            avail_packs = []
            for pk in packs:
                rel = release.latest_published(pk)
                if rel is not None:
                    avail_packs.append((pk, rel))
            arch_by_doi, arch_notes = fetch_archive_downloads(
                reg,
                avail_packs,
                prior_snapshots=prior_snaps,
                env=env,
                http_fn=http_fn,
            )
            notes.extend(arch_notes)
            warnings.extend(arch_notes)
            summary_counts = {"available": 0, "in_progress": 0, "requested": 0, "not_possible": 0}
            status_key_map = {
                "Available": "available",
                "In progress": "in_progress",
                "Requested": "requested",
                "Not possible": "not_possible",
            }
            daily_papers = {}
            for doi in sorted(status_map):
                st_info = status_map[doi]
                st_label = st_info["status"]
                summary_counts[status_key_map[st_label]] += 1
                w = wae_by_doi.get(doi) or {"people_views": 0, "agent_views": 0, "crawlers": 0, "rp_get": 0}
                a = arch_by_doi.get(doi) or {"zenodo_total": 0, "huggingface_total": 0, "github_total": 0}
                held, hold_reason = evaluate_spike_holdout(
                    doi,
                    w,
                    prior_snaps,
                    alias_dois=canonical_to_aliases.get(doi, ()),
                )
                dl_entry = {
                    "rp_get": int(w["rp_get"]),
                    "zenodo_total": int(a["zenodo_total"]),
                    "huggingface_total": int(a["huggingface_total"]),
                    "github_total": int(a["github_total"]),
                }
                if a.get("includes_aliases"):
                    dl_entry["includes_aliases"] = True
                daily_papers[doi] = {
                    "status": st_label,
                    "website_votes": int(st_info["website_votes"]),
                    "github_votes": int(st_info["github_votes"]),
                    "votes": int(st_info["votes"]),
                    "people_views": int(w["people_views"]),
                    "agent_views": int(w["agent_views"]),
                    "crawlers": int(w["crawlers"]),
                    "downloads": dl_entry,
                    "held": held,
                    "hold_reason": hold_reason,
                }

            snapshot = {
                "date": use_date,
                "summary": summary_counts,
                "papers": daily_papers,
            }
            if wae_ok is False:
                snapshot["wae_degraded"] = True
            write_json(daily_file, snapshot)
            daily_written = True

    public_stats = compile_public_stats(reg, sdir, use_date, status_map=status_map, all_events=all_events)
    if daily_written or appended_events or force_backfill or not out_file.is_file():
        write_json(out_file, public_stats)

    return {
        "date": use_date,
        "daily_file": str(daily_file),
        "daily_written": daily_written,
        "events_file": str(events_file),
        "events_appended": len(appended_events),
        "stats_file": str(out_file),
        "wae_ok": wae_ok,
        "held_spikes": public_stats["held_spikes"],
        "warnings": warnings,
        "notes": notes,
    }
