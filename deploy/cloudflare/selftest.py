#!/usr/bin/env python3
"""End-to-end check of the usage counter on runpapers.com (run by .github/workflows/usage-selftest.yml).

1. Resolves which paper to test (`RP_PAPER` if set; otherwise fetches `{SITE}/index.json` with `X-RunPapers-Internal: 1`
   and uses `papers[0]` when at least one pack is published; when zero packs are published yet, tests `/` across all
   four visitor kinds `person`, `agent`, `crawler` and `script`).
2. Sends marked requests through Cloudflare (each twice to check 1-hour deduplication), plus `/style.css`, a missing
   404 page, and `https://www.<host>/` (301 redirect), checking every response: served through Cloudflare, no cookie.
3. Reads the rows back from Workers Analytics Engine (`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`) and checks each
   expected `(kind, type, paper, path)` was counted once and that `/style.css`, 404s, and `www.` redirects were not counted.
4. Checks both HTTPS certificates: Cloudflare's (what visitors see) and GitHub Pages' own (behind the proxy), and
   warns when either has 14 days or less left.

Test rows carry the action "st-<run id>"; the nightly stats job ignores every action that starts with "st-".
Standard library only. Exit code 0 = everything passed.
"""
import datetime as dt
import hashlib
import json
import os
import re
import secrets
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SITE = os.environ.get("RP_SITE", "https://runpapers.com").rstrip("/")
HOST = urllib.parse.urlparse(SITE).hostname or SITE.split("://", 1)[-1].strip("/")
PAPER = os.environ.get("RP_PAPER", "10-1016-j-cell-2026-10-012")
GITHUB_PAGES_IP = "185.199.108.153"
UA = {
    "person": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/142.0.0.0 Safari/537.36",
    "agent": "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; Claude-User/1.0; "
             "+Claude-User@anthropic.com)",
    "crawler": "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.2; +https://openai.com/gptbot)",
    "script": "curl/8.5.0",
}


def _doi_slug(doi):
    norm = str(doi or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "-", norm).strip("-")
    if len(s) > 54:
        s = s[:45].rstrip("-") + "-" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8]
    return s


def build_cases(paper_slug):
    """Build test request cases for an available paper slug, or root-only four-kind cases when no pack is released yet."""
    if paper_slug:
        return [
            ("person", f"/papers/{paper_slug}/", 200, ("html", paper_slug)),
            ("agent", f"/papers/{paper_slug}/AGENT.md", 200, ("agent", paper_slug)),
            ("crawler", f"/papers/{paper_slug}/index.md", 200, ("md", paper_slug)),
            ("script", f"/papers/{paper_slug}/pack.json", 200, ("pack", paper_slug)),
            ("person", "/", 200, ("html", "")),
            ("person", "/style.css", 200, None),
            ("person", f"/papers/{paper_slug}/no-such-page-selftest", 404, None),
        ]
    return [
        ("person", "/", 200, ("html", "")),
        ("agent", "/", 200, ("html", "")),
        ("crawler", "/", 200, ("html", "")),
        ("script", "/", 200, ("html", "")),
        ("person", "/style.css", 200, None),
        ("person", "/no-such-page-selftest", 404, None),
    ]


# Default module-level cases when imported directly; `main()` resolves dynamically via `resolve_paper_slug()`.
CASES = build_cases(PAPER)

results = []   # (ok, check, detail)


def check(ok, name, detail=""):
    results.append((bool(ok), name, detail))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)
    return bool(ok)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def resolve_paper_slug(site=None, env=None):
    """Return `RP_PAPER` if set in `env`; else inspect `{site}/index.json` (marked internal) and return `papers[0]`'s
    slug, or `""` when zero published packs exist yet."""
    e = os.environ if env is None else env
    override = str(e.get("RP_PAPER", "")).strip()
    if override:
        return override
    base = (SITE if site is None else site).rstrip("/")
    req = urllib.request.Request(
        f"{base}/index.json",
        headers={"User-Agent": UA["script"], "X-RunPapers-Internal": "1", "Accept": "application/json"},
    )
    try:
        with OPENER.open(req, timeout=30) as r:
            if r.status != 200:
                return ""
            idx = json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return ""
    papers = idx.get("papers") if isinstance(idx, dict) else None
    if not papers or not isinstance(papers, list):
        return ""
    first = papers[0] if isinstance(papers[0], dict) else {}
    if first.get("slug"):
        return str(first["slug"]).strip()
    for field in ("url", "agent"):
        m = re.search(r"/papers/([a-z0-9-]+)/", str(first.get(field) or ""))
        if m:
            return m.group(1)
    if first.get("doi"):
        return _doi_slug(first["doi"])
    return ""


def get(url, ua, action):
    # Deliberately omit X-RunPapers-Internal / X-RunPapers-NoCount even inside GitHub Actions so the Worker writes
    # the "st-<hex>" test rows for read-back verification (ignored by `rp stats pull`).
    req = urllib.request.Request(url, headers={"User-Agent": ua, "X-RunPapers-Action": action})
    try:
        with OPENER.open(req, timeout=30) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


SEEN_FROM = {}   # (kind, path) -> [(public IP, Cloudflare location) of the first visit, of the repeat]


def edge_trace(site):
    """The public IP and Cloudflare location this machine reaches the site from (`/cdn-cgi/trace`, never counted)."""
    try:
        req = urllib.request.Request(site + "/cdn-cgi/trace", headers={"User-Agent": UA["script"]})
        with OPENER.open(req, timeout=15) as r:
            kv = dict(ln.split("=", 1) for ln in r.read().decode(errors="replace").splitlines() if "=" in ln)
        return kv.get("ip", ""), kv.get("colo", "")
    except Exception:  # noqa: BLE001 - diagnostics only
        return "", ""


def visit_moved(seen):
    """Why a repeat visit was a different visitor to the counter ("" when it was not): GitHub's runners can leave
    through another public IP or reach another Cloudflare location between two requests. IPs are never printed."""
    if len(seen) != 2:
        return ""
    (ip1, colo1), (ip2, colo2) = seen
    why = []
    if ip1 and ip2 and ip1 != ip2:
        why.append("the public IP changed")
    if colo1 and colo2 and colo1 != colo2:
        why.append(f"the Cloudflare location changed ({colo1} to {colo2})")
    return " and ".join(why)


def send_requests(action, sleep_seconds=2, site=None, host=None, cases=None):
    site = SITE if site is None else site.rstrip("/")
    host = HOST if host is None else host
    cases = CASES if cases is None else cases
    SEEN_FROM.clear()
    for kind, path, status, _ in cases:
        for attempt in (1, 2):
            code, headers, _ = get(site + path, UA[kind], action)
            ip, _ = edge_trace(site)   # right after the counted visit, from the same machine
            SEEN_FROM.setdefault((kind, path), []).append((ip, headers.get("cf-ray", "").rpartition("-")[2]))
            if attempt == 1:
                check(code == status, f"{path} as {kind}: HTTP {status}", f"got {code}")
                check("cf-ray" in headers, f"{path} ({kind}): served through Cloudflare")
                check("set-cookie" not in headers, f"{path} ({kind}): no cookie set")
            if sleep_seconds:
                time.sleep(sleep_seconds)   # the first request's "seen" mark must be stored before the repeat arrives
    code, headers, _ = get(f"https://www.{host}/", UA["person"], action)
    check(code == 301 and headers.get("location", "").rstrip("/") == site, f"www.{host} redirects to {site}",
          f"got {code} {headers.get('location', '')}")


def clean(name):
    """A pasted secret often carries a line break or spaces; Cloudflare's own values never contain whitespace."""
    return "".join(os.environ.get(name, "").split())


def describe(value, pattern):
    """Say what is wrong with a credential without revealing it."""
    if not value:
        return "empty"
    bad = sorted({c for c in value if not re.fullmatch(pattern, c)})
    if bad:
        return f"{len(value)} characters, {len(bad)} kind(s) of unexpected character (e.g. quotes, 'Bearer ', or non-ASCII)"
    return f"{len(value)} characters, looks well-formed"


def cf_api(path, body=None):
    token, account = clean("CLOUDFLARE_API_TOKEN"), clean("CLOUDFLARE_ACCOUNT_ID")
    req = urllib.request.Request(
        "https://api.cloudflare.com/client/v4" + path.format(account=account),
        data=body.encode() if body is not None else None,
        headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def read_back(action, want, poll_seconds=20, settle_seconds=45, timeout_seconds=420):
    if not re.fullmatch(r"st-[0-9a-f]+", action):
        raise ValueError(f"invalid selftest action: {action!r}")
    sql = ("SELECT blob1 AS kind, blob2 AS type, blob3 AS paper, blob5 AS path, SUM(_sample_interval) AS n, "
           "MAX(_sample_interval) AS si "
           f"FROM runpapers_hits WHERE blob4 = '{action}' AND timestamp > NOW() - INTERVAL '1' HOUR "
           "GROUP BY kind, type, paper, path FORMAT JSON")
    rows, deadline = None, time.time() + timeout_seconds
    while True:
        code, text = cf_api("/accounts/{account}/analytics_engine/sql", sql)
        if code != 200:
            check(False, "read the counts with the token (Account Analytics: Read)", f"HTTP {code}: {text[:300]}")
            return []
        rows = json.loads(text).get("data", [])
        if len(rows) >= len(want):
            if settle_seconds:
                time.sleep(settle_seconds)   # let any duplicate arrive before judging
            code2, text2 = cf_api("/accounts/{account}/analytics_engine/sql", sql)
            if code2 == 200:
                rows = json.loads(text2).get("data", [])
            break
        if time.time() >= deadline:
            break
        if poll_seconds:
            time.sleep(poll_seconds)
    check(rows is not None, "read the counts with the token (Account Analytics: Read)")
    return rows or []


def _request_json(method, url, payload=None, headers=None):
    hdrs = {"User-Agent": UA["script"], "Accept": "application/json", **(headers or {})}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with OPENER.open(req, timeout=30) as r:
            raw = r.read().decode("utf-8", errors="replace")
            return r.status, {k.lower(): v for k, v in r.headers.items()}, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except ValueError:
            parsed = {}
        return e.code, {k.lower(): v for k, v in e.headers.items()}, parsed


def check_intake_endpoints(site=None):
    """Verify unauthenticated public intake endpoints: `/_rp/api/public-counts` (200 JSON with `votes`,
    `approved_comments`, `turnstile_sitekey`, and zero `st-*` keys), `/_rp/api/vote` without Turnstile (403),
    and `/_rp/api/admin/queue` without bearer secret (401)."""
    base = (SITE if site is None else site).rstrip("/")
    sample_doi = "10.1016/j.cell.2026.10.012"

    code, hdrs, pub = _request_json(
        "GET",
        f"{base}/_rp/api/public-counts",
        headers={"X-RunPapers-Internal": "1"},
    )
    has_shape = (
        code == 200
        and isinstance(pub.get("votes"), dict)
        and isinstance(pub.get("approved_comments"), dict)
        and isinstance(pub.get("turnstile_sitekey"), str)
    )
    check(has_shape, "/_rp/api/public-counts returns votes, approved_comments, and turnstile_sitekey", f"HTTP {code}")
    check("set-cookie" not in hdrs, "/_rp/api/public-counts: no cookie set")
    if not has_shape:
        return

    st_leaks = [
        k for k in [*pub["votes"].keys(), *pub["approved_comments"].keys()]
        if str(k).startswith("st-")
    ]
    check(not st_leaks, "/_rp/api/public-counts exposes zero st-* test keys", f"leaked {st_leaks}" if st_leaks else "")
    before_votes = int(pub["votes"].get(sample_doi, 0))

    v_code, v_hdrs, v_body = _request_json("POST", f"{base}/_rp/api/vote", payload={"doi": sample_doi})
    check(v_code == 403 and v_body.get("ok") is False, "/_rp/api/vote without Turnstile is refused (HTTP 403)", f"HTTP {v_code}")
    check("set-cookie" not in v_hdrs, "/_rp/api/vote: no cookie set")

    code2, _, pub2 = _request_json("GET", f"{base}/_rp/api/public-counts", headers={"X-RunPapers-Internal": "1"})
    after_votes = int((pub2.get("votes") or {}).get(sample_doi, 0)) if code2 == 200 else -1
    check(after_votes == before_votes, "refused vote does not increment public counts", f"before={before_votes}, after={after_votes}")

    q_code, q_hdrs, q_body = _request_json(
        "GET",
        f"{base}/_rp/api/admin/queue",
        headers={"X-RunPapers-Internal": "1"},
    )
    check(q_code == 401 and q_body.get("ok") is False, "/_rp/api/admin/queue without secret is refused (HTTP 401)", f"HTTP {q_code}")
    check("set-cookie" not in q_hdrs, "/_rp/api/admin/queue: no cookie set")


def cert_days(connect_host, sni, now=None):
    ctx = ssl.create_default_context()
    with socket.create_connection((connect_host, 443), timeout=20) as sock:
        with ctx.wrap_socket(sock, server_hostname=sni) as s:
            cert = s.getpeercert()
    end = dt.datetime.strptime(cert["notAfter"], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=dt.timezone.utc)
    issuer = {k: v for rdn in cert.get("issuer", ()) for k, v in rdn}.get("organizationName", "?")
    ref = dt.datetime.now(dt.timezone.utc) if now is None else now
    return (end - ref).days, end.date().isoformat(), issuer


def main():
    results.clear()
    action = "st-" + secrets.token_hex(4)
    paper_slug = resolve_paper_slug(SITE)
    cases = build_cases(paper_slug)
    mode_desc = f"paper {paper_slug}" if paper_slug else "home page / across 4 visitor kinds (no published packs yet)"
    print(f"Self-test run {action} against {SITE} ({mode_desc})\n", flush=True)

    token, account = clean("CLOUDFLARE_API_TOKEN"), clean("CLOUDFLARE_ACCOUNT_ID")
    raw = os.environ.get("CLOUDFLARE_API_TOKEN", "")
    if raw and raw != token:
        print("note: the token secret has spaces or a line break around it; ignored", flush=True)
    has_token = check(token and re.fullmatch(r"[A-Za-z0-9_-]+", token),
                      "GitHub secret CLOUDFLARE_API_TOKEN is set", describe(token, r"[A-Za-z0-9_-]"))
    has_account = check(account and re.fullmatch(r"[0-9a-f]{32}", account),
                        "GitHub variable CLOUDFLARE_ACCOUNT_ID is set", describe(account, r"[0-9a-f]"))
    if has_token:
        code, text = cf_api("/user/tokens/verify")
        if code != 200 and has_account:
            code, text = cf_api("/accounts/{account}/tokens/verify")
        try:
            status = (json.loads(text).get("result") or {}).get("status") if text.startswith("{") else None
        except json.JSONDecodeError:
            status = None
        check(code == 200 and status == "active", "the Cloudflare token is active", f"HTTP {code}, status {status}")

    send_requests(action, cases=cases)
    check_intake_endpoints(SITE)

    want = {(kind, typ, paper, path): 1 for kind, path, _, exp in cases if exp for (typ, paper) in [exp]}
    rows = read_back(action, want) if has_token and has_account else []
    got = {(r["kind"], r["type"], r["paper"], r["path"]): int(float(r["n"])) for r in rows}
    judged = 0
    sampled = any(float(r.get("si") or 1) > 1 for r in rows)
    if sampled:
        # Analytics Engine keeps one row with weight N for N similar writes when an index is busy, so per-page counts
        # are estimates (2026-12-01: two pages showed 2 and two showed 0); the weighted total stays exact.
        total, want_total = sum(got.values()), sum(want.values())
        print("NOTE Analytics Engine sampled this run, so per-page counts are estimates; judging the total", flush=True)
        check(total == want_total, "counted once in total (sampled run)", f"{total} counted for {want_total} visits")
        judged = len(want)
    for key, n in ({} if sampled else want).items():
        kind, typ, paper, path = key
        moved = visit_moved(SEEN_FROM.get((kind, path), []))
        if rows and got.get(key) == n + 1 and moved:
            print(f"NOTE counted twice: {path} as {kind}: between the visit and its repeat {moved}, so the counter "
                  "rightly saw two visitors; not judged", flush=True)
            continue
        judged += 1
        check(got.get(key) == n, f"counted once: {path} as {kind} ({typ})",
              f"counted {got.get(key, 0)}" + (f" ({moved})" if moved else ""))
    if rows and not sampled:
        check(judged > 0, "at least one repeat visit came from the same IP and Cloudflare location",
              "" if judged else "every repeat changed network; run the self-test again")
    for key, n in got.items():
        if key not in want:
            check(False, "nothing else counted", f"unexpected {key} x{n}")
    if rows and all(k in want for k in got):
        check(True, "style sheets and missing pages are not counted")

    for label, connect in (("Cloudflare (what visitors see)", HOST), ("GitHub Pages, behind Cloudflare", GITHUB_PAGES_IP)):
        try:
            days, end, issuer = cert_days(connect, HOST)
            check(days > 14, f"HTTPS certificate, {label}", f"{issuer}, valid until {end} ({days} days left)")
        except Exception as e:   # noqa: BLE001
            check(False, f"HTTPS certificate, {label}", f"{type(e).__name__}: {e}")

    failed = [r for r in results if not r[0]]
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"## Usage counter self-test {action}: {'all passed' if not failed else f'{len(failed)} failed'}\n\n")
            f.write("| | Check | Detail |\n|---|---|---|\n")
            for ok, name, detail in results:
                f.write(f"| {'✅' if ok else '❌'} | {name} | {detail} |\n")
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
