"""Per-contributor open pull-request cap for external GitHub pull requests.

Enforces a maximum of 2 simultaneous open pull requests per outside contributor (`OWNER`, `MEMBER`, and
`COLLABORATOR` are exempt). Designed to run from the trusted default branch without ever checking out untrusted
fork pull-request code, reading metadata from `GITHUB_EVENT_PATH` (or explicit CLI arguments) and using an
injectable HTTP requester for offline unit testing. Standard library only."""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GITHUB_API = "https://api.github.com"
DEFAULT_MAX_OPEN_PRS = 2
EXEMPT_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})


class PrGuardError(RuntimeError):
    pass


def _default_requester(method, url, payload=None, headers=None):
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if body_bytes is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body_bytes, method=method, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = {"message": raw[:200]}
        return e.code, parsed
    except OSError as e:
        raise PrGuardError(f"GitHub API request failed ({method} {url}): {e}") from e


def _call_github(method, path, *, token=None, payload=None, requester=None):
    req_fn = requester or _default_requester
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "runpapers-pr-guard",
    }
    tok = "".join(str(token or "").split())
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    status, body = req_fn(method, GITHUB_API + path, payload, headers)
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8", errors="replace")
    if isinstance(body, str):
        try:
            body = json.loads(body) if body.strip() else {}
        except json.JSONDecodeError:
            body = {"message": body[:200]}
    if status < 200 or status >= 300:
        msg = body.get("message") if isinstance(body, dict) else str(body)[:200]
        raise PrGuardError(f"GitHub API {method} {path} failed (HTTP {status}): {msg}")
    return body


def format_cap_comment(max_open, other_open_numbers):
    refs = ", ".join(f"#{n}" for n in sorted(other_open_numbers)[:5])
    return (
        "Thank you for contributing to RunPapers.\n\n"
        f"To keep scientific and security review timely for everyone, RunPapers reviews at most "
        f"**{max_open} open pull requests** per contributor at a time (currently open from your account: {refs}).\n\n"
        "This pull request is being closed automatically for now; please re-open it (or open a fresh pull request) "
        "once one of your existing open pull requests has been merged or closed."
    )


def enforce_pr_cap(
    repo,
    pr_number,
    author,
    author_association="",
    *,
    max_open=DEFAULT_MAX_OPEN_PRS,
    token=None,
    requester=None,
    max_pages=10,
):
    """Check open PRs for `author` in `repo`; if `author` is external and already has `>= max_open` other open PRs,
    post an explanation comment and close `pr_number`."""
    repo_clean = str(repo or "").strip()
    if "/" not in repo_clean:
        raise PrGuardError(f"Expected owner/repo repository slug, got {repo!r}")
    num = int(pr_number)
    login = str(author or "").strip()
    if not login:
        raise PrGuardError("Pull request author login is required.")
    assoc = str(author_association or "").strip().upper()
    cap = int(max_open)

    if assoc in EXEMPT_ASSOCIATIONS:
        return {
            "repo": repo_clean,
            "pr_number": num,
            "author": login,
            "author_association": assoc,
            "action": "exempt",
            "closed": False,
            "open_other_prs": [],
        }

    login_low = login.lower()
    other_open = []
    for page in range(1, max_pages + 1):
        qs = urllib.parse.urlencode({"state": "open", "per_page": 100, "page": page})
        batch = _call_github("GET", f"/repos/{repo_clean}/pulls?{qs}", token=token, requester=requester)
        if not isinstance(batch, list) or not batch:
            break
        for item in batch:
            if not isinstance(item, dict):
                continue
            item_num = int(item.get("number") or 0)
            item_login = str((item.get("user") or {}).get("login") or "").strip().lower()
            if item_num and item_num != num and item_login == login_low:
                other_open.append(item_num)
        if len(batch) < 100:
            break

    other_open = sorted(set(other_open))
    if len(other_open) < cap:
        return {
            "repo": repo_clean,
            "pr_number": num,
            "author": login,
            "author_association": assoc,
            "action": "allow",
            "closed": False,
            "open_other_prs": other_open,
        }

    comment_body = format_cap_comment(cap, other_open)
    _call_github(
        "POST",
        f"/repos/{repo_clean}/issues/{num}/comments",
        token=token,
        payload={"body": comment_body},
        requester=requester,
    )
    _call_github(
        "PATCH",
        f"/repos/{repo_clean}/pulls/{num}",
        token=token,
        payload={"state": "closed"},
        requester=requester,
    )
    return {
        "repo": repo_clean,
        "pr_number": num,
        "author": login,
        "author_association": assoc,
        "action": "closed_over_cap",
        "closed": True,
        "open_other_prs": other_open,
        "comment_posted": True,
    }


def load_pr_event(event_path):
    data = json.loads(Path(event_path).read_text(encoding="utf-8"))
    pr = data.get("pull_request") or {}
    repo = ((data.get("repository") or {}).get("full_name") or "").strip()
    number = pr.get("number") or data.get("number")
    author = ((pr.get("user") or {}).get("login") or "").strip()
    assoc = str(pr.get("author_association") or "").strip()
    if not number or not author:
        raise PrGuardError(f"Missing pull_request.number or pull_request.user.login in {event_path}")
    return {
        "repo": repo,
        "pr_number": int(number),
        "author": author,
        "author_association": assoc,
    }


def main(argv=None, env=None, requester=None, out=None, err=None):
    e = os.environ if env is None else env
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err

    p = argparse.ArgumentParser(
        prog="python -m runpapers.pr_guard",
        description="Enforce the 2-open-PR cap for external contributors without checking out untrusted PR code.",
    )
    p.add_argument("--from-event", action="store_true", help="Read PR metadata from $GITHUB_EVENT_PATH.")
    p.add_argument("--event-path", help="Explicit GitHub event JSON path (overrides $GITHUB_EVENT_PATH).")
    p.add_argument("--repo", help="Repository owner/name (defaults to event JSON or $GITHUB_REPOSITORY).")
    p.add_argument("--pr-number", type=int, help="Pull request number.")
    p.add_argument("--author", help="Pull request author login.")
    p.add_argument("--author-association", default=None, help="GitHub author_association string.")
    p.add_argument("--max-open", type=int, default=DEFAULT_MAX_OPEN_PRS, help="Maximum simultaneous open PRs per external contributor.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = p.parse_args(argv)

    try:
        ev_path = args.event_path or (e.get("GITHUB_EVENT_PATH") if args.from_event else None)
        if ev_path:
            ev = load_pr_event(ev_path)
            repo = args.repo or ev["repo"] or e.get("GITHUB_REPOSITORY", "")
            pr_number = args.pr_number if args.pr_number is not None else ev["pr_number"]
            author = args.author or ev["author"]
            assoc = args.author_association if args.author_association is not None else ev["author_association"]
        else:
            repo = args.repo or e.get("GITHUB_REPOSITORY", "")
            pr_number = args.pr_number if args.pr_number is not None else int(e["PR_NUMBER"])
            author = args.author or e.get("PR_AUTHOR", "")
            assoc = args.author_association if args.author_association is not None else e.get("PR_AUTHOR_ASSOCIATION", "")

        tok = e.get("GITHUB_TOKEN") or e.get("GH_TOKEN")
        res = enforce_pr_cap(
            repo=repo,
            pr_number=pr_number,
            author=author,
            author_association=assoc,
            max_open=args.max_open,
            token=tok,
            requester=requester,
        )
        if args.json:
            print(json.dumps(res, indent=1, sort_keys=True), file=out)
        else:
            print(f"{res['action']}: PR #{res['pr_number']} by {res['author']} (other open: {res['open_other_prs']})", file=out)
        return 0
    except (KeyError, ValueError, OSError, PrGuardError) as exc:
        print(f"pr-guard error: {exc}", file=err)
        return 1


if __name__ == "__main__":
    sys.exit(main())
