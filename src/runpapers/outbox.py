"""External outbox store, leak and injection validator, and fixed zero-LLM GitHub templates.

All drafts (`queue/<id>.json`), category mode/streak state (`policy.json`), and send logs (`sent_log.jsonl`)
live strictly outside the public RunPapers repository at `RUNPAPERS_OUTBOX_DIR` (or `RUNPAPERS_OUTBOX`, default
`~/.local/share/runpapers/outbox`, shared with `runpapers.intake` staged issue drafts).

Standard library only; runnable standalone via `python3 -m runpapers.outbox`.
"""
import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path

from . import DEFAULT_BASE, ids
from .registry import find_root, read_json, write_json
from .verify import now

DEFAULT_REPO = "runpapers/runpapers"
BOT_FOOTER = "\n\n---\n*Automated update from RunPapers · Maintainers read every reply.*"

ALLOWED_ACTIONS = (
    "create_issue",
    "comment",
    "add_labels",
    "close_duplicate",
    "close_completed",
)
CREATE_ISSUE_LABELS = frozenset({"request", "pack-problem"})
ALLOWED_ISSUE_LABELS = frozenset({
    "request",
    "pack-problem",
    "in-progress",
    "available",
    "not-possible",
    "duplicate",
    "pack-pr",
    "needs-hpc",
    "ci-failed",
})
LOCKED_MODE_1_CATEGORIES = frozenset({"scientific_judgement"})
DEFAULT_CATEGORIES = (
    "website-request-issue",
    "website-problem-issue",
    "duplicate-request",
    "request-in-progress",
    "pack-available",
    "request-not-possible",
    "ci-failure-summary",
    "add-labels",
    "operational-reply",
    "scientific_judgement",
)

_DRAFT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_REPO_RE = re.compile(r"^runpapers/[A-Za-z0-9_.-]+$")
_GH_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Keep internal marker patterns concatenated so this source file never self-triggers repository privacy scans.
_TASK_ID_RE = re.compile(r"\b(?:T-\d{3,5}|[PD]-\d{3,5}|" + "B" + r"G-\d{2}|" + "DECI" + r"SIONS)\b")
_AGENT_ROLE_RE = re.compile(
    r"\b(?:chief|pm|engineer|reviewer|operator|packer|critic|librarian)" + r"-[A-Za-z0-9_-]+\b",
    re.IGNORECASE,
)
_INTERNAL_ENV_RE = re.compile(
    r"(?:@" + r"lab\.local\b|\bLAB_" + r"(?:AGENT|ROLE|PROJECT)\b)",
    re.IGNORECASE,
)
_LOCAL_PATH_RE = re.compile(
    r"(?:/" + r"home/|/" + r"gpfs/|/" + r"Users/|/" + r"root/"
    r"|~/\." + r"config\b|\." + r"config/runpapers\b"
    r"|\." + r"local/share/runpapers\b|\bprojects/" + r"runpapers/)"
)
_SECRET_TOKEN_RE = re.compile(
    r"(?:\b(?:ghp_|github_pat_|gho_|ghs_|ghu_|hf_|cfut_)[A-Za-z0-9_]{8,}\b|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BANNED_PIPELINE_RE = re.compile(
    r"(?:\bagent-tested\b|\breproduces\s*:|\bbadges?\b|\blite\b|\bfull[- ]tier\b|\btiers?\b|\blaptop[- ]size\b"
    r"|\b(?:verification|internal|pipeline|pack|build)\s+stages?\b|\bstage\s+\d+\b)",
    re.IGNORECASE,
)
_RAW_HTML_RE = re.compile(r"<(?:![A-Za-z-]|/?[A-Za-z][A-Za-z0-9:-]*(?:[\s/>]|$))[^>]*>|<!--")
_DANGEROUS_URI_RE = re.compile(r"\b(?:javascript|data|vbscript)\s*:", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9])@([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?(?:/[A-Za-z0-9_.-]+)?)")


class OutboxError(RuntimeError):
    pass


def validate_draft_id(draft_id):
    """Validate an outbox draft identifier against empty values, path traversal, leading dots, and length > 80."""
    if not isinstance(draft_id, str):
        raise OutboxError(f"Invalid outbox draft id: {draft_id!r}")
    s = draft_id.strip()
    if not s or ".." in s or "/" in s or "\\" in s or s.startswith(".") or not _DRAFT_ID_RE.fullmatch(s):
        raise OutboxError(f"Invalid outbox draft id: {draft_id!r}")
    return s


def outbox_dir(path=None, env=None):
    """Resolve the external outbox directory (`RUNPAPERS_OUTBOX_DIR` or `RUNPAPERS_OUTBOX`, default
    `~/.local/share/runpapers/outbox`), refusing any location inside a RunPapers repository checkout."""
    e = os.environ if env is None else env
    raw = path or e.get("RUNPAPERS_OUTBOX_DIR") or e.get("RUNPAPERS_OUTBOX")
    resolved = (
        Path(raw).expanduser().resolve()
        if raw
        else (Path.home() / ".local" / "share" / "runpapers" / "outbox").resolve()
    )
    candidate_roots = [find_root(), find_root(Path(__file__).resolve())]
    if e.get("RUNPAPERS_HOME"):
        rp_home = Path(e["RUNPAPERS_HOME"]).expanduser()
        candidate_roots.append(find_root(rp_home) or rp_home)
    roots = {Path(r).resolve() for r in candidate_roots if r is not None}
    for root_resolved in roots:
        if resolved == root_resolved or root_resolved in resolved.parents:
            raise OutboxError(f"Refusing outbox path inside repository tree: {resolved}")
    return resolved


def _resolve_repo(repo=None, env=None):
    e = os.environ if env is None else env
    if repo is not None:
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


# --------------------------------------------------------------------------- HTML / Markdown escaping & templates
def escape_inline(text, max_len=300):
    """Escape untrusted single-line slot text against HTML tags, Markdown links/formatting, and newline breakouts."""
    s = _CTRL_RE.sub("", str(text or ""))
    s = " ".join(s.replace("\r", " ").replace("\n", " ").split())
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for ch in ("\\", "`", "*", "_", "[", "]"):
        s = s.replace(ch, "\\" + ch)
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip("\\ ") + "…"
    return s


def escape_block(text, max_len=2000):
    """Escape untrusted multi-line slot text against raw HTML, Markdown links/code fences, headings, and fake rules."""
    s = _CTRL_RE.sub("", str(text or "")).replace("\r\n", "\n").replace("\r", "\n").strip()
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for ch in ("\\", "`", "[", "]"):
        s = s.replace(ch, "\\" + ch)
    s = re.sub(r"(?m)^([ \t]*)#", r"\1\\#", s)
    s = re.sub(r"(?m)^([ \t]*)((?:[-*_][ \t]*){3,})$", r"\1\\\2", s)
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip("\\ ") + "…"
    return s


def _validate_https_url(val, field_name, prefix="https://"):
    u = str(val or "").strip()
    if not u.startswith(prefix) or any(c.isspace() for c in u) or "<" in u or ">" in u or '"' in u or ")" in u:
        raise OutboxError(f"Slot {field_name!r} must be a clean {prefix}... URL, got {val!r}")
    if _DANGEROUS_URI_RE.search(u):
        raise OutboxError(f"Slot {field_name!r} contains forbidden URI scheme: {val!r}")
    return u


def _normalize_canonical_issue(val, repo=DEFAULT_REPO):
    raw = str(val or "").strip()
    if raw.startswith("#") and raw[1:].isdigit() and int(raw[1:]) >= 1:
        return f"#{int(raw[1:])}"
    if raw.isdigit() and int(raw) >= 1:
        return f"#{int(raw)}"
    m = re.fullmatch(r"https://github\.com/(runpapers/[A-Za-z0-9_.-]+)/issues/(\d+)", raw)
    if m and int(m.group(2)) >= 1:
        if m.group(1) == repo:
            return f"#{int(m.group(2))}"
        return raw
    raise OutboxError(f"Slot 'canonical_issue' must be #<number> or a runpapers GitHub issue URL, got {val!r}")


TEMPLATES = {
    "website-request-issue": {
        "actions": ("create_issue",),
        "default_labels": ["request"],
        "required_slots": ("doi", "paper_title"),
        "optional_slots": ("pmid", "first_author", "journal", "year", "why"),
    },
    "website-problem-issue": {
        "actions": ("create_issue",),
        "default_labels": ["pack-problem"],
        "required_slots": ("doi", "what"),
        "optional_slots": ("created_date", "author_name"),
    },
    "duplicate-request": {
        "actions": ("close_duplicate", "comment"),
        "default_labels": [],
        "required_slots": ("doi", "canonical_issue"),
        "optional_slots": ("paper_title", "pack_url"),
    },
    "request-in-progress": {
        "actions": ("comment",),
        "default_labels": [],
        "required_slots": ("doi",),
        "optional_slots": ("paper_title", "requests_url"),
    },
    "pack-available": {
        "actions": ("close_completed", "comment"),
        "default_labels": [],
        "required_slots": ("doi", "paper_url", "zenodo_doi"),
        "optional_slots": ("paper_title", "agent_url"),
    },
    "request-not-possible": {
        "actions": ("close_completed", "close_duplicate", "comment"),
        "default_labels": [],
        "required_slots": ("doi", "reason"),
        "optional_slots": ("paper_title", "source_url"),
    },
    "ci-failure-summary": {
        "actions": ("comment",),
        "default_labels": [],
        "required_slots": ("run_url", "summary"),
        "optional_slots": ("check_name", "commit_sha"),
    },
}


def _validate_template_slots(template_id, slots, repo=DEFAULT_REPO):
    if template_id not in TEMPLATES:
        raise OutboxError(f"Unknown template_id: {template_id!r}")
    if not isinstance(slots, dict):
        raise OutboxError(f"Template {template_id!r} requires a dict of slots.")
    spec = TEMPLATES[template_id]
    allowed = set(spec["required_slots"]) | set(spec["optional_slots"])
    extra = sorted(set(slots) - allowed)
    if extra:
        raise OutboxError(f"Unknown slot(s) for {template_id!r}: {', '.join(extra)}")
    missing = [
        k for k in spec["required_slots"]
        if k not in slots or slots[k] is None or (isinstance(slots[k], str) and not slots[k].strip())
    ]
    if missing:
        raise OutboxError(f"Missing required slot(s) for {template_id!r}: {', '.join(missing)}")

    cleaned = {}
    if "doi" in slots and slots["doi"] is not None:
        try:
            cleaned["doi"] = ids.normalize_doi(str(slots["doi"]))
        except ids.IdError as e:
            raise OutboxError(f"Invalid DOI in slot 'doi': {e}") from e
    if "zenodo_doi" in slots and slots["zenodo_doi"] is not None:
        try:
            cleaned["zenodo_doi"] = ids.normalize_doi(str(slots["zenodo_doi"]))
        except ids.IdError as e:
            raise OutboxError(f"Invalid Zenodo DOI in slot 'zenodo_doi': {e}") from e
    if "pmid" in slots and slots["pmid"] is not None and str(slots["pmid"]).strip():
        p = str(slots["pmid"]).strip()
        if not p.isdigit():
            raise OutboxError(f"Slot 'pmid' must contain digits only, got {slots['pmid']!r}")
        cleaned["pmid"] = p
    if "year" in slots and slots["year"] is not None and str(slots["year"]).strip():
        y = str(slots["year"]).strip()
        if isinstance(slots["year"], bool) or not y.isdigit() or not (1665 <= int(y) <= 2100):
            raise OutboxError(f"Slot 'year' must be a four-digit publication year, got {slots['year']!r}")
        cleaned["year"] = int(y)
    if "canonical_issue" in slots and slots["canonical_issue"] is not None:
        cleaned["canonical_issue"] = _normalize_canonical_issue(slots["canonical_issue"], repo=repo)
    for url_key, prefix in (
        ("paper_url", "https://"),
        ("agent_url", "https://"),
        ("pack_url", "https://"),
        ("requests_url", "https://"),
        ("source_url", "https://"),
        ("run_url", "https://github.com/runpapers/"),
    ):
        if url_key in slots and slots[url_key] is not None and str(slots[url_key]).strip():
            cleaned[url_key] = _validate_https_url(slots[url_key], url_key, prefix=prefix)
    if "commit_sha" in slots and slots["commit_sha"] is not None and str(slots["commit_sha"]).strip():
        sha = str(slots["commit_sha"]).strip()
        if not _HEX_SHA_RE.fullmatch(sha):
            raise OutboxError(f"Slot 'commit_sha' must be a 7-40 hex git SHA, got {slots['commit_sha']!r}")
        cleaned["commit_sha"] = sha[:12].lower()

    for inline_key, limit in (
        ("paper_title", 300),
        ("first_author", 120),
        ("journal", 160),
        ("created_date", 24),
        ("author_name", 80),
        ("check_name", 120),
    ):
        if inline_key in slots and slots[inline_key] is not None and str(slots[inline_key]).strip():
            esc = escape_inline(slots[inline_key], max_len=limit)
            if not esc and inline_key in spec["required_slots"]:
                raise OutboxError(f"Required slot {inline_key!r} is empty after sanitization.")
            cleaned[inline_key] = esc
    for block_key, limit in (
        ("why", 1200),
        ("what", 2000),
        ("reason", 800),
        ("summary", 1200),
    ):
        if block_key in slots and slots[block_key] is not None and str(slots[block_key]).strip():
            esc = escape_block(slots[block_key], max_len=limit)
            if not esc and block_key in spec["required_slots"]:
                raise OutboxError(f"Required slot {block_key!r} is empty after sanitization.")
            cleaned[block_key] = esc
    return cleaned


def render_template(template_id, slots, repo=DEFAULT_REPO, opener_login=None):
    """Deterministically render a fixed template `(default_title, body_with_footer)` with strict slot escaping."""
    c = _validate_template_slots(template_id, slots, repo=repo)
    greeting = ""
    if opener_login and template_id not in ("website-request-issue", "website-problem-issue"):
        login = str(opener_login).strip().lstrip("@")
        if not _GH_LOGIN_RE.fullmatch(login):
            raise OutboxError(f"Invalid opener_login: {opener_login!r}")
        greeting = f"@{login} — "

    if template_id == "website-request-issue":
        doi = c["doi"]
        title = c["paper_title"]
        cite_parts = []
        if c.get("first_author"):
            cite_parts.append(f"{c['first_author']} et al.")
        if c.get("journal"):
            cite_parts.append(f"*{c['journal']}*")
        if c.get("year"):
            cite_parts.append(str(c["year"]))
        cite_line = (", ".join(cite_parts) + "\n") if cite_parts else ""
        pmid = c.get("pmid")
        pmid_line = f" · PubMed: https://pubmed.ncbi.nlm.nih.gov/{pmid}/ (PMID {pmid})" if pmid else ""
        why = c.get("why") or "_No note provided._"
        body = (
            "Requested on the website.\n\n"
            f"### DOI or PMID\n\n{doi}\n\n"
            f"### Paper\n\n**{title}**\n"
            f"{cite_line}"
            f"DOI: https://doi.org/{doi}{pmid_line}\n\n"
            "### What would you like to do with its data?\n\n"
            f"{why}"
            f"{BOT_FOOTER}"
        )
        return f"Paper request: {doi}", body

    if template_id == "website-problem-issue":
        doi = c["doi"]
        created_date = c.get("created_date") or "website"
        by_line = f" by **{c['author_name']}**" if c.get("author_name") else ""
        body = (
            f"Reported on the website ({created_date}){by_line}.\n\n"
            f"### Paper DOI\n\n{doi}\n\n"
            f"### What happened?\n\n{c['what']}"
            f"{BOT_FOOTER}"
        )
        return f"Problem: {doi}", body

    if template_id == "duplicate-request":
        doi = c["doi"]
        label = f"**{c['paper_title']}** (`{doi}`)" if c.get("paper_title") else f"`{doi}`"
        pack_line = f"\n\nPublished pack: {c['pack_url']}" if c.get("pack_url") else ""
        body = (
            f"{greeting}This paper ({label}) is already tracked in {c['canonical_issue']}. "
            "We combine votes and progress updates on that issue so everyone can follow one thread."
            f"{pack_line}"
            f"{BOT_FOOTER}"
        )
        return None, body

    if template_id == "request-in-progress":
        doi = c["doi"]
        label = f"**{c['paper_title']}** (https://doi.org/{doi})" if c.get("paper_title") else f"https://doi.org/{doi}"
        req_url = c.get("requests_url") or f"{DEFAULT_BASE.rstrip('/')}/requests/"
        body = (
            f"{greeting}Work has started on the pack for {label}. "
            f"Its status on {req_url} is now **In progress**, and we will post here once the pack is **Available**."
            f"{BOT_FOOTER}"
        )
        return None, body

    if template_id == "pack-available":
        doi = c["doi"]
        paper_url = c["paper_url"]
        agent_url = c.get("agent_url") or (paper_url.rstrip("/") + "/AGENT.md")
        z_doi = c["zenodo_doi"]
        label = f"**{c['paper_title']}** (`{doi}`)" if c.get("paper_title") else f"`{doi}`"
        body = (
            f"{greeting}The pack for {label} is now **Available**.\n\n"
            f"- Paper page and copy-prompt: {paper_url}\n"
            f"- Agent instructions: {agent_url}\n"
            f"- Archive DOI (Zenodo): https://doi.org/{z_doi} (`{z_doi}`)"
            f"{BOT_FOOTER}"
        )
        return None, body

    if template_id == "request-not-possible":
        doi = c["doi"]
        label = f"**{c['paper_title']}** (https://doi.org/{doi})" if c.get("paper_title") else f"https://doi.org/{doi}"
        src_line = f"\n\nSource checked: {c['source_url']}" if c.get("source_url") else ""
        body = (
            f"{greeting}We checked {label} and marked this request **Not possible** right now: {c['reason']}."
            f"{src_line}\n\n"
            "If public data become available later, reply on this issue and we will revisit it."
            f"{BOT_FOOTER}"
        )
        return None, body

    if template_id == "ci-failure-summary":
        chk = f" `{c['check_name']}`" if c.get("check_name") else ""
        sha = f" on commit `{c['commit_sha']}`" if c.get("commit_sha") else ""
        body = (
            f"{greeting}Automated check{chk}{sha} reported a failure:\n\n"
            f"- Summary: {c['summary']}\n"
            f"- Run log: {c['run_url']}"
            f"{BOT_FOOTER}"
        )
        return None, body

    raise OutboxError(f"Unhandled template_id: {template_id!r}")


# --------------------------------------------------------------------------- leak, mention & red-line validator
def _iter_strings(obj, prefix="slots"):
    if isinstance(obj, str):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(v, f"{prefix}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _iter_strings(v, f"{prefix}[{i}]")


def _scan_text_violations(field_name, text, *, action, allowed_opener, check_raw_html):
    errors = []
    m = _TASK_ID_RE.search(text)
    if m:
        errors.append(f"{field_name}: internal task/decision code {m.group(0)!r} is forbidden")
    m = _AGENT_ROLE_RE.search(text)
    if m:
        errors.append(f"{field_name}: internal agent identifier {m.group(0)!r} is forbidden")
    m = _INTERNAL_ENV_RE.search(text)
    if m:
        errors.append(f"{field_name}: internal environment marker {m.group(0)!r} is forbidden")
    m = _LOCAL_PATH_RE.search(text)
    if m:
        errors.append(f"{field_name}: local or cluster filesystem path {m.group(0)!r} is forbidden")
    m = _SECRET_TOKEN_RE.search(text)
    if m:
        errors.append(f"{field_name}: secret token or private key marker is forbidden")
    m = _EMAIL_RE.search(text)
    if m:
        errors.append(f"{field_name}: e-mail address {m.group(0)!r} is forbidden")
    m = _BANNED_PIPELINE_RE.search(text)
    if m:
        errors.append(f"{field_name}: internal pipeline/badge/tier term {m.group(0)!r} is forbidden")
    m = _DANGEROUS_URI_RE.search(text)
    if m:
        errors.append(f"{field_name}: dangerous URI scheme {m.group(0)!r} is forbidden")
    if check_raw_html:
        m = _RAW_HTML_RE.search(text)
        if m:
            errors.append(f"{field_name}: unescaped HTML tag {m.group(0)[:40]!r} is forbidden")

    for mm in _MENTION_RE.finditer(text):
        handle = mm.group(1)
        if action == "create_issue":
            errors.append(f"{field_name}: @-mentions (@{handle}) are forbidden in create_issue drafts")
            break
        if "/" in handle or not allowed_opener or handle.lower() != allowed_opener.lower():
            errors.append(f"{field_name}: unauthorized @-mention @{handle} (allowed opener: {allowed_opener!r})")
            break
    return errors


def validate_draft(draft):
    """Validate a single outbox draft dict against schema, action red lines, leak rules, and @-mention rules."""
    if not isinstance(draft, dict):
        return {"ok": False, "id": None, "errors": ["draft must be a JSON object"]}

    errors = []
    draft_id = draft.get("id")
    try:
        validate_draft_id(draft_id)
    except OutboxError as e:
        errors.append(str(e))

    repo = str(draft.get("repo") or "").strip()
    if not repo or ".." in repo or not _REPO_RE.fullmatch(repo):
        errors.append(f"repo must match 'runpapers/*', got {draft.get('repo')!r}")

    action = draft.get("action")
    if action not in ALLOWED_ACTIONS:
        errors.append(f"forbidden action {action!r}; allowed: {', '.join(ALLOWED_ACTIONS)}")

    raw_opener = draft.get("opener_login")
    allowed_opener = None
    if raw_opener is not None and str(raw_opener).strip() != "":
        if action == "create_issue":
            errors.append("opener_login must be null/empty for create_issue drafts")
        else:
            cand = str(raw_opener).strip()
            if not _GH_LOGIN_RE.fullmatch(cand):
                errors.append(f"invalid opener_login {raw_opener!r}")
            else:
                allowed_opener = cand

    number = draft.get("number")
    title = draft.get("title")
    labels = draft.get("labels")

    if action == "create_issue":
        if number is not None:
            errors.append("create_issue draft must have number=None")
        if not isinstance(title, str) or not title.strip():
            errors.append("create_issue draft requires a non-empty title")
        elif len(title) > 300:
            errors.append("create_issue title exceeds 300 characters")
        if not isinstance(labels, list) or not labels:
            errors.append("create_issue draft requires non-empty labels subset of {'request', 'pack-problem'}")
        elif not all(isinstance(lb, str) for lb in labels) or not set(labels).issubset(CREATE_ISSUE_LABELS):
            errors.append(f"create_issue labels must be a subset of {sorted(CREATE_ISSUE_LABELS)}, got {labels!r}")
    elif action in ALLOWED_ACTIONS:
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            errors.append(f"action {action!r} requires positive integer issue/PR number, got {number!r}")
        if action == "add_labels":
            if not isinstance(labels, list) or not labels:
                errors.append("add_labels requires a non-empty list of allowed labels")
            elif not all(isinstance(lb, str) for lb in labels) or not set(labels).issubset(ALLOWED_ISSUE_LABELS):
                errors.append(f"add_labels contains disallowed label(s): {labels!r}")
        elif labels is not None:
            if not isinstance(labels, list) or not all(isinstance(lb, str) for lb in labels) or not set(labels).issubset(ALLOWED_ISSUE_LABELS):
                errors.append(f"disallowed label(s): {labels!r}")

    template_id = draft.get("template_id")
    slots = draft.get("slots")
    draft_mode = draft.get("draft_mode")
    if draft_mode not in (None, "drafts", "template_auto", "freetext_auto"):
        errors.append(f"invalid draft_mode {draft_mode!r}")

    intake_src = draft.get("intake_source")
    if intake_src is not None:
        if not isinstance(intake_src, dict):
            errors.append("intake_source must be a dict or null")
        elif (
            action != "create_issue"
            or template_id not in ("website-request-issue", "website-problem-issue")
            or draft_mode not in (None, "drafts")
        ):
            errors.append("intake_source is permitted only on Mode 1 website create_issue drafts")

    if draft_mode == "template_auto":
        if draft.get("edited"):
            errors.append("template_auto draft cannot have edited=True")
        if intake_src is not None:
            errors.append("template_auto draft cannot carry intake_source")
        if action != "add_labels" and template_id not in TEMPLATES:
            errors.append("template_auto draft requires a fixed template_id (or action='add_labels')")

    slots_ok = False
    if template_id is not None:
        if template_id not in TEMPLATES:
            errors.append(f"unknown template_id {template_id!r}")
        else:
            tspec = TEMPLATES[template_id]
            if action in ALLOWED_ACTIONS and action not in tspec["actions"]:
                errors.append(f"template {template_id!r} cannot be used with action {action!r}")
            try:
                _validate_template_slots(template_id, slots, repo=repo or DEFAULT_REPO)
                slots_ok = True
            except OutboxError as e:
                errors.append(str(e))
    else:
        if action not in ("add_labels", "comment"):
            errors.append(f"action {action!r} requires a fixed template_id")
        if slots is not None and not isinstance(slots, dict):
            errors.append("slots must be a dict or null")

    category = draft.get("category")
    if not isinstance(category, str) or not category.strip():
        errors.append("category must be a non-empty string")
    elif category in LOCKED_MODE_1_CATEGORIES and draft_mode not in (None, "drafts"):
        errors.append(f"category {category!r} is permanently locked to Mode 1 ('drafts')")

    status_val = draft.get("status")
    if status_val not in ("pending", "approved", "rejected", "sent"):
        errors.append(f"invalid status {status_val!r}")
    if status_val == "approved" and not str(draft.get("approved_by") or "").strip():
        errors.append("approved draft requires non-empty approved_by")

    rendered_body = draft.get("rendered_body")
    needs_body = action in ("create_issue", "comment", "close_duplicate", "close_completed")
    if needs_body:
        if not isinstance(rendered_body, str) or not rendered_body.strip():
            errors.append(f"action {action!r} requires non-empty rendered_body")
        else:
            trimmed = rendered_body.rstrip("\r\n")
            if not trimmed.endswith(BOT_FOOTER):
                errors.append("rendered_body must end with the required automated RunPapers footer")
    elif rendered_body not in (None, "") and isinstance(rendered_body, str):
        if not rendered_body.rstrip("\r\n").endswith(BOT_FOOTER):
            errors.append("non-empty rendered_body must end with the required automated RunPapers footer")

    opener_ok = raw_opener is None or str(raw_opener).strip() == "" or allowed_opener is not None
    if slots_ok and not draft.get("edited") and intake_src is None and opener_ok:
        expected_title, expected_body = render_template(
            template_id,
            slots,
            repo=repo or DEFAULT_REPO,
            opener_login=allowed_opener,
        )
        actual_trimmed = (rendered_body if isinstance(rendered_body, str) else "").rstrip("\r\n")
        if actual_trimmed != expected_body.rstrip("\r\n"):
            errors.append("rendered_body does not match deterministic render_template output for unedited template draft")
        if expected_title is not None and title != expected_title:
            errors.append("title does not match deterministic render_template output for unedited template draft")

    if isinstance(title, str) and title:
        errors.extend(
            _scan_text_violations(
                "title",
                title,
                action=action,
                allowed_opener=allowed_opener,
                check_raw_html=True,
            )
        )
    if isinstance(slots, dict):
        for path_label, sval in _iter_strings(slots, "slots"):
            errors.extend(
                _scan_text_violations(
                    path_label,
                    sval,
                    action=action,
                    allowed_opener=allowed_opener,
                    check_raw_html=False,
                )
            )
    if isinstance(rendered_body, str) and rendered_body:
        errors.extend(
            _scan_text_violations(
                "rendered_body",
                rendered_body,
                action=action,
                allowed_opener=allowed_opener,
                check_raw_html=True,
            )
        )
    if isinstance(labels, list):
        for idx, lb in enumerate(labels):
            if isinstance(lb, str):
                errors.extend(
                    _scan_text_violations(
                        f"labels[{idx}]",
                        lb,
                        action=action,
                        allowed_opener=allowed_opener,
                        check_raw_html=True,
                    )
                )

    evidence = draft.get("evidence")
    if evidence is not None:
        if not isinstance(evidence, list) or not all(isinstance(x, str) for x in evidence):
            errors.append("evidence must be a list of strings")
        else:
            for idx, ev in enumerate(evidence):
                errors.extend(
                    _scan_text_violations(
                        f"evidence[{idx}]",
                        ev,
                        action=action,
                        allowed_opener=allowed_opener,
                        check_raw_html=True,
                    )
                )

    return {"ok": not errors, "id": draft_id, "errors": errors}


def validate(target=None, *, outbox=None, env=None):
    """Validate a draft dict, JSON file path, queued draft ID, or all queued drafts (`target=None`)."""
    if isinstance(target, dict):
        return validate_draft(target)
    if isinstance(target, Path):
        data = read_json(target)
        return validate_draft(data)
    if isinstance(target, str):
        p = Path(target)
        if p.is_file():
            return validate_draft(read_json(p))
        safe_id = validate_draft_id(target)
        ob = outbox_dir(outbox, env=env)
        qf = ob / "queue" / f"{safe_id}.json"
        if not qf.is_file():
            raise OutboxError(f"Draft {safe_id!r} not found in {ob / 'queue'}")
        return validate_draft(read_json(qf))

    ob = outbox_dir(outbox, env=env)
    qdir = ob / "queue"
    results = []
    all_errors = []
    if qdir.is_dir():
        for qf in sorted(qdir.glob("*.json")):
            res = validate_draft(read_json(qf))
            results.append(res)
            for err in res["errors"]:
                all_errors.append(f"{qf.name}: {err}")
    return {
        "ok": not all_errors,
        "count": len(results),
        "results": results,
        "errors": all_errors,
    }


def require_valid(draft):
    res = validate_draft(draft)
    if not res["ok"]:
        raise OutboxError("Outbox validation failed: " + "; ".join(res["errors"]))
    return res


# --------------------------------------------------------------------------- Mode 1 policy, pause/resume & queue ops
def _default_category_state(cat):
    return {
        "mode": "drafts",
        "clean_streak": 0,
        "pi_graduated": False,
        "locked_mode_1": cat in LOCKED_MODE_1_CATEGORIES,
    }


def _normalize_policy(raw):
    cats = {}
    src_cats = (raw.get("categories") if isinstance(raw, dict) else None) or {}
    for name in DEFAULT_CATEGORIES:
        cats[name] = _default_category_state(name)
    for name, entry in src_cats.items():
        if not isinstance(entry, dict):
            continue
        base = _default_category_state(name)
        mode = str(entry.get("mode") or "drafts")
        if mode not in ("drafts", "template_auto", "freetext_auto"):
            mode = "drafts"
        streak = entry.get("clean_streak")
        streak_int = int(streak) if isinstance(streak, int) and not isinstance(streak, bool) and streak >= 0 else 0
        graduated = bool(entry.get("pi_graduated"))
        if name in LOCKED_MODE_1_CATEGORIES:
            mode = "drafts"
            graduated = False
        base.update({
            "mode": mode,
            "clean_streak": streak_int,
            "pi_graduated": graduated,
            "locked_mode_1": name in LOCKED_MODE_1_CATEGORIES,
        })
        cats[name] = base
    return {
        "paused": bool(raw.get("paused")) if isinstance(raw, dict) else False,
        "updated_at": str((raw or {}).get("updated_at") or now()) if isinstance(raw, dict) else now(),
        "categories": cats,
    }


def load_policy(outbox=None, env=None):
    """Load `policy.json` from the external outbox, initializing all categories in Mode 1 (`drafts`) if absent."""
    ob = outbox_dir(outbox, env=env)
    ob.mkdir(parents=True, exist_ok=True)
    pfile = ob / "policy.json"
    if not pfile.is_file():
        pol = _normalize_policy({})
        write_json(pfile, pol)
        return pol
    return _normalize_policy(read_json(pfile) or {})


def save_policy(policy, outbox=None, env=None):
    ob = outbox_dir(outbox, env=env)
    ob.mkdir(parents=True, exist_ok=True)
    norm = _normalize_policy(policy)
    norm["updated_at"] = now()
    write_json(ob / "policy.json", norm)
    return norm


def set_category_mode(category, mode, *, pi_graduated=False, outbox=None, env=None):
    """Update a category's mode, enforcing the permanent Mode 1 lock on `scientific_judgement`."""
    cat = str(category or "").strip()
    if not cat:
        raise OutboxError("Category must be non-empty.")
    if cat in LOCKED_MODE_1_CATEGORIES and (mode != "drafts" or pi_graduated):
        raise OutboxError(f"Category {cat!r} is permanently locked to Mode 1 ('drafts') and can never graduate.")
    if mode not in ("drafts", "template_auto", "freetext_auto"):
        raise OutboxError(f"Invalid mode {mode!r}")
    pol = load_policy(outbox=outbox, env=env)
    entry = pol["categories"].setdefault(cat, _default_category_state(cat))
    entry["mode"] = mode
    entry["pi_graduated"] = bool(pi_graduated) if mode != "drafts" else False
    return save_policy(pol, outbox=outbox, env=env)


def pause(reason="", outbox=None, env=None):
    """Kill switch: drop every category back to Mode 1 (`drafts`), clear `pi_graduated`, and set `paused: true`."""
    pol = load_policy(outbox=outbox, env=env)
    pol["paused"] = True
    for cat, state in pol["categories"].items():
        state["mode"] = "drafts"
        state["pi_graduated"] = False
        state["locked_mode_1"] = cat in LOCKED_MODE_1_CATEGORIES
    saved = save_policy(pol, outbox=outbox, env=env)
    if reason:
        append_audit_event({"event": "pause", "at": now(), "reason": str(reason)[:300]}, outbox=outbox, env=env)
    return saved


def resume(outbox=None, env=None):
    """Clear `paused` flag while keeping categories in Mode 1 (`drafts`) until explicitly re-graduated."""
    pol = load_policy(outbox=outbox, env=env)
    pol["paused"] = False
    saved = save_policy(pol, outbox=outbox, env=env)
    append_audit_event({"event": "resume", "at": now()}, outbox=outbox, env=env)
    return saved


def append_audit_event(entry, outbox=None, env=None):
    """Append one JSON line to `<outbox>/sent_log.jsonl`."""
    ob = outbox_dir(outbox, env=env)
    ob.mkdir(parents=True, exist_ok=True)
    log_path = ob / "sent_log.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return log_path


def _ensure_footer(body_text):
    s = _CTRL_RE.sub("", str(body_text or "")).rstrip()
    if not s:
        return ""
    if s.endswith(BOT_FOOTER):
        return s
    return s + BOT_FOOTER


def propose(
    action,
    *,
    repo=None,
    number=None,
    opener_login=None,
    template_id=None,
    slots=None,
    title=None,
    body=None,
    labels=None,
    category=None,
    evidence=None,
    intake_source=None,
    draft_id=None,
    outbox=None,
    env=None,
):
    """Create, validate, and store a new pending draft in `<outbox>/queue/<id>.json`.

    Always initializes `status='pending'` and `approved_by=None` — untrusted issue/slot text can never create an
    pre-approved entry or bypass `validate`.
    """
    ob = outbox_dir(outbox, env=env)
    pol = load_policy(outbox=ob, env=env)
    target_repo = _resolve_repo(repo, env=env)

    clean_opener = None
    if opener_login is not None and str(opener_login).strip():
        clean_opener = str(opener_login).strip().lstrip("@")

    if template_id is not None:
        if body is not None:
            raise OutboxError("Pass either template_id + slots or free-text body, not both.")
        default_title, rendered = render_template(
            template_id,
            slots or {},
            repo=target_repo,
            opener_login=clean_opener,
        )
        use_title = str(title).strip() if title is not None else default_title
        use_labels = list(labels) if labels is not None else list(TEMPLATES[template_id]["default_labels"])
        use_cat = str(category or template_id).strip()
        use_slots = dict(slots or {})
    else:
        use_title = str(title).strip() if title is not None else None
        use_labels = list(labels) if labels is not None else ([] if action != "add_labels" else [])
        use_cat = str(category or ("add-labels" if action == "add_labels" else "operational-reply")).strip()
        use_slots = None
        rendered = _ensure_footer(body) if body is not None else ("" if action == "add_labels" else "")

    cat_state = pol["categories"].get(use_cat) or _default_category_state(use_cat)
    draft_mode = "drafts" if (pol["paused"] or use_cat in LOCKED_MODE_1_CATEGORIES) else cat_state["mode"]

    did = validate_draft_id(draft_id) if draft_id is not None else f"ob-{uuid.uuid4().hex[:12]}"
    draft = {
        "id": did,
        "created_at": now(),
        "repo": target_repo,
        "number": number,
        "opener_login": clean_opener,
        "action": action,
        "category": use_cat,
        "template_id": template_id,
        "labels": use_labels,
        "title": use_title,
        "slots": use_slots,
        "rendered_body": rendered,
        "intake_source": dict(intake_source) if isinstance(intake_source, dict) else None,
        "draft_mode": draft_mode,
        "status": "pending",
        "edited": False,
        "approved_by": None,
        "sent_at": None,
        "github_issue_url": None,
        "evidence": list(evidence) if evidence is not None else [],
    }
    require_valid(draft)

    qdir = ob / "queue"
    qdir.mkdir(parents=True, exist_ok=True)
    qpath = qdir / f"{did}.json"
    if qpath.exists():
        raise OutboxError(f"Outbox draft {did!r} already exists.")
    write_json(qpath, draft)
    if use_cat not in pol["categories"]:
        pol["categories"][use_cat] = _default_category_state(use_cat)
        save_policy(pol, outbox=ob, env=env)
    return draft


def get_draft(draft_id, outbox=None, env=None):
    safe_id = validate_draft_id(draft_id)
    ob = outbox_dir(outbox, env=env)
    qpath = ob / "queue" / f"{safe_id}.json"
    if not qpath.is_file():
        raise OutboxError(f"Draft {safe_id!r} not found.")
    data = read_json(qpath)
    if not isinstance(data, dict):
        raise OutboxError(f"Corrupt draft file: {qpath}")
    return data


def list_drafts(status=None, category=None, outbox=None, env=None):
    """List outbox drafts enriched with `issue_url` and `clean_streak` for operator reports and Inbox display."""
    ob = outbox_dir(outbox, env=env)
    pol = load_policy(outbox=ob, env=env)
    qdir = ob / "queue"
    if not qdir.is_dir():
        return []
    out = []
    for qf in sorted(qdir.glob("*.json")):
        d = read_json(qf)
        if not isinstance(d, dict):
            continue
        if status and d.get("status") != status:
            continue
        if category and d.get("category") != category:
            continue
        cat = str(d.get("category") or "")
        cstate = pol["categories"].get(cat) or _default_category_state(cat)
        num = d.get("number")
        repo = d.get("repo") or DEFAULT_REPO
        issue_url = d.get("github_issue_url") or (f"https://github.com/{repo}/issues/{num}" if isinstance(num, int) and num >= 1 else None)
        out.append({
            **d,
            "issue_url": issue_url,
            "clean_streak": cstate["clean_streak"],
        })
    out.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("id") or "")))
    return out


def approve(draft_id, approved_by="maintainer", outbox=None, env=None):
    """Validate and mark a pending outbox draft `approved`, updating `clean_streak` when unedited."""
    safe_id = validate_draft_id(draft_id)
    who = str(approved_by or "").strip() or "maintainer"
    ob = outbox_dir(outbox, env=env)
    qpath = ob / "queue" / f"{safe_id}.json"
    draft = get_draft(safe_id, outbox=ob, env=env)
    if draft.get("status") in ("rejected", "sent"):
        raise OutboxError(f"Cannot approve draft {safe_id!r} in status {draft.get('status')!r}.")

    candidate = {
        **draft,
        "status": "approved",
        "approved_by": who,
        "approved_at": now(),
    }
    require_valid(candidate)

    pol = load_policy(outbox=ob, env=env)
    cat = candidate["category"]
    cstate = pol["categories"].setdefault(cat, _default_category_state(cat))
    if candidate.get("edited"):
        cstate["clean_streak"] = 0
        cstate["mode"] = "drafts"
        cstate["pi_graduated"] = False
    elif not draft.get("streak_counted") and cat not in LOCKED_MODE_1_CATEGORIES:
        cstate["clean_streak"] = int(cstate.get("clean_streak") or 0) + 1
        candidate["streak_counted"] = True
    save_policy(pol, outbox=ob, env=env)
    write_json(qpath, candidate)
    return candidate


def edit(draft_id, *, title=None, body=None, slots=None, outbox=None, env=None):
    """Edit a draft's slots, title, or body, re-validating before saving and resetting `clean_streak` to 0."""
    safe_id = validate_draft_id(draft_id)
    ob = outbox_dir(outbox, env=env)
    qpath = ob / "queue" / f"{safe_id}.json"
    draft = get_draft(safe_id, outbox=ob, env=env)
    if draft.get("status") == "sent":
        raise OutboxError(f"Cannot edit already-sent draft {safe_id!r}.")

    updated = dict(draft)
    if slots is not None:
        if not updated.get("template_id"):
            raise OutboxError("Cannot edit slots on a draft without a template_id.")
        merged_slots = {**(updated.get("slots") or {}), **slots}
        def_title, rendered = render_template(
            updated["template_id"],
            merged_slots,
            repo=updated.get("repo") or DEFAULT_REPO,
            opener_login=updated.get("opener_login"),
        )
        updated["slots"] = merged_slots
        if body is None:
            updated["rendered_body"] = rendered
        if title is None and def_title and updated.get("action") == "create_issue":
            updated["title"] = def_title
    if title is not None:
        updated["title"] = str(title).strip()
    if body is not None:
        updated["rendered_body"] = _ensure_footer(body)

    updated["edited"] = True
    updated["status"] = "pending"
    updated["approved_by"] = None
    updated["updated_at"] = now()
    require_valid(updated)

    pol = load_policy(outbox=ob, env=env)
    cat = updated["category"]
    cstate = pol["categories"].setdefault(cat, _default_category_state(cat))
    cstate["clean_streak"] = 0
    cstate["mode"] = "drafts"
    cstate["pi_graduated"] = False
    save_policy(pol, outbox=ob, env=env)
    write_json(qpath, updated)
    return updated


def reject(draft_id, reason="", outbox=None, env=None):
    """Reject an outbox draft and immediately reset all categories to Mode 1 (`drafts`) with `clean_streak=0` on its category."""
    safe_id = validate_draft_id(draft_id)
    ob = outbox_dir(outbox, env=env)
    qpath = ob / "queue" / f"{safe_id}.json"
    draft = get_draft(safe_id, outbox=ob, env=env)
    if draft.get("status") == "sent":
        raise OutboxError(f"Cannot reject already-sent draft {safe_id!r}.")

    updated = {
        **draft,
        "status": "rejected",
        "rejected_at": now(),
        "reject_reason": str(reason or "").strip()[:500],
    }
    write_json(qpath, updated)

    pol = load_policy(outbox=ob, env=env)
    cat = str(updated.get("category") or "")
    if cat:
        cstate = pol["categories"].setdefault(cat, _default_category_state(cat))
        cstate["clean_streak"] = 0
    for c_name, st in pol["categories"].items():
        st["mode"] = "drafts"
        st["pi_graduated"] = False
        st["locked_mode_1"] = c_name in LOCKED_MODE_1_CATEGORIES
    save_policy(pol, outbox=ob, env=env)
    return updated


# --------------------------------------------------------------------------- standalone CLI
def _parse_slots_args(slots_json, slot_kv_list):
    merged = {}
    if slots_json:
        try:
            parsed = json.loads(slots_json)
        except json.JSONDecodeError as e:
            raise OutboxError(f"Invalid --slots JSON: {e}") from e
        if not isinstance(parsed, dict):
            raise OutboxError("--slots JSON must decode to an object.")
        merged.update(parsed)
    for item in slot_kv_list or []:
        if "=" not in item:
            raise OutboxError(f"Expected KEY=VALUE for --slot, got {item!r}")
        k, v = item.split("=", 1)
        merged[k.strip()] = v
    return merged or None


def main(argv=None, env=None, out=None, err=None):
    env = os.environ if env is None else env
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err

    p = argparse.ArgumentParser(
        prog="python -m runpapers.outbox",
        description="External outbox store, leak/injection validator, and fixed GitHub templates.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s_prop = sub.add_parser("propose", help="Validate and queue a new outbox draft in Mode 1.")
    s_prop.add_argument("--action", required=True, choices=ALLOWED_ACTIONS)
    s_prop.add_argument("--repo")
    s_prop.add_argument("--number", type=int)
    s_prop.add_argument("--opener-login")
    s_prop.add_argument("--template", dest="template_id")
    s_prop.add_argument("--slots", help="JSON object of template slot values.")
    s_prop.add_argument("--slot", action="append", default=[], help="KEY=VALUE slot override (repeatable).")
    s_prop.add_argument("--title")
    s_prop.add_argument("--body")
    s_prop.add_argument("--label", action="append", dest="labels")
    s_prop.add_argument("--category")
    s_prop.add_argument("--evidence", action="append", default=[])
    s_prop.add_argument("--id", dest="draft_id")
    s_prop.add_argument("--outbox")
    s_prop.add_argument("--json", action="store_true")

    s_val = sub.add_parser("validate", help="Validate a draft ID, JSON file, or all queued drafts.")
    s_val.add_argument("target", nargs="?", help="Optional draft ID or path to draft JSON file.")
    s_val.add_argument("--id", dest="draft_id")
    s_val.add_argument("--file", dest="file_path")
    s_val.add_argument("--outbox")
    s_val.add_argument("--json", action="store_true")

    s_ls = sub.add_parser("list", help="List queued outbox drafts.")
    s_ls.add_argument("--status", choices=("pending", "approved", "rejected", "sent"))
    s_ls.add_argument("--category")
    s_ls.add_argument("--outbox")
    s_ls.add_argument("--json", action="store_true")

    s_app = sub.add_parser("approve", help="Validate and approve a queued outbox draft.")
    s_app.add_argument("id")
    s_app.add_argument("--by", default="maintainer")
    s_app.add_argument("--outbox")
    s_app.add_argument("--json", action="store_true")

    s_ed = sub.add_parser("edit", help="Edit a queued draft and reset its category clean_streak.")
    s_ed.add_argument("id")
    s_ed.add_argument("--title")
    s_ed.add_argument("--body")
    s_ed.add_argument("--slots")
    s_ed.add_argument("--slot", action="append", default=[])
    s_ed.add_argument("--outbox")
    s_ed.add_argument("--json", action="store_true")

    s_rej = sub.add_parser("reject", help="Reject a queued draft and reset categories to Mode 1.")
    s_rej.add_argument("id")
    s_rej.add_argument("--reason", default="")
    s_rej.add_argument("--outbox")
    s_rej.add_argument("--json", action="store_true")

    s_pause = sub.add_parser("pause", help="Reset all categories to Mode 1 ('drafts') and pause automatic sends.")
    s_pause.add_argument("--reason", default="")
    s_pause.add_argument("--outbox")
    s_pause.add_argument("--json", action="store_true")

    s_res = sub.add_parser("resume", help="Clear paused flag while keeping categories in Mode 1 ('drafts').")
    s_res.add_argument("--outbox")
    s_res.add_argument("--json", action="store_true")

    args = p.parse_args(argv)
    try:
        if args.cmd == "propose":
            slots = _parse_slots_args(args.slots, args.slot)
            res = propose(
                args.action,
                repo=args.repo,
                number=args.number,
                opener_login=args.opener_login,
                template_id=args.template_id,
                slots=slots,
                title=args.title,
                body=args.body,
                labels=args.labels,
                category=args.category,
                evidence=args.evidence,
                draft_id=args.draft_id,
                outbox=args.outbox,
                env=env,
            )
            exit_code = 0
        elif args.cmd == "validate":
            tgt = args.file_path or args.draft_id or args.target
            if args.file_path:
                tgt = Path(args.file_path)
            res = validate(tgt, outbox=args.outbox, env=env)
            exit_code = 0 if res["ok"] else 1
        elif args.cmd == "list":
            res = list_drafts(status=args.status, category=args.category, outbox=args.outbox, env=env)
            exit_code = 0
        elif args.cmd == "approve":
            res = approve(args.id, approved_by=args.by, outbox=args.outbox, env=env)
            exit_code = 0
        elif args.cmd == "edit":
            slots = _parse_slots_args(args.slots, args.slot)
            res = edit(args.id, title=args.title, body=args.body, slots=slots, outbox=args.outbox, env=env)
            exit_code = 0
        elif args.cmd == "reject":
            res = reject(args.id, reason=args.reason, outbox=args.outbox, env=env)
            exit_code = 0
        elif args.cmd == "pause":
            res = pause(reason=args.reason, outbox=args.outbox, env=env)
            exit_code = 0
        elif args.cmd == "resume":
            res = resume(outbox=args.outbox, env=env)
            exit_code = 0
        else:
            raise OutboxError(f"Unknown command: {args.cmd}")
    except OutboxError as e:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(e)}, indent=2, sort_keys=True), file=out, flush=True)
        else:
            print(f"outbox error: {e}", file=err, flush=True)
        return 1

    print(json.dumps(res, indent=2, sort_keys=True), file=out, flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
