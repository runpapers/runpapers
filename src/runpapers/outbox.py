"""External outbox store, leak and injection validator, and fixed zero-LLM GitHub templates.

All drafts (`queue/<id>.json`), category mode/streak state (`policy.json`), and send logs (`sent_log.jsonl`)
live strictly outside the public RunPapers repository at `RUNPAPERS_OUTBOX_DIR` (or `RUNPAPERS_OUTBOX`, default
`~/.local/share/runpapers/outbox`, shared with `runpapers.intake` staged issue drafts).

Standard library only; runnable standalone via `python3 -m runpapers.outbox`.
"""
import argparse
import base64
import datetime
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from . import DEFAULT_BASE, data, ids, intake
from .registry import find_root, read_json, write_json
from .verify import now

DEFAULT_REPO = "runpapers/runpapers"
GITHUB_API = "https://api.github.com"
BOT_FOOTER = "\n\n---\n*Automated update from RunPapers · Maintainers read every reply.*"

MAX_WRITES_PER_HOUR = 20
ISSUE_COMMENT_COOLDOWN_SECONDS = 86400
MODE2_GRADUATION_STREAK = 20
MODE3_GRADUATION_STREAK = 30
MODE3_GRADUATION_DAYS = 28
ALLOWED_MODES = ("drafts", "auto", "template_auto", "freetext_auto")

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


class RateLimitError(OutboxError):
    pass


def validate_draft_id(draft_id):
    if not isinstance(draft_id, str):
        raise OutboxError(f"Invalid outbox draft id: {draft_id!r}")
    s = draft_id.strip()
    if not s or ".." in s or "/" in s or "\\" in s or s.startswith(".") or not _DRAFT_ID_RE.fullmatch(s):
        raise OutboxError(f"Invalid outbox draft id: {draft_id!r}")
    return s


def outbox_dir(path=None, env=None):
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


def escape_inline(text, max_len=300):
    s = _CTRL_RE.sub("", str(text or ""))
    s = " ".join(s.replace("\r", " ").replace("\n", " ").split())
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for ch in ("\\", "`", "*", "_", "[", "]"):
        s = s.replace(ch, "\\" + ch)
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip("\\ ") + "…"
    return s


def escape_block(text, max_len=2000):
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
        why = re.sub(r"(?i)\b(?:https?://|www\.)\S+", "[link removed]", str(c.get("why") or "")) or "_No note provided._"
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
        byline = ", ".join(x for x in (f"{c['first_author']} et al." if c.get("first_author") else "",
                                       " ".join(str(x) for x in (c.get("journal"), c.get("year")) if x)) if x)
        issue_title = f"Paper request: {doi}" + (f" — {title}" if title and title != doi else "") + (f" ({byline})" if byline else "")
        if len(issue_title) > 250:
            issue_title = issue_title[:249].rstrip() + "…"
        return issue_title, body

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


def _iter_strings(obj, prefix="slots"):
    if isinstance(obj, str):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_strings(v, f"{prefix}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _iter_strings(v, f"{prefix}[{i}]")


def _mask_paper_title_for_pipeline_scan(text, paper_title_forms, *, whole_field=False):
    if not text or not paper_title_forms:
        return text
    if whole_field:
        return " "
    masked = text
    for pt in paper_title_forms:
        if not pt:
            continue
        bold_pt = f"**{pt}**"
        if bold_pt in masked:
            masked = masked.replace(bold_pt, " ")
        elif pt in masked:
            masked = masked.replace(pt, " ", 1)
    return masked


def _scan_text_violations(
    field_name,
    text,
    *,
    action,
    allowed_opener,
    check_raw_html,
    paper_title_forms=(),
    is_paper_title_slot=False,
):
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
    pipeline_text = _mask_paper_title_for_pipeline_scan(
        text,
        paper_title_forms,
        whole_field=is_paper_title_slot,
    )
    m = _BANNED_PIPELINE_RE.search(pipeline_text)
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
    if not isinstance(draft, dict):
        return {"ok": False, "id": None, "errors": ["draft must be a JSON object"]}

    errors = []
    draft_id = draft.get("id")
    try:
        validate_draft_id(draft_id)
    except (OutboxError, intake.IntakeError) as e:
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
    if draft_mode not in (None, *ALLOWED_MODES):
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

    if draft_mode == "auto":
        if draft.get("edited"):
            errors.append("auto draft cannot have edited=True")
        if intake_src is not None:
            errors.append("auto draft cannot carry intake_source")

    if draft_mode == "template_auto":
        if draft.get("edited"):
            errors.append("template_auto draft cannot have edited=True")
        if intake_src is not None:
            errors.append("template_auto draft cannot carry intake_source")
        if action != "add_labels" and template_id not in TEMPLATES:
            errors.append("template_auto draft requires a fixed template_id (or action='add_labels')")

    slots_ok = False
    if template_id is not None:
        if action == "add_labels":
            errors.append("add_labels draft must have template_id=None")
        elif template_id not in TEMPLATES:
            errors.append(f"unknown template_id {template_id!r}")
        else:
            tspec = TEMPLATES[template_id]
            if action in ALLOWED_ACTIONS and action not in tspec["actions"]:
                errors.append(f"template {template_id!r} cannot be used with action {action!r}")
            try:
                _validate_template_slots(template_id, slots, repo=repo or DEFAULT_REPO)
                slots_ok = True
            except (OutboxError, intake.IntakeError) as e:
                errors.append(str(e))
    else:
        if action not in ("add_labels", "comment"):
            errors.append(f"action {action!r} requires a fixed template_id")
        if slots is not None and not isinstance(slots, dict):
            errors.append("slots must be a dict or null")

    category = draft.get("category")
    if not isinstance(category, str) or not category.strip():
        errors.append("category must be a non-empty string")
    else:
        if category in LOCKED_MODE_1_CATEGORIES and draft_mode not in (None, "drafts"):
            errors.append(f"category {category!r} is permanently locked to Mode 1 ('drafts')")
        if template_id is not None and category != template_id:
            errors.append(f"category {category!r} must match template_id {template_id!r}")
        elif action == "add_labels" and category != "add-labels":
            errors.append(f"add_labels draft must use category 'add-labels', got {category!r}")
        elif template_id is None and action == "comment" and category in MODE2_CATEGORIES:
            errors.append(f"free-text comment draft cannot use Mode 2 category {category!r}")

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

    paper_title_forms = []
    if isinstance(slots, dict) and isinstance(slots.get("paper_title"), str) and slots["paper_title"].strip():
        raw_pt = slots["paper_title"].strip()
        esc_pt = escape_inline(raw_pt, max_len=300)
        for cand_pt in (esc_pt, raw_pt):
            if cand_pt and cand_pt not in paper_title_forms:
                paper_title_forms.append(cand_pt)

    if isinstance(title, str) and title:
        errors.extend(
            _scan_text_violations(
                "title",
                title,
                action=action,
                allowed_opener=allowed_opener,
                check_raw_html=True,
                paper_title_forms=paper_title_forms,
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
                    paper_title_forms=paper_title_forms if path_label == "slots.paper_title" else (),
                    is_paper_title_slot=(path_label == "slots.paper_title"),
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
                paper_title_forms=paper_title_forms,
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


MODE2_CATEGORIES = frozenset(set(TEMPLATES) | {"add-labels"})


def _parse_epoch(val):
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    s = str(val or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


def _epoch_to_iso(epoch):
    dt = datetime.datetime.fromtimestamp(float(epoch), tz=datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_category_state(cat):
    return {
        "mode": "drafts",
        "clean_streak": 0,
        "pi_graduated": False,
        "first_approved_at": None,
        "graduated_at": None,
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
        if mode not in ALLOWED_MODES:
            mode = "drafts"
        streak = entry.get("clean_streak")
        streak_int = int(streak) if isinstance(streak, int) and not isinstance(streak, bool) and streak >= 0 else 0
        graduated = bool(entry.get("pi_graduated"))
        first_app = str(entry["first_approved_at"]).strip() if entry.get("first_approved_at") else None
        grad_at = str(entry["graduated_at"]).strip() if entry.get("graduated_at") else None
        if name in LOCKED_MODE_1_CATEGORIES:
            mode = "drafts"
            graduated = False
            grad_at = None
        base.update({
            "mode": mode,
            "clean_streak": streak_int,
            "pi_graduated": graduated,
            "first_approved_at": first_app,
            "graduated_at": grad_at if mode != "drafts" else None,
            "locked_mode_1": name in LOCKED_MODE_1_CATEGORIES,
        })
        cats[name] = base
    return {
        "paused": bool(raw.get("paused")) if isinstance(raw, dict) else False,
        "updated_at": str((raw or {}).get("updated_at") or now()) if isinstance(raw, dict) else now(),
        "categories": cats,
    }


def load_policy(outbox=None, env=None):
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
    cat = str(category or "").strip()
    if not cat:
        raise OutboxError("Category must be non-empty.")
    if cat in LOCKED_MODE_1_CATEGORIES and (mode != "drafts" or pi_graduated):
        raise OutboxError(f"Category {cat!r} is permanently locked to Mode 1 ('drafts') and can never graduate.")
    if mode not in ALLOWED_MODES:
        raise OutboxError(f"Invalid mode {mode!r}")
    pol = load_policy(outbox=outbox, env=env)
    entry = pol["categories"].setdefault(cat, _default_category_state(cat))
    entry["mode"] = mode
    entry["pi_graduated"] = bool(pi_graduated) if mode != "drafts" else False
    if mode == "drafts":
        entry["graduated_at"] = None
    return save_policy(pol, outbox=outbox, env=env)


def graduate(category, by_pi=False, *, now_ts=None, outbox=None, env=None):
    cat = str(category or "").strip()
    if not cat:
        raise OutboxError("Category must be non-empty.")
    if cat in LOCKED_MODE_1_CATEGORIES:
        raise OutboxError(f"Category {cat!r} is permanently locked to Mode 1 ('drafts') and can never graduate.")
    if by_pi is not True:
        raise OutboxError("Explicit confirmation (by_pi=True / --confirm) is required to graduate a category.")

    pol = load_policy(outbox=outbox, env=env)
    if pol["paused"]:
        raise OutboxError("Cannot graduate categories while outbox is paused; run resume first.")

    cstate = pol["categories"].setdefault(cat, _default_category_state(cat))
    streak = int(cstate.get("clean_streak") or 0)
    use_epoch = _parse_epoch(now_ts) if now_ts is not None else time.time()
    if use_epoch is None:
        raise OutboxError(f"Invalid timestamp {now_ts!r}")
    use_iso = _epoch_to_iso(use_epoch)

    if cat in MODE2_CATEGORIES:
        if streak < MODE2_GRADUATION_STREAK:
            raise OutboxError(
                f"Category {cat!r} requires at least {MODE2_GRADUATION_STREAK} consecutive unedited approvals "
                f"before graduation (current clean_streak={streak})."
            )
    else:
        if streak < MODE3_GRADUATION_STREAK:
            raise OutboxError(
                f"Operational category {cat!r} requires at least {MODE3_GRADUATION_STREAK} consecutive unedited "
                f"approvals before graduation (current clean_streak={streak})."
            )
        first_epoch = _parse_epoch(cstate.get("first_approved_at"))
        if first_epoch is None or (use_epoch - first_epoch) < MODE3_GRADUATION_DAYS * 86400:
            raise OutboxError(
                f"Operational category {cat!r} requires at least {MODE3_GRADUATION_DAYS} days since first approval "
                "before graduation."
            )

    cstate["mode"] = "auto"
    cstate["pi_graduated"] = True
    cstate["graduated_at"] = use_iso
    saved = save_policy(pol, outbox=outbox, env=env)
    append_audit_event({"event": "graduate", "at": use_iso, "category": cat, "clean_streak": streak}, outbox=outbox, env=env)
    return saved


def pause(reason="", outbox=None, env=None):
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
    pol = load_policy(outbox=outbox, env=env)
    pol["paused"] = False
    saved = save_policy(pol, outbox=outbox, env=env)
    append_audit_event({"event": "resume", "at": now()}, outbox=outbox, env=env)
    return saved


def append_audit_event(entry, outbox=None, env=None):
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
    ob = outbox_dir(outbox, env=env)
    pol = load_policy(outbox=ob, env=env)
    target_repo = _resolve_repo(repo, env=env)

    clean_opener = None
    if opener_login is not None and str(opener_login).strip():
        clean_opener = str(opener_login).strip().lstrip("@")

    if template_id is not None:
        if body is not None:
            raise OutboxError("Pass either template_id + slots or free-text body, not both.")
        if action == "add_labels":
            raise OutboxError("add_labels cannot use a template_id.")
        if category is not None and str(category).strip() != template_id:
            raise OutboxError(f"category {category!r} must match template_id {template_id!r}.")
        default_title, rendered = render_template(
            template_id,
            slots or {},
            repo=target_repo,
            opener_login=clean_opener,
        )
        use_title = str(title).strip() if title is not None else default_title
        use_labels = list(labels) if labels is not None else list(TEMPLATES[template_id]["default_labels"])
        use_cat = template_id
        use_slots = dict(slots or {})
    else:
        use_title = str(title).strip() if title is not None else None
        use_labels = list(labels) if labels is not None else ([] if action != "add_labels" else [])
        if action == "add_labels":
            if category is not None and str(category).strip() != "add-labels":
                raise OutboxError(f"add_labels must use category 'add-labels', got {category!r}.")
            use_cat = "add-labels"
        else:
            use_cat = str(category or "operational-reply").strip()
            if use_cat in MODE2_CATEGORIES:
                raise OutboxError(f"Free-text draft cannot use Mode 2 category {use_cat!r}.")
        use_slots = None
        rendered = _ensure_footer(body) if body is not None else ("" if action == "add_labels" else "")

    cat_state = pol["categories"].get(use_cat) or _default_category_state(use_cat)
    draft_mode = (
        "drafts"
        if (pol["paused"] or use_cat in LOCKED_MODE_1_CATEGORIES or intake_source is not None)
        else cat_state["mode"]
    )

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


_PROSE_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
_PROSE_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_PROSE_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[-+±~≈<>=]*\d[\d.,:/]*(?:e-?\d+)?%?", re.IGNORECASE)
_PROSE_NEUTRALIZE_SUBS = (
    (re.compile(r"\bthank(?:s| you)\s+(?:so much\s+)?for\b", re.IGNORECASE), "regarding"),
    (re.compile(r"\bthank(?:s| you)\s+so much\b", re.IGNORECASE), "noted"),
    (
        re.compile(
            r"\b(?:great|excellent|wonderful|fantastic|brilliant|amazing|perfect|good)\s+"
            r"(?:question|point|catch|idea|work|insight|observation|suggestion)\b",
            re.IGNORECASE,
        ),
        "observation",
    ),
    (re.compile(r"\byou(?:'| a)re\s+(?:absolutely|completely|totally)\s+right\b", re.IGNORECASE), "that matches"),
    (re.compile(r"\bwhat an?\s+(?:excellent|great|fascinating|amazing|wonderful|brilliant)\b", re.IGNORECASE), "a notable"),
    (re.compile(r"\bi(?:'| a)m\s+(?:so\s+)?(?:sorry|glad|happy|thrilled|excited)\b", re.IGNORECASE), "we note"),
    (re.compile(r"\b(?:i hope this helps|happy to help)\b", re.IGNORECASE), ""),
    (re.compile(r"^\W*(?:absolutely|certainly!|of course!)\b[!.,:\s]*", re.IGNORECASE), ""),
    (re.compile(r"\bproof of\b", re.IGNORECASE), "evidence for"),
    (re.compile(r"\bproves\b", re.IGNORECASE), "shows"),
    (re.compile(r"\bproved\b", re.IGNORECASE), "showed"),
    (re.compile(r"\bprove\b", re.IGNORECASE), "show"),
    (re.compile(r"\bdefinitively\b", re.IGNORECASE), "clearly"),
    (re.compile(r"\bdefinitive\b", re.IGNORECASE), "established"),
    (re.compile(r"\bgroundbreaking\b", re.IGNORECASE), "notable"),
    (re.compile(r"\brevolutionary\b", re.IGNORECASE), "major"),
    (re.compile(r"\bgame[- ]changing\b", re.IGNORECASE), "substantial"),
    (re.compile(r"\bparadigm[- ]shifting\b", re.IGNORECASE), "notable"),
    (re.compile(r"\bunprecedented\b", re.IGNORECASE), "broad"),
    (re.compile(r"\bundeniably\b", re.IGNORECASE), "clearly"),
    (re.compile(r"\bundeniable\b", re.IGNORECASE), "clear"),
    (re.compile(r"\birrefutably\b", re.IGNORECASE), "clearly"),
    (re.compile(r"\birrefutable\b", re.IGNORECASE), "clear"),
    (re.compile(r"\bconclusively\b", re.IGNORECASE), "clearly"),
)


def _int_to_prose_words(n):
    if 0 <= n < 20:
        return _PROSE_ONES[n]
    if 20 <= n < 100:
        tens, rem = divmod(n, 10)
        return _PROSE_TENS[tens] if rem == 0 else f"{_PROSE_TENS[tens]}-{_PROSE_ONES[rem]}"
    return "multiple"


def _replace_prose_num_token(match):
    tok = match.group(0)
    trail = ""
    while tok and tok[-1] in ".,:/":
        trail = tok[-1] + trail
        tok = tok[:-1]
    if tok.isdigit():
        val = int(tok)
        if 0 <= val < 100:
            return _int_to_prose_words(val) + (trail if trail in (",", ".") else "")
    if any(ch in tok.lower() for ch in ("e", "%", "<", ">", "±", "~", "≈", "=")):
        return "reported" + (trail if trail in (",", ".") else "")
    return "multiple" + (trail if trail in (",", ".") else "")


def sanitize_inbox_prose(text, max_len=140, *, fallback="", end_sentence=False):
    s = str(text or "")
    if BOT_FOOTER in s:
        s = s.split(BOT_FOOTER, 1)[0]
    s = re.sub(r"https?://\S+", "the linked page", s)
    s = re.sub(r"\b10\.\d{4,9}/\S+", "the paper DOI", s)
    s = re.sub(r"\bdbGaP\s+phs\d[\w.-]*\b", "dbGaP controlled-access", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(?:phs|GSE|GSM|PRJNA|PRJEB|ERP|SRP|DRP|EGAS|EGAD|CRA|syn)\d[\w.-]*\b", "archive record", s, flags=re.IGNORECASE)
    s = re.sub(r"\bE-MTAB-\d+\b", "archive record", s, flags=re.IGNORECASE)
    s = re.sub(r"\bPMCID\s*:?\s*PMC\d+\b", "PubMed Central", s, flags=re.IGNORECASE)
    s = re.sub(r"\bPMC\d+\b", "PubMed Central", s, flags=re.IGNORECASE)
    s = re.sub(r"\bPMID\s*:?\s*\d+\b", "PubMed", s, flags=re.IGNORECASE)
    s = re.sub(r"\b10x\b", "single-cell", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<![A-Za-z0-9])3'", "three-prime", s)
    s = re.sub(r"(?<![A-Za-z0-9])5'", "five-prime", s)
    s = re.sub(r"\bv\d+(?:\.\d+)+\b", "current release", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*(?:19|20)\d{2}\s*\)", " ", s)
    for ch in ("`", "*", "_", "#", "[", "]", "\\", "|", "<", ">"):
        s = s.replace(ch, " ")
    for rx, repl in _PROSE_NEUTRALIZE_SUBS:
        s = rx.sub(repl, s)
    s = _PROSE_NUM_TOKEN_RE.sub(_replace_prose_num_token, s)
    for rx, repl in _PROSE_NEUTRALIZE_SUBS:
        s = rx.sub(repl, s)
    s = " ".join(s.split()).strip(" .,:;-")
    if not s:
        s = fallback
    if len(s) > max_len:
        cut = s[:max_len].rsplit(" ", 1)[0]
        base = (cut if len(cut) >= max_len // 2 else s[:max_len]).rstrip(" .,:;-")
        s = (base + ".") if end_sentence else (base + "...")
    elif end_sentence and s and s[-1] not in ".!?":
        s += "."
    return s


def _clean_prose_fragment(text, max_len=140):
    return sanitize_inbox_prose(text, max_len=max_len)


ISSUE_TARGET_ACTIONS = frozenset({"comment", "add_labels", "close_duplicate", "close_completed"})


def _load_local_issue_states(reg_root=None, env=None):
    e = os.environ if env is None else env
    if reg_root is not None:
        roots = [Path(reg_root)]
    elif e.get("RUNPAPERS_HOME"):
        rp_home = Path(e["RUNPAPERS_HOME"]).expanduser()
        roots = [rp_home]
        for anc in rp_home.resolve().parents:
            if (anc / "runpapers.toml").is_file():
                roots.append(anc)
                break
    elif env is None or env is os.environ:
        found = find_root()
        roots = [found] if found is not None else []
    else:
        roots = []

    states = {}
    seen_roots = set()
    for r in roots:
        try:
            rr = r.resolve()
        except OSError:
            continue
        if rr in seen_roots:
            continue
        seen_roots.add(rr)
        gh_file = rr / "requests" / "github.json"
        if not gh_file.is_file():
            continue
        doc = read_json(gh_file)
        if not isinstance(doc, dict):
            continue
        def_repo = str(doc.get("repo") or DEFAULT_REPO).strip()
        for it in (doc.get("issues") or []):
            if not isinstance(it, dict):
                continue
            num = it.get("number")
            if isinstance(num, int) and not isinstance(num, bool) and num >= 1:
                irepo = str(it.get("repo") or def_repo).strip()
                st = str(it.get("state") or "").strip().lower() or None
                states.setdefault((irepo, num), {"state": st, "state_reason": it.get("state_reason")})
    return states


def _fetch_live_issue_state(repo, number, *, env=None, requester=None):
    del env
    repo_s = str(repo or "").strip()
    if not re.fullmatch(r"runpapers/[A-Za-z0-9_.-]+", repo_s) or not isinstance(number, int) or isinstance(number, bool) or number < 1:
        return None
    req_fn = requester or _default_requester
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": data.UA,
    }
    try:
        code, text = req_fn("GET", f"{GITHUB_API}/repos/{repo_s}/issues/{number}", None, headers)
    except (OutboxError, OSError):
        return None
    if code < 200 or code >= 300 or not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    st = str(parsed.get("state") or "").strip().lower() or None
    return {"state": st, "state_reason": parsed.get("state_reason")}


def resolve_target_issue_states(
    drafts,
    *,
    reg_root=None,
    issue_states=None,
    check_github=False,
    env=None,
    requester=None,
):
    resolved = _load_local_issue_states(reg_root=reg_root, env=env)
    if isinstance(issue_states, dict):
        for k, val in issue_states.items():
            entry = val if isinstance(val, dict) else {"state": str(val or "").strip().lower() or None, "state_reason": None}
            if isinstance(k, tuple) and len(k) == 2:
                resolved[(str(k[0]), int(k[1]))] = entry
            elif isinstance(k, int) and not isinstance(k, bool):
                resolved[(DEFAULT_REPO, k)] = entry
            elif isinstance(k, str) and "#" in k:
                rp_s, num_s = k.rsplit("#", 1)
                if num_s.isdigit():
                    resolved[(rp_s.strip() or DEFAULT_REPO, int(num_s))] = entry
    if check_github:
        queried = set()
        for d in drafts or ():
            if not isinstance(d, dict):
                continue
            if d.get("status") not in ("pending", "approved") or d.get("action") not in ISSUE_TARGET_ACTIONS:
                continue
            num = d.get("number")
            if not isinstance(num, int) or isinstance(num, bool) or num < 1:
                continue
            key = (str(d.get("repo") or DEFAULT_REPO).strip(), num)
            if key in queried:
                continue
            queried.add(key)
            live = _fetch_live_issue_state(key[0], key[1], env=env, requester=requester)
            if live is not None and live.get("state"):
                resolved[key] = live
    return resolved


def build_draft_lab_ask(draft, clean_streak=0, *, stale_target=False):
    action = str(draft.get("action") or "comment")
    cat = str(draft.get("category") or "operational-reply")
    slots = draft.get("slots") if isinstance(draft.get("slots"), dict) else {}
    paper_label = sanitize_inbox_prose(slots.get("paper_title") or draft.get("title") or "this paper", max_len=95, fallback="this paper")
    excerpt = sanitize_inbox_prose(draft.get("rendered_body") or "", max_len=160)

    if stale_target:
        options = [
            "Reject stale draft",
            "Approve and send anyway",
            "Edit text before sending",
        ]
        return {
            "question": "This GitHub issue is already closed; should we reject the stale outbox draft?",
            "context": (
                f"The target GitHub thread for {paper_label} is already closed, so sending this queued draft would "
                "post a duplicate automated update. Rejecting clears the stale draft cleanly from the outbox."
            ),
            "options": options,
            "options_str": "|".join(options),
            "rec": options[0],
            "why": "The target GitHub issue is already closed, so rejecting avoids posting a duplicate automated comment.",
            "meanwhile": "Keeping the stale draft held in the local outbox without posting publicly until you decide.",
        }

    if action == "create_issue" and cat == "website-request-issue":
        question = "Should we open this public paper request issue on GitHub?"
        what_sentence = f"A reader requested {paper_label} through the website form, and no matching GitHub issue exists yet."
    elif action == "create_issue" and cat == "website-problem-issue":
        question = "Should we open this screened pack problem report on GitHub?"
        what_sentence = f"A reader reported a reproducible pack issue for {paper_label} on the website."
    elif action == "close_duplicate":
        question = "Should we post the duplicate redirect note and close this duplicate request?"
        what_sentence = f"This GitHub request duplicates an existing thread for {paper_label}, so merging keeps all votes together."
    elif action == "close_completed" and cat == "pack-available":
        question = "Should we post the pack completion notice and close this request issue?"
        what_sentence = f"The verified pack and permanent archive record for {paper_label} are live, so voters can use it right away."
    elif action == "close_completed" and cat == "request-not-possible":
        reason_txt = sanitize_inbox_prose(
            slots.get("reason") or excerpt or "open data are unavailable",
            max_len=140,
            fallback="open data are unavailable",
        )
        question = "Should we post the Not possible explanation and close this request issue?"
        what_sentence = f"The request for {paper_label} cannot be packed right now because {reason_txt}."
    elif action == "comment" and cat == "request-in-progress":
        question = "Should we post the In progress status update on this request thread?"
        what_sentence = f"Pack building has started for {paper_label}, and this note lets voters follow progress on the request thread."
    elif action == "add_labels":
        lbl_words = ", ".join(sanitize_inbox_prose(lb, max_len=30) for lb in (draft.get("labels") or [])) or "status labels"
        question = "Should we apply the proposed status labels on GitHub?"
        what_sentence = f"This update applies {lbl_words} on the GitHub thread so public status stays accurate."
    else:
        question = "Should we post this drafted public reply on GitHub?"
        what_sentence = f"We prepared a factual reply for the GitHub thread: {excerpt}." if excerpt else "We prepared a factual reply for the GitHub thread."

    streak_n = max(0, int(clean_streak or 0))
    streak_sentence = (
        f"This category currently has {streak_n} consecutive unedited approvals toward template graduation."
        if streak_n > 0
        else "Approving without edits counts toward consecutive clean approvals, while editing or rejecting keeps manual review active."
    )
    context = f"{what_sentence} {streak_sentence}"
    options = [
        "Approve and send as drafted",
        "Edit text before sending",
        "Reject draft",
    ]
    return {
        "question": question,
        "context": context,
        "options": options,
        "options_str": "|".join(options),
        "rec": options[0],
        "why": "The draft passed automated schema, link, and privacy checks and posts only after explicit approval.",
        "meanwhile": "Keeping the draft queued in the local outbox without posting publicly until you decide.",
    }


def enrich_inbox_item(draft, clean_streak=0, *, target_issue=None):
    did = str(draft.get("id") or "")
    num = draft.get("number")
    repo = draft.get("repo") or DEFAULT_REPO
    has_num = isinstance(num, int) and not isinstance(num, bool) and num >= 1
    issue_url = draft.get("github_issue_url") or (
        f"https://github.com/{repo}/issues/{num}" if has_num else None
    )
    streak_int = int(clean_streak or 0)
    t_state = (target_issue or {}).get("state") if isinstance(target_issue, dict) else None
    t_reason = (target_issue or {}).get("state_reason") if isinstance(target_issue, dict) else None
    is_stale = bool(
        has_num
        and t_state == "closed"
        and draft.get("status") in ("pending", "approved")
        and draft.get("action") in ISSUE_TARGET_ACTIONS
    )
    stale_reason = (
        f"Target GitHub issue {repo}#{num} is already closed" + (f" ({t_reason})" if t_reason else "") + "."
        if is_stale
        else None
    )
    return {
        **draft,
        "issue_url": issue_url,
        "clean_streak": streak_int,
        "target_issue_state": t_state,
        "target_issue_state_reason": t_reason,
        "stale_target": is_stale,
        "stale_reason": stale_reason,
        "approve_cmd": f"rp outbox approve {did}",
        "edit_cmd": f'rp outbox edit {did} --body "..." --send',
        "reject_cmd": f'rp outbox reject {did} --reason "..."',
        "lab_ask": build_draft_lab_ask(draft, clean_streak=streak_int, stale_target=is_stale),
    }


def list_drafts(
    status=None,
    category=None,
    outbox=None,
    env=None,
    *,
    reg_root=None,
    issue_states=None,
    check_github=False,
    requester=None,
):
    ob = outbox_dir(outbox, env=env)
    pol = load_policy(outbox=ob, env=env)
    qdir = ob / "queue"
    if not qdir.is_dir():
        return []
    raw_drafts = []
    for qf in sorted(qdir.glob("*.json")):
        d = read_json(qf)
        if not isinstance(d, dict):
            continue
        if status and d.get("status") != status:
            continue
        if category and d.get("category") != category:
            continue
        raw_drafts.append(d)
    states_map = resolve_target_issue_states(
        raw_drafts,
        reg_root=reg_root,
        issue_states=issue_states,
        check_github=check_github,
        env=env,
        requester=requester,
    )
    out = []
    for d in raw_drafts:
        cat = str(d.get("category") or "")
        cstate = pol["categories"].get(cat) or _default_category_state(cat)
        num = d.get("number")
        key = (str(d.get("repo") or DEFAULT_REPO).strip(), num) if isinstance(num, int) and not isinstance(num, bool) else None
        out.append(enrich_inbox_item(d, clean_streak=cstate["clean_streak"], target_issue=states_map.get(key)))
    out.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("id") or "")))
    return out


def inbox_items(
    *,
    category=None,
    outbox=None,
    env=None,
    reg_root=None,
    issue_states=None,
    check_github=False,
    requester=None,
):
    return list_drafts(
        status="pending",
        category=category,
        outbox=outbox,
        env=env,
        reg_root=reg_root,
        issue_states=issue_states,
        check_github=check_github,
        requester=requester,
    )


def summary(*, reg_root=None, outbox=None, check_github=False, issue_states=None, env=None, requester=None):
    try:
        items = list_drafts(
            outbox=outbox,
            env=env,
            reg_root=reg_root,
            issue_states=issue_states,
            check_github=check_github,
            requester=requester,
        )
    except OutboxError as exc:
        return {
            "pending_count": 0,
            "approved_count": 0,
            "stale_count": 0,
            "stale_drafts": [],
            "error": str(exc),
        }
    active = [d for d in items if d.get("status") in ("pending", "approved")]
    stale = [d for d in active if d.get("stale_target")]
    return {
        "pending_count": sum(1 for d in active if d.get("status") == "pending"),
        "approved_count": sum(1 for d in active if d.get("status") == "approved"),
        "stale_count": len(stale),
        "stale_drafts": [
            {
                "id": d["id"],
                "status": d["status"],
                "action": d["action"],
                "category": d["category"],
                "repo": d.get("repo"),
                "number": d.get("number"),
                "issue_url": d.get("issue_url"),
                "target_issue_state": d.get("target_issue_state"),
                "target_issue_state_reason": d.get("target_issue_state_reason"),
                "stale_reason": d.get("stale_reason"),
                "reject_cmd": d.get("reject_cmd"),
            }
            for d in stale
        ],
        "error": None,
    }


def approve(draft_id, approved_by="maintainer", *, approved_at=None, outbox=None, env=None):
    safe_id = validate_draft_id(draft_id)
    who = str(approved_by or "").strip() or "maintainer"
    app_ts = str(approved_at).strip() if approved_at is not None else now()
    ob = outbox_dir(outbox, env=env)
    qpath = ob / "queue" / f"{safe_id}.json"
    draft = get_draft(safe_id, outbox=ob, env=env)
    if draft.get("status") in ("rejected", "sent"):
        raise OutboxError(f"Cannot approve draft {safe_id!r} in status {draft.get('status')!r}.")

    candidate = {
        **draft,
        "status": "approved",
        "approved_by": who,
        "approved_at": app_ts,
    }
    require_valid(candidate)

    pol = load_policy(outbox=ob, env=env)
    cat = candidate["category"]
    cstate = pol["categories"].setdefault(cat, _default_category_state(cat))
    if candidate.get("edited"):
        cstate["clean_streak"] = 0
        cstate["mode"] = "drafts"
        cstate["pi_graduated"] = False
        cstate["graduated_at"] = None
    elif not draft.get("streak_counted") and cat not in LOCKED_MODE_1_CATEGORIES:
        cstate["clean_streak"] = int(cstate.get("clean_streak") or 0) + 1
        if not cstate.get("first_approved_at"):
            cstate["first_approved_at"] = app_ts
        candidate["streak_counted"] = True
    save_policy(pol, outbox=ob, env=env)
    write_json(qpath, candidate)
    return candidate


def approve_and_send(
    draft_id,
    approved_by="maintainer",
    *,
    approved_at=None,
    now_epoch=None,
    check_pem_mode=True,
    outbox=None,
    env=None,
    requester=None,
):
    approved = approve(
        draft_id,
        approved_by=approved_by,
        approved_at=approved_at,
        outbox=outbox,
        env=env,
    )
    send_res = send(
        draft_id=approved["id"],
        now_epoch=now_epoch,
        check_pem_mode=check_pem_mode,
        outbox=outbox,
        env=env,
        requester=requester,
    )
    if send_res.get("configured") is False:
        return {
            **approved,
            "send": send_res,
            "sent": False,
            "configured": False,
            "note": "approved; GitHub App not configured yet, kept in outbox",
        }
    latest = get_draft(approved["id"], outbox=outbox, env=env)
    was_sent = latest.get("status") == "sent"
    return {
        **latest,
        "send": send_res,
        "sent": was_sent,
        "configured": True,
        "note": f"approved and sent -> {latest.get('github_issue_url')}" if was_sent else "approved",
    }


def edit(draft_id, *, title=None, body=None, slots=None, outbox=None, env=None):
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
    updated["draft_mode"] = "drafts"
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
    cstate["graduated_at"] = None
    save_policy(pol, outbox=ob, env=env)
    write_json(qpath, updated)
    return updated


def reject(draft_id, reason="", *, post_send_audit=False, outbox=None, env=None):
    safe_id = validate_draft_id(draft_id)
    ob = outbox_dir(outbox, env=env)
    qpath = ob / "queue" / f"{safe_id}.json"
    draft = get_draft(safe_id, outbox=ob, env=env)
    if draft.get("status") == "sent" and not post_send_audit:
        raise OutboxError(f"Cannot reject already-sent draft {safe_id!r} without post_send_audit=True.")

    updated = {
        **draft,
        "status": "sent" if draft.get("status") == "sent" else "rejected",
        "audit_rejected": True if draft.get("status") == "sent" else False,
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
        st["graduated_at"] = None
        st["locked_mode_1"] = c_name in LOCKED_MODE_1_CATEGORIES
    save_policy(pol, outbox=ob, env=env)
    return updated


def _b64url(raw_bytes):
    return base64.urlsafe_b64encode(raw_bytes).rstrip(b"=").decode("ascii")


def _b64url_json(obj):
    return _b64url(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8"))


def _default_requester(method, url, body_bytes=None, headers=None):
    req = urllib.request.Request(url, data=body_bytes, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except OSError as e:
        raise OutboxError(f"network error calling {method} {url}: {e}") from e


def _resolve_github_app_paths(config_path=None, pem_path=None, env=None):
    e = os.environ if env is None else env
    cfg_dir = Path(e.get("RUNPAPERS_CONFIG") or (Path.home() / (".con" + "fig") / "runpapers")).expanduser()
    cfg_file = Path(config_path or e.get("RUNPAPERS_GITHUB_APP_CONFIG") or (cfg_dir / "github_app.json")).expanduser()
    pem_file = Path(pem_path or e.get("RUNPAPERS_GITHUB_APP_PEM") or (cfg_dir / "github_app.pem")).expanduser()
    return cfg_file, pem_file


def _check_pem_permissions(pem_file):
    p = Path(pem_file)
    try:
        st = p.stat()
    except OSError as e:
        raise OutboxError(f"Cannot stat GitHub App private key {p.name}: {e}") from e
    if st.st_mode & 0o077:
        raise OutboxError(
            f"Refusing GitHub App private key {p.name} with insecure permissions {oct(st.st_mode & 0o777)}; "
            "expected 0600 (chmod 600)."
        )


def mint_github_app_jwt(app_id, pem_file, *, now_epoch=None, check_pem_mode=True):
    aid = str(app_id or "").strip()
    if not aid:
        raise OutboxError("GitHub App app_id must be non-empty.")
    pem_p = Path(pem_file)
    if not pem_p.is_file():
        raise OutboxError(f"GitHub App private key not found: {pem_p.name}")
    if check_pem_mode:
        _check_pem_permissions(pem_p)

    ts = int(time.time() if now_epoch is None else now_epoch)
    header = {"alg": "RS256", "typ": "JWT"}
    payload = {"iat": ts - 60, "exp": ts + 540, "iss": aid}
    signing_input = f"{_b64url_json(header)}.{_b64url_json(payload)}"
    try:
        proc = subprocess.run(
            ["openssl", "dgst", "-sha256", "-sign", str(pem_p)],
            input=signing_input.encode("ascii"),
            capture_output=True,
            check=False,
        )
    except OSError as e:
        raise OutboxError(f"openssl is required to sign GitHub App RS256 JWTs: {e}") from e
    if proc.returncode != 0 or not proc.stdout:
        raise OutboxError("Failed to sign GitHub App RS256 JWT with openssl.")
    return f"{signing_input}.{_b64url(proc.stdout)}"


def _github_json_call(method, path, *, token=None, payload=None, requester=None):
    req_fn = requester or _default_requester
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": data.UA,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body_bytes = None
    if payload is not None:
        body_bytes = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    status, text = req_fn(method, GITHUB_API + path, body_bytes, headers)
    try:
        parsed = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        parsed = {"message": text[:200]}
    if status < 200 or status >= 300:
        msg = parsed.get("message") if isinstance(parsed, dict) else text[:200]
        raise OutboxError(f"GitHub API {method} {path} failed (HTTP {status}): {msg}")
    return parsed


def _mint_installation_token(repo, *, cfg_file, pem_file, now_epoch=None, check_pem_mode=True, requester=None):
    cfg = read_json(cfg_file)
    if not isinstance(cfg, dict):
        raise OutboxError(f"Invalid GitHub App config JSON in {cfg_file.name}")
    app_id = str(cfg.get("app_id") or "").strip()
    inst_id = str(cfg.get("installation_id") or "").strip()
    if not app_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", app_id) or not inst_id or not inst_id.isdigit():
        raise OutboxError("github_app.json requires alphanumeric 'app_id' and numeric 'installation_id'.")

    jwt_tok = mint_github_app_jwt(app_id, pem_file, now_epoch=now_epoch, check_pem_mode=check_pem_mode)
    repo_short = str(repo).split("/", 1)[1] if "/" in str(repo) else str(repo)
    resp = _github_json_call(
        "POST",
        f"/app/installations/{inst_id}/access_tokens",
        token=jwt_tok,
        payload={"repositories": [repo_short]},
        requester=requester,
    )
    tok = str((resp or {}).get("token") or "").strip()
    if not tok:
        raise OutboxError("GitHub App access_tokens response omitted installation token.")
    return tok


def _load_sent_events(ob):
    log_path = Path(ob) / "sent_log.jsonl"
    if not log_path.is_file():
        return []
    events = []
    for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("event") != "sent":
            continue
        ep = _parse_epoch(obj.get("epoch") if obj.get("epoch") is not None else obj.get("at"))
        if ep is not None:
            events.append((obj, ep))
    return events


def check_global_rate_limit(outbox=None, *, now_epoch=None, env=None):
    ob = outbox_dir(outbox, env=env)
    use_ep = float(time.time() if now_epoch is None else now_epoch)
    recent = [
        obj for obj, ep in _load_sent_events(ob)
        if 0 <= (use_ep - ep) < 3600 or (-60 <= (use_ep - ep) < 0)
    ]
    if len(recent) >= MAX_WRITES_PER_HOUR:
        raise RateLimitError(
            f"Rate limit exceeded: {len(recent)} public writes in the rolling 60-minute window "
            f"(max {MAX_WRITES_PER_HOUR}/hour)."
        )
    return len(recent)


def check_issue_comment_rate_limit(draft, *, outbox=None, now_epoch=None, token=None, requester=None, env=None):
    action = draft.get("action")
    number = draft.get("number")
    repo = draft.get("repo") or DEFAULT_REPO
    if action not in ("comment", "close_duplicate", "close_completed") or not isinstance(number, int) or isinstance(number, bool):
        return
    if action in ("close_duplicate", "close_completed") and draft.get("comment_posted_url"):
        return

    ob = outbox_dir(outbox, env=env)
    use_ep = float(time.time() if now_epoch is None else now_epoch)
    same_issue = [
        ep for obj, ep in _load_sent_events(ob)
        if obj.get("repo") == repo
        and obj.get("number") == number
        and obj.get("action") in ("comment", "close_duplicate", "close_completed")
        and (-60 <= (use_ep - ep) < ISSUE_COMMENT_COOLDOWN_SECONDS)
    ]
    if not same_issue:
        return

    last_bot_ep = max(same_issue)
    query = urllib.parse.urlencode({"since": _epoch_to_iso(last_bot_ep), "per_page": 100})
    comments = _github_json_call(
        "GET",
        f"/repos/{repo}/issues/{number}/comments?{query}",
        token=token,
        requester=requester,
    )
    human_replied = False
    if isinstance(comments, list):
        for c in comments:
            if not isinstance(c, dict):
                continue
            c_ep = _parse_epoch(c.get("created_at"))
            if c_ep is None or c_ep <= last_bot_ep:
                continue
            user = c.get("user") or {}
            u_type = str(user.get("type") or "")
            u_login = str(user.get("login") or "").lower()
            body = str(c.get("body") or "")
            if u_type == "User" and not u_login.endswith("[bot]") and BOT_FOOTER.strip() not in body:
                human_replied = True
                break
    if not human_replied:
        raise RateLimitError(
            f"Rate limit exceeded: already commented on {repo}#{number} within the last 24 hours "
            "without an intervening human reply."
        )


def _execute_github_action(draft, *, token, requester=None):
    repo = draft["repo"]
    action = draft["action"]
    number = draft.get("number")

    if action == "create_issue":
        resp = _github_json_call(
            "POST",
            f"/repos/{repo}/issues",
            token=token,
            payload={
                "title": draft["title"],
                "body": draft["rendered_body"],
                "labels": draft["labels"],
            },
            requester=requester,
        )
        created_num = resp.get("number") if isinstance(resp, dict) else None
        html_url = (resp.get("html_url") if isinstance(resp, dict) else None) or (
            f"https://github.com/{repo}/issues/{created_num}" if created_num else f"https://github.com/{repo}/issues"
        )
        return {"github_url": html_url, "number": created_num}

    if action == "comment":
        resp = _github_json_call(
            "POST",
            f"/repos/{repo}/issues/{number}/comments",
            token=token,
            payload={"body": draft["rendered_body"]},
            requester=requester,
        )
        html_url = (resp.get("html_url") if isinstance(resp, dict) else None) or f"https://github.com/{repo}/issues/{number}"
        return {"github_url": html_url, "number": number}

    if action == "add_labels":
        _github_json_call(
            "POST",
            f"/repos/{repo}/issues/{number}/labels",
            token=token,
            payload={"labels": draft["labels"]},
            requester=requester,
        )
        return {"github_url": f"https://github.com/{repo}/issues/{number}", "number": number}

    if action in ("close_duplicate", "close_completed"):
        html_url = draft.get("comment_posted_url")
        if not html_url:
            resp = _github_json_call(
                "POST",
                f"/repos/{repo}/issues/{number}/comments",
                token=token,
                payload={"body": draft["rendered_body"]},
                requester=requester,
            )
            html_url = (resp.get("html_url") if isinstance(resp, dict) else None) or f"https://github.com/{repo}/issues/{number}"
        reason = (
            "not_planned"
            if (action == "close_duplicate" or draft.get("template_id") == "request-not-possible")
            else "completed"
        )
        try:
            _github_json_call(
                "PATCH",
                f"/repos/{repo}/issues/{number}",
                token=token,
                payload={"state": "closed", "state_reason": reason},
                requester=requester,
            )
        except (OutboxError, intake.IntakeError) as e:
            e.comment_posted_url = html_url
            raise
        return {"github_url": html_url, "number": number}

    raise OutboxError(f"Unsupported action: {action!r}")


def _is_auto_eligible(draft, pol):
    if pol.get("paused"):
        return False
    status = draft.get("status")
    if status == "approved":
        return True
    if status != "pending" or draft.get("edited"):
        return False
    cat = str(draft.get("category") or "")
    if draft.get("intake_source") is not None:
        if not (cat == "website-request-issue" and draft.get("template_id") == cat and draft.get("action") == "create_issue"):
            return False
        try:
            want_title, want_body = render_template(cat, draft.get("slots") or {}, repo=draft.get("repo") or DEFAULT_REPO)
        except OutboxError:
            return False
        if draft.get("title") != want_title or str(draft.get("rendered_body") or "").rstrip("\r\n") != want_body.rstrip("\r\n"):
            return False
    if not cat or cat in LOCKED_MODE_1_CATEGORIES:
        return False
    template_id = draft.get("template_id")
    action = draft.get("action")
    if template_id is not None and cat != template_id:
        return False
    if action == "add_labels" and (template_id is not None or cat != "add-labels"):
        return False
    if template_id is None and action == "comment" and cat in MODE2_CATEGORIES:
        return False
    cstate = (pol.get("categories") or {}).get(cat) or {}
    return bool(cstate.get("pi_graduated")) and cstate.get("mode") in ("auto", "template_auto", "freetext_auto")


def send(
    draft_id=None,
    *,
    auto=False,
    config_path=None,
    pem_path=None,
    check_pem_mode=True,
    now_epoch=None,
    outbox=None,
    env=None,
    requester=None,
    reg_root=None,
    issue_states=None,
    check_github=False,
):
    e = os.environ if env is None else env
    ob = outbox_dir(outbox, env=e)
    pol = load_policy(outbox=ob, env=e)

    if draft_id is not None and auto:
        raise OutboxError("Pass either draft_id (--id) or auto=True (--auto), not both.")

    if auto and pol.get("paused"):
        return {"ok": True, "paused": True, "configured": None, "sent": [], "rate_limited": [], "kept": []}

    candidates = []
    if draft_id is not None:
        d = get_draft(draft_id, outbox=ob, env=e)
        if d.get("status") == "sent":
            return {"ok": True, "configured": True, "already_sent": True, "sent": [], "rate_limited": [], "kept": []}
        if d.get("status") != "approved":
            raise OutboxError(f"Draft {d['id']!r} must be approved before sending (current status={d.get('status')!r}).")
        candidates.append(d)
    else:
        qdir = ob / "queue"
        if qdir.is_dir():
            for qf in sorted(qdir.glob("*.json")):
                d = read_json(qf)
                if not isinstance(d, dict):
                    continue
                if auto:
                    if _is_auto_eligible(d, pol):
                        candidates.append(d)
                elif d.get("status") == "approved":
                    candidates.append(d)
        candidates.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("id") or "")))
        if auto and candidates:
            states_map = resolve_target_issue_states(
                candidates,
                reg_root=reg_root,
                issue_states=issue_states,
                check_github=check_github,
                env=e,
                requester=requester,
            )
            filtered = []
            skipped_closed = []
            for cand in candidates:
                num = cand.get("number")
                has_num = isinstance(num, int) and not isinstance(num, bool) and num >= 1
                key = (str(cand.get("repo") or DEFAULT_REPO).strip(), num) if has_num else None
                t_st = (states_map.get(key) or {}).get("state") if key else None
                if cand.get("status") == "pending" and cand.get("action") in ISSUE_TARGET_ACTIONS and t_st == "closed":
                    skipped_closed.append({"id": cand["id"], "repo": key[0], "number": num, "reason": "target issue already closed"})
                else:
                    filtered.append(cand)
            candidates = filtered
        else:
            skipped_closed = []
    if draft_id is not None:
        skipped_closed = []

    if not candidates:
        return {
            "ok": True,
            "paused": bool(pol.get("paused")),
            "configured": None,
            "sent": [],
            "rate_limited": [],
            "skipped_closed": skipped_closed,
            "kept": [s["id"] for s in skipped_closed],
        }

    for cand in candidates:
        require_valid(cand)

    cfg_file, pem_file = _resolve_github_app_paths(config_path=config_path, pem_path=pem_path, env=e)
    if not cfg_file.is_file() or not pem_file.is_file():
        return {
            "ok": True,
            "configured": False,
            "note": "GitHub App not configured yet; approved draft kept in outbox",
            "sent": [],
            "rate_limited": [],
            "skipped_closed": skipped_closed,
            "kept": [c["id"] for c in candidates] + [s["id"] for s in skipped_closed],
        }

    if check_pem_mode:
        _check_pem_permissions(pem_file)

    use_ep = float(time.time() if now_epoch is None else now_epoch)
    use_iso = _epoch_to_iso(use_ep)
    tokens_by_repo = {}
    sent_items = []
    rate_limited = []

    for cand in candidates:
        did = cand["id"]
        repo = cand["repo"]
        try:
            check_global_rate_limit(ob, now_epoch=use_ep, env=e)
            tok = tokens_by_repo.get(repo)
            if tok is None:
                tok = _mint_installation_token(
                    repo,
                    cfg_file=cfg_file,
                    pem_file=pem_file,
                    now_epoch=use_ep,
                    check_pem_mode=check_pem_mode,
                    requester=requester,
                )
                tokens_by_repo[repo] = tok
            check_issue_comment_rate_limit(
                cand,
                outbox=ob,
                now_epoch=use_ep,
                token=tok,
                requester=requester,
                env=e,
            )
        except RateLimitError as rle:
            if draft_id is not None:
                raise
            rate_limited.append({"id": did, "reason": str(rle)})
            continue

        qpath = ob / "queue" / f"{did}.json"
        had_prior_comment = bool(cand.get("comment_posted_url"))
        try:
            gh_res = _execute_github_action(cand, token=tok, requester=requester)
        except OutboxError as exc:
            partial_url = getattr(exc, "comment_posted_url", None)
            if partial_url and not had_prior_comment:
                write_json(qpath, {**cand, "comment_posted_url": partial_url})
                append_audit_event(
                    {
                        "event": "sent",
                        "at": use_iso,
                        "epoch": use_ep,
                        "id": did,
                        "repo": repo,
                        "action": "comment",
                        "number": cand.get("number"),
                        "category": cand["category"],
                        "github_url": partial_url,
                    },
                    outbox=ob,
                    env=e,
                )
            raise
        html_url = gh_res["github_url"]
        final_num = gh_res["number"] if cand["action"] == "create_issue" else cand.get("number")
        updated_draft = {
            **cand,
            "number": final_num,
            "status": "sent",
            "sent_at": use_iso,
            "github_issue_url": html_url,
        }
        write_json(qpath, updated_draft)
        append_audit_event(
            {
                "event": "close_completed_retry" if had_prior_comment else "sent",
                "at": use_iso,
                "epoch": use_ep,
                "id": did,
                "repo": repo,
                "action": cand["action"],
                "number": final_num,
                "category": cand["category"],
                "github_url": html_url,
            },
            outbox=ob,
            env=e,
        )

        intake_synced = False
        intake_sync_error = None
        if cand["action"] == "create_issue" and isinstance(cand.get("intake_source"), dict):
            secret = "".join(str(e.get("RP_INTAKE_SECRET") or "").split())
            if secret:
                try:
                    intake.record_sent_issue(
                        html_url,
                        draft_id=did,
                        outbox=str(ob),
                        env=e,
                        requester=requester,
                    )
                    intake_synced = True
                except intake.IntakeError as ie:
                    intake_sync_error = str(ie)
                updated_draft["intake_synced"] = intake_synced
                if intake_sync_error:
                    updated_draft["intake_sync_error"] = intake_sync_error
                updated_draft["sent_at"] = use_iso
                write_json(qpath, updated_draft)

        sent_entry = {
            "id": did,
            "action": cand["action"],
            "repo": repo,
            "number": final_num,
            "github_url": html_url,
            "intake_synced": intake_synced,
        }
        if intake_sync_error:
            sent_entry["intake_sync_error"] = intake_sync_error
        sent_items.append(sent_entry)

    tokens_by_repo.clear()
    return {
        "ok": bool(sent_items) or not rate_limited,
        "configured": True,
        "sent": sent_items,
        "rate_limited": rate_limited,
        "skipped_closed": skipped_closed,
        "kept": [r["id"] for r in rate_limited] + [s["id"] for s in skipped_closed],
    }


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


def main(argv=None, env=None, requester=None, out=None, err=None):
    env = os.environ if env is None else env
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err

    p = argparse.ArgumentParser(
        prog="python -m runpapers.outbox",
        description="External outbox store, leak/injection validator, fixed GitHub templates, and deterministic sender.",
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
    s_ls.add_argument("--check-github", action="store_true", help="Query GitHub API for live target issue states.")
    s_ls.add_argument("--outbox")
    s_ls.add_argument("--json", action="store_true")

    s_ib = sub.add_parser("inbox", help="List pending outbox drafts with one-click Inbox prompts.")
    s_ib.add_argument("--category")
    s_ib.add_argument("--check-github", action="store_true", help="Query GitHub API for live target issue states.")
    s_ib.add_argument("--outbox")
    s_ib.add_argument("--json", action="store_true")

    s_app = sub.add_parser("approve", help="Validate, approve, and send a queued outbox draft (if GitHub App is configured).")
    s_app.add_argument("id")
    s_app.add_argument("--by", default="maintainer")
    s_app.add_argument("--no-send", action="store_true", help="Mark approved without attempting immediate send.")
    s_app.add_argument("--outbox")
    s_app.add_argument("--json", action="store_true")

    s_ed = sub.add_parser("edit", help="Edit a queued draft, reset clean_streak, and optionally approve & send (--send).")
    s_ed.add_argument("id")
    s_ed.add_argument("--title")
    s_ed.add_argument("--body")
    s_ed.add_argument("--slots")
    s_ed.add_argument("--slot", action="append", default=[])
    s_ed.add_argument("--send", action="store_true", help="Also approve and send the edited draft immediately.")
    s_ed.add_argument("--by", default="maintainer")
    s_ed.add_argument("--outbox")
    s_ed.add_argument("--json", action="store_true")

    s_rej = sub.add_parser("reject", help="Reject a queued draft and reset categories to Mode 1.")
    s_rej.add_argument("id")
    s_rej.add_argument("--reason", default="")
    s_rej.add_argument("--post-send-audit", action="store_true")
    s_rej.add_argument("--outbox")
    s_rej.add_argument("--json", action="store_true")

    s_pause = sub.add_parser("pause", help="Reset all categories to Mode 1 ('drafts') and pause automatic sends.")
    s_pause.add_argument("--reason", default="")
    s_pause.add_argument("--outbox")
    s_pause.add_argument("--json", action="store_true")

    s_res = sub.add_parser("resume", help="Clear paused flag while keeping categories in Mode 1 ('drafts').")
    s_res.add_argument("--outbox")
    s_res.add_argument("--json", action="store_true")

    s_grad = sub.add_parser("graduate", help="Graduate an eligible category from Mode 1 ('drafts') to 'auto'.")
    s_grad.add_argument("category")
    s_grad.add_argument("--confirm", "--by-pi", dest="by_pi", action="store_true", help="Explicit maintainer confirmation.")
    s_grad.add_argument("--outbox")
    s_grad.add_argument("--json", action="store_true")

    s_send = sub.add_parser("send", help="Validate, rate-limit, and send approved (or graduated --auto) outbox items.")
    s_send.add_argument("--id", dest="draft_id")
    s_send.add_argument("--auto", action="store_true")
    s_send.add_argument("--check-github", action="store_true", help="Query GitHub API before auto-sending issue updates.")
    s_send.add_argument("--outbox")
    s_send.add_argument("--json", action="store_true")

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
            res = list_drafts(
                status=args.status,
                category=args.category,
                outbox=args.outbox,
                env=env,
                check_github=bool(args.check_github),
                requester=requester,
            )
            exit_code = 0
        elif args.cmd == "inbox":
            res = inbox_items(
                category=args.category,
                outbox=args.outbox,
                env=env,
                check_github=bool(args.check_github),
                requester=requester,
            )
            exit_code = 0
        elif args.cmd == "approve":
            if args.no_send:
                res = approve(args.id, approved_by=args.by, outbox=args.outbox, env=env)
            else:
                res = approve_and_send(
                    args.id,
                    approved_by=args.by,
                    outbox=args.outbox,
                    env=env,
                    requester=requester,
                )
            exit_code = 0
        elif args.cmd == "edit":
            slots = _parse_slots_args(args.slots, args.slot)
            res = edit(args.id, title=args.title, body=args.body, slots=slots, outbox=args.outbox, env=env)
            if args.send:
                res = approve_and_send(
                    res["id"],
                    approved_by=args.by,
                    outbox=args.outbox,
                    env=env,
                    requester=requester,
                )
            exit_code = 0
        elif args.cmd == "reject":
            res = reject(
                args.id,
                reason=args.reason,
                post_send_audit=bool(args.post_send_audit),
                outbox=args.outbox,
                env=env,
            )
            exit_code = 0
        elif args.cmd == "pause":
            res = pause(reason=args.reason, outbox=args.outbox, env=env)
            exit_code = 0
        elif args.cmd == "resume":
            res = resume(outbox=args.outbox, env=env)
            exit_code = 0
        elif args.cmd == "graduate":
            res = graduate(args.category, by_pi=bool(args.by_pi), outbox=args.outbox, env=env)
            exit_code = 0
        elif args.cmd == "send":
            res = send(
                draft_id=args.draft_id,
                auto=bool(args.auto),
                outbox=args.outbox,
                env=env,
                requester=requester,
                check_github=bool(args.check_github),
            )
            exit_code = 0 if res.get("ok") else 1
        else:
            raise OutboxError(f"Unknown command: {args.cmd}")
    except (OutboxError, intake.IntakeError) as e:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(e)}, indent=2, sort_keys=True), file=out, flush=True)
        else:
            print(f"outbox error: {e}", file=err, flush=True)
        return 1

    print(json.dumps(res, indent=2, sort_keys=True), file=out, flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
