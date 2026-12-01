"""Releases and publishing. A release is one pack version, frozen: a zip with the pack, the reproduced outputs and
every verification record, plus metadata for archives. Publishing sends it to GitHub (repository, tag, release),
Zenodo (a citable DOI) and Hugging Face (the agent-ready dataset). Credentials are read from the environment or
~/.config/runpapers/<name>_token and never written anywhere else.

Nothing here runs without a passing sign-off and passing naive-user tests on the exact content being released."""
import hashlib
import http.client
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from . import DEFAULT_BASE, __version__, data, figures, ids
from .registry import read_json, sha256_file, write_json
from .verify import PUBLIC_TARGETS, now, record, status, vdir
from .workspace import shipped

CONFIG = Path(os.environ.get("RUNPAPERS_CONFIG", "~/.config/runpapers")).expanduser()
ZENODO = {"zenodo": "https://zenodo.org", "sandbox": "https://sandbox.zenodo.org"}
_AGENT_ENV_KEY = "LAB_" + "AGENT"
_PUBLIC_HOLD_FORBIDDEN_RX = re.compile(r"\b(?:agent-tested|reproduces|badge|badges|stage|stages|lite|tier|tiers)\b", re.I)
_ZENODO_NUM_RX = re.compile(r"(?:zenodo\.org/records/|/records/|10\.(?:5281|5072)/zenodo\.)(\d+)")


def fmt_pdf_mb(n_bytes):
    """Format PDF byte count in MB for 'All reproduced figures (PDF, N pages, X MB)'."""
    n = int(n_bytes or 0)
    if n <= 0:
        return None
    mb = n / 1e6
    if mb >= 0.1:
        return f"{mb:.1f} MB"
    return f"{max(0.01, mb):.2f} MB"


def _zenodo_record_id(z):
    """The Zenodo record number from a `published.zenodo` record (its deposition id, or the version DOI's suffix)."""
    if not isinstance(z, dict):
        return None
    rid = z.get("deposition_id") or z.get("record_id")
    if not rid:
        m = re.search(r"zenodo\.(\d+)$", str(z.get("doi") or ""))
        rid = m.group(1) if m else None
    return str(rid) if rid and str(rid).isdigit() else None


def has_github_release(g, name=None, entry=None):
    """True for versions published with a GitHub release (its assets, or a `/releases/` link); since 2026-11-30 a
    version on GitHub is only its git tag."""
    g = g if isinstance(g, dict) else {}
    link = str(g.get("url") or ((entry or {}).get("github") if isinstance(entry, dict) else "") or "")
    return bool((name and name in (g.get("assets") or [])) or "/releases/" in link)


def zip_urls(entry, *, slug=None, github_repo="runpapers/runpapers"):
    """Where a published version's zip can be downloaded, fastest first. Packs no longer get a GitHub release (the PI,
    2026-11-30: a version is a git tag; Zenodo is the archive, Hugging Face the browsable copy), so Zenodo is the zip's
    source; a GitHub release asset is listed only for versions that have one (BG-03 0.1.0)."""
    pub = entry.get("published") if isinstance(entry, dict) and isinstance(entry.get("published"), dict) else {}
    name = entry.get("zip") if isinstance(entry, dict) else None
    if not name:
        return []
    out = []
    g = pub.get("github") if isinstance(pub.get("github"), dict) else {}
    if has_github_release(g, name, entry):
        tag = g.get("tag") or entry.get("github_tag") or (f"pack/{slug}/v{entry.get('version')}" if slug else None)
        if tag:
            out.append(f"https://github.com/{github_repo}/releases/download/{urllib.parse.quote(tag, safe='/')}/{urllib.parse.quote(name)}")
    rid = _zenodo_record_id(pub.get("zenodo"))
    if rid:
        out.append(f"https://zenodo.org/records/{rid}/files/{urllib.parse.quote(name)}?download=1")
    return out


def figures_pdf_meta(entry, *, slug=None, github_repo="runpapers/runpapers", hf_org="RunPapers"):
    """Build structured `{filename, url, mirror_url, hf_url, zenodo_url, github_url, pages, bytes, sha256}` metadata."""
    if not isinstance(entry, dict):
        return None
    if isinstance(entry.get("figures_pdf"), dict):
        return dict(entry["figures_pdf"])
    pdf_name = entry.get("figures_pdf")
    if not pdf_name or not isinstance(pdf_name, str):
        return None
    version = entry.get("version")
    pages = entry.get("figures_pdf_pages")
    size_bytes = entry.get("figures_pdf_bytes")
    sha256 = entry.get("figures_pdf_sha256")
    pub = entry.get("published") if isinstance(entry.get("published"), dict) else {}
    z = pub.get("zenodo") if isinstance(pub.get("zenodo"), dict) else {}
    h = pub.get("huggingface") if isinstance(pub.get("huggingface"), dict) else {}
    g = pub.get("github") if isinstance(pub.get("github"), dict) else {}
    q_name = urllib.parse.quote(pdf_name)

    rec_id = z.get("deposition_id")
    if rec_id is None:
        for cand in (z.get("url"), z.get("doi"), entry.get("zenodo"), entry.get("doi")):
            m = _ZENODO_NUM_RX.search(str(cand or ""))
            if m:
                rec_id = int(m.group(1))
                break
    zenodo_url = f"https://zenodo.org/records/{rec_id}/files/{q_name}?download=1" if rec_id is not None else None

    hf_repo = h.get("repo")
    if not hf_repo:
        hf_cand = str(h.get("url") or entry.get("huggingface") or "")
        if "huggingface.co/datasets/" in hf_cand:
            hf_repo = hf_cand.split("huggingface.co/datasets/", 1)[1].strip("/")
    hf_tag = h.get("tag") or entry.get("huggingface_tag") or (f"v{version}" if version else "main")
    hf_url = f"https://huggingface.co/datasets/{hf_repo}/resolve/{hf_tag}/{q_name}" if hf_repo else None

    gh_tag = g.get("tag") or entry.get("github_tag")
    if not gh_tag and (g.get("url") or entry.get("github")) and slug and version:
        gh_tag = f"pack/{slug}/v{version}"
    gh_repo = github_repo or "runpapers/runpapers"
    gh_cand = str(g.get("url") or entry.get("github") or "")
    m_gh = re.match(r"^https://github\.com/([^/]+/[^/]+)/", gh_cand)
    if m_gh:
        gh_repo = m_gh.group(1)
    # Only versions published with a GitHub release have the PDF there (packs get a git tag only since 2026-11-30).
    has_release = has_github_release(g, pdf_name, entry)
    github_url = f"https://github.com/{gh_repo}/releases/download/{gh_tag}/{q_name}" if (gh_tag and gh_repo and has_release) else None

    url = zenodo_url or hf_url or github_url
    mirror_url = hf_url if (hf_url and hf_url != url) else None
    return {
        "filename": pdf_name,
        "url": url,
        "mirror_url": mirror_url,
        "hf_url": hf_url,
        "zenodo_url": zenodo_url,
        "github_url": github_url,
        "pages": int(pages) if pages is not None else None,
        "bytes": int(size_bytes) if size_bytes is not None else None,
        "sha256": sha256,
    }


def drop_zenodo_draft(pack, sandbox=False):
    """Drop any recorded Zenodo draft (`draft_id`, `reserved_doi`, and `<kind>-draft` mark) from `verify/release.json`."""
    kind = "sandbox" if sandbox else "zenodo"
    draft_key = ("zenodo-sandbox" if sandbox else "zenodo") + "-draft"
    rel_path = vdir(pack) / "release.json"
    rel = record(pack, "release") or {}
    dropped_id = None
    z_map = rel.get("zenodo")
    if isinstance(z_map, dict):
        z_slot = z_map.get(kind)
        if isinstance(z_slot, dict):
            dropped_id = z_slot.pop("draft_id", None)
            z_slot.pop("reserved_doi", None)
            if not z_slot:
                z_map.pop(kind, None)
        if not z_map:
            rel.pop("zenodo", None)
    for item in rel.get("releases") or []:
        if not isinstance(item, dict):
            continue
        pub = item.get("published")
        if isinstance(pub, dict) and draft_key in pub:
            d_meta = pub.pop(draft_key, None)
            if dropped_id is None and isinstance(d_meta, dict):
                dropped_id = d_meta.get("draft_id")
    if rel_path.is_file() or dropped_id is not None:
        write_json(rel_path, rel)
    return {"doi": pack.doi, "kind": kind, "dropped_draft_id": dropped_id}


def require_maintainer_env(action_label="rp release hold", *, env=None):
    """Refuse maintainer-only release actions when executed inside an automated agent environment."""
    use_env = os.environ if env is None else env
    if str(use_env.get(_AGENT_ENV_KEY) or "").strip():
        raise SystemExit(f"{action_label} is maintainer-only and cannot be run by automated agents")


def active_hold(pack):
    """Return the active hold record `{active: True, reason, at, by}` if `pack` is on hold, else `None`."""
    rel = record(pack, "release") or {}
    h = rel.get("hold")
    if isinstance(h, dict) and h.get("active"):
        return dict(h)
    return None


def hold(pack, *, reason=None, clear=False, by="RunPapers", env=None):
    """Place or clear a maintainer-only public release hold without deleting or modifying archival records."""
    from . import spec

    require_maintainer_env("rp release hold", env=env)
    clear = bool(clear)
    if clear and reason is not None and str(reason).strip():
        raise SystemExit("cannot combine --reason and --clear")

    actor = " ".join(str(by or "RunPapers").split()).strip() or "RunPapers"
    actor_errs = [m for sev, _, m in spec.scan_text(actor, "hold.by") if sev == "error"]
    if actor_errs:
        raise SystemExit(f"invalid --by value: {actor_errs[0]}")

    rel = record(pack, "release") or {"releases": []}
    ts = now()
    if clear:
        prev = rel.get("hold") if isinstance(rel.get("hold"), dict) else {}
        hold_obj = {
            "active": False,
            "reason": str(prev.get("reason") or ""),
            "at": prev.get("at"),
            "by": prev.get("by") or actor,
            "cleared_at": ts,
            "cleared_by": actor,
        }
    else:
        clean_reason = " ".join(str(reason or "").split()).strip()
        if not clean_reason:
            raise SystemExit("rp release hold requires a non-empty --reason")
        reason_errs = [m for sev, _, m in spec.scan_text(clean_reason, "hold.reason") if sev == "error"]
        if reason_errs:
            raise SystemExit(f"hold reason failed public text check: {reason_errs[0]}")
        m_jargon = _PUBLIC_HOLD_FORBIDDEN_RX.search(clean_reason)
        if m_jargon:
            raise SystemExit(
                f"hold reason cannot expose internal pipeline term {m_jargon.group(0)!r}; write a plain public sentence"
            )
        hold_obj = {
            "active": True,
            "reason": clean_reason,
            "at": ts,
            "by": actor,
        }

    rel["hold"] = hold_obj
    write_json(vdir(pack) / "release.json", rel)
    return {"doi": pack.doi, "hold": hold_obj}


# --------------------------------------------------------------------------- credentials (presence only, never printed)
def token(name):
    v = os.environ.get(f"RUNPAPERS_{name.upper()}_TOKEN")
    if v:
        return v.strip()
    p = CONFIG / f"{name}_token"
    return p.read_text().strip() if p.is_file() else None


def targets(reg):
    """Which publishing targets are configured (without revealing any secret)."""
    pub = reg.config.get("publish", {})
    remote = subprocess.run(["git", "-C", str(reg.root), "remote", "get-url", "origin"],
                            capture_output=True, encoding="utf-8", errors="replace")
    # --active: only the account gh actually uses. A second, stale account in the keyring makes plain
    # `gh auth status` fail even though publishing works.
    gh = shutil.which("gh") is not None and subprocess.run(["gh", "auth", "status", "--active"],
                                                           capture_output=True).returncode == 0
    return {
        "github": {"ready": remote.returncode == 0 and gh, "remote": remote.stdout.strip() or None, "gh_auth": gh,
                   "repo": pub.get("github_repo")},
        "zenodo": {"ready": bool(token("zenodo")), "sandbox_ready": bool(token("zenodo_sandbox")), "community": pub.get("zenodo_community")},
        "huggingface": {"ready": bool(token("hf")), "org": pub.get("hf_org")},
        "site": {"base_url": reg.config.get("site", {}).get("base_url"), "install_cmd": reg.config.get("site", {}).get("install_cmd")},
    }


# --------------------------------------------------------------------------- pre-publication privacy scan
_BINARY_NO_EMAIL_SCAN = (".woff2", ".ttf", ".otf", ".png", ".ico", ".ase", ".pdf", ".zip")
_NON_EMAIL_SUFFIXES = (
    "noreply@anthropic.com", ".md", ".py", ".txt", ".json", ".toml", ".csv", ".yml", ".yaml", ".html", ".png", ".svg",
)
_REVIEW_PDF_MARKERS = (
    b"/RPReviewOnly",
    b"review_only_do_not_publish",
    b"review-only-do-not-publish",
    b"review\\055only\\055do\\055not\\055publish",
    "review-only-do-not-publish".encode("utf-16-be"),
)


def _has_review_pdf_marker(raw_bytes):
    return any(m in raw_bytes for m in _REVIEW_PDF_MARKERS)


def _is_private_email(addr):
    return not addr.endswith(_NON_EMAIL_SUFFIXES)


def _private_reference_hashes(reg):
    """Collect SHA-256 digests of private `refs/` files and `build/gallery/*/review.pdf` files."""
    hashes = set()
    roots = [reg.root / "refs"]
    if os.environ.get("RUNPAPERS_REFS"):
        roots.append(Path(os.environ["RUNPAPERS_REFS"]).expanduser())
    gal_root = reg.root / "build" / "gallery"
    if gal_root.is_dir():
        for rp in gal_root.rglob("review.pdf"):
            if rp.is_file() and rp.stat().st_size > 0:
                hashes.add(sha256_file(rp))
    for rdir in roots:
        if rdir.is_dir():
            for fp in rdir.rglob("*"):
                if fp.is_file() and fp.stat().st_size > 0:
                    hashes.add(sha256_file(fp))
    return hashes


def prepublish_scan(reg, extra_words=()):
    """Look for anything private in tracked files, staged public builds, and git history: home paths, the local user
    name, lab-internal identifiers, e-mail addresses other than the project's, tokens, private keys, `refs/` images,
    and `review.pdf`."""
    home = os.path.expanduser("~")
    user = os.path.basename(home)
    # Keep internal marker literals split in source so release.py (and its git diff) never self-matches this scan.
    internal_markers = ("@" + "lab.local", "LAB_" + "AGENT")
    ci = bool(os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"))
    words = [home, f"/home/{user}", *([user] if len(user) > 3 and not ci else []), *internal_markers, *extra_words]
    rx = re.compile("|".join(re.escape(w) for w in words if w) +
                    r"|\b(hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----")
    email_rx = re.compile(r"\b[A-Za-z0-9._%+-]+@(?!runpapers\.(?:org|com)\b|anthropic\.com\b|example\.org\b|users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[a-z]{2,}\b")
    priv_hashes = _private_reference_hashes(reg)
    found = []
    files = subprocess.run(
        ["git", "-C", str(reg.root), "ls-files"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.split("\n")
    for f in filter(None, files):
        if f.startswith("refs/"):
            found.append(("error", f, "published figure images must never be tracked"))
            continue
        if PurePosixPath(f).name == "review.pdf":
            found.append(("error", f, "private review.pdf must never be tracked"))
            continue
        p = reg.root / f
        if not p.is_file():
            continue
        if priv_hashes and p.stat().st_size > 0 and sha256_file(p) in priv_hashes:
            found.append(("error", f, "tracked file matches private refs/ image or review.pdf"))
            continue
        if p.suffix.lower() == ".pdf" and _has_review_pdf_marker(p.read_bytes()):
            found.append(("error", f, "tracked PDF carries private review-only marker"))
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except (IsADirectoryError, FileNotFoundError):
            continue
        for m in rx.finditer(text):
            found.append(("error", f, f"private text: {m.group(0)[:40]!r}"))
            break
        if p.suffix.lower() not in _BINARY_NO_EMAIL_SCAN:
            for m in email_rx.finditer(text):
                if _is_private_email(m.group(0)):
                    found.append(("warn", f, f"e-mail address: {m.group(0)}"))
                    break

    # Also scan staged public build outputs (`build/release/` and `build/site/`) for `review.pdf` or `refs/` leaks.
    for pub_sub in ("release", "site"):
        sdir = reg.root / "build" / pub_sub
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(reg.root).as_posix()
            sub_parts = p.relative_to(sdir).parts
            if p.name == "review.pdf" or "refs" in sub_parts:
                found.append(("error", rel, "private review.pdf or refs/ file staged for publication"))
                continue
            if p.suffix.lower() == ".zip":
                try:
                    with zipfile.ZipFile(p, "r") as zf:
                        for info in zf.infolist():
                            if info.is_dir():
                                continue
                            zparts = PurePosixPath(info.filename).parts
                            if PurePosixPath(info.filename).name == "review.pdf" or "refs" in zparts:
                                found.append(("error", f"{rel}:{info.filename}", "private review.pdf or refs/ file inside release zip"))
                                break
                            is_pdf_member = info.filename.lower().endswith(".pdf")
                            if priv_hashes or is_pdf_member:
                                raw_member = zf.read(info.filename)
                                if is_pdf_member and _has_review_pdf_marker(raw_member):
                                    found.append(("error", f"{rel}:{info.filename}", "archive member carries private review-only marker"))
                                    break
                                if priv_hashes and hashlib.sha256(raw_member).hexdigest() in priv_hashes:
                                    found.append(("error", f"{rel}:{info.filename}", "archive member matches private refs/ image or review.pdf"))
                                    break
                except zipfile.BadZipFile:
                    pass
                continue
            if priv_hashes and p.stat().st_size > 0 and sha256_file(p) in priv_hashes:
                found.append(("error", rel, "staged file matches private refs/ image or review.pdf"))
                continue
            if p.suffix.lower() == ".pdf" and _has_review_pdf_marker(p.read_bytes()):
                found.append(("error", rel, "staged PDF carries private review-only marker"))
                continue
    hist = subprocess.run(
        ["git", "-C", str(reg.root), "log", "--exclude=refs/heads/pre-public-*", "--all", "-p",
         "--format=%an <%ae> %cn <%ce>"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    ).stdout
    # Commits are deposited from the PI's own GitHub account on purpose (2026-11-25): its public noreply address
    # (<id>+<login>@users.noreply.github.com) may carry the login, which is not a leak.
    hist = re.sub(r"\b\d+\+[A-Za-z0-9-]+@users\.noreply\.github\.com\b", "<github-noreply>", hist)
    if rx.search(hist):
        found.append(("error", "git history", "earlier commits contain private text; publish a fresh history (`rp ops fresh-history`)"))
    for m in email_rx.finditer(hist):
        if _is_private_email(m.group(0)):
            found.append(("error", "git history", f"commit identity or content has e-mail {m.group(0)}; publish a fresh history"))
            break
    return found


def fresh_history(reg, message="RunPapers: first public version"):
    """Replace main with a single commit of the current tree. The old history stays in a local branch
    (pre-public-<date>) that is never pushed."""
    root = str(reg.root)
    if subprocess.run(["git", "-C", root, "status", "--porcelain"],
                      capture_output=True, encoding="utf-8", errors="replace").stdout.strip():
        raise SystemExit("commit or stash your changes first")
    backup = "pre-public-" + now()[:10]
    subprocess.run(["git", "-C", root, "branch", "-f", backup, "main"], check=True)
    subprocess.run(["git", "-C", root, "checkout", "-q", "--orphan", "rp-fresh"], check=True)
    subprocess.run(["git", "-C", root, "commit", "-q", "-m", message], check=True)
    subprocess.run(["git", "-C", root, "branch", "-f", "main", "rp-fresh"], check=True)
    subprocess.run(["git", "-C", root, "checkout", "-q", "main"], check=True)
    subprocess.run(["git", "-C", root, "branch", "-q", "-D", "rp-fresh"], check=True)
    return backup


# --------------------------------------------------------------------------- building a release
def readiness(reg, pack):
    st = status(pack)
    b = st["badges"]
    l1_outputs_ok, _ = figures.verify_l1_outputs(reg, pack)
    checks = {
        "lint clean": st["lint"]["errors"] == 0,
        "runs (L1) on this content": b["runs"] == "pass",
        "reproduced figure outputs in build/l1 on this content": l1_outputs_ok,
        "critic review on this content": b["checked"] == "pass",
        "sign-off on this content": b["reproduces"] == "pass",
        "naive-user tests (>= 2 companies) on this content": b["agent-tested"] == "pass",
    }
    return {"ready": all(checks.values()), "checks": checks, "status": st}


def release_dir(reg, pack, version):
    return reg.root / "build" / "release" / pack.slug / version


def _install(reg):
    return reg.config.get("site", {}).get("install_cmd") or "uvx runpapers"


def _terms_link(pack):
    for d in pack.data:
        m = re.search(r"https?://[^\s)]+", d.get("license", ""))
        if m:
            return m.group(0).rstrip(".,;")
    return None


def _pdf_name(pack, version):
    return f"runpapers-{pack.slug}-v{version}-figures.pdf"


def readme(pack, version, st, install="uvx runpapers"):
    p = pack.paper
    terms = sorted({d.get("license", "") for d in pack.data})
    return f"""# RunPapers pack: {pack.title}

{p.get('first_author', '')} et al., *{p.get('journal', '')}* {p.get('year', '')}. DOI [{pack.doi}](https://doi.org/{pack.doi})
{f"· PMID {p['pmid']}" if p.get('pmid') else ''}

Pack version {version}. Verified: {", ".join(k for k, v in st["badges"].items() if v == "pass")}.

{pack.meta.get('pack', {}).get('summary', '')}

## Use it with your AI agent
Ask your agent (Claude Code, Codex, Antigravity, ...): "Use RunPapers to work with the data of DOI {pack.doi}:
reproduce a figure, then answer my question." Or run `{install} get {pack.doi}` yourself.

## Contents
- `{_pdf_name(pack, version)}`: every reproduced panel, laid out figure by figure as in the paper. Open this first.
- `pack/`: the pack (instructions for agents in SKILL.md, recipes, the paper's numbers in targets.toml)
- `reproduced/`: the figures and tables our recipes produced from the original data, with `result.json`
  (the paper's numbers next to ours)
- `verification/`: the records behind every badge (automatic runs, review, sign-off, naive-user tests)

## Data terms
The data are not included; recipes download them from the original repositories. Terms: {"; ".join(terms)}.

## Cite
Cite the paper (https://doi.org/{pack.doi}) and this pack.
"""


def build(reg, pack, version=None, force=False):
    """Freeze the current pack as a release: zip + metadata + verify/release.json. Returns the release record."""
    version = version or pack.version
    h = pack.content_hash()
    rel = record(pack, "release") or {"releases": []}
    for x in rel.get("releases", []):
        if x["version"] == version and x["pack_hash"] != h and set(x.get("published") or {}) & PUBLIC_TARGETS:
            raise SystemExit(f"version {version} was already released with other content; bump [pack] version")
    r = readiness(reg, pack)
    if not r["ready"] and not force:
        missing = [k for k, ok in r["checks"].items() if not ok]
        raise SystemExit("not ready to release: " + "; ".join(missing))
    d = release_dir(reg, pack, version)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    name = f"runpapers-{pack.slug}-v{version}"
    zpath = d / f"{name}.zip"
    pdf_path = d / f"{name}-figures.pdf"
    l1 = reg.root / "build" / "l1" / pack.slug
    pdf_info = figures.build_pdf(reg, pack, out=pdf_path, review=False, version=version, l1_root=l1)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}/README.md", readme(pack, version, r["status"], _install(reg)))
        # The PI (2026-11-30): the figures PDF also sits inside the folder, next to README.md, so whoever opens the
        # zip (or Zenodo's preview of it, which lists every file) finds it first. Stored as is: a PDF barely deflates.
        z.write(pdf_path, f"{name}/{pdf_path.name}", compress_type=zipfile.ZIP_STORED)
        for f in pack.files():
            if shipped(f):
                z.write(pack.dir / f, f"{name}/pack/{f}")
        for rec in sorted(vdir(pack).glob("*.json")):
            if rec.name != "release.json":
                z.write(rec, f"{name}/verification/{rec.name}")
        known_rids = {r["id"] for r in pack.recipes}
        for f in sorted(l1.glob("*/*")):
            if f.parent.name in known_rids and f.suffix in (".png", ".csv", ".json") and not f.name.startswith("."):
                z.write(f, f"{name}/reproduced/{f.parent.name}/{f.name}")
    pub_qs = [q.get("ask") for q in pack.evals if q.get("public", True)][:8]
    entry = {
        "version": version,
        "pack_hash": h,
        "built": now(),
        "rp_version": __version__,
        "zip": zpath.name,
        "zip_sha256": sha256_file(zpath),
        "zip_bytes": zpath.stat().st_size,
        "figures_pdf": pdf_info["filename"],
        "figures_pdf_sha256": pdf_info["sha256"],
        "figures_pdf_pages": pdf_info["pages"],
        "figures_pdf_bytes": pdf_info["bytes"],
        "questions": pub_qs,
        "published": {},
    }
    rel["releases"] = [x for x in rel.get("releases", []) if x["version"] != version] + [entry]
    rel["pack_hash"] = h   # status() treats the pack as released when this matches and a target is published
    write_json(vdir(pack) / "release.json", rel)
    write_json(d / "zenodo.json", zenodo_metadata(reg, pack, version))
    return entry


def current(pack):
    rel = record(pack, "release") or {}
    return next((x for x in reversed(rel.get("releases", [])) if x["pack_hash"] == pack.content_hash()), None)


def _published_summary(e, cur_hash):
    pub = (e or {}).get("published") or {}
    if not (set(pub) & PUBLIC_TARGETS):
        return None
    z, h, g = pub.get("zenodo") or {}, pub.get("huggingface") or {}, pub.get("github") or {}
    pub_times = sorted(
        info["at"]
        for tgt, info in pub.items()
        if tgt in PUBLIC_TARGETS and isinstance(info, dict) and info.get("at")
    )
    published_at = pub_times[0] if pub_times else e.get("built")
    return {
        "version": e["version"],
        "pack_hash": e["pack_hash"],
        "zip": e.get("zip"),
        "zip_sha256": e.get("zip_sha256"),
        "zip_bytes": e.get("zip_bytes"),
        "zip_urls": zip_urls(e),
        "figures_pdf": e.get("figures_pdf"),
        "figures_pdf_sha256": e.get("figures_pdf_sha256"),
        "figures_pdf_pages": e.get("figures_pdf_pages"),
        "figures_pdf_bytes": e.get("figures_pdf_bytes"),
        "doi": z.get("doi"),
        "concept_doi": z.get("concept_doi"),
        "zenodo": z.get("url"),
        "huggingface": h.get("url"),
        "huggingface_tag": h.get("tag"),
        "github": g.get("url"),
        "github_tag": g.get("tag"),
        "published": pub,
        "published_at": published_at,
        "questions": e.get("questions"),
        "is_current": e["pack_hash"] == cur_hash,
        "update_in_progress": e["pack_hash"] != cur_hash,
    }


def published(pack):
    """{version, doi, concept_doi, zenodo, huggingface, github} for the release of the current content, or None."""
    rel = record(pack, "release") or {}
    if isinstance(rel.get("hold"), dict) and rel["hold"].get("active"):
        return None
    e = current(pack)
    pub = (e or {}).get("published") or {}
    if not (set(pub) & PUBLIC_TARGETS):
        return None
    z, h, g = pub.get("zenodo") or {}, pub.get("huggingface") or {}, pub.get("github") or {}
    return {"version": e["version"], "doi": z.get("doi"), "concept_doi": z.get("concept_doi"), "zenodo": z.get("url"),
            "huggingface": h.get("url"), "github": g.get("url")}


def latest_published(pack):
    """Latest release entry published to any PUBLIC_TARGETS (unless on hold), even when main has newer edits."""
    rel = record(pack, "release") or {}
    if isinstance(rel.get("hold"), dict) and rel["hold"].get("active"):
        return None
    cur_hash = pack.content_hash()
    for e in reversed(rel.get("releases") or []):
        if not isinstance(e, dict):
            continue
        summary = _published_summary(e, cur_hash)
        if summary is not None:
            return summary
    return None


def _default_asset_get(url):
    headers = {"User-Agent": f"runpapers/{__version__}"}
    gh_tok = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if gh_tok and url.startswith("https://github.com/"):
        headers["Authorization"] = f"Bearer {gh_tok}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def _safe_rel_parts(parts):
    if not parts:
        return None
    for seg in parts:
        if not seg or seg in (".", "..") or "\\" in seg:
            return None
    return "/".join(parts)


def _extract_release_zip(zpath, staging, slug):
    with zipfile.ZipFile(zpath, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
            if len(raw_parts) < 3:
                continue
            area = raw_parts[1]
            sub_rel = _safe_rel_parts(raw_parts[2:])
            if not sub_rel:
                continue
            if area == "pack":
                if not shipped(sub_rel) or sub_rel.startswith("verify/"):
                    continue
                dst = staging / "pack" / sub_rel
            elif area == "reproduced":
                if len(raw_parts) < 4:
                    continue
                dst = staging / "l1" / slug / sub_rel
            elif area == "verification" and len(raw_parts) == 3 and raw_parts[2].endswith(".json"):
                dst = staging / "verification" / raw_parts[2]
                v_dst = staging / "pack" / "verify" / raw_parts[2]
                v_dst.parent.mkdir(parents=True, exist_ok=True)
                v_dst.write_bytes(zf.read(info))
            else:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(info))


def _extract_from_git_tag(reg, pack, tag, expected_hash, staging):
    from .registry import Pack, SKIP_FILES

    chk = subprocess.run(
        ["git", "-C", str(reg.root), "rev-parse", "--verify", f"refs/tags/{tag}"],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        return None
    prefix = f"papers/{pack.slug}"
    arc = subprocess.run(
        ["git", "-C", str(reg.root), "archive", "--format=zip", tag, prefix],
        capture_output=True,
    )
    if arc.returncode != 0 or not arc.stdout:
        return None
    tmp_arc = Path(tempfile.mkdtemp(prefix="rp-tag-arc-"))
    try:
        zfile = tmp_arc / "tag.zip"
        zfile.write_bytes(arc.stdout)
        full_pack_dir = tmp_arc / "full"
        full_pack_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zfile, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/")
                if not norm.startswith(prefix + "/"):
                    continue
                sub = _safe_rel_parts([p for p in norm[len(prefix) + 1:].split("/") if p])
                if not sub:
                    continue
                dst = full_pack_dir / sub
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(info))
        if not (full_pack_dir / "pack.toml").is_file():
            return None
        tag_pk = Pack(full_pack_dir)
        if expected_hash and tag_pk.content_hash() != expected_hash:
            raise SystemExit(
                f"{pack.doi}: git tag {tag} content hash {tag_pk.content_hash()[:12]} "
                f"does not match release hash {expected_hash[:12]}"
            )
        pub_qs = [q.get("ask") for q in tag_pk.evals if q.get("public", True)][:8]
        for rel_file in tag_pk.files():
            if shipped(rel_file) and rel_file not in SKIP_FILES:
                dst = staging / "pack" / rel_file
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(full_pack_dir / rel_file, dst)
        v_src = full_pack_dir / "verify"
        if v_src.is_dir():
            for vf in sorted(v_src.glob("*.json")):
                if vf.name == "release.json":
                    continue
                for v_dst in (staging / "verification" / vf.name, staging / "pack" / "verify" / vf.name):
                    v_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(vf, v_dst)
        return pub_qs
    finally:
        shutil.rmtree(tmp_arc, ignore_errors=True)


def _local_l1_complete(pack, want_hash, l1_root):
    l1 = record(pack, "l1") or {}
    if l1.get("pack_hash") != want_hash or not l1.get("pass"):
        return False
    recs = l1.get("recipes") or {}
    doi_out = Path(l1_root) / pack.slug
    for r in pack.recipes:
        rid = r["id"]
        lr = recs.get(rid)
        if not isinstance(lr, dict) or not lr.get("pass"):
            return False
        for fig_name in lr.get("figures") or ():
            if not (doi_out / rid / fig_name).is_file():
                return False
    return True


def materialize_published(reg, pack, version=None, *, cache_dir=None, l1_dir=None, http_get=None):
    """Materialize a verified published snapshot (`pack`, `l1_root`, `l1_record`, `usertest_record`, `pack_hash`).

    Checks local `build/release/<DOI as a name>/<ver>/<zip>`, shared `~/.cache/runpapers/releases`, GitHub Releases asset
    download (SHA-256 verified against `zip_sha256`), and local git tag `pack/<slug>/v<ver>` fallback.
    """
    from .registry import Pack

    rel = record(pack, "release") or {}
    if version is None and isinstance(rel.get("hold"), dict) and rel["hold"].get("active"):
        h_reason = str(rel["hold"].get("reason") or "temporarily held").strip()
        raise SystemExit(f"{pack.doi} is currently on release hold ({h_reason}); pass --unreleased to use the current working tree")

    entries = [x for x in (rel.get("releases") or []) if isinstance(x, dict)]
    if version is not None:
        want_ver = str(version).strip().lstrip("v")
        e = next(
            (x for x in reversed(entries) if str(x.get("version")) == want_ver and (set(x.get("published") or {}) & PUBLIC_TARGETS)),
            None,
        )
        if e is None:
            raise SystemExit(f"{pack.doi}: version {want_ver!r} has no published release")
    else:
        e = next((x for x in reversed(entries) if set(x.get("published") or {}) & PUBLIC_TARGETS), None)
        if e is None:
            raise SystemExit(
                f"{pack.doi} has no published release yet; pass --unreleased to create a workspace from the current working tree"
            )

    ver = str(e["version"])
    want_hash = e.get("pack_hash") or ""
    zip_name = e.get("zip") or f"runpapers-{pack.slug}-v{ver}.zip"
    want_zip_sha = e.get("zip_sha256") or ""
    rel_cache = Path(cache_dir) if cache_dir is not None else (data.cache_root() / "releases")
    slug = pack.slug
    data.migrate_legacy_dir(rel_cache, pack.doi)

    # Zero-extraction fast path only when the working tree matches want_hash AND local verify/l1.json + all figures are intact on disk.
    cur_hash = pack.content_hash()
    local_l1_root = Path(l1_dir) if l1_dir is not None else (reg.root / "build" / "l1")
    local_zip = release_dir(reg, pack, ver) / zip_name
    cache_zip = rel_cache / slug / ver / zip_name
    if want_hash and cur_hash == want_hash and _local_l1_complete(pack, want_hash, local_l1_root):
        return {
            "pack": pack,
            "version": ver,
            "pack_hash": want_hash,
            "l1_root": local_l1_root,
            "l1_record": record(pack, "l1") or {},
            "usertest_record": record(pack, "usertest") or {},
            "questions": e.get("questions") if e.get("questions") is not None else [q.get("ask") for q in pack.evals if q.get("public", True)][:8],
            "summary": _published_summary(e, cur_hash),
        }

    key_token = (want_zip_sha or want_hash or ver)[:16]
    dest_root = rel_cache / slug / f"extracted-v{ver}-{key_token}"
    marker = dest_root / ".complete.json"
    if marker.is_file() and (dest_root / "pack" / "pack.toml").is_file():
        meta_done = read_json(marker) or {}
        data.migrate_legacy_dir(dest_root / "l1", pack.doi)
        mat_pk = Pack(dest_root / "pack")
        return {
            "pack": mat_pk,
            "version": ver,
            "pack_hash": want_hash,
            "l1_root": dest_root / "l1",
            "l1_record": read_json(dest_root / "verification" / "l1.json") or {},
            "usertest_record": read_json(dest_root / "verification" / "usertest.json") or {},
            "questions": meta_done.get("questions") if meta_done.get("questions") is not None else e.get("questions"),
            "summary": _published_summary(e, cur_hash),
        }

    verified_zip = None
    if local_zip.is_file():
        actual = sha256_file(local_zip)
        if want_zip_sha and actual != want_zip_sha:
            raise SystemExit(f"{local_zip}: SHA-256 mismatch ({actual[:12]} != {want_zip_sha[:12]})")
        verified_zip = local_zip
    elif cache_zip.is_file():
        actual = sha256_file(cache_zip)
        if not want_zip_sha or actual == want_zip_sha:
            verified_zip = cache_zip
        else:
            cache_zip.unlink(missing_ok=True)

    if verified_zip is None and want_zip_sha:
        getter = http_get or _default_asset_get
        pub_gh = ((e.get("published") or {}).get("github") or {})
        tag = pub_gh.get("tag") or f"pack/{pack.slug}/v{ver}"
        repo = reg.config.get("publish", {}).get("github_repo", "runpapers/runpapers")
        candidate_urls = []
        if pub_gh.get("asset_url"):
            candidate_urls.append(str(pub_gh["asset_url"]))
        # A GitHub release exists only for versions published before 2026-11-30 (or records without a Zenodo copy);
        # newer versions download from Zenodo. The git tag fallback below covers both.
        if has_github_release(pub_gh, zip_name) or not _zenodo_record_id((e.get("published") or {}).get("zenodo")):
            for encoded_tag in (urllib.parse.quote(tag, safe="/"), urllib.parse.quote(tag, safe="")):
                u = f"https://github.com/{repo}/releases/download/{encoded_tag}/{urllib.parse.quote(zip_name)}"
                if u not in candidate_urls:
                    candidate_urls.append(u)
        for u in zip_urls(e, slug=pack.slug, github_repo=repo):
            if u not in candidate_urls:
                candidate_urls.append(u)
        for u in candidate_urls:
            try:
                raw = getter(u)
            except (OSError, urllib.error.URLError):
                continue
            if not raw:
                continue
            got_sha = hashlib.sha256(raw).hexdigest()
            if got_sha != want_zip_sha:
                raise SystemExit(
                    f"{pack.doi} v{ver}: downloaded release zip from {u} failed SHA-256 verification "
                    f"({got_sha[:12]} != {want_zip_sha[:12]})"
                )
            cache_zip.parent.mkdir(parents=True, exist_ok=True)
            tmp_z = cache_zip.with_suffix(".zip.tmp")
            tmp_z.write_bytes(raw)
            os.replace(tmp_z, cache_zip)
            verified_zip = cache_zip
            break

    staging = rel_cache / slug / f".tmp-v{ver}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "pack").mkdir(parents=True, exist_ok=True)
    (staging / "l1" / slug).mkdir(parents=True, exist_ok=True)
    (staging / "verification").mkdir(parents=True, exist_ok=True)

    pub_questions = e.get("questions")
    try:
        if verified_zip is not None:
            _extract_release_zip(verified_zip, staging, slug)
        else:
            pub_gh = ((e.get("published") or {}).get("github") or {})
            tag = pub_gh.get("tag") or f"pack/{pack.slug}/v{ver}"
            tag_qs = _extract_from_git_tag(reg, pack, tag, want_hash, staging)
            if tag_qs is None:
                raise SystemExit(
                    f"{pack.doi} v{ver}: published archive bundle ({zip_name}) not found locally, "
                    f"on GitHub Releases, or at git tag {tag}"
                )
            if pub_questions is None:
                pub_questions = tag_qs

        if not (staging / "pack" / "pack.toml").is_file():
            raise SystemExit(f"{pack.doi} v{ver}: extracted release archive contains no pack/pack.toml")

        write_json(staging / ".complete.json", {"version": ver, "pack_hash": want_hash, "questions": pub_questions})
        dest_root.parent.mkdir(parents=True, exist_ok=True)
        if dest_root.exists():
            shutil.rmtree(dest_root)
        os.replace(staging, dest_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    mat_pk = Pack(dest_root / "pack")
    return {
        "pack": mat_pk,
        "version": ver,
        "pack_hash": want_hash,
        "l1_root": dest_root / "l1",
        "l1_record": read_json(dest_root / "verification" / "l1.json") or {},
        "usertest_record": read_json(dest_root / "verification" / "usertest.json") or {},
        "questions": pub_questions,
        "summary": _published_summary(e, cur_hash),
    }


def _mark(pack, version, target, info):
    rel = record(pack, "release")
    for x in rel["releases"]:
        if x["version"] == version:
            x.setdefault("published", {})[target] = {"at": now(), **info}
    write_json(vdir(pack) / "release.json", rel)


def _record_completion_notice_meta(pack, version, meta):
    rel = record(pack, "release")
    if not isinstance(rel, dict):
        return
    changed = False
    for x in rel.get("releases") or []:
        if isinstance(x, dict) and str(x.get("version")) == str(version):
            if x.get("completion_notice") != meta:
                x["completion_notice"] = meta
                changed = True
    if changed:
        write_json(vdir(pack) / "release.json", rel)


def queue_completion_notice(reg, pack, *, outbox_path=None, env=None):
    """Queue at most one `pack-available` (`close_completed`) outbox notice when `pack` is publicly `Available`
    with a published Zenodo archive DOI and has an open matching GitHub `request` issue (including PMID, PMCID,
    and preprint DOI aliases). Never raises `OutboxError` after external publication."""
    import sys
    from . import outbox, requests_log

    pub = published(pack) or latest_published(pack)
    if pub is None:
        return {"queued": False, "already_queued": False, "reason": "not_published"}

    zenodo_doi = str(pub.get("doi") or "").strip()
    if not zenodo_doi:
        return {"queued": False, "already_queued": False, "reason": "awaiting_zenodo_doi"}

    issue = requests_log.open_request_issue(reg, pack.doi)
    if issue is None:
        return {"queued": False, "already_queued": False, "reason": "no_open_request_issue"}

    repo = reg.config.get("publish", {}).get("github_repo", "runpapers/runpapers")
    issue_num = int(issue["number"])
    issue_url = issue.get("url") or f"https://github.com/{repo}/issues/{issue_num}"
    base = (reg.config.get("site", {}).get("base_url") or DEFAULT_BASE).rstrip("/")
    paper_url = f"{base}/{ids.page_path(pack.doi)}/"
    agent_url = f"{paper_url}AGENT.md"
    rel_ver = str(pub.get("version") or pack.version)

    try:
        existing_list = outbox.list_drafts(category="pack-available", outbox=outbox_path, env=env)
        rel_rec = record(pack, "release")
        recorded_cn = None
        for entry_rec in (rel_rec.get("releases") or []):
            if str(entry_rec.get("version") or "") == rel_ver and isinstance(entry_rec.get("completion_notice"), dict):
                recorded_cn = entry_rec["completion_notice"]
        if recorded_cn and recorded_cn.get("issue_number") == issue_num and recorded_cn.get("draft_id"):
            rec_id = str(recorded_cn["draft_id"])
            local_match = next((ex for ex in existing_list if ex.get("id") == rec_id), None)
            if local_match is None or local_match.get("status") != "rejected":
                return {
                    "queued": False,
                    "already_queued": True,
                    "draft_id": rec_id,
                    "status": (local_match or {}).get("status") or "recorded",
                    "issue_number": issue_num,
                    "issue_url": issue_url,
                    "paper_url": paper_url,
                    "zenodo_doi": zenodo_doi,
                    "ready_to_close": True,
                }

        for ex in existing_list:
            if ex.get("status") == "rejected":
                continue
            ex_doi = (ex.get("slots") or {}).get("doi")
            same_issue = ex.get("number") == issue_num
            active_doi_notice = ex_doi == pack.doi and ex.get("status") in ("pending", "approved")
            if ex.get("repo") == repo and (same_issue or active_doi_notice):
                meta = {
                    "draft_id": ex["id"],
                    "issue_number": issue_num,
                    "issue_url": issue_url,
                    "zenodo_doi": zenodo_doi,
                    "paper_url": paper_url,
                    "ready_to_close": True,
                    "at": ex.get("created_at") or now(),
                }
                _record_completion_notice_meta(pack, rel_ver, meta)
                return {
                    "queued": False,
                    "already_queued": True,
                    "draft_id": ex["id"],
                    "status": ex.get("status"),
                    "issue_number": issue_num,
                    "issue_url": issue_url,
                    "paper_url": paper_url,
                    "zenodo_doi": zenodo_doi,
                    "ready_to_close": True,
                }

        doi_digest = hashlib.sha256(pack.doi.encode("utf-8")).hexdigest()[:12]
        base_id = f"avail-{issue_num}-{doi_digest}"
        ob_dir = outbox.outbox_dir(outbox_path, env=env)
        draft_id = base_id
        attempt = 2
        while (ob_dir / "queue" / f"{draft_id}.json").exists():
            draft_id = f"{base_id}-r{attempt}"
            attempt += 1

        draft = outbox.propose(
            "close_completed",
            repo=repo,
            number=issue_num,
            opener_login=issue.get("opener_login"),
            template_id="pack-available",
            slots={
                "doi": pack.doi,
                "paper_title": pack.title,
                "paper_url": paper_url,
                "agent_url": agent_url,
                "zenodo_doi": zenodo_doi,
            },
            evidence=[paper_url, f"https://doi.org/{zenodo_doi}", issue_url],
            draft_id=draft_id,
            outbox=outbox_path,
            env=env,
        )
    except (outbox.OutboxError, OSError) as exc:
        print(f"warning: completion notice not queued for {pack.doi}: {exc}", file=sys.stderr)
        return {
            "queued": False,
            "already_queued": False,
            "reason": "outbox_error",
            "error": str(exc),
        }

    meta = {
        "draft_id": draft["id"],
        "issue_number": issue_num,
        "issue_url": issue_url,
        "zenodo_doi": zenodo_doi,
        "paper_url": paper_url,
        "ready_to_close": True,
        "at": draft["created_at"],
    }
    _record_completion_notice_meta(pack, rel_ver, meta)
    return {
        "queued": True,
        "already_queued": False,
        "draft_id": draft["id"],
        "status": draft["status"],
        "issue_number": issue_num,
        "issue_url": issue_url,
        "paper_url": paper_url,
        "zenodo_doi": zenodo_doi,
        "ready_to_close": True,
    }


# --------------------------------------------------------------------------- Zenodo
_NC_RX = re.compile(r"non-?commercial|\bNC\b|cc-by-nc", re.I)


def html_escape(s):
    import html
    return html.escape(s, quote=False)


def license_for(pack):
    """The archive's license: CC BY 4.0, unless a data source allows only noncommercial use. The release contains
    tables derived from the data, so it can't be more open than its most restrictive source."""
    return "cc-by-nc-4.0" if any(_NC_RX.search(d.get("license", "")) for d in pack.data) else "cc-by-4.0"


def _pm(paper, before="", after=""):
    """' , PMID 43020019' style fragment, or '' when the paper has no PMID."""
    return f"{before}{paper['pmid']}{after}" if paper.get("pmid") else ""


def zenodo_metadata(reg, pack, version):
    p = pack.paper
    pub = reg.config.get("publish", {})
    base = reg.config.get("site", {}).get("base_url", DEFAULT_BASE).rstrip("/")
    rel_ids = [{"relation": "isSupplementTo", "identifier": pack.doi, "scheme": "doi", "resource_type": "publication-article"},
               {"relation": "isDocumentedBy", "identifier": f"{base}/{ids.page_path(pack.doi)}/", "scheme": "url"}]
    if p.get("pmid"):
        rel_ids.append({"relation": "isSupplementTo", "identifier": str(p["pmid"]), "scheme": "pmid", "resource_type": "publication-article"})
    for pre_d in pack.alias_dois():
        rel_ids.append({"relation": "isSupplementTo", "identifier": pre_d, "scheme": "doi", "resource_type": "publication-preprint"})
    for src in sorted({d["url"].split("/metadata/")[0] if "/metadata/" in d["url"] else d["url"] for d in pack.data})[:5]:
        rel_ids.append({"relation": "isDerivedFrom", "identifier": src, "scheme": "url"})
    gh = pub.get("github_repo") or "runpapers/runpapers"
    terms = sorted({d.get("license", "").strip() for d in pack.data if d.get("license", "").strip()}) or ["see pack/pack.toml"]
    if gh:
        rel_ids.append({"relation": "isSupplementTo", "identifier": f"https://github.com/{gh}", "scheme": "url"})
    meta = {
        "upload_type": "software",
        "title": f"RunPapers pack {pack.doi}{_pm(p, ', PMID ')}: {pack.title} ({p.get('first_author', '').split()[-1] if p.get('first_author') else ''} et al., {p.get('journal', '')} {p.get('year', '')})",
        "creators": [{"name": pub.get("creator", "RunPapers")}],
        "description": (f"<p>A verified, agent-ready pack for <a href='https://doi.org/{pack.doi}'>{pack.title}</a> "
                        f"(DOI {pack.doi}{_pm(p, ', PMID ')}). "
                        f"{pack.meta.get('pack', {}).get('summary', '')}</p><p>Any AI agent can use it to reproduce the "
                        f"paper's figures from the original data and answer new questions. The original data are not "
                        f"included: recipes download them from the original repositories. The reproduced tables and "
                        f"figures in <code>reproduced/</code> are derived from those data and stay under the source's "
                        f"terms: {html_escape('; '.join(terms))}. RunPapers' own instructions and recipes are also "
                        f"available under the MIT license at <a href='https://github.com/{gh}'>github.com/{gh}</a>.</p>"
                        f"<p><b>Files.</b> <code>{_pdf_name(pack, version)}</code> shows every reproduced panel figure "
                        f"by figure, as in the paper. <code>runpapers-{pack.slug}-v{version}.zip</code> is the whole "
                        f"pack in one folder: the same PDF, <code>pack/</code> (instructions for agents, recipes, the "
                        f"paper's numbers), <code>reproduced/</code> (every figure and table we produced) and "
                        f"<code>verification/</code> (the records behind each badge). Press Preview next to the zip "
                        f"to see every file in it without downloading. Zenodo does not keep folders, so the pack "
                        f"stays one zip.</p>"),
        "version": version,
        "license": license_for(pack),
        "keywords": ["RunPapers", pack.doi, *([f"PMID {p['pmid']}"] if p.get("pmid") else []), "reproducibility", "AI agents", "agent skills", *pack.meta.get("profile", {}).get("assays", [])[:3],
                     *pack.meta.get("profile", {}).get("tissues", [])[:2]],
        "related_identifiers": rel_ids,
        "notes": "Data terms: " + "; ".join(sorted({d.get("license", "") for d in pack.data})),
    }
    if pub.get("zenodo_community"):
        meta["communities"] = [{"identifier": pub["zenodo_community"]}]
    return meta


RDM_JSON = "application/vnd.inveniordm.v1+json"
_HTTP_RETRY_METHODS = frozenset({"GET", "PUT", "DELETE"})
_HTTP_RETRY_CODES = frozenset({500, 502, 503, 504})
_HTTP_RETRY_DELAYS = (1, 3, 7)


def _redact_token(text, tok):
    out = str(text or "")
    for secret in (tok, str(tok or "").strip()):
        if secret and len(secret) >= 4:
            out = out.replace(secret, "[REDACTED]")
            esc = secret.encode("unicode_escape").decode("ascii")
            if len(esc) >= 4:
                out = out.replace(esc, "[REDACTED]")
    return re.sub(r"(?i)(Bearer\s+)\S+", r"\1[REDACTED]", out)


def _redact_token_bytes(raw_bytes, tok):
    b = bytes(raw_bytes or b"")
    for secret in (tok, str(tok or "").strip()):
        if secret and len(secret) >= 4:
            sb = secret.encode("utf-8", errors="ignore")
            if len(sb) >= 4:
                b = b.replace(sb, b"[REDACTED]")
    return re.sub(rb"(?i)(Bearer\s+)\S+", rb"\1[REDACTED]", b)


def _zenodo_err_text(err, tok):
    if isinstance(err, urllib.error.HTTPError):
        try:
            raw_err = err.read()
        except (ValueError, OSError, http.client.HTTPException):
            raw_err = b""
        finally:
            try:
                err.close()
            except Exception:
                pass
        snippet = _redact_token_bytes(raw_err, tok)[:400]
        url_part = _redact_token(str(getattr(err, "url", "") or "").split("?")[0], tok)
        prefix = f"{url_part}: " if url_part else ""
        return f"{prefix}HTTP {err.code} {snippet!r}"
    return _redact_token(str(err), tok)[:400]


def _http(method, url, tok, data=None, ctype="application/json", raw=None, sleep_fn=None):
    if raw is not None and not isinstance(raw, (bytes, bytearray, memoryview)):
        raw = raw.read()
    body = raw if raw is not None else (json.dumps(data).encode() if data is not None else None)
    headers = {"Authorization": f"Bearer {tok}", "Content-Type": ctype, "User-Agent": f"runpapers/{__version__}"}
    if "/api/records/" in url or "/api/communities/" in url:
        # Zenodo answers `/api/records/...` in its legacy deposit format unless asked for InvenioRDM's own: reading
        # that and writing it back replaced the draft's metadata (creators, license, resource type, community gone).
        headers["Accept"] = RDM_JSON
    can_retry = str(method or "").upper() in _HTTP_RETRY_METHODS
    delays = _HTTP_RETRY_DELAYS if can_retry else ()
    sleeper = time.sleep if sleep_fn is None else sleep_fn
    for attempt in range(len(delays) + 1):
        req = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                txt = r.read()
            return json.loads(txt) if txt else {}
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read()
            except (ValueError, OSError, http.client.HTTPException):
                err_body = b""
            finally:
                try:
                    e.close()
                except Exception:
                    pass
            if can_retry and e.code in _HTTP_RETRY_CODES and attempt < len(delays):
                sleeper(delays[attempt])
                continue
            clean_url = _redact_token(url.split("?")[0], tok)
            snippet = _redact_token_bytes(err_body, tok)[:400]
            raise SystemExit(f"{method} {clean_url}: HTTP {e.code} {snippet!r}") from None
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            if can_retry and attempt < len(delays):
                sleeper(delays[attempt])
                continue
            clean_url = _redact_token(url.split("?")[0], tok)
            reason = _redact_token(str(getattr(e, "reason", None) or e), tok)[:400]
            raise SystemExit(f"{method} {clean_url}: network error ({type(e).__name__}: {reason})") from None
        except ValueError as e:
            clean_url = _redact_token(url.split("?")[0], tok)
            detail = _redact_token(str(e), tok)[:400]
            raise SystemExit(f"{method} {clean_url}: invalid response or request ({type(e).__name__}: {detail})") from None


def _persist_zenodo_draft_slot(pack, kind, draft_id, reserved_doi=None, prior_concept_doi=None):
    rel = record(pack, "release") or {"releases": []}
    z_slot = rel.setdefault("zenodo", {}).setdefault(kind, {})
    if prior_concept_doi and not z_slot.get("concept_doi"):
        z_slot["concept_doi"] = prior_concept_doi
    z_slot["draft_id"] = draft_id
    if reserved_doi is not None or "reserved_doi" not in z_slot:
        z_slot["reserved_doi"] = reserved_doi
    write_json(vdir(pack) / "release.json", rel)
    return rel


def _zenodo_set_default_preview(use_http, api, tok, rec_id, pdf_name, zip_name):
    draft = use_http("GET", f"{api}/api/records/{rec_id}/draft", tok) or {}
    legacy = {"conceptrecid", "owners", "submitted", "state"} & set(draft) or \
        {"upload_type", "access_right"} & set(draft.get("metadata") or {})
    if legacy:   # a PUT of this would replace the InvenioRDM metadata with the legacy subset
        raise SystemExit(f"Zenodo returned draft {rec_id} in its legacy format, so the preview file was not set "
                         "(the draft's metadata is intact); report this to the engineer")
    draft_payload = {k: draft[k] for k in ("pids", "metadata", "custom_fields", "access") if k in draft}
    draft_payload["files"] = {
        "enabled": True,
        "default_preview": pdf_name,
        "order": [pdf_name, zip_name],
    }
    put = use_http("PUT", f"{api}/api/records/{rec_id}/draft", tok, draft_payload) or {}
    if isinstance(put.get("metadata"), dict) and not put["metadata"].get("creators"):
        raise SystemExit(f"Zenodo draft {rec_id} lost its creators while setting the preview file; run again")
    return pdf_name


def _zenodo_attach_community(use_http, api, tok, rec_id, slug):
    """Make the draft a submission to community `slug`. InvenioRDM ignores the legacy `communities` field, so without
    this a draft published by hand on zenodo.org lands outside the community. Returns the community's id."""
    com = use_http("GET", f"{api}/api/communities/{slug}", tok) or {}
    if not com.get("id"):
        raise SystemExit(f"Zenodo community '{slug}' not found; the draft {rec_id} is made, pick the community on "
                         "zenodo.org before publishing")
    use_http("PUT", f"{api}/api/records/{rec_id}/draft/review", tok,
             {"receiver": {"community": com["id"]}, "type": "community-submission"})
    return com["id"]


def _prior_zenodo_state(rel, kind, sandbox):
    """Resolve prior Zenodo `{draft_id, deposition_id, concept_doi}` from `rel['zenodo'][kind]` or earlier releases."""
    z = dict(((rel or {}).get("zenodo") or {}).get(kind) or {})
    if z.get("deposition_id") and z.get("concept_doi"):
        return z
    tgt = "zenodo-sandbox" if sandbox else "zenodo"
    for item in reversed((rel or {}).get("releases") or []):
        if not isinstance(item, dict):
            continue
        pub_z = ((item.get("published") or {}).get(tgt)) or {}
        if not isinstance(pub_z, dict) or not pub_z:
            continue
        if not z.get("deposition_id"):
            if pub_z.get("deposition_id") is not None:
                z["deposition_id"] = pub_z["deposition_id"]
            else:
                for cand in (pub_z.get("url"), pub_z.get("doi")):
                    m = _ZENODO_NUM_RX.search(str(cand or ""))
                    if m:
                        z["deposition_id"] = int(m.group(1))
                        break
        if not z.get("concept_doi") and pub_z.get("concept_doi"):
            z["concept_doi"] = pub_z["concept_doi"]
        if z.get("deposition_id"):
            break
    return z


def _entry_pdf_label(entry, pdf_path=None):
    pages = (entry or {}).get("figures_pdf_pages")
    n_bytes = (entry or {}).get("figures_pdf_bytes")
    if not n_bytes and pdf_path is not None and Path(pdf_path).is_file():
        n_bytes = Path(pdf_path).stat().st_size
    sz = fmt_pdf_mb(n_bytes)
    bits = ["PDF"]
    if pages:
        bits.append(f"{int(pages)} page" if int(pages) == 1 else f"{int(pages)} pages")
    if sz:
        bits.append(sz)
    return f"All reproduced figures ({', '.join(bits)})"


def publish_zenodo(reg, pack, sandbox=False, publish=True, api=None, http_fn=None, sleep_fn=None):
    """Create (or add a new version to) the pack's Zenodo record, upload the figures PDF (preview) + zip, and publish."""
    if http_fn is not None:
        use_http = http_fn
    elif sleep_fn is None:
        use_http = _http
    else:
        def use_http(method, url, tok, data=None, ctype="application/json", raw=None):
            return _http(method, url, tok, data=data, ctype=ctype, raw=raw, sleep_fn=sleep_fn)
    entry = current(pack)
    if not entry:
        raise SystemExit("build the release first (`rp release build`)")
    kind = "sandbox" if sandbox else "zenodo"
    tok = token("zenodo_sandbox" if sandbox else "zenodo")
    if not tok:
        raise SystemExit(f"no {kind} token (~/.config/runpapers/{'zenodo_sandbox' if sandbox else 'zenodo'}_token)")
    api = (api or ZENODO[kind]).rstrip("/")
    rel = record(pack, "release") or {}
    z = _prior_zenodo_state(rel, kind, sandbox)
    prior_concept_doi = z.get("concept_doi")
    dep = None
    if z.get("draft_id"):   # the private draft made by a preview: publish that one (its DOI is already reserved)
        draft_id = z["draft_id"]
        try:
            dep = use_http("GET", f"{api}/api/deposit/depositions/{draft_id}", tok)
        except urllib.error.HTTPError as e:
            code = e.code
            try:
                e.close()
            except Exception:
                pass
            if code in (403, 404):
                drop_zenodo_draft(pack, sandbox=sandbox)
                raise SystemExit(
                    f"the recorded Zenodo draft {draft_id} is not in this account; it was dropped, run again"
                ) from None
            raise SystemExit(f"GET {api}/api/deposit/depositions/{draft_id}: HTTP {code}") from None
        except SystemExit as e:
            if re.search(r"\bHTTP\s+40[34]\b", str(e)):
                drop_zenodo_draft(pack, sandbox=sandbox)
                raise SystemExit(
                    f"the recorded Zenodo draft {draft_id} is not in this account; it was dropped, run again"
                ) from None
            raise
        if dep.get("submitted"):   # published by hand on zenodo.org meanwhile
            return _zenodo_done(reg, pack, entry, kind, dep, sandbox, prior_concept_doi=prior_concept_doi)
    d = release_dir(reg, pack, entry["version"])
    zpath = d / entry["zip"]
    pdf_name = entry.get("figures_pdf") or f"runpapers-{pack.slug}-v{entry['version']}-figures.pdf"
    pdf_path = d / pdf_name
    if not pdf_path.is_file():
        raise SystemExit(f"missing figures PDF {pdf_path.name}; rebuild with `rp release build`")
    if dep is None:
        if z.get("deposition_id"):   # already published once: a new version of the same record (same concept DOI)
            nv = use_http("POST", f"{api}/api/deposit/depositions/{z['deposition_id']}/actions/newversion", tok)
            if not prior_concept_doi and nv.get("conceptdoi"):
                prior_concept_doi = nv.get("conceptdoi")
            latest_url = nv["links"]["latest_draft"]
            m_draft = re.search(r"/depositions/(\d+)(?:$|[/?#])", str(latest_url))
            if m_draft:
                _persist_zenodo_draft_slot(
                    pack, kind, int(m_draft.group(1)), prior_concept_doi=prior_concept_doi
                )
            dep = use_http("GET", latest_url, tok)
        else:
            dep = use_http("POST", f"{api}/api/deposit/depositions", tok, {})
    if not prior_concept_doi and dep.get("conceptdoi"):
        prior_concept_doi = dep.get("conceptdoi")
    init_reserved = ((dep.get("metadata") or {}).get("prereserve_doi") or {}).get("doi") or z.get("reserved_doi")
    init_url = (dep.get("links") or {}).get("html")
    _persist_zenodo_draft_slot(
        pack, kind, dep["id"], reserved_doi=init_reserved, prior_concept_doi=prior_concept_doi
    )
    for f in dep.get("files", []):
        use_http("DELETE", f"{api}/api/deposit/depositions/{dep['id']}/files/{f['id']}", tok)
    # Upload the figures PDF first (first file + default_preview -> Zenodo opens directly on the figures).
    use_http("PUT", f"{dep['links']['bucket']}/{pdf_path.name}", tok, raw=pdf_path.read_bytes(), ctype="application/octet-stream")
    use_http("PUT", f"{dep['links']['bucket']}/{zpath.name}", tok, raw=zpath.read_bytes(), ctype="application/octet-stream")
    meta = json.loads((d / "zenodo.json").read_text())
    dep = use_http("PUT", f"{api}/api/deposit/depositions/{dep['id']}", tok, {"metadata": meta}) or dep
    reserved = ((dep.get("metadata") or {}).get("prereserve_doi") or {}).get("doi") or init_reserved
    draft_url = (dep.get("links") or {}).get("html") or init_url or f"{api}/uploads/{dep['id']}"
    if reserved != init_reserved:
        _persist_zenodo_draft_slot(
            pack, kind, dep["id"], reserved_doi=reserved, prior_concept_doi=prior_concept_doi
        )
    if not publish:
        warnings = []
        preview_file = None
        try:
            preview_file = _zenodo_set_default_preview(use_http, api, tok, dep["id"], pdf_path.name, zpath.name)
        except (SystemExit, urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
            warnings.append(
                f"Zenodo draft {dep['id']} uploaded, but setting default_preview ({pdf_path.name}) failed: "
                f"{_zenodo_err_text(e, tok)}"
            )
        community = reg.config.get("publish", {}).get("zenodo_community")
        attached_community = None
        if community:   # zenodo.org then offers "Publish to community" when publishing the draft
            try:
                _zenodo_attach_community(use_http, api, tok, dep["id"], community)
                attached_community = community
            except (SystemExit, urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
                warnings.append(
                    f"Zenodo draft {dep['id']} uploaded, but attaching community '{community}' failed: "
                    f"{_zenodo_err_text(e, tok)}"
                )
        out = {
            "draft_id": dep["id"],
            "reserved_doi": reserved,
            "url": draft_url,
            "preview_file": preview_file,
            "files": [pdf_path.name, zpath.name],
            "draft": True,
            **({"community": attached_community} if attached_community else {}),
            **({"warnings": warnings} if warnings else {}),
        }
        _persist_zenodo_draft_slot(
            pack, kind, dep["id"], reserved_doi=reserved, prior_concept_doi=prior_concept_doi
        )
        _mark(pack, entry["version"], ("zenodo-sandbox" if sandbox else "zenodo") + "-draft", out)
        return out
    _zenodo_set_default_preview(use_http, api, tok, dep["id"], pdf_path.name, zpath.name)
    res = use_http("POST", f"{api}/api/deposit/depositions/{dep['id']}/actions/publish", tok)
    return _zenodo_done(
        reg,
        pack,
        entry,
        kind,
        res,
        sandbox,
        prior_concept_doi=prior_concept_doi,
        preview_file=pdf_path.name,
        files=[pdf_path.name, zpath.name],
    )


def _zenodo_done(reg, pack, entry, kind, res, sandbox, prior_concept_doi=None, preview_file=None, files=None):
    concept_doi = res.get("conceptdoi") or res.get("concept_doi") or prior_concept_doi
    pdf_name = preview_file or entry.get("figures_pdf")
    out = {
        "deposition_id": res["id"],
        "doi": res.get("doi"),
        "concept_doi": concept_doi,
        "url": (res.get("links") or {}).get("record_html") or (res.get("links") or {}).get("html"),
        **({"preview_file": pdf_name} if pdf_name else {}),
        **({"files": list(files)} if files else {}),
        "draft": False,
    }
    rel = record(pack, "release") or {"releases": []}
    rel.setdefault("zenodo", {})[kind] = {"deposition_id": out["deposition_id"], "concept_doi": concept_doi}
    write_json(vdir(pack) / "release.json", rel)
    _mark(pack, entry["version"], "zenodo-sandbox" if sandbox else "zenodo", out)
    if not sandbox:
        notice = queue_completion_notice(reg, pack)
        if notice.get("queued") or notice.get("already_queued") or notice.get("reason") == "outbox_error":
            out = {**out, "completion_notice": notice}
    return out


# --------------------------------------------------------------------------- Hugging Face
def hf_card(reg, pack, version, repo_id, entry=None, private=False):
    p = pack.paper
    if entry is None:
        rel_rec = record(pack, "release") or {}
        entry = next((x for x in reversed(rel_rec.get("releases") or []) if isinstance(x, dict) and x.get("version") == version), None)
    pdf_name = (entry or {}).get("figures_pdf") or f"runpapers-{pack.slug}-v{version}-figures.pdf"
    pdf_rev = "main" if private else f"v{version}"
    pdf_url = f"https://huggingface.co/datasets/{repo_id}/resolve/{pdf_rev}/{urllib.parse.quote(pdf_name)}"
    pdf_label = _entry_pdf_label(entry)
    l1 = reg.root / "build" / "l1" / pack.slug
    tables = sorted({(f.parent.name, f.name) for f in l1.glob("*/*.csv")})
    configs = "\n".join(f"- config_name: {Path(t).stem}\n  data_files: \"reproduced/{r}/{t}\"" for r, t in tables)
    terms = sorted({d.get("license", "").strip() for d in pack.data if d.get("license", "").strip()})
    link = _terms_link(pack)
    lic = (f"license: other\nlicense_name: source-data-terms\nlicense_link: {link}" if link else "license: other")
    prof = pack.meta.get("profile", {})
    tags = ["runpapers", "agent-ready", "reproducibility", "biology",
            *[str(x).lower().replace(" ", "-") for x in (prof.get("tissues", []) + prof.get("assays", []))[:4]]]
    table_lines = "\n".join(f"- `reproduced/{r}/{t}`" for r, t in tables)
    return f"""---
{lic}
pretty_name: "RunPapers: {pack.title}"
tags: [{", ".join(dict.fromkeys(tags))}]
configs:
{configs}
---

# RunPapers pack: {pack.title}

**[{pdf_label}]({pdf_url})**

{p.get('first_author', '')} et al., *{p.get('journal', '')}* {p.get('year', '')}, DOI [{pack.doi}](https://doi.org/{pack.doi}){f", PMID [{p['pmid']}]({ids.pubmed_url(p['pmid'])})" if p.get("pmid") else ""}.
Pack version {version}.

This dataset is the agent-ready layer of a [RunPapers](https://github.com/{reg.config.get('publish', {}).get('github_repo', 'runpapers/runpapers')})
pack: the instructions any AI agent can follow (`pack/SKILL.md`), the recipes that reproduce published panels from the
original data, and the tables and figures those recipes produced (`reproduced/`), with the paper's numbers next to ours
(`reproduced/*/result.json`).

Tables (`pack/SKILL.md` explains each one):
{table_lines or "- none"}

The raw files are not re-hosted; `pack/pack.toml` lists their original locations and checksums.

**Use it from an agent:** "Use RunPapers to work with the data of DOI {pack.doi}{_pm(p, ' (PMID ', ')')}" or `{_install(reg)} get {pack.doi}`.
Website: {reg.config.get("site", {}).get("base_url", DEFAULT_BASE).rstrip("/")}/{ids.page_path(pack.doi)}/

**Terms:** the reproduced tables are derived from the original data, which stay under their source terms:
{"; ".join(terms) or "see pack/pack.toml"}. Cite the paper and the data source as those terms require.
RunPapers' own instructions and recipes are CC BY 4.0 / MIT.
{_hf_cite(pack, version, entry)}"""


def _hf_cite(pack, version, entry):
    """The pack's own citation once Zenodo has its DOI: the version DOI, and the all-versions DOI."""
    z = ((entry or {}).get("published") or {}).get("zenodo") or {}
    if not z.get("doi"):
        return ""
    allv = f" (all versions: [{z['concept_doi']}](https://doi.org/{z['concept_doi']}))" if z.get("concept_doi") else ""
    return (f"\n**Cite:** the paper (DOI [{pack.doi}](https://doi.org/{pack.doi})) and this pack: RunPapers pack for "
            f"{pack.doi}, version {version}, Zenodo, DOI [{z['doi']}](https://doi.org/{z['doi']}){allv}.\n")


def publish_hf(reg, pack, repo_id=None, private=False, run_fn=None):
    use_run = run_fn or subprocess.run
    entry = current(pack)
    if not entry:
        raise SystemExit("build the release first (`rp release build`)")
    tok = token("hf")
    if not tok:
        raise SystemExit("no Hugging Face token (~/.config/runpapers/hf_token)")
    org = reg.config.get("publish", {}).get("hf_org", "runpapers")
    repo_id = repo_id or f"{org}/{pack.slug}"
    d = release_dir(reg, pack, entry["version"])
    pdf_name = entry.get("figures_pdf") or f"runpapers-{pack.slug}-v{entry['version']}-figures.pdf"
    pdf_path = d / pdf_name
    if not pdf_path.is_file():
        raise SystemExit(f"missing figures PDF {pdf_path.name}; rebuild with `rp release build`")
    stage = d / "hf"
    if stage.exists():
        shutil.rmtree(stage)
    with zipfile.ZipFile(d / entry["zip"]) as z:
        z.extractall(stage)
    root = next(stage.iterdir())
    for stale_pdf in root.glob("runpapers-*-figures.pdf"):
        stale_pdf.unlink()
    shutil.copy2(pdf_path, root / pdf_path.name)
    (root / "README.md").write_text(hf_card(reg, pack, entry["version"], repo_id, entry=entry, private=private))
    script = (
        "import sys\nfrom huggingface_hub import HfApi\napi=HfApi(token=open(sys.argv[3]).read().strip())\n"
        "rid, folder, ver, private = sys.argv[1], sys.argv[2], sys.argv[4], sys.argv[5] == '1'\n"
        "if private and api.repo_exists(rid, repo_type='dataset') and not api.dataset_info(rid).private:\n"
        "    print('SKIP already public; a preview would change the public dataset'); sys.exit(0)\n"
        "api.create_repo(rid, repo_type='dataset', exist_ok=True, private=private)\n"
        "c=api.upload_folder(repo_id=rid, repo_type='dataset', folder_path=folder, "
        "commit_message='RunPapers pack v'+ver, delete_patterns=['*'])\n"
        "if not private:\n"
        "    api.update_repo_settings(rid, private=False, repo_type='dataset')\n"
        "    api.create_tag(rid, tag='v'+ver, repo_type='dataset', exist_ok=True)\n"
        "print(c.commit_url)\n")
    tf = stage / ".tok"
    tf.write_text(tok)
    os.chmod(tf, 0o600)
    try:
        r = use_run(
            ["uv", "run", "--quiet", "--no-project", "--with", "huggingface_hub>=0.30", "python", "-c", script,
             repo_id, str(root), str(tf), entry["version"], "1" if private else "0"],
            capture_output=True,
            text=True,
            timeout=900,
        )
    finally:
        tf.unlink(missing_ok=True)
    if r.returncode != 0:
        raise SystemExit(f"Hugging Face upload failed: {(r.stderr or r.stdout)[-600:]}")
    last = (r.stdout.strip().splitlines() or [""])[-1]
    out = {
        "repo": repo_id,
        "url": f"https://huggingface.co/datasets/{repo_id}",
        "figures_pdf": pdf_path.name,
        "private": private,
    }
    if last.startswith("SKIP"):
        return {**out, "skipped": last[5:]}
    out["commit"] = last
    if not private:
        out["tag"] = f"v{entry['version']}"
    _mark(pack, entry["version"], "huggingface-preview" if private else "huggingface", out)
    if not private:
        notice = queue_completion_notice(reg, pack)
        if notice.get("queued") or notice.get("already_queued") or notice.get("reason") == "outbox_error":
            out = {**out, "completion_notice": notice}
    return out


# --------------------------------------------------------------------------- GitHub (repository, tag, release)
def publish_github(reg, pack, run_fn=None):
    use_run = run_fn or subprocess.run
    entry = current(pack)
    if not entry:
        raise SystemExit("build the release first (`rp release build`)")
    root = str(reg.root)
    if use_run(["git", "-C", root, "remote", "get-url", "origin"], capture_output=True).returncode != 0:
        raise SystemExit("no git remote 'origin' (set up with `rp ops github-setup`)")
    bad = [f for f in prepublish_scan(reg) if f[0] == "error"]
    if bad:
        raise SystemExit("pre-publication scan failed: " + "; ".join(f"{a}: {c}" for _, a, c in bad[:5]))
    d = release_dir(reg, pack, entry["version"])
    zpath = d / entry["zip"]
    pdf_name = entry.get("figures_pdf") or f"runpapers-{pack.slug}-v{entry['version']}-figures.pdf"
    pdf_path = d / pdf_name
    if not pdf_path.is_file():
        raise SystemExit(f"missing figures PDF {pdf_path.name}; rebuild with `rp release build`")
    tag = f"pack/{pack.slug}/v{entry['version']}"
    use_run(["git", "-C", root, "add", "-A", "papers"], check=True)
    use_run(["git", "-C", root, "commit", "-q", "-m", f"{pack.doi}: release v{entry['version']}"], capture_output=True)
    use_run(["git", "-C", root, "tag", "-f", tag], check=True, capture_output=True)
    p = use_run(["git", "-C", root, "push", "-q", "origin", "main", tag], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"git push failed: {p.stderr[-400:]}")
    # The PI (2026-11-30): a pack version on GitHub is its git tag, the exact source that built it. No GitHub release:
    # Zenodo keeps the zip and the figures PDF (the citable archive), Hugging Face the browsable copy.
    repo = reg.config.get("publish", {}).get("github_repo") or "runpapers/runpapers"
    out = {"tag": tag, "url": f"https://github.com/{repo}/tree/{urllib.parse.quote(tag, safe='/')}"}

    _mark(pack, entry["version"], "github", out)
    notice = queue_completion_notice(reg, pack)
    if notice.get("queued") or notice.get("already_queued") or notice.get("reason") == "outbox_error":
        out = {**out, "completion_notice": notice}
    return out


MAIN_PR_RULESET_NAME = "main-pr-governance"
ADMIN_REPOSITORY_ROLE_ID = 5
_GH_REPO_RX = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GH_LOGIN_RX = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")


def _parse_gh_api_include(stdout_str, stderr_str, returncode):
    rem = stdout_str or ""
    status_code = None
    while rem.lstrip().startswith("HTTP/"):
        rem = rem.lstrip()
        m_sep = re.search(r"\r?\n\r?\n", rem)
        if m_sep is None:
            hdr, rem = rem, ""
        else:
            hdr, rem = rem[:m_sep.start()], rem[m_sep.end():]
        m = re.match(r"^HTTP/\S+\s+(\d{3})", hdr)
        if m:
            status_code = int(m.group(1))
    if status_code is None:
        status_code = 200 if returncode == 0 else 500
    body_txt = rem.strip()
    try:
        parsed = json.loads(body_txt) if body_txt else {}
    except ValueError:
        parsed = {"message": (stderr_str or body_txt)[:400]}
    return status_code, parsed


def github_rest_api(method, endpoint, payload=None, *, tok=None):
    """GitHub REST API (`2022-11-28`) via Bearer token or `gh api`, returning `(status, json_body)`."""
    path = endpoint.lstrip("/")
    auth_tok = tok or token("github") or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if auth_tok:
        url = f"https://api.github.com/{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Authorization": f"Bearer {auth_tok.strip()}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": f"runpapers/{__version__}",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, method=method.upper(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
                return resp.status, (json.loads(raw) if raw.strip() else {})
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")
            try:
                err_obj = json.loads(raw_err) if raw_err.strip() else {}
            except ValueError:
                err_obj = {"message": raw_err[:400]}
            return exc.code, err_obj
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SystemExit(f"GitHub API {method.upper()} /{path} failed: {exc}") from exc
    if shutil.which("gh"):
        cmd = ["gh", "api", "-i", "-X", method.upper(), path]
        inp = json.dumps(payload) if payload is not None else None
        if inp is not None:
            cmd.extend(["--input", "-"])
        proc = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=60)
        return _parse_gh_api_include(proc.stdout, proc.stderr, proc.returncode)
    raise SystemExit("GitHub authentication required (set GITHUB_TOKEN or run `gh auth login`)")


def build_main_pr_ruleset(name=MAIN_PR_RULESET_NAME):
    """PR-only `main` ruleset with `RepositoryRole` admin (`actor_id=5`) `always` bypass."""
    return {
        "name": name,
        "target": "branch",
        "enforcement": "active",
        "conditions": {"ref_name": {"include": ["refs/heads/main"], "exclude": []}},
        "bypass_actors": [{"actor_id": ADMIN_REPOSITORY_ROLE_ID, "actor_type": "RepositoryRole", "bypass_mode": "always"}],
        "rules": [
            {
                "type": "pull_request",
                "parameters": {
                    "required_approving_review_count": 1,
                    "dismiss_stale_reviews_on_push": True,
                    "require_code_owner_review": True,
                    "require_last_push_approval": False,
                    "required_review_thread_resolution": True,
                },
            },
            {
                "type": "required_status_checks",
                "parameters": {
                    "strict_required_status_checks_policy": False,
                    "do_not_enforce_on_create": False,
                    "required_status_checks": [{"context": "test"}, {"context": "packs"}],
                },
            },
            {"type": "non_fast_forward"},
            {"type": "deletion"},
        ],
    }


def configure_github_governance(repo, *, maintainer_login=None, team_slug="pi", api_fn=None):
    """Idempotently configure `@<org>/pi`, `all_external_contributors` fork approval, and `main` PR ruleset."""
    if not isinstance(repo, str) or not _GH_REPO_RX.fullmatch(repo.strip()) or ".." in repo:
        raise SystemExit(f"invalid GitHub repository {repo!r} (expected 'org/name')")
    org, repo_name = repo.strip().split("/", 1)
    api = api_fn or github_rest_api

    login = (maintainer_login or "").strip()
    if not login:
        u_code, u_body = api("GET", "user")
        if u_code != 200 or not isinstance(u_body, dict) or not str(u_body.get("login") or "").strip():
            raise SystemExit(f"cannot determine maintainer GitHub login (GET /user returned HTTP {u_code})")
        login = str(u_body["login"]).strip()
    if not _GH_LOGIN_RX.fullmatch(login):
        raise SystemExit(f"invalid GitHub maintainer login: {login!r}")

    t_code, t_body = api("GET", f"orgs/{org}/teams/{team_slug}")
    team_created = False
    if t_code == 404:
        t_code, t_body = api(
            "POST",
            f"orgs/{org}/teams",
            {"name": team_slug, "description": "Lead maintainer code-owner team", "privacy": "closed", "notification_setting": "notifications_enabled"},
        )
        team_created = True
    if t_code not in (200, 201):
        raise SystemExit(f"failed to ensure team @{org}/{team_slug}: HTTP {t_code} {t_body!r}")

    rp_code, rp_body = api("PUT", f"orgs/{org}/teams/{team_slug}/repos/{org}/{repo_name}", {"permission": "admin"})
    if rp_code not in (200, 201, 204):
        raise SystemExit(f"failed to grant @{org}/{team_slug} access to {repo}: HTTP {rp_code} {rp_body!r}")

    m_code, m_body = api(f"PUT", f"orgs/{org}/teams/{team_slug}/memberships/{urllib.parse.quote(login, safe='')}", {"role": "maintainer"})
    if m_code not in (200, 201):
        raise SystemExit(f"failed to set {login} on @{org}/{team_slug}: HTTP {m_code} {m_body!r}")

    all_members, page = [], 1
    while True:
        lm_code, lm_body = api("GET", f"orgs/{org}/teams/{team_slug}/members?per_page=100&page={page}")
        if lm_code != 200 or not isinstance(lm_body, list):
            raise SystemExit(f"failed to list @{org}/{team_slug} members: HTTP {lm_code} {lm_body!r}")
        all_members.extend(lm_body)
        if len(lm_body) < 100:
            break
        page += 1

    removed_members = []
    for member in all_members:
        mlogin = str((member or {}).get("login") or "").strip()
        if mlogin and mlogin.lower() != login.lower():
            d_code, d_body = api("DELETE", f"orgs/{org}/teams/{team_slug}/memberships/{urllib.parse.quote(mlogin, safe='')}")
            if d_code not in (200, 204):
                raise SystemExit(f"failed to remove extra member {mlogin!r} from @{org}/{team_slug}: HTTP {d_code} {d_body!r}")
            removed_members.append(mlogin)

    fa_code, fa_body = api(
        "PUT",
        f"repos/{org}/{repo_name}/actions/permissions/fork-pr-contributor-approval",
        {"approval_policy": "all_external_contributors"},
    )
    if fa_code not in (200, 204):
        raise SystemExit(f"failed to set fork PR approval policy on {repo}: HTTP {fa_code} {fa_body!r}")

    rs_list_code, rs_list = api("GET", f"repos/{org}/{repo_name}/rulesets?per_page=100")
    if rs_list_code != 200 or not isinstance(rs_list, list):
        raise SystemExit(f"failed to list rulesets on {repo}: HTTP {rs_list_code} {rs_list!r}")
    existing_rs = next((item for item in rs_list if isinstance(item, dict) and item.get("name") == MAIN_PR_RULESET_NAME), None)
    rs_payload = build_main_pr_ruleset(MAIN_PR_RULESET_NAME)
    if existing_rs and existing_rs.get("id") is not None:
        rs_code, rs_body = api("PUT", f"repos/{org}/{repo_name}/rulesets/{existing_rs['id']}", rs_payload)
        rs_action = "updated"
    else:
        rs_code, rs_body = api("POST", f"repos/{org}/{repo_name}/rulesets", rs_payload)
        rs_action = "created"
    if rs_code not in (200, 201):
        raise SystemExit(f"failed to configure {MAIN_PR_RULESET_NAME} ruleset on {repo}: HTTP {rs_code} {rs_body!r}")

    return {
        "team": f"@{org}/{team_slug}",
        "team_created": team_created,
        "maintainer": login,
        "removed_extra_members": removed_members,
        "fork_pr_approval_policy": "all_external_contributors",
        "ruleset": {
            "id": (rs_body or {}).get("id", (existing_rs or {}).get("id")),
            "name": MAIN_PR_RULESET_NAME,
            "action": rs_action,
            "target": "branch",
            "enforcement": "active",
            "require_code_owner_review": True,
            "bypass_actors": rs_payload["bypass_actors"],
        },
    }


def github_setup(reg, repo, *, maintainer_login=None, api_fn=None, governance_only=False):
    """Create the public repository (repo = 'org/name'), add it as origin, push main, turn on Pages (Actions),
    and idempotently configure `@<org>/pi`, fork PR workflow approval, and PR-only `main` rulesets."""
    root = str(reg.root)
    bad = [f for f in prepublish_scan(reg) if f[0] == "error"]
    if bad:
        raise SystemExit("pre-publication scan failed; fix first: " + "; ".join(f"{a}: {c}" for _, a, c in bad[:5]))
    url = f"https://github.com/{repo}.git"
    run_git_steps = (api_fn is None) and (not governance_only)
    if run_git_steps:
        if subprocess.run(["gh", "repo", "view", repo], capture_output=True).returncode != 0:
            r = subprocess.run(["gh", "repo", "create", repo, "--public", "--description",
                                "Verified, agent-ready packs: reproduce published papers' figures and ask new questions with your own AI agent."],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"gh repo create failed: {r.stderr[-400:]}")
        if subprocess.run(["git", "-C", root, "remote", "get-url", "origin"], capture_output=True).returncode == 0:
            subprocess.run(["git", "-C", root, "remote", "set-url", "origin", url], check=True)
        else:
            subprocess.run(["git", "-C", root, "remote", "add", "origin", url], check=True)
        subprocess.run(["gh", "auth", "setup-git"], capture_output=True)
        p = subprocess.run(["git", "-C", root, "push", "-u", "origin", "main"], capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"git push failed: {p.stderr[-400:]}")
        subprocess.run(["gh", "api", "-X", "POST", f"repos/{repo}/pages", "-f", "build_type=workflow"], capture_output=True)
    cfg_login = maintainer_login or (reg.config.get("publish") or {}).get("maintainer_login")
    gov = configure_github_governance(repo, maintainer_login=cfg_login, api_fn=api_fn)
    return {
        "repo": repo,
        "remote": url,
        "pages": f"https://{repo.split('/')[0]}.github.io/{repo.split('/')[1]}/",
        "governance": gov,
    }


# --------------------------------------------------------------------------- tool release (PyPI + MCP Registry sync)
def check_tool_version_sync(root=None):
    """Verify `pyproject.toml`, `src/runpapers/__init__.py`, and `server.json` carry the identical semver."""
    import tomllib
    repo_root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    errors = []
    versions = {}

    pyproject_path = repo_root / "pyproject.toml"
    if pyproject_path.is_file():
        versions["pyproject.toml"] = str((tomllib.loads(pyproject_path.read_text()).get("project") or {}).get("version") or "")
    else:
        errors.append("missing pyproject.toml")

    init_path = repo_root / "src" / "runpapers" / "__init__.py"
    if init_path.is_file():
        m = re.search(r'^__version__\s*=\s*"([^"]+)"', init_path.read_text(), re.MULTILINE)
        versions["__init__.py"] = m.group(1) if m else ""
    else:
        versions["__init__.py"] = __version__

    server_path = repo_root / "server.json"
    if server_path.is_file():
        srv = read_json(server_path) or {}
        versions["server.json"] = str(srv.get("version") or "")
        pkgs = srv.get("packages") or []
        versions["server.json.packages[0]"] = str((pkgs[0] if pkgs else {}).get("version") or "")
    else:
        errors.append("missing server.json")

    distinct = {v for v in versions.values() if v}
    ver = next(iter(distinct), __version__)
    if len(distinct) != 1 or any(not v for v in versions.values()):
        errors.append(f"version mismatch: {versions}")
    if ver and not re.fullmatch(r"\d+\.\d+\.\d+", ver):
        errors.append(f"version {ver!r} is not X.Y.Z semver")
    return {
        "ok": not errors,
        "version": ver,
        "tag": f"v{ver}",
        "versions": versions,
        "errors": errors,
    }


def _pypi_version_is_live(package, version):
    url = f"https://pypi.org/pypi/{package}/{version}/json"
    req = urllib.request.Request(url, headers={"User-Agent": f"runpapers/{__version__}", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read())
            return str((data.get("info") or {}).get("version") or "") == str(version)
    except (OSError, ValueError):
        return False


def switch_install_cmd_to_pypi(reg, package="runpapers", pypi_check_fn=None, require_live=True):
    """Switch `runpapers.toml` `[site] install_cmd` to `'uvx runpapers'` during the maintainer Publish flow once
    `runpapers==<version>` resolves on PyPI (never called automatically before PyPI publication)."""
    sync = check_tool_version_sync(reg.root)
    if not sync["ok"]:
        raise SystemExit("tool version check failed: " + "; ".join(sync["errors"]))
    checker = pypi_check_fn or _pypi_version_is_live
    if require_live and not checker(package, sync["version"]):
        raise SystemExit(
            f"{package}=={sync['version']} is not live on PyPI yet; push tag {sync['tag']} and wait for pypi.yml first"
        )
    cfg_path = reg.root / "runpapers.toml"
    text = cfg_path.read_text()
    new_cmd = f"uvx {package}"
    updated, n = re.subn(
        r'^(\s*install_cmd\s*=\s*)"[^"]*"',
        rf'\1"{new_cmd}"',
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n == 0:
        raise SystemExit("install_cmd not found in runpapers.toml")
    cfg_path.write_text(updated)
    import tomllib
    reg.config = tomllib.loads(updated)
    return {"version": sync["version"], "install_cmd": new_cmd, "changed": updated != text}


def publish_tool_tag(reg, version=None, push=False):
    """Validate tool version sync + privacy scan and create semver tool tag `v<version>` (pushing only on explicit
    maintainer publish; automated go-live never pushes tags)."""
    sync = check_tool_version_sync(reg.root)
    if not sync["ok"]:
        raise SystemExit("tool version check failed: " + "; ".join(sync["errors"]))
    ver = str(version or sync["version"]).lstrip("v")
    if ver != sync["version"]:
        raise SystemExit(f"requested version {ver!r} does not match synced version {sync['version']!r}")
    bad = [f for f in prepublish_scan(reg) if f[0] == "error"]
    if bad:
        raise SystemExit("pre-publication scan failed: " + "; ".join(f"{a}: {c}" for _, a, c in bad[:5]))
    tag = f"v{ver}"
    root = str(reg.root)
    subprocess.run(["git", "-C", root, "tag", "-f", tag], check=True, capture_output=True)
    if push:
        p = subprocess.run(["git", "-C", root, "push", "-q", "origin", tag], capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"git push {tag} failed: {p.stderr[-400:]}")
    return {"tag": tag, "version": ver, "pushed": bool(push)}
