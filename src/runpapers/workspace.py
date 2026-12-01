"""`rp get`: turn a published pack into a working folder for the user's own agent (Claude Code, Codex,
Antigravity, Gemini CLI, Cursor...). The folder carries the instructions in every form agents look for
(AGENTS.md, CLAUDE.md, GEMINI.md, .claude/skills, .agents/skills), the recipes, and a link to the cached data."""
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from . import DEFAULT_BASE as _SITE, data, ids
from .registry import PACK_FILE, Pack, Registry, find_root, read_json, sha256_file, write_json

WS_FILE = ".runpapers.json"
DEFAULT_BASE = os.environ.get("RUNPAPERS_BASE", _SITE)
# The test questions are the held-out exam for naive-user tests: never copied into a user's workspace.
NOT_SHIPPED = ("evals/",)
_PRESERVE_IN_WORKSPACE = {WS_FILE, "out", "analyses", "data", ".rp-incoming"}


def shipped(rel):
    return not rel.startswith(NOT_SHIPPED)


def _clean_existing_workspace(target):
    """Remove prior pack files/skill mirrors when refreshing an existing workspace while preserving outputs and analyses."""
    if not target.is_dir() or not (target / WS_FILE).is_file():
        return
    for item in list(target.iterdir()):
        if item.name in _PRESERVE_IN_WORKSPACE:
            continue
        if item.is_symlink() or item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def find_workspace(start=None):
    p = Path(start or os.getcwd()).resolve()
    for d in [p, *p.parents]:
        if (d / WS_FILE).is_file():
            return d
    return None


def load_workspace(start=None):
    ws = find_workspace(start)
    if not ws:
        return None, None, None
    meta = read_json(ws / WS_FILE)
    return ws, Pack(ws), meta


def _fetch_bytes(url, action=None):
    req = urllib.request.Request(url, headers=data.request_headers(action=action))
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _copy_from_registry(pack, dest):
    for rel in pack.files():
        if shipped(rel):
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pack.dir / rel, dest / rel)


def _copy_from_site(base, doi, dest):
    root = f"{base.rstrip('/')}/{ids.page_path(doi)}"
    listing = json.loads(_fetch_bytes(f"{root}/pack.json", action="get"))
    for f in listing["files"]:
        rel = f["path"]
        if ".." in Path(rel).parts or rel.startswith("/"):
            raise SystemExit(f"refusing unsafe path in pack listing: {rel}")
        b = _fetch_bytes(f"{root}/pack/{rel}")
        if hashlib.sha256(b).hexdigest() != f["sha256"]:
            raise SystemExit(f"{rel}: checksum mismatch; the download was corrupted or tampered with")
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(b)
    return listing


AGENTS_MD = """# RunPapers workspace: {title}

This folder lets you (an AI agent) reproduce figures from, and answer new questions with the data of:
**{title}**, {first_author} et al., *{journal}* {year}. DOI {doi}{pmid_line}.

1. Read `SKILL.md` in full before you do anything else, and follow its guardrails.
2. Reproduce a published panel: `{rp} run <recipe>` (list panels and resource needs: `{rp} needs`). Each run downloads
   only that recipe's data files into the shared cache, then writes `out/<recipe>/` with the figure, `metrics.json`,
   and `result.json` (the paper's numbers next to ours). Show the user the figure and say plainly which numbers matched
   and which did not.
3. New questions: write scripts in `analyses/`, reading files from `data/` (see `SKILL.md` -> Data). Say what you
   computed and how sure you are; keep observation and interpretation apart.
4. Cite the paper (DOI {doi}) and the pack (RunPapers {doi} v{version}).

Data files live in the shared cache: {data_dir}
"""


def _copy_pinned_from_github_release(repo, doi, ver, dest, *, expected_sha256, zip_name=None, github_tag=None, zip_urls=None):
    if not expected_sha256:
        raise SystemExit(f"{doi} v{ver}: missing expected zip_sha256; refusing unverified archive download")
    slug = ids.doi_slug(doi)
    tags = list(dict.fromkeys([t for t in (github_tag, f"pack/{slug}/v{ver}") if t]))
    zname = zip_name or f"runpapers-{slug}-v{ver}.zip"
    cache_zip = data.cache_root() / "releases" / slug / str(ver) / zname
    raw = None
    if cache_zip.is_file():
        if sha256_file(cache_zip) == expected_sha256:
            raw = cache_zip.read_bytes()
        else:
            cache_zip.unlink(missing_ok=True)
    if raw is None:
        # index.json lists where each version's zip lives (Zenodo; a GitHub release only for BG-03 0.1.0).
        candidate_urls = [u for u in (zip_urls or []) if isinstance(u, str) and u.startswith("https://")]
        for tag in tags if not candidate_urls else ():
            for enc_tag in (urllib.parse.quote(tag, safe="/"), urllib.parse.quote(tag, safe="")):
                u = f"https://github.com/{repo}/releases/download/{enc_tag}/{urllib.parse.quote(zname)}"
                if u not in candidate_urls:
                    candidate_urls.append(u)
        for url in candidate_urls:
            try:
                raw = _fetch_bytes(url, action="get")
                if raw:
                    break
            except (OSError, urllib.error.URLError) as exc:
                if hasattr(exc, "close"):
                    try:
                        exc.close()
                    except Exception:
                        pass
                continue
        if not raw:
            raise SystemExit(f"{doi} v{ver}: release archive {zname} not found (tried {len(candidate_urls)} source(s))")
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != expected_sha256:
            raise SystemExit(
                f"{doi} v{ver}: release archive failed SHA-256 verification ({got_sha[:12]} != {expected_sha256[:12]})"
            )
        cache_zip.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = cache_zip.with_suffix(f".zip.tmp.{os.getpid()}")
        tmp_zip.write_bytes(raw)
        os.replace(tmp_zip, cache_zip)
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            wrote = False
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
                if len(parts) < 3 or parts[1] != "pack":
                    continue
                sub_parts = parts[2:]
                if any(p in (".", "..") for p in sub_parts):
                    raise SystemExit(f"refusing unsafe path in release archive: {info.filename}")
                rel = "/".join(sub_parts)
                if not shipped(rel) or rel.startswith("verify/"):
                    continue
                out_p = dest / rel
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(zf.read(info))
                wrote = True
            if not wrote or not (dest / PACK_FILE).is_file():
                raise SystemExit(f"{doi} v{ver}: release archive contained no pack files")
    except zipfile.BadZipFile as exc:
        raise SystemExit(f"{doi} v{ver}: corrupted release archive ({exc})")


def _match_index_paper(idx, kind, val):
    """Find a published paper entry in `index.json` matching `doi` (including `preprint_doi` and `other_dois`), `pmid`, or `pmcid`."""
    papers = (idx or {}).get("papers") or []
    if kind == "doi":
        for p in papers:
            if not isinstance(p, dict):
                continue
            for raw_cand in [p.get("doi"), p.get("preprint_doi"), *(p.get("other_dois") or [])]:
                if not raw_cand:
                    continue
                try:
                    if ids.normalize_doi(str(raw_cand)) == val:
                        return p
                except ids.IdError:
                    continue
        return None
    for p in papers:
        if isinstance(p, dict) and str(p.get(kind) or "").upper() == val.upper():
            return p
    return None


def get(ident, dest=None, source=None, fetch_data=False, rp_cmd=None, quiet=False, version=None, unreleased=False, **_ignored):
    """Create the workspace (latest published version by default; pass `unreleased=True` for local draft packs)."""
    raw_ident = str(ident or "").strip()
    if "@" in raw_ident and not raw_ident.startswith(("http://", "https://")):
        base_ident, inline_ver = raw_ident.rsplit("@", 1)
        if base_ident and inline_ver:
            raw_ident = base_ident
            if version is None:
                version = inline_ver
    want_ver = str(version).strip().lstrip("v") if version else None
    if want_ver and unreleased:
        raise SystemExit("cannot combine --version and --unreleased")

    use_rp_cmd = rp_cmd or os.environ.get("RUNPAPERS_RP_CMD") or ("rp" if shutil.which("rp") else "uvx runpapers")
    src = source or (str(find_root()) if find_root() else DEFAULT_BASE)
    canonical_pack_hash = None

    if src.startswith(("http://", "https://")):
        kind, val = ids.parse_id(raw_ident)
        idx = None
        matched_live = None
        if kind != "doi" or want_ver:
            idx = json.loads(_fetch_bytes(f"{src.rstrip('/')}/index.json"))
            matched_live = _match_index_paper(idx, kind, val)
            if matched_live is None:
                raise SystemExit(f"{raw_ident}: not found at {src}")
            val = matched_live["doi"]
        doi = val
        stage = Path(dest or ".").resolve() / ".rp-incoming"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        try:
            if want_ver:
                if str(matched_live.get("version")) == want_ver:
                    listing = _copy_from_site(src, doi, stage)
                    canonical_pack_hash = listing.get("pack_hash")
                else:
                    rel_list = matched_live.get("releases") or []
                    rel_entry = next(
                        (r for r in rel_list if isinstance(r, dict) and str(r.get("version")) == want_ver),
                        None,
                    )
                    if rel_entry is None:
                        raise SystemExit(f"{doi}: version {want_ver!r} has no published release at {src}")
                    gh_repo = (idx or {}).get("github_repo") or "runpapers/runpapers"
                    _copy_pinned_from_github_release(
                        gh_repo,
                        doi,
                        want_ver,
                        stage,
                        expected_sha256=str(rel_entry.get("zip_sha256") or "").strip(),
                        zip_name=rel_entry.get("zip"),
                        github_tag=rel_entry.get("github_tag"),
                        zip_urls=rel_entry.get("zip_urls"),
                    )
                    canonical_pack_hash = rel_entry.get("pack_hash")
            else:
                try:
                    listing = _copy_from_site(src, doi, stage)
                except urllib.error.HTTPError as exc:
                    err_code = exc.code
                    try:
                        exc.close()
                    except Exception:
                        pass
                    if err_code != 404:
                        raise
                    idx = json.loads(_fetch_bytes(f"{src.rstrip('/')}/index.json"))
                    matched_live = _match_index_paper(idx, "doi", doi)
                    if matched_live is None or matched_live.get("doi") == doi:
                        raise SystemExit(f"{raw_ident}: not found at {src}") from None
                    doi = matched_live["doi"]
                    listing = _copy_from_site(src, doi, stage)
                canonical_pack_hash = listing.get("pack_hash")
            pack = Pack(stage)
            target = Path(dest).resolve() if dest else Path.cwd() / pack.slug
            if target.exists() and any(p.name != ".rp-incoming" for p in target.iterdir()) and target != stage:
                if not (target / WS_FILE).is_file():
                    raise SystemExit(f"{target} exists and is not a RunPapers workspace")
            _clean_existing_workspace(target)
            target.mkdir(parents=True, exist_ok=True)
            for item in stage.iterdir():
                dst = target / item.name
                if dst.is_dir():
                    shutil.rmtree(dst)
                shutil.move(str(item), dst)
        finally:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)
    else:
        from . import release
        reg = Registry(src)
        pk = reg.pack(raw_ident)
        if unreleased:
            src_pk = pk
            canonical_pack_hash = pk.content_hash()
        else:
            mat = release.materialize_published(reg, pk, version=want_ver)
            src_pk = mat["pack"]
            canonical_pack_hash = mat["pack_hash"]
        target = Path(dest).resolve() if dest else Path.cwd() / src_pk.slug
        if target.exists() and any(target.iterdir()) and not (target / WS_FILE).is_file():
            raise SystemExit(f"{target} exists and is not a RunPapers workspace")
        _clean_existing_workspace(target)
        target.mkdir(parents=True, exist_ok=True)
        _copy_from_registry(src_pk, target)

    pack = Pack(target)
    if not canonical_pack_hash:
        canonical_pack_hash = pack.content_hash()
    dd = data.data_dir(pack.doi)
    dd.mkdir(parents=True, exist_ok=True)
    notes = []
    if fetch_data:
        _, notes = data.fetch(pack, quiet=quiet, dest_dir=dd)
    link = target / "data"
    if link.is_symlink() or link.exists():
        if link.is_symlink() or link.is_file():
            link.unlink()
    try:
        if not link.exists():
            link.symlink_to(dd, target_is_directory=True)
    except OSError:  # e.g. Windows without symlink rights: the path is in .runpapers.json and AGENTS.md
        pass
    p = pack.paper
    text = AGENTS_MD.format(title=pack.title, first_author=p.get("first_author", ""), journal=p.get("journal", ""),
                            year=p.get("year", ""), doi=pack.doi, version=pack.version, rp=use_rp_cmd, data_dir=dd,
                            pmid_line=f", PMID {p['pmid']}" if p.get("pmid") else "")
    (target / "AGENTS.md").write_text(text)
    (target / "CLAUDE.md").write_text("@AGENTS.md\n@SKILL.md\n")
    (target / "GEMINI.md").write_text(text)
    skill = (target / "SKILL.md").read_text()
    for d in (".claude/skills", ".agents/skills", ".gemini/skills"):
        sd = target / d / f"runpapers-{pack.slug}"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "SKILL.md").write_text(skill)
    (target / "analyses").mkdir(exist_ok=True)
    write_json(target / WS_FILE, {"doi": pack.doi, "version": pack.version, "pack_hash": canonical_pack_hash,
                                  "source": src, "data_dir": str(dd)})
    if not quiet:
        print(f"workspace ready: {target}", file=sys.stderr)
        for n in notes:
            print(f"note: {n}", file=sys.stderr)
    return target, notes
