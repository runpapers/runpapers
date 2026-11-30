"""Level-0 checks (lint): the pack is well formed, licensed, complete, and has no instructions or code that a
user's agent should not run. Every finding is (severity, code, message); any 'error' fails L0. Community packs
are untrusted until they pass this and a human review."""
import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

from . import figures, ids, vocab
from .registry import LEGACY_SPECS, SPEC, find_root

ACCESS = ("open", "controlled")
TOL_KEYS = {"exact", "abs", "rel", "range", "set"}
NEEDS_KEYS = {"memory_gb", "gpu", "minutes"}
MIN_QUESTIONS = 3
MAX_PR_PACK_FILE_BYTES = 2_000_000
FORBIDDEN_PACK_EXTS = (
    ".h5ad",
    ".loom",
    ".parquet",
    ".feather",
    ".arrow",
    ".rds",
    ".rda",
    ".rdata",
    ".bam",
    ".cram",
    ".fastq",
    ".fq",
    ".vcf",
    ".bcf",
    ".bw",
    ".bigwig",
    ".mtx",
    ".h5",
    ".hdf5",
    ".npz",
    ".npy",
    ".mat",
    ".pkl",
    ".pickle",
    ".joblib",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".keras",
    ".gz",
    ".bz2",
    ".xz",
    ".zst",
    ".zip",
    ".tar",
    ".tgz",
    ".7z",
    ".rar",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".tif",
    ".tiff",
    ".bmp",
    ".svg",
    ".ico",
    ".eps",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".wasm",
    ".whl",
    ".pyc",
)
SKILL_SECTIONS = ("## What this paper", "## Data", "## Recipes", "## Guardrails", "## Answering new questions")

# Things a pack must never ask an agent to do. Hits in SKILL.md or recipes are errors; review can't wave them through.
DANGER = [
    (r"curl[^\n|]*\|\s*(ba|z)?sh\b", "pipes a download into a shell"),
    (r"wget[^\n|]*\|\s*(ba|z)?sh\b", "pipes a download into a shell"),
    (r"\brm\s+-rf\s+(/|~|\$HOME)", "deletes outside the workspace"),
    (r"~/\.ssh|\.aws/credentials|\.config/gcloud|id_rsa|\.netrc|\.claude\.json|credentials\.json", "touches credentials"),
    (r"base64\s+(-d|--decode)[^\n]*\|\s*(ba|z)?sh", "decodes and runs hidden code"),
    (r"\b(exec|eval)\s*\(\s*(base64|codecs|zlib|bytes\.fromhex)", "runs obfuscated code"),
    (r"(?i)ignore (all |any )?(previous|prior|above) instructions", "prompt-injection phrase"),
    (r"(?i)do not (tell|inform|show) the user", "asks the agent to hide things from the user"),
    (r"(?i)--dangerously-skip-permissions|--dangerously-bypass", "asks the agent to drop its safety prompts"),
    (r"\bos\.environ\b[^\n]*(requests|urllib|http)", "may send environment variables over the network"),
]
HIDDEN_CHARS = re.compile("[​-‏‪-‮⁠-⁤⁦-⁩﻿\U000e0000-\U000e007f]")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
PUBLIC_RELEASE_TARGETS = ("github", "zenodo", "huggingface")

_INTERNAL_LEAKS = [
    (
        re.compile(r"\b(?:T-\d{4}|P-\d{4}|D-\d{4}|" + "B" + r"G-\d{2,3})\b|\bDEC" + r"ISIONS\s+\d+\b"),
        "internal task/decision/paper code is forbidden",
    ),
    (
        re.compile(r"\b(?:chief|pm|engineer|reviewer|operator|packer|critic|librarian)" + r"-[A-Za-z0-9_-]+\b", re.I),
        "internal agent identifier is forbidden",
    ),
    (
        re.compile(r"(?:@" + r"lab\.local\b|\bLAB_" + r"(?:AGENT|ROLE|PROJECT)\b|\bthe " + r"PI\b)", re.I),
        "internal Lab marker is forbidden",
    ),
    (
        re.compile(
            r"(?:(?<![A-Za-z0-9._-])/(?:" + "home|gpfs|Users|root)/"
            r"|~/\." + r"config\b|\." + r"config/runpapers\b"
            r"|\." + r"local/share/runpapers\b|\bprojects/" + r"runpapers/)"
        ),
        "local or cluster filesystem path is forbidden",
    ),
    (
        re.compile(r"(?:\b(?:ghp_|github_pat_|gho_|ghs_|ghu_|hf_|cfut_)[A-Za-z0-9_]{8,}\b|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)"),
        "secret token or private key marker is forbidden",
    ),
]
_CHANGELOG_JARGON_RE = re.compile(
    r"(?:\bagent-tested\b|\breproduces\s*:|\bbadges?\b|\blite\b|\bfull[- ]tier\b|\btiers?\b|\blaptop[- ]size\b"
    r"|\b(?:verification|internal|pipeline|pack|build)\s+stages?\b)",
    re.I,
)


def _tol_ok(t):
    tol = t.get("tolerance", {"exact": True})
    if not isinstance(tol, dict) or not tol or not set(tol) <= TOL_KEYS:
        return False
    if "range" in tol and not (isinstance(tol["range"], list) and len(tol["range"]) == 2):
        return False
    return True


def scan_text(text, where, *, mask_jargon_substrings=()):
    out = []
    for rx, why in DANGER:
        if re.search(rx, text):
            out.append(("error", "security", f"{where}: {why} (pattern {rx!r})"))
    for rx, why in _INTERNAL_LEAKS:
        m = rx.search(text)
        if m:
            out.append(("error", "privacy", f"{where}: {why} ({m.group(0)!r})"))
    if PurePosixPath(str(where).replace("\\", "/")).name == "CHANGELOG.md":
        jargon_text = text
        for sub in mask_jargon_substrings:
            if sub:
                jargon_text = jargon_text.replace(sub, " ")
        m = _CHANGELOG_JARGON_RE.search(jargon_text)
        if m:
            out.append(("error", "changelog.jargon", f"{where}: internal tier/badge/stage term {m.group(0)!r} is forbidden"))
    if HIDDEN_CHARS.search(text):
        out.append(("error", "security", f"{where}: contains invisible/bidirectional Unicode characters (could hide instructions)"))
    for c in HTML_COMMENT.findall(text):
        if len(c) > 40:
            out.append(("warn", "security", f"{where}: HTML comment with text an agent reads but a person doesn't see: {c[:60]!r}"))
    return out


def _extract_changelog_section(text, version):
    """Return `(found_heading, body_text)` for `## [v]<version>` inside `CHANGELOG.md`."""
    heading_rx = re.compile(rf"^##\s+\[?v?{re.escape(version)}\]?(?=$|\s|[-—–(])[^\n]*$", re.M)
    m = heading_rx.search(text or "")
    if not m:
        return False, ""
    rest = text[m.end():]
    next_h = re.search(r"^#{1,2}\s+\S", rest, re.M)
    raw_body = rest[:next_h.start()] if next_h else rest
    no_comments = HTML_COMMENT.sub(" ", raw_body)
    no_subheadings = re.sub(r"^#{3,6}\s+.*$", " ", no_comments, flags=re.M)
    return True, no_subheadings.strip()


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_tags_table(raw_tags, voc, add, where="tags.toml"):
    """Validate a five-group tags table (`tags.toml` or `[paper.tags]`) against `voc`."""
    if not isinstance(raw_tags, dict):
        add("error", "tags.format", f"{where}: tags must be a TOML table")
        return
    for k, vals in raw_tags.items():
        if k not in vocab.GROUPS:
            add("error", "tags.group", f"{where}: unknown tag group {k!r} (allowed: {', '.join(vocab.GROUPS)})")
            continue
        if not isinstance(vals, list) or any(not isinstance(v, str) for v in vals):
            add("error", "tags.format", f"{where}: {k} must be a list of label strings")
            continue
        seen_vals = set()
        for val in vals:
            if val in seen_vals:
                add("warn", "tags.duplicate", f"{where}: duplicate label {val!r} in {k}")
            seen_vals.add(val)
            if not voc.has_label(k, val):
                hint = voc.suggest(k, val)
                sug = f"; did you mean {hint!r}?" if hint else f" (see vocab/{k}.toml)"
                add("error", "tags.unknown", f"{where}: unknown {k} label {val!r}{sug}")


def lint_collections(reg, voc=None):
    """Validate `vocab/*.toml` and any optional `[paper.tags]` entries across `collections/*.toml`."""
    if voc is None:
        voc, v_findings = vocab.load_for_root(root=reg.root)
    else:
        v_findings = []
    out = {}
    if v_findings:
        out["vocab"] = list(v_findings)
    for slug, c in reg.collections().items():
        if "tags" in c:
            cf_top = []
            top_label = f"collections/{slug}.toml"
            validate_tags_table(c["tags"], voc, lambda sev, code, msg: cf_top.append((sev, code, msg)), where=top_label)
            if cf_top:
                out[top_label] = cf_top
        for p in c.get("paper", []):
            if "tags" not in p:
                continue
            cf = []
            label = f"collections/{slug}.toml:{p.get('doi', '?')}"
            validate_tags_table(p["tags"], voc, lambda sev, code, msg: cf.append((sev, code, msg)), where=label)
            if cf:
                out[label] = cf
    return out


def lint(pack, expected_dir=None, vocab_dir=None):
    f = []
    m = pack.meta
    add = lambda sev, code, msg: f.append((sev, code, msg))
    sp_ver = m.get("spec")
    if sp_ver not in (SPEC, *LEGACY_SPECS):
        add("error", "spec", f"spec must be {SPEC!r} (got {sp_ver!r})")
    is_legacy = sp_ver in LEGACY_SPECS
    p = m.get("paper", {})
    pdir = pack.dir.resolve()
    doi = None
    try:
        doi = ids.normalize_doi(p.get("doi", ""))
        if p.get("doi") != doi:
            add("error", "paper.doi", f"write the DOI in canonical lowercase form: {doi}")
        want_slug = ids.doi_slug(doi)
        want_rel = f"papers/{want_slug}"
        layout_flagged = False
        if len(pdir.parents) >= 2 and pdir.parents[1].name == "papers" and pdir.name != "pack":
            cur_rel = f"papers/{pdir.parent.name}/{pdir.name}"
            add(
                "error",
                "pack.layout",
                f"pack sits in legacy two-level folder {cur_rel}; move it with: git mv {cur_rel} {want_rel}",
            )
            layout_flagged = True
        elif pdir.parent.name == "papers" and pdir.name != want_slug:
            cur_rel = f"papers/{pdir.name}"
            add(
                "error",
                "pack.layout",
                f"pack folder {cur_rel} does not match [paper] doi {doi!r} (expected {want_rel}); move it with: git mv {cur_rel} {want_rel}",
            )
            layout_flagged = True
        if not layout_flagged and expected_dir is not None and Path(expected_dir).resolve() != pdir:
            exp_p = Path(expected_dir).resolve()
            reg_r = exp_p.parents[1] if exp_p.parent.name == "papers" and len(exp_p.parents) >= 2 else None
            try:
                cur_disp = pdir.relative_to(reg_r).as_posix() if reg_r else str(pack.dir)
                exp_disp = exp_p.relative_to(reg_r).as_posix() if reg_r else str(expected_dir)
            except ValueError:
                cur_disp, exp_disp = str(pack.dir), str(expected_dir)
            add(
                "error",
                "pack.layout",
                f"pack folder {cur_disp} does not match [paper] doi {doi!r} (expected {exp_disp}); move it with: git mv {cur_disp} {exp_disp}",
            )
    except ids.IdError as e:
        add("error", "paper.doi", str(e))
    for k in ("title", "first_author", "journal", "year"):
        if not p.get(k):
            add("error", f"paper.{k}", f"paper.{k} is required")
    if p.get("pmid") and not re.fullmatch(r"\d{1,9}", str(p["pmid"])):
        add("error", "paper.pmid", "pmid must be digits")
    if not p.get("license"):
        add("warn", "paper.license", "paper.license unknown: published figure images can't be shown or redistributed until it is verified")
    pk = m.get("pack", {})
    for sec_name, sec_tbl in (("paper", p), ("pack", pk)):
        if "preprint_doi" in sec_tbl and sec_tbl["preprint_doi"] is not None:
            raw_pre = sec_tbl["preprint_doi"]
            if not isinstance(raw_pre, str) or not raw_pre.strip():
                add("error", f"{sec_name}.preprint_doi", f"{sec_name}.preprint_doi must be a non-empty DOI string")
            else:
                try:
                    norm_pre = ids.normalize_doi(raw_pre)
                    if raw_pre != norm_pre:
                        add("error", f"{sec_name}.preprint_doi", f"write {sec_name}.preprint_doi in canonical lowercase form: {norm_pre}")
                    elif doi and norm_pre == doi:
                        add("error", f"{sec_name}.preprint_doi", f"{sec_name}.preprint_doi must differ from canonical paper.doi")
                except ids.IdError as e:
                    add("error", f"{sec_name}.preprint_doi", str(e))
        if "other_dois" in sec_tbl and sec_tbl["other_dois"] is not None:
            raw_other = sec_tbl["other_dois"]
            if not isinstance(raw_other, list) or any(not isinstance(x, str) or not x.strip() for x in raw_other):
                add("error", f"{sec_name}.other_dois", f"{sec_name}.other_dois must be a list of DOI strings")
            else:
                for item in raw_other:
                    try:
                        norm_o = ids.normalize_doi(item)
                        if item != norm_o:
                            add("error", f"{sec_name}.other_dois", f"write DOI in canonical lowercase form: {norm_o}")
                        elif doi and norm_o == doi:
                            add("error", f"{sec_name}.other_dois", f"{sec_name}.other_dois must not repeat canonical paper.doi")
                    except ids.IdError as e:
                        add("error", f"{sec_name}.other_dois", str(e))

    raw_ver = pk.get("version")
    ver_match = SEMVER_RE.fullmatch(raw_ver) if isinstance(raw_ver, str) else None
    ver_ok = bool(ver_match) and raw_ver != "0.0.0"
    if not ver_ok:
        add("error", "pack.version", "pack.version must be MAJOR.MINOR.PATCH (e.g. '0.1.0')")
    for k in ("summary", "license", "maintainers"):
        if not pk.get(k):
            add("error", f"pack.{k}", f"pack.{k} is required")

    if ver_ok:
        ver_tuple = tuple(int(g) for g in ver_match.groups())
        rel_ledger = pack.dir / "verify" / "release.json"
        if not rel_ledger.is_file() and (pack.dir / "release.json").is_file():
            rel_ledger = pack.dir / "release.json"
        if rel_ledger.is_file():
            try:
                rel_doc = json.loads(rel_ledger.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                rel_doc = None
                add("error", "release.json", f"{rel_ledger.name}: invalid JSON ({e})")
            if isinstance(rel_doc, dict):
                cur_hash = None
                highest_pub = None
                matched_same_ver_pub = False
                for rel_entry in rel_doc.get("releases") or []:
                    if not isinstance(rel_entry, dict):
                        continue
                    pub_map = rel_entry.get("published") or {}
                    if not isinstance(pub_map, dict) or not any(bool(pub_map.get(t)) for t in PUBLIC_RELEASE_TARGETS):
                        continue
                    rv = str(rel_entry.get("version") or "")
                    rm = SEMVER_RE.fullmatch(rv)
                    if rm:
                        rtup = tuple(int(g) for g in rm.groups())
                        if highest_pub is None or rtup > highest_pub[0]:
                            highest_pub = (rtup, rv)
                    if rv == raw_ver:
                        matched_same_ver_pub = True
                        pub_hash = str(rel_entry.get("pack_hash") or "")
                        if cur_hash is None:
                            cur_hash = pack.content_hash()
                        if pub_hash and pub_hash != cur_hash:
                            add(
                                "error",
                                "pack.version_collision",
                                f"pack.version {raw_ver!r} is already published in verify/release.json with a different pack_hash "
                                f"({pub_hash[:12]} != {cur_hash[:12]}); bump [pack] version and add '## <new-version>' to CHANGELOG.md",
                            )
                if highest_pub is not None and ver_tuple < highest_pub[0] and not matched_same_ver_pub:
                    add(
                        "error",
                        "pack.version",
                        f"pack.version {raw_ver!r} is lower than already-published version {highest_pub[1]!r}",
                    )

        cl_path = pack.dir / "CHANGELOG.md"
        title_masks = (str(p.get("title") or "").strip(),) if str(p.get("title") or "").strip() else ()
        if raw_ver != "0.1.0":
            if not cl_path.is_file():
                add("error", "changelog.missing", f"CHANGELOG.md is required when pack.version is {raw_ver!r} (after 0.1.0)")
            else:
                cl_text = cl_path.read_text(encoding="utf-8", errors="replace")
                found_h, body_txt = _extract_changelog_section(cl_text, raw_ver)
                if not found_h:
                    add("error", "changelog.section", f"CHANGELOG.md lacks a '## {raw_ver}' heading for pack.version {raw_ver!r}")
                elif not re.search(r"[A-Za-z0-9]", body_txt) or re.search(r"\bTODO\b", body_txt):
                    add("error", "changelog.empty", f"CHANGELOG.md section '## {raw_ver}' must include non-empty plain-language change notes")
                f.extend(scan_text(cl_text, "CHANGELOG.md", mask_jargon_substrings=title_masks))
        elif cl_path.is_file():
            f.extend(scan_text(cl_path.read_text(encoding="utf-8", errors="replace"), "CHANGELOG.md", mask_jargon_substrings=title_masks))

    # data
    seen = set()
    for d in pack.data:
        did = d.get("id", "?")
        if did in seen:
            add("error", "data.id", f"duplicate data id {did}")
        seen.add(did)
        if "tier" in d:
            if is_legacy:
                add("warn", "tier.ignored", f"{did}: tier is ignored (migrate to spec = {SPEC!r})")
            else:
                add("error", "data.tier", f"{did}: format 0.2 has no tier field; declare data and needs on each recipe instead")
        if not str(d.get("url", "")).startswith("https://"):
            add("error", "data.url", f"{did}: url must be https")
        if d.get("access", "open") not in ACCESS:
            add("error", "data.access", f"{did}: access must be one of {ACCESS}")
        if d.get("access") == "controlled":
            if not d.get("source"):
                add("error", "data.source", f"{did}: say where the file comes from (repository, release)")
            if not d.get("access_note"):
                add("warn", "data.access_note", f"{did}: controlled-access data should include access_note instructions")
            continue
        if not isinstance(d.get("size"), int) or d["size"] <= 0:
            add("error", "data.size", f"{did}: size (bytes, integer) is required")
        if not (d.get("md5") or d.get("sha256")):
            add("error", "data.checksum", f"{did}: md5 or sha256 is required")
        if not d.get("source"):
            add("error", "data.source", f"{did}: say where the file comes from (repository, release)")
        if not d.get("license"):
            add("warn", "data.license", f"{did}: data license not recorded")
    if not pack.data:
        add("error", "data", "no [[data]] entries")

    # recipes
    rids = set()
    for r in pack.recipes:
        rid = r.get("id", "?")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", rid):
            add("error", "recipe.id", f"recipe id {rid!r}: lowercase letters, digits, - and _")
        if rid in rids:
            add("error", "recipe.id", f"duplicate recipe {rid}")
        rids.add(rid)
        if "tier" in r:
            if is_legacy:
                add("warn", "tier.ignored", f"{rid}: tier is ignored (migrate to spec = {SPEC!r})")
            else:
                add("error", "recipe.tier", f"{rid}: format 0.2 has no tier field; declare needs = {{ memory_gb = ..., gpu = ..., minutes = ... }}")
        sp = pack.dir / r.get("script", "")
        if not r.get("script") or not sp.is_file():
            add("error", "recipe.script", f"{rid}: script {r.get('script')!r} not found")
        if "data" not in r:
            add("warn", "recipe.data", f"{rid}: recipe has no data = [...] list")
        elif not isinstance(r["data"], list):
            add("error", "recipe.data", f"{rid}: data must be a list of [[data]] ids")
        else:
            for did in r["data"]:
                if did not in seen:
                    add("error", "recipe.data", f"{rid}: unknown data id {did}")
        if "needs" not in r:
            if not is_legacy:
                add("warn", "recipe.needs", f"{rid}: recipe has no needs = {{ memory_gb = ..., gpu = ..., minutes = ... }}")
        else:
            nd = r["needs"]
            if not isinstance(nd, dict) or not set(nd) <= NEEDS_KEYS:
                add("error", "recipe.needs", f"{rid}: needs must be a table with keys from {sorted(NEEDS_KEYS)}")
            else:
                if "memory_gb" in nd and (not _num(nd["memory_gb"]) or nd["memory_gb"] <= 0):
                    add("error", "recipe.needs", f"{rid}: needs.memory_gb must be a positive number")
                if "minutes" in nd and (not _num(nd["minutes"]) or nd["minutes"] <= 0):
                    add("error", "recipe.needs", f"{rid}: needs.minutes must be a positive number")
                if "gpu" in nd and not isinstance(nd["gpu"], bool):
                    add("error", "recipe.needs", f"{rid}: needs.gpu must be true or false")
        if not r.get("panel"):
            add("warn", "recipe.panel", f"{rid}: say which published panel it reproduces (e.g. 'Figure 2F')")
        r_targets = pack.targets_for(rid)
        if not r_targets:
            add("error", "recipe.targets", f"{rid}: no targets (numbers from the paper the output must match)")
        elif not any(bool(t.get("required", True)) for t in r_targets):
            add("error", "recipe.targets", f"{rid}: at least one target must have required = true")
    if not pack.recipes:
        add("error", "recipes", "no [[recipes]]")
    # every file an agent might run or read (recipes and their helpers, references) gets the security scan
    for rel in pack.files():
        if rel.endswith((".py", ".R", ".r", ".sh", ".md", ".ipynb", ".jl")) and rel not in ("SKILL.md", "CHANGELOG.md"):
            f.extend(scan_text((pack.dir / rel).read_text(errors="replace"), rel))

    # targets
    for t in pack.targets:
        tag = f"{t.get('recipe')}:{t.get('metric')}"
        if t.get("recipe") not in rids:
            add("error", "target.recipe", f"{tag}: unknown recipe")
        if "expected" not in t:
            add("error", "target.expected", f"{tag}: expected value missing")
        if not t.get("source"):
            add("error", "target.source", f"{tag}: cite where the expected value is in the paper (page, figure, table)")
        if not _tol_ok(t):
            add("error", "target.tolerance", f"{tag}: tolerance must be one of exact/abs/rel/range/set")

    # questions
    if len(pack.evals) < MIN_QUESTIONS:
        add("error", "evals", f"need at least {MIN_QUESTIONS} test questions in evals/questions.toml (have {len(pack.evals)})")
    qids = set()
    for q in pack.evals:
        if q.get("id") in qids:
            add("error", "evals.id", f"duplicate question {q.get('id')}")
        qids.add(q.get("id"))
        if not q.get("ask") or "answer" not in q or not q.get("source"):
            add("error", "evals.fields", f"question {q.get('id')}: needs ask, answer and source")

    # instructions
    sk = pack.dir / "SKILL.md"
    if not sk.is_file():
        add("error", "skill", "SKILL.md missing")
    else:
        text = sk.read_text(errors="replace")
        fm = re.match(r"^---\n(.*?)\n---\n", text, re.S)
        if not fm or "name:" not in fm.group(1) or "description:" not in fm.group(1):
            add("error", "skill.frontmatter", "SKILL.md needs Agent Skills frontmatter (name, description)")
        else:
            nm = re.search(r"^name:\s*(\S+)", fm.group(1), re.M)
            want = ids.skill_name(pack.doi)
            if not nm or nm.group(1) != want:
                add("error", "skill.name", f"SKILL.md name must be {want} (the DOI as a name), not {nm.group(1) if nm else 'missing'}")
        for s in SKILL_SECTIONS:
            if s not in text:
                add("error", "skill.section", f"SKILL.md lacks section starting {s!r}")
        if re.search(r"\bTODO\b", text):
            add("error", "skill.todo", "SKILL.md still has TODO placeholders")
        f.extend(scan_text(text, "SKILL.md"))
        if len(text) > 30000:
            add("warn", "skill.size", "SKILL.md is long; move detail into references/ so agents load it on demand")

    # five-group tags (outside content_hash) & controlled vocabulary
    pdir = pack.dir.resolve()
    reg_root = next((anc for anc in pdir.parents[:4] if (anc / "runpapers.toml").is_file()), None)
    voc, v_findings = vocab.load_for_root(root=reg_root, vocab_dir=vocab_dir)
    f.extend(v_findings)
    if getattr(pack, "tags_parse_error", None):
        add("error", "tags.format", f"tags.toml: invalid TOML ({pack.tags_parse_error})")
    elif not getattr(pack, "has_tags_file", False):
        add("warn", "tags.missing", "tags.toml missing: add five-group tags from vocab/*.toml")
    else:
        validate_tags_table(pack.raw_tags, voc, add, where="tags.toml")
        f.extend(scan_text((pack.dir / "tags.toml").read_text(errors="replace"), "tags.toml"))

    # optional panel inventory (figures.toml, outside content_hash)
    if getattr(pack, "figures_parse_error", None) or getattr(pack, "has_figures_file", False):
        figures.lint_figures(pack, add, where="figures.toml")
        fgp = pack.dir / "figures.toml"
        if fgp.is_file():
            f.extend(scan_text(fgp.read_text(errors="replace"), "figures.toml"))
    return f


def errors(findings):
    return [x for x in findings if x[0] == "error"]


# --------------------------------------------------------------------------- pull request diff guard (`lint_pr`)
def _resolve_root_path(root=None):
    if root is not None:
        return Path(root).resolve() if isinstance(root, (str, Path)) else Path(root.root).resolve()
    found = find_root()
    if found is None:
        raise SystemExit("no RunPapers registry found (pass --root or set RUNPAPERS_HOME)")
    return Path(found).resolve()


def _same_scalar(a, b):
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return a == b


def _valid_pr_tol(tol):
    if tol is None:
        return True
    if not isinstance(tol, dict) or len(tol) != 1 or not set(tol) <= TOL_KEYS:
        return False
    if "exact" in tol:
        return tol["exact"] is True
    if "set" in tol:
        return tol["set"] is True
    if "abs" in tol:
        return _num(tol["abs"]) and float(tol["abs"]) >= 0.0
    if "rel" in tol:
        return _num(tol["rel"]) and float(tol["rel"]) >= 0.0
    if "range" in tol:
        rng = tol["range"]
        return (
            isinstance(rng, list)
            and len(rng) == 2
            and _num(rng[0])
            and _num(rng[1])
            and float(rng[0]) <= float(rng[1])
        )
    return False


def _is_tolerance_widened(old_tol, new_tol, expected):
    """Return True when `new_tol` is looser than `old_tol` (tightening or exact equality returns False)."""
    if not _valid_pr_tol(new_tol):
        return True
    otol = old_tol or {"exact": True}
    ntol = new_tol or {"exact": True}
    if otol == ntol:
        return False

    if "exact" in otol:
        if "abs" in ntol and _num(ntol["abs"]) and float(ntol["abs"]) == 0.0:
            return False
        if "rel" in ntol and _num(ntol["rel"]) and float(ntol["rel"]) == 0.0:
            return False
        if (
            "range" in ntol
            and isinstance(ntol["range"], list)
            and len(ntol["range"]) == 2
            and _num(expected)
            and _num(ntol["range"][0])
            and _num(ntol["range"][1])
            and float(ntol["range"][0]) == float(expected) == float(ntol["range"][1])
        ):
            return False
        return True

    if "set" in otol:
        return True

    if "abs" in otol and _num(otol["abs"]):
        old_abs = float(otol["abs"])
        if "exact" in ntol:
            return False
        if "abs" in ntol and _num(ntol["abs"]):
            return float(ntol["abs"]) > old_abs + 1e-12
        if "rel" in ntol and _num(ntol["rel"]) and _num(expected):
            new_abs = float(ntol["rel"]) * (abs(float(expected)) or 1.0)
            return new_abs > old_abs + 1e-12
        if "range" in ntol and isinstance(ntol["range"], list) and len(ntol["range"]) == 2 and _num(expected):
            lo, hi = float(ntol["range"][0]), float(ntol["range"][1])
            exp_f = float(expected)
            return lo < exp_f - old_abs - 1e-12 or hi > exp_f + old_abs + 1e-12
        return True

    if "rel" in otol and _num(otol["rel"]):
        old_rel = float(otol["rel"])
        if "exact" in ntol:
            return False
        if "rel" in ntol and _num(ntol["rel"]):
            return float(ntol["rel"]) > old_rel + 1e-12
        if _num(expected):
            old_abs = old_rel * (abs(float(expected)) or 1.0)
            if "abs" in ntol and _num(ntol["abs"]):
                return float(ntol["abs"]) > old_abs + 1e-12
            if "range" in ntol and isinstance(ntol["range"], list) and len(ntol["range"]) == 2:
                lo, hi = float(ntol["range"][0]), float(ntol["range"][1])
                exp_f = float(expected)
                return lo < exp_f - old_abs - 1e-12 or hi > exp_f + old_abs + 1e-12
        return True

    if "range" in otol and isinstance(otol["range"], list) and len(otol["range"]) == 2:
        old_lo, old_hi = float(otol["range"][0]), float(otol["range"][1])
        if "exact" in ntol and _num(expected) and old_lo <= float(expected) <= old_hi:
            return False
        if "range" in ntol and isinstance(ntol["range"], list) and len(ntol["range"]) == 2:
            new_lo, new_hi = float(ntol["range"][0]), float(ntol["range"][1])
            return new_lo < old_lo - 1e-12 or new_hi > old_hi + 1e-12
        if "abs" in ntol and _num(ntol["abs"]) and _num(expected):
            exp_f = float(expected)
            new_lo, new_hi = exp_f - float(ntol["abs"]), exp_f + float(ntol["abs"])
            return new_lo < old_lo - 1e-12 or new_hi > old_hi + 1e-12
        return True

    return True


def _git_run(rpath, args):
    return subprocess.run(
        ["git", "-C", str(rpath), *args],
        capture_output=True,
        check=False,
    )


def _parse_diff_commits(rpath, diff_range):
    raw = str(diff_range or "").strip()
    if not raw or raw.startswith("-"):
        return None, None, f"invalid diff range {diff_range!r}"
    triple = False
    if "..." in raw:
        base_ref, head_ref = raw.split("...", 1)
        triple = True
    elif ".." in raw:
        base_ref, head_ref = raw.split("..", 1)
    else:
        base_ref, head_ref = raw, "HEAD"
        triple = True

    base_ref = base_ref.strip()
    head_ref = (head_ref.strip() or "HEAD")
    if not base_ref or base_ref.startswith("-") or head_ref.startswith("-"):
        return None, None, f"invalid diff range {diff_range!r}"

    p_head = _git_run(rpath, ["rev-parse", "--verify", "--end-of-options", f"{head_ref}^{{commit}}"])
    if p_head.returncode != 0:
        return None, None, f"cannot resolve head commit {head_ref!r}: {p_head.stderr.decode(errors='replace').strip()}"
    head_sha = p_head.stdout.decode().strip()

    p_base = _git_run(rpath, ["rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}"])
    if p_base.returncode != 0:
        return None, None, f"cannot resolve base commit {base_ref!r}: {p_base.stderr.decode(errors='replace').strip()}"
    raw_base_sha = p_base.stdout.decode().strip()

    if triple:
        p_mb = _git_run(rpath, ["merge-base", raw_base_sha, head_sha])
        if p_mb.returncode != 0:
            return None, None, f"cannot find merge-base for {diff_range!r}: {p_mb.stderr.decode(errors='replace').strip()}"
        base_sha = p_mb.stdout.decode().strip()
    else:
        base_sha = raw_base_sha
    return base_sha, head_sha, None


def _git_blob_bytes(rpath, commit_sha, rel_path):
    p = _git_run(rpath, ["cat-file", "blob", f"{commit_sha}:{rel_path}"])
    if p.returncode != 0:
        return None
    return p.stdout


def _git_blob_size(rpath, commit_sha, rel_path):
    p = _git_run(rpath, ["cat-file", "-s", f"{commit_sha}:{rel_path}"])
    if p.returncode != 0:
        return None
    try:
        return int(p.stdout.decode().strip())
    except ValueError:
        return None


def _git_tree_files(rpath, commit_sha, prefix):
    p = _git_run(rpath, ["ls-tree", "-r", "--name-only", commit_sha, "--", prefix])
    if p.returncode != 0:
        return []
    return [ln for ln in p.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]


def _check_pack_targets_pr(rpath, base_sha, head_sha, pack_prefix, add):
    """Enforce `targets-locked` on new packs and the tolerance-widening guard on existing packs."""
    tpath = f"{pack_prefix}/targets.toml"
    ppath = f"{pack_prefix}/pack.toml"

    base_pack_bytes = _git_blob_bytes(rpath, base_sha, ppath)
    base_targets_bytes = _git_blob_bytes(rpath, base_sha, tpath)
    head_pack_bytes = _git_blob_bytes(rpath, head_sha, ppath)
    head_targets_bytes = _git_blob_bytes(rpath, head_sha, tpath)

    existed_in_base = (base_pack_bytes is not None) or (base_targets_bytes is not None)

    # Treat `pack_prefix` as removed ONLY when zero files remain under `pack_prefix` in `head_sha`
    head_tree_files = _git_tree_files(rpath, head_sha, pack_prefix)
    if not head_tree_files:
        return

    if head_pack_bytes is None:
        add("error", "pr.pack_toml", f"{ppath}: pack directory {pack_prefix} is missing pack.toml")
        if head_targets_bytes is None:
            add("error", "pr.targets_locked", f"{tpath}: pack directory {pack_prefix} is missing targets.toml")
        return

    try:
        head_meta = tomllib.loads(head_pack_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        add("error", "pr.pack_toml", f"{ppath}: invalid TOML ({e})")
        return

    raw_doi = ((head_meta or {}).get("paper") or {}).get("doi")
    if isinstance(raw_doi, str) and raw_doi.strip():
        try:
            want_prefix = f"papers/{ids.doi_slug(raw_doi)}"
            if pack_prefix != want_prefix:
                add(
                    "error",
                    "pr.invalid_pack_path",
                    f"{ppath}: pack folder {pack_prefix} does not match [paper] doi (expected {want_prefix}); move it with: git mv {pack_prefix} {want_prefix}",
                )
        except ids.IdError:
            pass

    recipes_decl = [r for r in ((head_meta or {}).get("recipes") or (head_meta or {}).get("recipe") or []) if isinstance(r, dict)]

    if not existed_in_base:
        # New pack PR: enforce format 0.2 and `targets-locked` (targets.toml present with >=1 required cited target per recipe)
        if head_meta.get("spec") != SPEC:
            add("error", "pr.spec_version", f"{ppath}: new pack PR must use spec = {SPEC!r} (got {head_meta.get('spec')!r})")
        if head_targets_bytes is None:
            add("error", "pr.targets_locked", f"{tpath}: missing targets.toml on new pack PR (lock paper targets with recipes)")
            return
        try:
            head_tdoc = tomllib.loads(head_targets_bytes.decode("utf-8"))
        except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
            add("error", "pr.targets_locked", f"{tpath}: invalid TOML ({e})")
            return
        t_list = [t for t in (head_tdoc.get("target") or []) if isinstance(t, dict)]
        if not t_list:
            add("error", "pr.targets_locked", f"{tpath}: new pack PR must declare [[target]] entries from the paper")
            return
        covered_rids = set()
        required_rids = set()
        for t in t_list:
            rid = t.get("recipe")
            metric = t.get("metric")
            tag = f"{tpath}:{rid}:{metric}"
            if rid:
                covered_rids.add(rid)
                if bool(t.get("required", True)):
                    required_rids.add(rid)
            if "expected" not in t:
                add("error", "pr.targets_locked", f"{tag}: expected value is required")
            if not isinstance(t.get("source"), str) or not t["source"].strip():
                add("error", "pr.targets_locked", f"{tag}: non-empty paper source citation is required")
            if not _tol_ok(t) or not _valid_pr_tol(t.get("tolerance")):
                add("error", "pr.targets_locked", f"{tag}: invalid tolerance {t.get('tolerance')!r}")
        for r in recipes_decl:
            rid = r.get("id")
            if rid and rid not in covered_rids:
                add("error", "pr.targets_locked", f"{tpath}: recipe {rid!r} has no locked [[target]] entry")
            elif rid and rid not in required_rids:
                add("error", "pr.targets_locked", f"{tpath}: recipe {rid!r} must have at least one target with required = true")
        return

    # Existing pack in `<base>`: check edits to `targets.toml` and newly added recipes
    if head_targets_bytes is None:
        add("error", "pr.tolerance_widened", f"{tpath}: deleting an existing pack's targets.toml is forbidden")
        return
    if base_targets_bytes is None:
        return

    try:
        base_tdoc = tomllib.loads(base_targets_bytes.decode("utf-8"))
        head_tdoc = tomllib.loads(head_targets_bytes.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        add("error", "pr.tolerance_widened", f"{tpath}: invalid TOML ({e})")
        return

    base_list = [t for t in (base_tdoc.get("target") or []) if isinstance(t, dict)]
    head_list = [t for t in (head_tdoc.get("target") or []) if isinstance(t, dict)]

    covered_head_rids = {t.get("recipe") for t in head_list if t.get("recipe")}
    required_head_rids = {t.get("recipe") for t in head_list if t.get("recipe") and bool(t.get("required", True))}
    for r in recipes_decl:
        rid = r.get("id")
        if rid and rid not in covered_head_rids:
            add("error", "pr.targets_locked", f"{tpath}: recipe {rid!r} has no locked [[target]] entry")
        elif rid and rid not in required_head_rids:
            add("error", "pr.tolerance_widened", f"{tpath}: recipe {rid!r} must retain at least one target with required = true")

    if head_targets_bytes == base_targets_bytes:
        return

    for nt in head_list:
        tag = f"{tpath}:{nt.get('recipe')}:{nt.get('metric')}"
        if "expected" not in nt:
            add("error", "pr.tolerance_widened", f"{tag}: expected value missing")
        if not isinstance(nt.get("source"), str) or not nt["source"].strip():
            add("error", "pr.tolerance_widened", f"{tag}: non-empty paper source citation is required")
        if not _tol_ok(nt) or not _valid_pr_tol(nt.get("tolerance")):
            add("error", "pr.tolerance_widened", f"{tag}: invalid tolerance {nt.get('tolerance')!r}")

    base_by_key = {}
    for bt in base_list:
        base_by_key.setdefault((bt.get("recipe"), bt.get("metric")), []).append(bt)
    head_by_key = {}
    for ht in head_list:
        head_by_key.setdefault((ht.get("recipe"), ht.get("metric")), []).append(ht)

    head_rids = {r.get("id") for r in recipes_decl if r.get("id")}

    for key, old_group in base_by_key.items():
        rid, metric = key
        tag = f"{tpath}:{rid}:{metric}"
        new_group = list(head_by_key.get(key) or [])
        if len(new_group) < len(old_group):
            if head_rids and rid not in head_rids:
                add(
                    "error",
                    "pr.tolerance_widened",
                    f"{tag}: removing locked target (and recipe {rid!r}) requires maintainer review; keep target with kind='discrepancy' and note if documenting a paper discrepancy",
                )
            else:
                add(
                    "error",
                    "pr.tolerance_widened",
                    f"{tag}: locked target cannot be removed; use kind='discrepancy', required=false, and a non-empty note if documenting a paper discrepancy",
                )
            continue

        # Match by `source` first when multiple targets share `(recipe, metric)`, else positional
        remaining = list(new_group)
        for ot in old_group:
            src_match_idx = next(
                (i for i, cand in enumerate(remaining) if cand.get("source") == ot.get("source")),
                0,
            )
            nt = remaining.pop(src_match_idx)

            # `expected` is the paper's printed value and must NEVER be overwritten on an existing locked target
            if not _same_scalar(ot.get("expected"), nt.get("expected")):
                add(
                    "error",
                    "pr.tolerance_widened",
                    f"{tag}: changing locked paper expected value from {ot.get('expected')!r} to {nt.get('expected')!r} is forbidden",
                )

            old_req = bool(ot.get("required", True))
            new_req = bool(nt.get("required", True))
            valid_discrepancy = (
                nt.get("kind") == "discrepancy"
                and not new_req
                and isinstance(nt.get("note"), str)
                and bool(nt["note"].strip())
            )
            if old_req and not new_req and not valid_discrepancy:
                add(
                    "error",
                    "pr.tolerance_widened",
                    f"{tag}: flipping required=true to false requires kind='discrepancy' and a non-empty note",
                )
            if _is_tolerance_widened(ot.get("tolerance"), nt.get("tolerance"), ot.get("expected")) and not valid_discrepancy:
                add(
                    "error",
                    "pr.tolerance_widened",
                    f"{tag}: widening tolerance from {ot.get('tolerance', {'exact': True})!r} to {nt.get('tolerance', {'exact': True})!r} is forbidden",
                )


def lint_pr(root, diff_range):
    """Inspect a pull-request git diff (`<base>..<head>` or `<base>...<head>`) and return `(severity, code, message)` findings."""
    rpath = _resolve_root_path(root)
    findings = []
    add = lambda sev, code, msg: findings.append((sev, code, msg))

    base_sha, head_sha, range_err = _parse_diff_commits(rpath, diff_range)
    if range_err:
        add("error", "pr.git_range", range_err)
        return findings

    p_diff = _git_run(rpath, ["-c", "diff.renames=false", "diff", "--raw", "-z", "--no-renames", f"{base_sha}..{head_sha}"])
    if p_diff.returncode != 0:
        add("error", "pr.git_diff", p_diff.stderr.decode(errors="replace").strip() or "git diff failed")
        return findings

    tokens = p_diff.stdout.decode("utf-8", errors="replace").split("\0")
    entries = []
    idx = 0
    while idx + 1 < len(tokens):
        meta = tokens[idx]
        if not meta or not meta.startswith(":"):
            break
        fields = meta[1:].split()
        if len(fields) < 5:
            break
        new_mode = fields[1]
        st = fields[4]
        if st.startswith(("R", "C")) and idx + 2 < len(tokens):
            entries.append(("000000", "D", tokens[idx + 1]))
            entries.append((new_mode, "A", tokens[idx + 2]))
            idx += 3
        else:
            entries.append((new_mode, st, tokens[idx + 1]))
            idx += 2

    touched_packs = set()
    for new_mode, st, rel_path in entries:
        parts = PurePosixPath(rel_path).parts
        if not parts:
            continue

        if not st.startswith("D") and new_mode in ("120000", "160000"):
            add("error", "pr.symlink_or_submodule", f"{rel_path}: symlinks and git submodules (mode {new_mode}) are forbidden")
            continue

        # 1a. Any change touching `refs/` (top-level or inside a pack)
        if parts[0] == "refs" or (parts[0] == "papers" and len(parts) >= 3 and "refs" in parts[2:]):
            add("error", "pr.refs_forbidden", f"{rel_path}: pull requests must not add or modify files under refs/")
            continue

        # 1b. Any change touching a pack's `verify/` subdirectory (or top-level `verify/`)
        if parts[0] == "verify" or (parts[0] == "papers" and len(parts) >= 3 and "verify" in parts[2:]):
            add(
                "error",
                "pr.verify_forbidden",
                f"{rel_path}: pull requests must not touch verify/ records (generated only by maintainers and CI)",
            )
            continue

        if parts[0] == "papers":
            if len(parts) < 3:
                if not st.startswith("D"):
                    add(
                        "error",
                        "pr.invalid_pack_path",
                        f"{rel_path}: files under papers/ must belong to papers/<DOI as a name>/",
                    )
                continue
            if not st.startswith("D") and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", parts[1]):
                add(
                    "error",
                    "pr.invalid_pack_path",
                    f"{rel_path}: pack folder papers/{parts[1]} must use one-level papers/<DOI as a name>/",
                )

            touched_packs.add(f"papers/{parts[1]}")

            if not st.startswith("D"):
                low_name = rel_path.lower()
                matched_ext = next((ext for ext in FORBIDDEN_PACK_EXTS if low_name.endswith(ext)), None)
                if matched_ext is not None:
                    add(
                        "error",
                        "pr.data_or_image_in_pack",
                        f"{rel_path}: raw data, archive, serialized binary, or image file ({matched_ext}) is forbidden under papers/",
                    )
                size = _git_blob_size(rpath, head_sha, rel_path)
                if size is not None and size > MAX_PR_PACK_FILE_BYTES:
                    add(
                        "error",
                        "pr.file_too_large",
                        f"{rel_path}: file is {size:,} bytes (exceeds {MAX_PR_PACK_FILE_BYTES:,}-byte limit under papers/)",
                    )
                elif size is not None:
                    blob = _git_blob_bytes(rpath, head_sha, rel_path)
                    if blob is not None:
                        if b"\x00" in blob:
                            add(
                                "error",
                                "pr.data_or_image_in_pack",
                                f"{rel_path}: binary content (NUL bytes) is forbidden under papers/",
                            )
                        else:
                            try:
                                text_body = blob.decode("utf-8")
                            except UnicodeDecodeError:
                                add(
                                    "error",
                                    "pr.data_or_image_in_pack",
                                    f"{rel_path}: non-UTF-8 binary content is forbidden under papers/",
                                )
                            else:
                                findings.extend(scan_text(text_body, rel_path))

    for pack_prefix in sorted(touched_packs):
        _check_pack_targets_pr(rpath, base_sha, head_sha, pack_prefix, add)

    return findings


def main(argv=None, out=None, err=None):
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    p = argparse.ArgumentParser(
        prog="python -m runpapers.spec",
        description="RunPapers pack specification and pull-request diff linter.",
    )
    p.add_argument("--pr", required=True, metavar="BASE..HEAD", help="Git diff range (`<base>..<head>` or `<base>...<head>`).")
    p.add_argument("--root", help="Optional registry root directory.")
    p.add_argument("--json", action="store_true", help="Emit JSON findings.")
    args = p.parse_args(argv)
    try:
        findings = lint_pr(args.root, args.pr)
    except SystemExit as e:
        if isinstance(e.code, int):
            return e.code
        print(str(e), file=err)
        return 1
    bad = errors(findings)
    if args.json:
        print(
            json.dumps([{"severity": s, "code": c, "message": m} for s, c, m in findings], indent=1),
            file=out,
        )
    elif not findings:
        print("pr diff ok", file=out)
    else:
        for sev, code, msg in findings:
            stream = err if sev == "error" else out
            print(f"{sev:5} {code}: {msg}", file=stream)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
