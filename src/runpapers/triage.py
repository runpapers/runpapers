"""Librarian request-triage schema (`requests/triage/<DOI as a name>.toml`) and `triage lint` validator.

Every requested paper gets a public, reproducible fact audit before pack scaffolding (`rp new`): canonical lowercase
DOI and aliases (`pmid`, `pmcid`, `preprint_doi`), open vs controlled-access data sources with quoted source terms,
URLs and retrieval dates, per-panel reproducibility and compute needs, or a plain-sentence `not_possible_reason`
when no main-figure panels have usable open data.

Standard library only; runnable standalone via `python3 -m runpapers.triage lint [<doi> | --all] [--json]`.
"""
import argparse
import datetime
import json
import re
import sys
import tomllib
from pathlib import Path

from . import ids, spec
from .registry import find_root

SOURCE_ACCESS = ("open", "controlled", "missing")
PANEL_ACCESS = ("open", "controlled", "missing")
PANEL_NEEDS = ("laptop", "cluster", "gpu", "not_reproducible")

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PMID_RE = re.compile(r"^\d{1,9}$")
_PMCID_RE = re.compile(r"^PMC\d{1,12}$")

# Keep internal marker patterns concatenated so this module never self-matches repository privacy scans.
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
    r"(?:(?<![A-Za-z0-9])(?:/" + r"home/|/" + r"gpfs/|/" + r"Users/|/" + r"root/)"
    r"|~/\." + r"config\b|\." + r"config/runpapers\b"
    r"|\." + r"local/share/runpapers\b|\bprojects/" + r"runpapers/)"
)
_SECRET_TOKEN_RE = re.compile(
    r"(?:\b(?:ghp_|github_pat_|gho_|ghs_|ghu_|hf_|cfut_)[A-Za-z0-9_]{8,}\b|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BANNED_TIER_BADGE_RE = re.compile(
    r"\b(?:lite|full[- ]tier|tiers?|laptop[- ]size|badges?|agent-tested)\b|\breproduces\s*:",
    re.IGNORECASE,
)
_BANNED_STAGE_RE = re.compile(r"\bstages?\b", re.IGNORECASE)


class TriageError(RuntimeError):
    pass


def _root_path(root=None):
    if root is not None:
        return Path(root).resolve() if isinstance(root, (str, Path)) else Path(root.root).resolve()
    found = find_root()
    if found is None:
        raise TriageError("No RunPapers registry found (pass --root or set RUNPAPERS_HOME).")
    return Path(found).resolve()


def triage_dir(root=None):
    return _root_path(root) / "requests" / "triage"


def triage_path(root, doi):
    norm = ids.normalize_doi(doi)
    return triage_dir(root) / f"{ids.doi_slug(norm)}.toml"


def _valid_iso_date(val):
    if not isinstance(val, str) or not _ISO_DATE_RE.fullmatch(val):
        return False
    try:
        datetime.date.fromisoformat(val)
        return True
    except ValueError:
        return False


def _valid_https_url(val):
    if not isinstance(val, str):
        return False
    u = val.strip()
    return u.startswith("https://") and len(u) > len("https://") and not any(c.isspace() for c in u)


def _scan_privacy_and_terms(text, where, add, *, check_stage=True):
    for sev, code, msg in spec.scan_text(text, where):
        if sev == "error":
            add("error", code, msg)
        else:
            add("warn", code, msg)

    m = _TASK_ID_RE.search(text)
    if m:
        add("error", "privacy.task_id", f"{where}: internal task/decision marker {m.group(0)!r} is forbidden")
    m = _AGENT_ROLE_RE.search(text)
    if m:
        add("error", "privacy.agent", f"{where}: internal agent identifier {m.group(0)!r} is forbidden")
    m = _INTERNAL_ENV_RE.search(text)
    if m:
        add("error", "privacy.env", f"{where}: internal environment marker {m.group(0)!r} is forbidden")
    m = _LOCAL_PATH_RE.search(text)
    if m:
        add("error", "privacy.path", f"{where}: local or cluster path {m.group(0)!r} is forbidden")
    m = _SECRET_TOKEN_RE.search(text)
    if m:
        add("error", "privacy.secret", f"{where}: secret token or private key marker is forbidden")
    m = _EMAIL_RE.search(text)
    if m:
        add("error", "privacy.email", f"{where}: e-mail address {m.group(0)!r} is forbidden")
    m = _BANNED_TIER_BADGE_RE.search(text)
    if m:
        add("error", "terms.banned", f"{where}: banned tier/badge term {m.group(0)!r}")
    if check_stage:
        m = _BANNED_STAGE_RE.search(text)
        if m:
            add("error", "terms.stage", f"{where}: banned stage term {m.group(0)!r}")


def lint_file(path):
    """Validate one `requests/triage/<DOI as a name>.toml` file against the triage schema and privacy/term rules."""
    p = Path(path)
    findings = []

    def add(sev, code, msg):
        findings.append((sev, code, msg))

    if not p.is_file():
        add("error", "file.missing", f"{p}: triage file does not exist")
        return {
            "ok": False,
            "path": str(p),
            "doi": None,
            "feasible": None,
            "errors": [m for s, _, m in findings if s == "error"],
            "warnings": [m for s, _, m in findings if s == "warn"],
            "findings": findings,
            "record": None,
        }

    try:
        raw_text = p.read_text(encoding="utf-8")
    except OSError as e:
        add("error", "file.read", f"{p.name}: cannot read file: {e}")
        return {
            "ok": False,
            "path": str(p),
            "doi": None,
            "feasible": None,
            "errors": [m for s, _, m in findings if s == "error"],
            "warnings": [],
            "findings": findings,
            "record": None,
        }

    try:
        doc = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as e:
        add("error", "toml.parse", f"{p.name}: invalid TOML: {e}")
        return {
            "ok": False,
            "path": str(p),
            "doi": None,
            "feasible": None,
            "errors": [m for s, _, m in findings if s == "error"],
            "warnings": [],
            "findings": findings,
            "record": None,
        }

    # Scan full file text (masking only the published paper's own `title` string when checking bare `stage`)
    title_val = doc.get("title") if isinstance(doc.get("title"), str) else ""
    masked_for_stage = raw_text.replace(title_val, "", 1) if title_val else raw_text
    _scan_privacy_and_terms(raw_text, p.name, add, check_stage=False)
    m_stage = _BANNED_STAGE_RE.search(masked_for_stage)
    if m_stage:
        add("error", "terms.stage", f"{p.name}: banned stage term {m_stage.group(0)!r}")

    raw_doi = doc.get("doi")
    norm_doi = None
    if not isinstance(raw_doi, str) or not raw_doi.strip():
        add("error", "doi.missing", f"{p.name}: 'doi' is required")
    else:
        try:
            norm_doi = ids.normalize_doi(raw_doi)
            if raw_doi != norm_doi:
                add("error", "doi.canonical", f"{p.name}: 'doi' must be canonical lowercase {norm_doi!r}, got {raw_doi!r}")
            expected_name = f"{ids.doi_slug(norm_doi)}.toml"
            if p.name != expected_name:
                add("error", "file.name", f"{p.name}: filename must be {expected_name!r} for DOI {norm_doi!r}")
        except ids.IdError as e:
            add("error", "doi.invalid", f"{p.name}: {e}")

    # Optional identifier aliases (`pmid`, `pmcid`, `preprint_doi`, `other_dois`)
    pmid = doc.get("pmid")
    if pmid not in (None, ""):
        if not isinstance(pmid, str) or not _PMID_RE.fullmatch(pmid):
            add("error", "pmid.invalid", f"{p.name}: 'pmid' must be a string of 1-9 digits, got {pmid!r}")

    pmcid = doc.get("pmcid")
    if pmcid not in (None, ""):
        if not isinstance(pmcid, str) or not _PMCID_RE.fullmatch(pmcid):
            add("error", "pmcid.invalid", f"{p.name}: 'pmcid' must match 'PMC<digits>', got {pmcid!r}")

    preprint_doi = doc.get("preprint_doi")
    if preprint_doi not in (None, ""):
        if not isinstance(preprint_doi, str):
            add("error", "preprint_doi.invalid", f"{p.name}: 'preprint_doi' must be a string")
        else:
            try:
                norm_pre = ids.normalize_doi(preprint_doi)
                if preprint_doi != norm_pre:
                    add("error", "preprint_doi.canonical", f"{p.name}: 'preprint_doi' must be canonical lowercase {norm_pre!r}")
                elif norm_doi and norm_pre == norm_doi:
                    add("error", "preprint_doi.duplicate", f"{p.name}: 'preprint_doi' must differ from canonical 'doi'")
            except ids.IdError as e:
                add("error", "preprint_doi.invalid", f"{p.name}: invalid preprint_doi: {e}")

    other_dois = doc.get("other_dois")
    if other_dois is not None:
        if not isinstance(other_dois, list) or not all(isinstance(x, str) and x.strip() for x in other_dois):
            add("error", "other_dois.invalid", f"{p.name}: 'other_dois' must be a list of DOI strings")
        else:
            for od in other_dois:
                try:
                    nod = ids.normalize_doi(od)
                    if od != nod:
                        add("error", "other_dois.canonical", f"{p.name}: 'other_dois' entry {od!r} must be lowercase {nod!r}")
                    elif norm_doi and nod == norm_doi:
                        add("error", "other_dois.duplicate", f"{p.name}: 'other_dois' entry {nod!r} must differ from canonical 'doi'")
                except ids.IdError as e:
                    add("error", "other_dois.invalid", f"{p.name}: invalid DOI in 'other_dois': {e}")

    if not isinstance(doc.get("title"), str) or not doc["title"].strip():
        add("error", "title.missing", f"{p.name}: non-empty 'title' is required")

    checked_at = doc.get("checked_at")
    if not _valid_iso_date(checked_at):
        add("error", "checked_at.invalid", f"{p.name}: 'checked_at' must be a valid 'YYYY-MM-DD' string, got {checked_at!r}")

    est_bytes = doc.get("estimated_open_bytes")
    if isinstance(est_bytes, bool) or not isinstance(est_bytes, int) or est_bytes < 0:
        add("error", "bytes.invalid", f"{p.name}: 'estimated_open_bytes' must be an integer >= 0, got {est_bytes!r}")

    for bkey in ("feasible", "needs_cluster", "needs_gpu"):
        if not isinstance(doc.get(bkey), bool):
            add("error", f"{bkey}.invalid", f"{p.name}: {bkey!r} must be a boolean, got {doc.get(bkey)!r}")

    if "collection" in doc and doc["collection"] is not None and not isinstance(doc["collection"], str):
        add("error", "collection.invalid", f"{p.name}: 'collection' must be a string")

    feasible = doc.get("feasible") if isinstance(doc.get("feasible"), bool) else None

    sources = doc.get("sources")
    if sources is not None and (not isinstance(sources, list) or not all(isinstance(s, dict) for s in sources)):
        add("error", "sources.format", f"{p.name}: 'sources' must be an array of [[sources]] tables")
        sources_list = []
    else:
        sources_list = list(sources or [])

    for idx, src in enumerate(sources_list):
        loc = f"{p.name}:sources[{idx}]"
        if "name" in src and (not isinstance(src["name"], str) or not src["name"].strip()):
            add("error", "sources.name", f"{loc}: 'name' must be a non-empty string when provided")
        if not _valid_https_url(src.get("url")):
            add("error", "sources.url", f"{loc}: 'url' must be a valid https:// URL, got {src.get('url')!r}")
        if src.get("access") not in SOURCE_ACCESS:
            add("error", "sources.access", f"{loc}: 'access' must be one of {SOURCE_ACCESS}, got {src.get('access')!r}")
        if not isinstance(src.get("terms"), str) or not src["terms"].strip():
            add("error", "sources.terms", f"{loc}: non-empty 'terms' is required")
        if not _valid_https_url(src.get("terms_url")):
            add("error", "sources.terms_url", f"{loc}: 'terms_url' must be a valid https:// URL, got {src.get('terms_url')!r}")
        if not _valid_iso_date(src.get("retrieved_at")):
            add("error", "sources.retrieved_at", f"{loc}: 'retrieved_at' must be a valid 'YYYY-MM-DD' string, got {src.get('retrieved_at')!r}")

    panels = doc.get("panels")
    if panels is not None and (not isinstance(panels, list) or not all(isinstance(x, dict) for x in panels)):
        add("error", "panels.format", f"{p.name}: 'panels' must be an array of [[panels]] tables")
        panels_list = []
    else:
        panels_list = list(panels or [])

    open_repro_count = 0
    for idx, pan in enumerate(panels_list):
        loc = f"{p.name}:panels[{idx}]"
        if not isinstance(pan.get("figure"), str) or not pan["figure"].strip():
            add("error", "panels.figure", f"{loc}: non-empty 'figure' is required")
        if not isinstance(pan.get("reproducible"), bool):
            add("error", "panels.reproducible", f"{loc}: 'reproducible' must be a boolean")
        if pan.get("access") not in PANEL_ACCESS:
            add("error", "panels.access", f"{loc}: 'access' must be one of {PANEL_ACCESS}, got {pan.get('access')!r}")
        if pan.get("needs") not in PANEL_NEEDS:
            add("error", "panels.needs", f"{loc}: 'needs' must be one of {PANEL_NEEDS}, got {pan.get('needs')!r}")
        if "note" in pan and pan["note"] is not None and not isinstance(pan["note"], str):
            add("error", "panels.note", f"{loc}: 'note' must be a string")
        if pan.get("reproducible") is True and pan.get("access") == "open":
            if pan.get("needs") == "not_reproducible":
                add("error", "panels.needs_conflict", f"{loc}: reproducible=true panel cannot have needs='not_reproducible'")
            else:
                open_repro_count += 1

    if feasible is True:
        if "not_possible_reason" in doc and doc["not_possible_reason"] not in (None, ""):
            add(
                "error",
                "reason.contradiction",
                f"{p.name}: 'not_possible_reason' must be empty when feasible=true, got {doc['not_possible_reason']!r}",
            )
        if not sources_list:
            add("error", "sources.empty", f"{p.name}: feasible=true requires at least one [[sources]] entry")
        if not panels_list:
            add("error", "panels.empty", f"{p.name}: feasible=true requires at least one [[panels]] entry")
        elif open_repro_count < 1:
            add(
                "error",
                "panels.no_open_reproducible",
                f"{p.name}: feasible=true requires at least one [[panels]] entry with reproducible=true and access='open'",
            )
    elif feasible is False:
        reason = doc.get("not_possible_reason")
        if not isinstance(reason, str):
            add("error", "reason.missing", f"{p.name}: feasible=false requires 'not_possible_reason' string")
        else:
            r_clean = reason.strip()
            if not (10 <= len(r_clean) <= 240):
                add(
                    "error",
                    "reason.length",
                    f"{p.name}: 'not_possible_reason' must be 10..240 characters (got {len(r_clean)})",
                )
            _scan_privacy_and_terms(r_clean, f"{p.name}:not_possible_reason", add, check_stage=True)

    errors = [m for s, _, m in findings if s == "error"]
    warnings = [m for s, _, m in findings if s == "warn"]
    return {
        "ok": not errors,
        "path": str(p),
        "doi": norm_doi,
        "feasible": feasible,
        "errors": errors,
        "warnings": warnings,
        "findings": findings,
        "record": doc,
    }


def _doc_alias_keys(doc, norm_doi=None):
    """Extract normalized `(kind, value)` identifier keys claimed by a parsed triage document."""
    if not isinstance(doc, dict):
        return []
    keys = []
    seen = set()

    def push(k):
        if k not in seen:
            seen.add(k)
            keys.append(k)

    if norm_doi:
        push(("doi", norm_doi))
    pmid = doc.get("pmid")
    if isinstance(pmid, str) and _PMID_RE.fullmatch(pmid):
        push(("pmid", pmid))
    pmcid = doc.get("pmcid")
    if isinstance(pmcid, str) and _PMCID_RE.fullmatch(pmcid):
        push(("pmcid", pmcid))
    raw_other = doc.get("other_dois")
    other_list = raw_other if isinstance(raw_other, (list, tuple)) else ()
    for raw_d in [doc.get("preprint_doi"), *other_list]:
        if isinstance(raw_d, str) and raw_d.strip():
            try:
                nd = ids.normalize_doi(raw_d)
                if nd != norm_doi:
                    push(("doi", nd))
            except ids.IdError:
                pass
    return keys


def lint_triage(root, doi=None):
    """Lint one `requests/triage/<slug>.toml` (when `doi` is given) or all `requests/triage/*.toml` files."""
    rpath = _root_path(root)
    tdir = triage_dir(rpath)
    if doi is not None:
        norm = ids.normalize_doi(doi)
        target_path = triage_path(rpath, norm)
        res = lint_file(target_path)
        if res["record"] and tdir.is_dir():
            my_keys = _doc_alias_keys(res["record"], res["doi"])
            other_claims = {}
            for tf in sorted(tdir.glob("*.toml")):
                if tf.resolve() == target_path.resolve():
                    continue
                try:
                    odoc = tomllib.loads(tf.read_text(encoding="utf-8"))
                except (OSError, tomllib.TOMLDecodeError):
                    continue
                if not isinstance(odoc, dict):
                    continue
                raw_odoi = odoc.get("doi")
                odoi = None
                if isinstance(raw_odoi, str) and raw_odoi.strip():
                    try:
                        odoi = ids.normalize_doi(raw_odoi)
                    except ids.IdError:
                        odoi = None
                for ak in _doc_alias_keys(odoc, odoi):
                    other_claims.setdefault(ak, tf.name)
            for ak in my_keys:
                if ak in other_claims:
                    msg = f"{target_path.name}: duplicate {ak[0]} alias {ak[1]!r} (already claimed by {other_claims[ak]})"
                    res["errors"].append(msg)
                    res["findings"].append(("error", "alias.collision", msg))
                    res["ok"] = False
        return {
            "ok": res["ok"],
            "count": 1,
            "results": {norm: res},
            "errors": list(res["errors"]),
        }

    results = {}
    all_errors = []
    seen_dois = {}
    seen_aliases = {}
    if tdir.is_dir():
        for tf in sorted(tdir.glob("*.toml")):
            res = lint_file(tf)
            key = res["doi"] or tf.name
            if res["doi"]:
                if res["doi"] in seen_dois:
                    dup_msg = f"{tf.name}: duplicate triage DOI {res['doi']!r} (already in {seen_dois[res['doi']]})"
                    res["errors"].append(dup_msg)
                    res["findings"].append(("error", "doi.duplicate", dup_msg))
                    res["ok"] = False
                    key = f"{res['doi']}#{tf.name}"
                else:
                    seen_dois[res["doi"]] = tf.name
            for ak in _doc_alias_keys(res["record"], res["doi"]):
                owner = seen_aliases.get(ak)
                if owner and owner != tf.name:
                    if ak == ("doi", res["doi"]) and seen_dois.get(res["doi"]) == owner:
                        continue
                    dup_alias_msg = f"{tf.name}: duplicate {ak[0]} alias {ak[1]!r} (already claimed by {owner})"
                    res["errors"].append(dup_alias_msg)
                    res["findings"].append(("error", "alias.collision", dup_alias_msg))
                    res["ok"] = False
                else:
                    seen_aliases.setdefault(ak, tf.name)
            results[key] = res
            all_errors.extend(res["errors"])
    return {
        "ok": not all_errors,
        "count": len(results),
        "results": results,
        "errors": all_errors,
    }


def triage_status(root, doi):
    """Inspect pre-build triage readiness for `doi`: returns `{state, ready, feasible, path, errors, record}`."""
    norm = ids.normalize_doi(doi)
    tp = triage_path(root, norm)
    if not tp.is_file():
        return {
            "doi": norm,
            "state": "missing",
            "ready": False,
            "feasible": None,
            "path": str(tp),
            "errors": [f"missing {tp.name}"],
            "record": None,
        }
    res = lint_file(tp)
    if not res["ok"]:
        return {
            "doi": norm,
            "state": "invalid",
            "ready": False,
            "feasible": res["feasible"],
            "path": str(tp),
            "errors": res["errors"],
            "record": res["record"],
        }
    if res["feasible"] is True:
        return {
            "doi": norm,
            "state": "ready",
            "ready": True,
            "feasible": True,
            "path": str(tp),
            "errors": [],
            "record": res["record"],
        }
    return {
        "doi": norm,
        "state": "not_possible",
        "ready": False,
        "feasible": False,
        "path": str(tp),
        "errors": [],
        "record": res["record"],
    }


def load_all_triage(root):
    """Load all syntactically valid `requests/triage/*.toml` files keyed by canonical DOI."""
    tdir = triage_dir(root)
    if not tdir.is_dir():
        return {}
    out = {}
    canonical_named = set()
    for tf in sorted(tdir.glob("*.toml")):
        try:
            doc = tomllib.loads(tf.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                continue
            raw_doi = doc.get("doi")
            if not isinstance(raw_doi, str) or not raw_doi.strip():
                continue
            d = ids.normalize_doi(raw_doi)
        except (OSError, tomllib.TOMLDecodeError, ids.IdError):
            continue
        is_canonical_name = tf.name == f"{ids.doi_slug(d)}.toml"
        if d in canonical_named and not is_canonical_name:
            continue
        out[d] = doc
        if is_canonical_name:
            canonical_named.add(d)
    return out


def alias_map(root):
    """Build `(kind, normalized_value) -> canonical_doi` from `requests/triage/*.toml`."""
    amap = {}
    for d, doc in load_all_triage(root).items():
        amap[("doi", d)] = d
        raw_pmid = doc.get("pmid")
        if isinstance(raw_pmid, (str, int)) and not isinstance(raw_pmid, bool):
            pmid = str(raw_pmid).strip()
            if pmid and _PMID_RE.fullmatch(pmid):
                amap[("pmid", pmid)] = d
        raw_pmcid = doc.get("pmcid")
        if isinstance(raw_pmcid, str):
            pmcid = raw_pmcid.strip().upper()
            if _PMCID_RE.fullmatch(pmcid):
                amap[("pmcid", pmcid)] = d
        raw_other = doc.get("other_dois")
        other_list = raw_other if isinstance(raw_other, (list, tuple)) else ()
        for raw_pre in [doc.get("preprint_doi"), *other_list]:
            if isinstance(raw_pre, str) and raw_pre.strip():
                try:
                    amap[("doi", ids.normalize_doi(raw_pre))] = d
                except ids.IdError:
                    pass
    return amap


def main(argv=None, out=None, err=None):
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err

    p = argparse.ArgumentParser(
        prog="python -m runpapers.triage",
        description="Validate requests/triage/<DOI as a name>.toml files.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    s_lint = sub.add_parser("lint", help="Validate one triage file by DOI or all triage files (--all).")
    s_lint.add_argument("doi", nargs="?", help="Canonical DOI (omit with --all).")
    s_lint.add_argument("--all", action="store_true", help="Validate every requests/triage/*.toml file.")
    s_lint.add_argument("--root", help="Optional registry root directory.")
    s_lint.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    args = p.parse_args(argv)
    try:
        if args.cmd == "lint":
            if not args.all and not args.doi:
                raise TriageError("Pass a <doi> or --all to `triage lint`.")
            if args.all and args.doi:
                raise TriageError("Pass either <doi> or --all, not both.")
            res = lint_triage(args.root, doi=None if args.all else args.doi)
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True), file=out, flush=True)
            elif res["ok"]:
                print(f"ok ({res['count']} triage file(s) checked)", file=out, flush=True)
            else:
                for msg in res["errors"]:
                    print(f"error: {msg}", file=err, flush=True)
            return 0 if res["ok"] else 1
        raise TriageError(f"Unknown command: {args.cmd}")
    except (TriageError, ids.IdError) as e:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(e)}, indent=2, sort_keys=True), file=out, flush=True)
        else:
            print(f"triage error: {e}", file=err, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
