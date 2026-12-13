"""Paper identifiers (canonical lowercase DOI; PMID, PMCID, and preprint DOIs as aliases)."""
import hashlib
import re
import urllib.parse

DOI_RX = re.compile(r"^10\.\d{4,9}/\S+$")
_SAFE = set("abcdefghijklmnopqrstuvwxyz0123456789.-_")
_DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/",
                 "https://www.doi.org/", "http://www.doi.org/", "dx.doi.org/", "www.doi.org/",
                 "doi.org/", "doi:", "doi ")


class IdError(ValueError):
    pass


def normalize_doi(s):
    t = (s or "").strip()
    low = t.lower()
    for p in _DOI_PREFIXES:
        if low.startswith(p):
            t = t[len(p):]
            break
    t = urllib.parse.unquote(t).strip().lower()
    if not DOI_RX.match(t):
        raise IdError(f"not a DOI: {s!r}")
    return t


def parse_id(s):
    t = (s or "").strip()
    low = t.lower()
    m = re.match(r"^(?:pmid:\s*|https?://(?:www\.)?(?:pubmed\.ncbi\.nlm\.nih\.gov|ncbi\.nlm\.nih\.gov/pubmed)/)?(\d{1,9})/?$", low)
    if m:
        return "pmid", m.group(1)
    m = re.match(r"^(?:pmcid:\s*|https?://(?:www\.)?(?:ncbi\.nlm\.nih\.gov/pmc/articles|pmc\.ncbi\.nlm\.nih\.gov/articles)/)?(pmc\d+)/?$", low)
    if m:
        return "pmcid", m.group(1).upper()
    return "doi", normalize_doi(t)


def encode_suffix(suffix):
    out = []
    for ch in suffix:
        if ch in _SAFE:
            out.append(ch)
        else:
            out.extend("%{:02X}".format(b) for b in ch.encode("utf-8"))
    return "".join(out)


def doi_relpath(doi):
    doi = normalize_doi(doi)
    prefix, suffix = doi.split("/", 1)
    return f"{prefix}/{encode_suffix(suffix)}"


def relpath_doi(rel):
    prefix, enc = rel.strip("/").split("/", 1)
    return normalize_doi(f"{prefix}/{urllib.parse.unquote(enc)}")


def doi_slug(doi):
    s = re.sub(r"[^a-z0-9]+", "-", normalize_doi(doi)).strip("-")
    if len(s) > 54:
        s = s[:45].rstrip("-") + "-" + hashlib.sha256(normalize_doi(doi).encode()).hexdigest()[:8]
    return s


def page_path(doi):
    return "papers/" + doi_slug(doi)


def skill_name(doi):
    return "runpapers-" + doi_slug(doi)


def doi_url(doi):
    return "https://doi.org/" + normalize_doi(doi)


def pubmed_url(pmid):
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def extract_doi_aliases(paper_meta, pack_meta=None, canonical_doi=None):
    p = paper_meta if isinstance(paper_meta, dict) else {}
    pk = pack_meta if isinstance(pack_meta, dict) else {}
    canon = None
    if canonical_doi:
        try:
            canon = normalize_doi(canonical_doi)
        except IdError:
            canon = None

    raw_pre = p.get("preprint_doi") if p.get("preprint_doi") else pk.get("preprint_doi")
    preprint = None
    if isinstance(raw_pre, str) and raw_pre.strip():
        try:
            cand = normalize_doi(raw_pre)
            if cand != canon:
                preprint = cand
        except IdError:
            pass

    other = []
    for raw_list in (p.get("other_dois"), pk.get("other_dois")):
        if not isinstance(raw_list, (list, tuple)):
            continue
        for item in raw_list:
            if not isinstance(item, str) or not item.strip():
                continue
            try:
                cand = normalize_doi(item)
            except IdError:
                continue
            if cand != canon and cand not in other:
                other.append(cand)

    all_aliases = []
    for d in ([preprint] if preprint else []) + other:
        if d and d != canon and d not in all_aliases:
            all_aliases.append(d)
    return preprint, other, all_aliases
