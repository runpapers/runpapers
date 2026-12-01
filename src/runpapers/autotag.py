"""Tags for requested papers outside a curated collection, with no AI: the paper's PubMed record (MeSH headings,
author keywords, title, abstract) matched against the controlled vocabulary in `vocab/`.

Only terms already in the vocabulary are ever assigned, so tags stay the same five filterable groups everywhere.
Matching is deliberately strict: short or generic synonyms that name many things in free text ("AD", "brain",
"spatial", "control") are skipped, species come from MeSH when PubMed has indexed the paper, and "None (healthy
donors)" and Collection are never guessed. Curated collection tags always win over these."""
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from . import vocab

EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
MAX_PER_GROUP = 6
SKIP_GROUPS = ("collection",)
SKIP_SLUGS = {("disease", "none")}
# Synonyms that are right inside a curated record but too broad in an abstract.
SKIP_SYNONYMS = {
    s.lower() for s in (
        "brain", "cortex", "spatial", "control", "normal", "healthy", "tau", "amyloid", "iPSC", "hESC",
        "organoid", "organoids", "nociception", "electrophysiology", "patch clamp", "morphoelectric",
        "DNA methylation", "methylome", "ATAC-seq", "chromatin accessibility", "MRI", "histology",
        "multiome", "subcortex", "psychosis", "bipolar", "depression", "seizure", "Macaca", "Callithrix", "Saimiri",
        "nonhuman primate", "rhesus", "Parkinson", "Alzheimer", "Huntington", "dorsal horn", "ventral horn",
    )
}
# MeSH organism headings (exact) to species slugs.
MESH_SPECIES = {
    "humans": "human",
    "mice": "mouse", "mice, inbred c57bl": "mouse", "mice, transgenic": "mouse", "mice, knockout": "mouse",
    "rats": "rat", "rats, sprague-dawley": "rat", "rats, wistar": "rat",
    "macaca mulatta": "macaque", "macaca fascicularis": "macaque", "macaca nemestrina": "macaque", "macaca": "macaque",
    "callithrix": "marmoset",
    "saimiri": "squirrel-monkey",
}


def _ua():
    from .data import UA
    return UA


_last_call = [0.0]


def fetch_pubmed(pmid, timeout=30, tries=3):
    """One PubMed record as plain fields: title, abstract, mesh (descriptor names), keywords; {} when PubMed has no
    such record. Stays under NCBI's 3 requests a second and retries a busy or failed call; raises OSError when PubMed
    can't be reached, so the paper is tagged again at the next sync instead of from its title alone."""
    url = EFETCH + urllib.parse.urlencode({"db": "pubmed", "id": str(pmid), "retmode": "xml"})
    req = urllib.request.Request(url, headers={"User-Agent": _ua()})
    err = None
    for i in range(tries):
        wait = _last_call[0] + 0.4 - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            try:
                return parse_pubmed_xml(raw)
            except ET.ParseError:
                return {}
        except OSError as ex:   # includes HTTP 429 / 5xx and timeouts
            err = ex
            time.sleep(1.5 * (i + 1))
    raise OSError(f"PubMed unavailable for PMID {pmid}: {err}")


def parse_pubmed_xml(raw):
    root = ET.fromstring(raw)
    art = root.find(".//PubmedArticle")
    if art is None:
        return {}
    text = lambda el: re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""
    return {
        "title": text(art.find(".//ArticleTitle")),
        "abstract": " ".join(text(a) for a in art.findall(".//Abstract/AbstractText")),
        "mesh": [text(d) for d in art.findall(".//MeshHeading/DescriptorName")],
        "keywords": [text(k) for k in art.findall(".//KeywordList/Keyword")],
    }


def _aliases(term):
    """Strings that may assign `term` from free text, strictest first."""
    out = [term["label"]]
    if term.get("scientific_name"):
        out.append(term["scientific_name"])
    for s in term.get("synonyms") or []:
        if s.lower() in SKIP_SYNONYMS or len(s) <= 2:
            continue
        out.append(s)
    return out


def _found(alias, text):
    # Acronyms (no lowercase letters, or short mixed-case like "STRd") must match case and stand alone.
    acronym = alias.upper() == alias or (len(alias) <= 4 and not alias.islower())
    pat = r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])"
    if not acronym:
        # Allow a plural or possessive ending on words ("Putamens", "Parkinson's disease").
        pat = r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?:s|es|'s)?(?![A-Za-z0-9])"
    return re.search(pat, text, 0 if acronym else re.I) is not None


def suggest(record, voc=None):
    """{group: [label, ...]} for a PubMed-style record (title, abstract, mesh, keywords). Empty groups are omitted."""
    voc = voc or vocab.load()
    record = record or {}
    mesh = [m for m in (record.get("mesh") or []) if m]
    text = "\n".join([record.get("title") or "", record.get("abstract") or "", *(record.get("keywords") or []), *mesh])
    out = {}
    for g in vocab.GROUPS:
        if g in SKIP_GROUPS:
            continue
        hits = []
        for t in voc.groups.get(g) or []:
            if (g, t["slug"]) in SKIP_SLUGS:
                continue
            if g == "species" and mesh:
                if t["slug"] in {MESH_SPECIES.get(m.lower()) for m in mesh}:
                    hits.append(t["label"])
                continue
            if any(_found(a, text) for a in _aliases(t)):
                hits.append(t["label"])
        if hits:
            out[g] = hits[:MAX_PER_GROUP]
    return out


def tags_for(pmid=None, title="", abstract="", voc=None, fetch=fetch_pubmed):
    """Tags for one paper: from its PubMed record when there is a PMID, else from the title and abstract given."""
    rec = fetch(pmid) if pmid else {}
    if not rec:
        rec = {"title": title or "", "abstract": abstract or ""}
    return suggest(rec, voc=voc)
