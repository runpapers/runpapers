"""Offline tests for the 2026-11-30 site redesign: clickable tags, compact list rows, the checked-numbers page,
and tags for requested papers outside a curated collection (autotag, no AI)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import autotag, papers_page, requests_log, site, vocab  # noqa: E402

PUBMED_XML = b"""<?xml version="1.0"?>
<PubmedArticleSet><PubmedArticle><MedlineCitation>
<Article><ArticleTitle>Spatial transcriptomics of the human putamen in Parkinson's disease.</ArticleTitle>
<Abstract><AbstractText>We profiled the putamen and caudate nucleus with MERFISH and snRNA-seq.
AD and the brain at large were not studied; tau was not measured. Control donors were included.</AbstractText></Abstract>
</Article>
<MeshHeadingList>
<MeshHeading><DescriptorName>Humans</DescriptorName></MeshHeading>
<MeshHeading><DescriptorName>Mice</DescriptorName></MeshHeading>
<MeshHeading><DescriptorName>Parkinson Disease</DescriptorName></MeshHeading>
</MeshHeadingList>
<KeywordList><Keyword>basal ganglia</Keyword></KeywordList>
</MedlineCitation></PubmedArticle></PubmedArticleSet>"""


class AutotagTests(unittest.TestCase):
    def setUp(self):
        self.voc = vocab.load()

    def test_pubmed_record_maps_to_vocabulary_strictly(self):
        rec = autotag.parse_pubmed_xml(PUBMED_XML)
        self.assertEqual(rec["mesh"], ["Humans", "Mice", "Parkinson Disease"])
        tags = autotag.suggest(rec, voc=self.voc)
        # Species come from MeSH when PubMed has indexed the paper.
        self.assertEqual(tags["species"], ["Human", "Mouse"])
        self.assertIn("Putamen", tags["tissue_cell"])
        self.assertIn("Caudate nucleus", tags["tissue_cell"])
        self.assertIn("Basal ganglia", tags["tissue_cell"])
        self.assertNotIn("Whole brain", tags["tissue_cell"])          # "brain" is too broad in free text
        self.assertIn("Spatial transcriptomics", tags["data_type"])
        self.assertIn("Single-nucleus RNA-seq", tags["data_type"])
        self.assertEqual(tags["disease"], ["Parkinson's disease"])     # never Alzheimer's from "AD" or "tau"
        self.assertNotIn("collection", tags)                          # collections are curated only
        for g, labels in tags.items():
            for lbl in labels:
                self.assertTrue(self.voc.has_label(g, lbl), (g, lbl))

    def test_acronyms_match_case_and_healthy_is_never_guessed(self):
        tags = autotag.suggest({"title": "An als-like phenotype in normal control mice", "abstract": "", "mesh": []}, voc=self.voc)
        self.assertNotIn("disease", tags)                              # "als" is not ALS; "normal"/"control" skipped
        tags = autotag.suggest({"title": "Motor neurons in ALS", "abstract": "", "mesh": []}, voc=self.voc)
        self.assertEqual(tags.get("disease"), ["Amyotrophic lateral sclerosis"])

    def test_resolve_meta_tags_once_and_retries_when_offline(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "meta.json"
            cache.write_text(json.dumps({"10.1/x": {"title": "A paper", "pmid": "123"}}))
            calls = []

            def tagger(pmid, title):
                calls.append(pmid)
                return {"species": ["Human"], "disease": []}

            out = requests_log.resolve_meta(["10.1/x"], lookup=lambda d: {}, cache_path=cache, tagger=tagger)
            self.assertEqual(out["10.1/x"]["tags"], {"species": ["Human"]})
            requests_log.resolve_meta(["10.1/x"], lookup=lambda d: {}, cache_path=cache, tagger=tagger)
            self.assertEqual(calls, ["123"])                           # cached after the first lookup

            cache.write_text(json.dumps({"10.1/y": {"title": "B paper", "pmid": "456"}}))

            def offline(pmid, title):
                raise OSError("offline")

            out = requests_log.resolve_meta(["10.1/y"], lookup=lambda d: {}, cache_path=cache, tagger=offline)
            self.assertNotIn("tags", out["10.1/y"])
            self.assertNotIn("tags", json.loads(cache.read_text())["10.1/y"])   # tried again next sync


class RowAndTagTests(unittest.TestCase):
    ENTRY = {
        "doi": "10.1234/req.2026",
        "pmid": "42",
        "title": "A requested <b>paper</b>",
        "first_author": "Ana Ruiz",
        "journal": "Cell",
        "year": 2026,
        "status": "requested",
        "website_votes": 2,
        "github_votes": 1,
        "tags": {"species": ["Human", "Mouse"], "tissue_cell": ["Putamen"], "data_type": ["Spatial transcriptomics"],
                 "disease": ["None (healthy donors)"], "collection": ["BICAN basal ganglia 2026"]},
    }

    def test_tags_link_to_the_filtered_papers_list(self):
        html = papers_page._tags_html(self.ENTRY["tags"], prefix="../papers/")
        self.assertIn('<a class="tag" href="../papers/?species=human"', html)
        self.assertIn('href="../papers/?tissue_cell=putamen"', html)
        self.assertIn('href="../papers/?data_type=spatial-transcriptomics"', html)
        self.assertNotIn("None (healthy donors)", html)                # rows skip the healthy-donor tag
        self.assertNotIn("BICAN", html)                                # and collections
        grouped = site._grouped_tags_html(self.ENTRY["tags"], prefix="../../papers/")
        self.assertIn("<dt>Species</dt>", grouped)
        self.assertIn('href="../../papers/?collection=bican-2026"', grouped)
        self.assertIn('href="../../papers/?disease=none"', grouped)

    def test_requested_row_is_compact_and_escapes_text(self):
        html = papers_page._requested_row_html(self.ENTRY, "runpapers/runpapers")
        self.assertIn("A requested &lt;b&gt;paper&lt;/b&gt;", html)
        self.assertIn("Ana Ruiz et al., Cell 2026", html)
        self.assertIn('href="https://doi.org/10.1234/req.2026"', html)
        self.assertIn(">3 votes<", html)
        self.assertIn('title="2 on runpapers.com, 1 on GitHub"', html)
        self.assertIn('class="btn-vote"', html)
        self.assertIn(">Vote on GitHub<", html)                        # shown without JavaScript
        no_tags = papers_page._requested_row_html(self.ENTRY, "runpapers/runpapers", show_tags=False)
        self.assertNotIn('class="tags"', no_tags)

    def test_home_lists_open_requests_and_browse_links(self):
        html = site.home_html([], "https://github.com/x", top_requests=[self.ENTRY], n_requests=7,
                              browse=[("species", "human", "Human", 3)])
        self.assertIn("All 7 requests", html)
        self.assertIn('href="papers/?species=human"', html)
        self.assertIn("No packs are available yet.", html)
        self.assertNotIn('class="tags"', html.split("Most requested", 1)[1])
        # A request made after the build is added live: the short list keeps 5 rows and the count goes up.
        self.assertIn('class="plist req-list" data-max="5"', html)
        self.assertIn('data-req-count="7" data-one="All {n} request" data-many="All {n} requests"', html)


if __name__ == "__main__":
    unittest.main()
