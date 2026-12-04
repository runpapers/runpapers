"""Offline tests for five-group `vocab/*.toml`, hash-exempt `tags.toml`, `rp lint`, and unified 5-group search."""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import tomllib
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import catalog, cli, ids, mcp_server, ops, requests_log, search, site, spec, verify, vocab, workspace  # noqa: E402
from runpapers.registry import Pack, Registry  # noqa: E402

DOI = "10.9999/bg.tags.2026"
CSV = b"donor,group,n\nd1,A,10\nd1,B,30\nd2,A,20\nd2,B,20\n"

RECIPE = textwrap.dedent("""\
    import csv, json, os
    from pathlib import Path
    rows = list(csv.DictReader(open(Path(os.environ["RP_DATA_DIR"]) / "counts.csv")))
    tot = sum(int(r["n"]) for r in rows)
    out = Path(os.environ["RP_OUT_DIR"])
    (out / "metrics.json").write_text(json.dumps({"n_total": tot}))
    (out / "figure.png").write_bytes(b"\\x89PNG fake")
""")

PACK_TOML = f'''spec = "runpapers/0.2"
[paper]
doi = "{DOI}"
pmid = "88888888"
title = "Tagged primate basal ganglia test paper"
first_author = "Ada Tester"
journal = "Cell"
year = 2026
license = "CC-BY-4.0"
collections = ["bican-2026"]
[pack]
version = "0.1.0"
summary = "Test pack for five-group tags."
license = "CC-BY-4.0"
maintainers = [{{ name = "RunPapers" }}]
[[data]]
id = "counts"
url = "https://example.org/counts.csv"
size = {len(CSV)}
md5 = "{hashlib.md5(CSV).hexdigest()}"
source = "Test Archive"
license = "CC0"
[[recipes]]
id = "fig1"
title = "Summary counts"
panel = "Figure 1B"
script = "recipes/fig1.py"
data = ["counts"]
needs = {{ memory_gb = 4, gpu = false, minutes = 2 }}
'''

TARGETS_TOML = '''[[target]]
recipe = "fig1"
metric = "n_total"
expected = 80
tolerance = { exact = true }
source = "Table S1"
'''

SKILL_MD = f"""---
name: {ids.skill_name(DOI)}
description: Test skill
---
# Tagged primate basal ganglia test paper
## What this paper did and found
Profiled primate basal ganglia nuclei.
## Data
counts.csv holds per-donor counts.
## Recipes
fig1 reproduces Figure 1B.
## Guardrails
Donors, not cells, are the replicates.
## Answering new questions
Aggregate per donor first.
"""

QUESTIONS_TOML = "".join(
    f'[[question]]\nid = "q{i}"\nask = "Q{i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "s"\n'
    for i in range(1, 4)
)

BG03_LIKE_TAGS = '''species = ["Human", "Macaque", "Marmoset"]
tissue_cell = [
  "Caudate nucleus",
  "Putamen",
  "Nucleus accumbens",
  "Globus pallidus",
  "Subthalamic nucleus",
  "Substantia nigra",
]
data_type = ["Single-nucleus multiome", "Spatial transcriptomics", "Patch-seq"]
disease = ["None (healthy donors)"]
collection = ["BICAN basal ganglia 2026"]
'''


class TagsAndVocabTests(unittest.TestCase):
    def setUp(self):
        self._saved = {
            k: os.environ.get(k)
            for k in ("RUNPAPERS_HOME", "RUNPAPERS_CACHE", "RUNPAPERS_NO_CAP", "RUNPAPERS_STATS", "RUNPAPERS_INTAKE")
        }
        self.addCleanup(self._restore_env)
        os.environ.pop("RUNPAPERS_STATS", None)
        os.environ.pop("RUNPAPERS_INTAKE", None)
        self.tmp = Path(tempfile.mkdtemp(prefix="rp-tags-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "reg"
        (self.root / "papers").mkdir(parents=True)
        (self.root / "collections").mkdir()
        (self.root / "runpapers.toml").write_text('name = "RunPapers"\n')
        shutil.copytree(ROOT / "vocab", self.root / "vocab")
        (self.root / "collections" / "bican-2026.toml").write_text(
            '[[paper]]\ndoi = "10.9999/planned.bican.1"\npmid = "77777777"\ntitle = "Planned BICAN paper"\n'
        )
        os.environ["RUNPAPERS_HOME"] = str(self.root)
        os.environ["RUNPAPERS_CACHE"] = str(self.tmp / "cache")
        os.environ["RUNPAPERS_NO_CAP"] = "1"
        self.reg = Registry(self.root)

        d = self.reg.pack_dir(DOI)
        (d / "recipes").mkdir(parents=True)
        (d / "evals").mkdir()
        (d / "pack.toml").write_text(PACK_TOML)
        (d / "targets.toml").write_text(TARGETS_TOML)
        (d / "SKILL.md").write_text(SKILL_MD)
        (d / "evals" / "questions.toml").write_text(QUESTIONS_TOML)
        (d / "recipes" / "fig1.py").write_text(RECIPE)
        cache = Path(os.environ["RUNPAPERS_CACHE"]) / "data" / ids.doi_slug(DOI)
        cache.mkdir(parents=True)
        (cache / "counts.csv").write_bytes(CSV)
        self.dir = d

    def _restore_env(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        self._restore_env()

    # `rp lint` fails on a `tags.toml` label not in `vocab/` and passes when it is.
    def test_lint_rejects_unknown_vocab_label_and_accepts_known(self):
        # Missing tags.toml emits warning `tags.missing` and zero errors during migration.
        f_missing = spec.lint(self.reg.pack(DOI), self.dir)
        self.assertEqual(spec.errors(f_missing), [])
        self.assertIn("tags.missing", {c for s, c, _ in f_missing if s == "warn"})

        # Unknown label fails `rp lint` with `tags.unknown` (and suggests canonical label when a synonym matches).
        (self.dir / "tags.toml").write_text(
            'species = ["Human", "Callithrix jacchus", "Martian"]\n'
            'data_type = ["MERFISH"]\n'
        )
        f_bad = spec.lint(self.reg.pack(DOI), self.dir)
        errs_bad = [(c, m) for s, c, m in spec.errors(f_bad)]
        self.assertTrue(any(c == "tags.unknown" and "did you mean 'Marmoset'?" in m for c, m in errs_bad), errs_bad)
        self.assertTrue(any(c == "tags.unknown" and "did you mean 'Spatial transcriptomics'?" in m for c, m in errs_bad), errs_bad)
        self.assertTrue(any(c == "tags.unknown" and "'Martian'" in m for c, m in errs_bad), errs_bad)

        # CLI `rp lint <DOI>` exits non-zero on unknown label.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_fail:
                cli.main(["lint", "--json", DOI])
        self.assertEqual(ctx_fail.exception.code, 1)

        # Unknown tag group key fails with `tags.group`.
        (self.dir / "tags.toml").write_text('species = ["Human"]\nruns_on = ["Laptop"]\n')
        codes_grp = {c for _, c, _ in spec.errors(spec.lint(self.reg.pack(DOI), self.dir))}
        self.assertIn("tags.group", codes_grp)

        # Known labels across all five groups pass `rp lint` with zero errors and zero warnings.
        (self.dir / "tags.toml").write_text(BG03_LIKE_TAGS)
        pk = self.reg.pack(DOI)
        self.assertEqual(spec.lint(pk, self.dir), [])
        self.assertEqual(pk.tags["species"], ["Human", "Macaque", "Marmoset"])
        self.assertEqual(pk.card()["tags"]["collection"], ["BICAN basal ganglia 2026"])

        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_ok:
                cli.main(["lint", "--json", DOI])
        self.assertEqual(ctx_ok.exception.code, 0)
        self.assertEqual(json.loads(buf_ok.getvalue())[DOI], [])

    # Editing `tags.toml` does not change the pack's content hash or invalidate badges.
    def test_editing_tags_toml_preserves_pack_content_hash(self):
        pk0 = self.reg.pack(DOI)
        h0 = pk0.content_hash()
        self.assertNotIn("tags.toml", pk0.files())

        # Earn runs, checked, and reproduces badges before tags.toml exists.
        l1_dir = ops.l1_out(self.reg, pk0)
        self.assertTrue(verify.run_l1(pk0, ci=False, quiet=True, keep_out=l1_dir)["pass"])
        verify.record_review(pk0, "pass", "critic")
        verify.record_signoff(pk0, "approve", "RunPapers")
        self.assertEqual(verify.status(pk0)["stage"], "reproduces")
        ws0_dir, _ = workspace.get(DOI, dest=self.tmp / "ws-before", quiet=True, unreleased=True)
        ws0_hash = json.loads((ws0_dir / ".runpapers.json").read_text())["pack_hash"]

        # Adding tags.toml preserves content_hash and keeps every badge current ("pass", not "stale").
        (self.dir / "tags.toml").write_text(BG03_LIKE_TAGS)
        pk1 = self.reg.pack(DOI)
        self.assertNotIn("tags.toml", pk1.files())
        self.assertEqual(pk1.content_hash(), h0)
        st1 = verify.status(pk1)
        self.assertEqual(st1["stage"], "reproduces")
        self.assertEqual(st1["badges"]["runs"], "pass")
        self.assertEqual(st1["badges"]["checked"], "pass")
        self.assertEqual(st1["badges"]["reproduces"], "pass")

        # Editing tags.toml again preserves content_hash.
        (self.dir / "tags.toml").write_text('species = ["Human", "Mouse"]\ndisease = ["Parkinson\'s disease"]\n')
        pk2 = self.reg.pack(DOI)
        self.assertEqual(pk2.content_hash(), h0)
        self.assertEqual(pk2.tags["disease"], ["Parkinson's disease"])
        self.assertEqual(pk2.tags["tissue_cell"], [])

        # Site build exposes `tags` in index.json and `workspace.get` over HTTP does not need tags.toml in pack.json.
        sdir, _ = site.build(self.reg, out=self.tmp / "site", base_url="http://127.0.0.1", include_unreleased=True)
        idx = json.loads((sdir / "index.json").read_text())
        self.assertEqual(idx["papers"][0]["tags"]["species"], ["Human", "Mouse"])
        pack_json = json.loads((sdir / ids.page_path(DOI) / "pack.json").read_text())
        self.assertEqual(pack_json["pack_hash"], h0)
        self.assertFalse(any(f["path"] == "tags.toml" for f in pack_json["files"]))

        httpd = site.serve(sdir, port=0, quiet=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            ws_dir, _ = workspace.get(DOI, dest=self.tmp / "ws-http", source=url, quiet=True)
            self.assertTrue((ws_dir / "SKILL.md").is_file())
            self.assertFalse((ws_dir / "tags.toml").exists())
            self.assertEqual(json.loads((ws_dir / ".runpapers.json").read_text())["pack_hash"], ws0_hash)
        finally:
            httpd.shutdown()
            httpd.server_close()

        # Removing tags.toml also leaves content_hash unchanged.
        (self.dir / "tags.toml").unlink()
        self.assertEqual(self.reg.pack(DOI).content_hash(), h0)

    def test_collection_tags_and_vocab_structure_validation(self):
        (self.dir / "tags.toml").write_text(BG03_LIKE_TAGS)

        # Planned papers in bican-2026.toml inherit default collection label and normalize explicit [paper.tags].
        (self.root / "collections" / "bican-2026.toml").write_text(
            '[[paper]]\ndoi = "10.9999/planned.bican.1"\npmid = "77777777"\ntitle = "Planned 1"\n'
            '[paper.tags]\nspecies = ["Human", "Macaque"]\ndata_type = ["Patch-seq"]\n'
        )
        planned = self.reg.planned()["10.9999/planned.bican.1"]
        self.assertEqual(planned["tags"]["species"], ["Human", "Macaque"])
        self.assertEqual(planned["tags"]["data_type"], ["Patch-seq"])
        self.assertEqual(planned["tags"]["collection"], ["BICAN basal ganglia 2026"])
        self.assertEqual(spec.lint_collections(self.reg), {})

        # Invalid collection paper tags fail `rp lint --all` with `tags.unknown` and `tags.group`.
        (self.root / "collections" / "bican-2026.toml").write_text(
            '[[paper]]\ndoi = "10.9999/planned.bican.1"\ntitle = "Planned 1"\n'
            '[paper.tags]\nspecies = ["Unicorn"]\nextra_group = ["x"]\n'
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["lint", "--all", "--json"])
        self.assertEqual(ctx.exception.code, 1)
        rep = json.loads(buf.getvalue())
        col_codes = {x["code"] for x in rep["collections/bican-2026.toml:10.9999/planned.bican.1"]}
        self.assertEqual(col_codes, {"tags.unknown", "tags.group"})

        # Restore clean collection and test vocab/*.toml structural validation (duplicate slug/label, ontology key, extra file).
        (self.root / "collections" / "bican-2026.toml").write_text(
            '[[paper]]\ndoi = "10.9999/planned.bican.1"\ntitle = "Planned 1"\n'
        )
        (self.root / "vocab" / "extra_facet.toml").write_text('[[terms]]\nslug = "x"\nlabel = "X"\n')
        (self.root / "vocab" / "disease.toml").write_text(
            '[[terms]]\nslug = "none"\nlabel = "None (healthy donors)"\nid = "MONDO:0000001"\n'
            '[[terms]]\nslug = "none"\nlabel = "Duplicate slug"\n'
        )
        _, vf = vocab.validate_dir(self.root / "vocab")
        vcodes = {c for _, c, _ in vf}
        self.assertIn("vocab.group", vcodes)
        self.assertIn("vocab.keys", vcodes)
        self.assertIn("vocab.slug", vcodes)

    def test_repo_vocab_resolver_and_synonym_expansion(self):
        voc, findings = vocab.validate_dir(ROOT / "vocab")
        self.assertEqual(findings, [])
        self.assertEqual(tuple(voc.groups), vocab.GROUPS)

        self.assertEqual(voc.resolve_slug("species", "Marmoset"), "marmoset")
        self.assertEqual(voc.resolve_label("species", "Callithrix jacchus"), "Marmoset")
        self.assertEqual(voc.resolve_label("species", "Callithrix"), "Marmoset")
        self.assertEqual(voc.resolve_label("species", "Macaca nemestrina"), "Macaque")
        self.assertEqual(voc.resolve_slug("data_type", "Patch-seq"), "patch-seq")
        self.assertEqual(voc.resolve_label("data_type", "MERFISH"), "Spatial transcriptomics")

        marm = voc.expand("marmoset", group="species")
        self.assertIn("callithrix jacchus", marm)
        self.assertIn("callithrix", marm)
        self.assertNotIn("nhp", marm)
        self.assertNotIn("nonhuman primate", marm)
        self.assertIn("marmoset", voc.expand("Callithrix"))
        self.assertNotIn("nhp", voc.expand("Callithrix"))
        # Shared umbrella synonyms expand to all member terms only when queried directly.
        nhp = voc.expand("NHP", group="species")
        self.assertIn("macaque", nhp)
        self.assertIn("marmoset", nhp)
        self.assertNotIn("strd", voc.expand("putamen", group="tissue_cell"))
        self.assertTrue({"caudate nucleus", "putamen"} <= voc.expand("STRd", group="tissue_cell"))

        # Deduplicate repeated labels in normalize_tags and allow Pack(".") lint from inside a pack directory.
        dedup = vocab.normalize_tags({"species": ["Human", "Marmoset", "Human"], "disease": ["None (healthy donors)", "None (healthy donors)"]})
        self.assertEqual(dedup["species"], ["Human", "Marmoset"])
        self.assertEqual(dedup["disease"], ["None (healthy donors)"])

        (self.dir / "tags.toml").write_text(BG03_LIKE_TAGS)
        old_cwd = os.getcwd()
        try:
            os.chdir(self.dir)
            self.assertEqual(spec.lint(Pack(".")), [])
        finally:
            os.chdir(old_cwd)

        # Wheel packaging bundles vocab/*.toml into runpapers/_vocab for standalone installs.
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
        force_inc = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
        self.assertEqual(force_inc.get("vocab"), "runpapers/_vocab")

    def _add_pack(self, doi, *, pmid, title, first_author, year=2026, preprint_doi=None, key_genes=(), cell_types=(), tags_toml=""):
        d = self.reg.pack_dir(doi)
        (d / "recipes").mkdir(parents=True, exist_ok=True)
        (d / "evals").mkdir(exist_ok=True)
        pre_line = f'preprint_doi = "{preprint_doi}"\n' if preprint_doi else ""
        (d / "pack.toml").write_text(
            f'spec = "runpapers/0.2"\n'
            f'[paper]\n'
            f'doi = "{doi}"\n'
            f'pmid = "{pmid}"\n'
            f'{pre_line}'
            f'title = {json.dumps(title)}\n'
            f'first_author = {json.dumps(first_author)}\n'
            f'journal = "Cell"\n'
            f'year = {year}\n'
            f'license = "CC-BY-4.0"\n'
            f'collections = ["bican-2026"]\n'
            f'[pack]\n'
            f'version = "0.1.0"\n'
            f'summary = {json.dumps("Verified summary for " + title)}\n'
            f'license = "CC-BY-4.0"\n'
            f'maintainers = [{{ name = "RunPapers" }}]\n'
            f'[profile]\n'
            f'key_genes = {json.dumps(list(key_genes))}\n'
            f'cell_types = {json.dumps(list(cell_types))}\n'
            f'[[data]]\n'
            f'id = "counts"\n'
            f'url = "https://example.org/counts.csv"\n'
            f'size = {len(CSV)}\n'
            f'md5 = "{hashlib.md5(CSV).hexdigest()}"\n'
            f'source = "Test Archive"\n'
            f'license = "CC0"\n'
            f'[[recipes]]\n'
            f'id = "fig1"\n'
            f'title = "Summary counts"\n'
            f'panel = "Figure 1B"\n'
            f'script = "recipes/fig1.py"\n'
            f'data = ["counts"]\n'
            f'needs = {{ memory_gb = 4, gpu = false, minutes = 2 }}\n'
        )
        (d / "targets.toml").write_text(TARGETS_TOML)
        (d / "SKILL.md").write_text(SKILL_MD.replace(ids.skill_name(DOI), ids.skill_name(doi)))
        (d / "evals" / "questions.toml").write_text(QUESTIONS_TOML)
        (d / "recipes" / "fig1.py").write_text(RECIPE)
        if tags_toml:
            (d / "tags.toml").write_text(tags_toml)
        cache = Path(os.environ["RUNPAPERS_CACHE"]) / "data" / ids.doi_slug(doi)
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "counts.csv").write_bytes(CSV)
        return self.reg.pack(doi)

    def _cli_search_dois(self, args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["search", *args, "--json"])
        return [r["doi"] for r in json.loads(buf.getvalue())]

    # Searching "marmoset", "Callithrix", the DOI, the PMID or "SMYD2" finds the primate basal ganglia pack
    # without cross-species/umbrella false positives or mid-word acronym false positives;
    # papers/search.json contains zero tier, stage, or badge strings.
    def test_search_finds_bg03_by_common_scientific_doi_pmid_and_gene(self):
        bg03_doi = "10.1016/j.cell.2026.10.012"
        macaque_only_doi = "10.9999/macaque.only.2026"
        caudate_only_doi = "10.9999/caudate.only.2026"
        self._add_pack(
            bg03_doi,
            pmid="43020019",
            preprint_doi="10.64898/2025.12.15.694496",
            title="Cross-species multiomic atlas of the primate basal ganglia",
            first_author="Nelson J. Johansen",
            key_genes=["SMYD2", "HTR7", "DRD2"],
            cell_types=["D2 SPN", "astrocyte"],
            tags_toml=BG03_LIKE_TAGS,
        )
        # Macaque-only cortex pack (shares umbrella synonym "NHP" with Marmoset, but has zero Marmoset).
        self._add_pack(
            macaque_only_doi,
            pmid="43020091",
            title="Rhesus macaque cortical Patch-seq map",
            first_author="Mina Macaque",
            tags_toml=(
                'species = ["Macaque"]\n'
                'tissue_cell = ["Cerebral cortex"]\n'
                'data_type = ["Patch-seq"]\n'
                'disease = ["None (healthy donors)"]\n'
            ),
        )
        # Caudate-only human pack (shares umbrella synonym "STRd" with Putamen, but has zero Putamen).
        self._add_pack(
            caudate_only_doi,
            pmid="43020092",
            title="Integrated caudate atlas across human individuals and mammals",
            first_author="Ada Tester",
            tags_toml=(
                'species = ["Human"]\n'
                'tissue_cell = ["Caudate nucleus"]\n'
                'data_type = ["Single-nucleus RNA-seq"]\n'
                'disease = ["None (healthy donors)"]\n'
            ),
        )
        # Healthy adult mouse snRNA-seq pack containing words with mid-word substrings ("Adult", "broad", "Ada", "snrna-seq").
        (self.dir / "pack.toml").write_text(
            PACK_TOML.replace(
                'title = "Tagged primate basal ganglia test paper"',
                'title = "Adult mouse cortex broad transcriptomic map"',
            )
        )
        (self.dir / "tags.toml").write_text(
            'species = ["Mouse"]\n'
            'tissue_cell = ["Cerebral cortex"]\n'
            'data_type = ["Single-nucleus RNA-seq"]\n'
            'disease = ["None (healthy donors)"]\n'
        )
        sdir, _ = site.build(self.reg, out=self.tmp / "site-ac3", base_url="http://127.0.0.1", include_unreleased=True)
        search_json_path = sdir / "papers" / "search.json"
        self.assertTrue(search_json_path.is_file())
        raw_search_json = search_json_path.read_text()
        self.assertIsNone(
            re.search(r"\b(lite|full|tier|tiers|tiered|stage|badges|badge)\b", raw_search_json, re.I),
            raw_search_json[:400],
        )
        sidx = json.loads(raw_search_json)
        self.assertEqual(tuple(sidx["vocab"]), vocab.GROUPS)
        lcat = catalog.LocalCatalog(self.reg)

        # 1. Exact primate basal ganglia pack lookups: "marmoset" and "Callithrix" MUST NOT match macaque_only_doi via "NHP".
        for q in (
            "marmoset",
            "Callithrix",
            "Callithrix jacchus",
            bg03_doi,
            "43020019",
            "PMID: 43020019",
            "10.64898/2025.12.15.694496",
            "SMYD2",
            "MERFISH",
            "SN",
        ):
            res_page = search.filter_search_index(sidx, query=q)
            self.assertEqual([e["doi"] for e in res_page["entries"]], [bg03_doi], q)
            self.assertEqual(self._cli_search_dois([q]), [bg03_doi], q)
            mcp_hits = mcp_server.handle_tool_call(lcat, "search_papers", {"query": q})
            self.assertEqual([m["doi"] for m in mcp_hits["structuredContent"]["matches"]], [bg03_doi], q)

        # 2. "putamen" matches the primate basal ganglia pack only (NOT caudate_only_doi via shared "STRd");
        #    umbrella queries "NHP" and "STRd" match both respective packs.
        self.assertEqual([e["doi"] for e in search.filter_search_index(sidx, query="putamen")["entries"]], [bg03_doi])
        self.assertEqual(
            set(e["doi"] for e in search.filter_search_index(sidx, query="NHP")["entries"]),
            {bg03_doi, macaque_only_doi},
        )
        self.assertEqual(
            set(e["doi"] for e in search.filter_search_index(sidx, query="STRd")["entries"]),
            {bg03_doi, caudate_only_doi},
        )

        # 3. Short acronyms and disease/species terms do NOT match mid-word substrings
        #    ("Alzheimer"/"ad" vs "Adult"/"broad"/"Ada", "rat" vs "Integrated", "ALS" vs "individuals"/"mammals").
        for absent_q in ("Alzheimer", "ALS", "rat"):
            self.assertEqual(search.filter_search_index(sidx, query=absent_q)["entries"], [], absent_q)
            self.assertEqual(self._cli_search_dois([absent_q]), [], absent_q)
            mcp_none = mcp_server.handle_tool_call(lcat, "search_papers", {"query": absent_q})
            self.assertEqual(mcp_none["structuredContent"]["matches"], [], absent_q)

    # A requested paper (GitHub issue with votes) appears after all available papers with its vote count.
    def test_requested_papers_rank_after_available_with_votes(self):
        (self.dir / "tags.toml").write_text(BG03_LIKE_TAGS)
        second_avail = "10.9999/avail.striatum.2025"
        self._add_pack(
            second_avail,
            pmid="55555555",
            title="Available human striatum multiomic study",
            first_author="Bea Builder",
            year=2025,
            tags_toml='species = ["Human"]\ntissue_cell = ["Striatum"]\ndata_type = ["Single-nucleus multiome"]\ndisease = ["None (healthy donors)"]\n',
        )
        (self.root / "collections" / "bican-2026.toml").write_text(
            '[[paper]]\ndoi = "10.9999/planned.bican.1"\npmid = "77777777"\n'
            'title = "Planned basal ganglia striatum study"\nyear = 2026\n'
            '[paper.tags]\nspecies = ["Human"]\ntissue_cell = ["Striatum"]\n'
            '[[paper]]\ndoi = "10.9999/inprog.bican.2"\npmid = "77777778"\n'
            'title = "In-progress basal ganglia study"\nyear = 2026\nstatus = "in_progress"\n'
            '[[paper]]\ndoi = "10.9999/notposs.bican.3"\npmid = "77777779"\n'
            'title = "Closed basal ganglia study"\nyear = 2026\nstatus = "not_possible"\n'
            'status_reason = "No open source data deposited"\n'
        )
        issues = [
            {
                "number": 10,
                "html_url": "https://github.com/runpapers/runpapers/issues/10",
                "title": "Paper request: 10.1234/requested.ganglia.2026",
                "body": "### DOI or PMID\n\n10.1234/requested.ganglia.2026\n",
                "state": "open",
                "created_at": "2026-11-10T00:00:00Z",
                "reactions": {"+1": 11},  # 1 + 11 = 12 votes
            },
            {
                "number": 11,
                "html_url": "https://github.com/runpapers/runpapers/issues/11",
                "title": "Paper request: 10.9999/planned.bican.1",
                "body": "### DOI or PMID\n\n10.9999/planned.bican.1\n",
                "state": "open",
                "created_at": "2026-11-11T00:00:00Z",
                "reactions": {"+1": 4},  # 1 + 4 = 5 votes
            },
        ]
        requests_log.sync_github(
            self.reg,
            "runpapers/runpapers",
            fetch=lambda u, tok: issues if "page=1" in u else [],
            resolve_online=False,
        )

        sdir, _ = site.build(self.reg, out=self.tmp / "site-ac5", base_url="http://127.0.0.1", include_unreleased=True)
        sidx = json.loads((sdir / "papers" / "search.json").read_text())
        entries = sidx["entries"]

        # All available packs rank strictly ahead of all non-available papers, even when requests have more votes.
        statuses = [e["status"] for e in entries]
        last_avail = max(i for i, st in enumerate(statuses) if st == "available")
        first_non_avail = min(i for i, st in enumerate(statuses) if st != "available")
        self.assertLess(last_avail, first_non_avail, statuses)
        self.assertEqual({e["doi"] for e in entries[:first_non_avail]}, {DOI, second_avail})

        non_avail = entries[first_non_avail:]
        self.assertEqual(non_avail[0]["doi"], "10.1234/requested.ganglia.2026")
        self.assertEqual(non_avail[0]["status"], "requested")
        self.assertEqual(non_avail[0]["votes"], 12)
        self.assertEqual(non_avail[0]["issue_url"], "https://github.com/runpapers/runpapers/issues/10")
        self.assertIsNone(non_avail[0]["url"])

        self.assertEqual(non_avail[1]["doi"], "10.9999/planned.bican.1")
        self.assertEqual(non_avail[1]["votes"], 5)
        self.assertEqual(non_avail[1]["issue_url"], "https://github.com/runpapers/runpapers/issues/11")

        by_doi = {e["doi"]: e for e in non_avail}
        self.assertEqual(by_doi["10.9999/inprog.bican.2"]["status"], "in_progress")
        self.assertEqual(by_doi["10.9999/notposs.bican.3"]["status"], "not_possible")
        self.assertEqual(by_doi["10.9999/notposs.bican.3"]["status_reason"], "No open source data deposited")

        # Even on a text query matching both available and high-vote requested papers ("ganglia"), available comes first.
        q_page = [e["doi"] for e in search.filter_search_index(sidx, query="ganglia")["entries"]]
        self.assertEqual(q_page[0], DOI)
        self.assertEqual(q_page[1], "10.1234/requested.ganglia.2026")
        self.assertEqual(self._cli_search_dois(["ganglia"]), q_page)
        mcp_q = mcp_server.handle_tool_call(catalog.LocalCatalog(self.reg), "search_papers", {"query": "ganglia"})
        self.assertEqual([m["doi"] for m in mcp_q["structuredContent"]["matches"]], q_page)

    # `rp search --species marmoset --json` and MCP `search_papers` return the exact same DOIs as `search.json` filtering
    # (both locally and via standalone `RemoteCatalog` over HTTP).
    def test_cli_mcp_and_search_json_return_identical_dois(self):
        (self.dir / "tags.toml").write_text(BG03_LIKE_TAGS)
        doi_marm_rna = "10.9999/marmoset.rna.2025"
        self._add_pack(
            doi_marm_rna,
            pmid="66666661",
            title="Marmoset cortex single-nucleus RNA atlas",
            first_author="Cara Cortex",
            year=2025,
            tags_toml=(
                'species = ["Marmoset"]\n'
                'tissue_cell = ["Cerebral cortex"]\n'
                'data_type = ["Single-nucleus RNA-seq"]\n'
                'disease = ["None (healthy donors)"]\n'
            ),
        )
        doi_mouse_pd = "10.9999/mouse.pd.2026"
        self._add_pack(
            doi_mouse_pd,
            pmid="66666662",
            title="Mouse substantia nigra Parkinson model",
            first_author="Dan Dopamine",
            year=2026,
            tags_toml=(
                'species = ["Mouse"]\n'
                'tissue_cell = ["Substantia nigra"]\n'
                'data_type = ["Patch-seq"]\n'
                'disease = ["Parkinson\'s disease"]\n'
            ),
        )
        (self.root / "collections" / "bican-2026.toml").write_text(
            '[[paper]]\ndoi = "10.9999/planned.marmoset.patch"\npmid = "77777771"\n'
            'title = "Planned marmoset striatal Patch-seq study"\nyear = 2026\n'
            '[paper.tags]\nspecies = ["Marmoset", "Human"]\ntissue_cell = ["Putamen"]\ndata_type = ["Patch-seq"]\n'
        )
        requests_log.vote(self.reg, "10.9999/planned.marmoset.patch", by="scientist1")

        # Add a custom term in the registry's vocab/ to confirm RemoteCatalog hydrates `vocab` from `index.json`.
        with open(self.root / "vocab" / "species.toml", "a") as fh:
            fh.write('\n[[terms]]\nslug = "zebra-finch"\nlabel = "Zebra finch"\nscientific_name = "Taeniopygia guttata"\nsynonyms = ["songbird"]\n')
        doi_finch = "10.9999/finch.2026"
        self._add_pack(
            doi_finch,
            pmid="66666663",
            title="Songbird basal ganglia nucleus X",
            first_author="Eve Finch",
            year=2026,
            tags_toml='species = ["Zebra finch"]\ntissue_cell = ["Basal ganglia"]\ndata_type = ["Patch-seq"]\ndisease = ["None (healthy donors)"]\n',
        )

        sdir, _ = site.build(self.reg, out=self.tmp / "site-ac7", base_url="http://127.0.0.1", include_unreleased=True)
        sidx = json.loads((sdir / "papers" / "search.json").read_text())
        lcat = catalog.LocalCatalog(self.reg)

        cases = [
            # 1. Single species filter (slug)
            (
                {"species": ["marmoset"]},
                ["--species", "marmoset"],
                {"species": ["marmoset"]},
                [DOI, doi_marm_rna, "10.9999/planned.marmoset.patch"],
            ),
            # 2. Cross-group AND: Species = Marmoset AND Data type = Patch-seq (available first, then planned)
            (
                {"species": ["Marmoset"], "data_type": ["Patch-seq"]},
                ["--species", "marmoset", "--data-type", "patch-seq"],
                {"species": ["marmoset"], "data_type": ["patch-seq"]},
                [DOI, "10.9999/planned.marmoset.patch"],
            ),
            # 3. Within-group OR + cross-group AND: Species in (Marmoset OR Mouse) AND Data type = Patch-seq
            #    ("Mouse..." sorts before "Tagged..." on equal year=2026 by title asc, both ahead of planned)
            (
                {"species": ["marmoset", "mouse"], "data_type": ["patch-seq"]},
                ["--species", "marmoset", "--species", "mouse", "--data-type", "patch-seq"],
                {"species": ["marmoset", "mouse"], "data_type": ["patch-seq"]},
                [doi_mouse_pd, DOI, "10.9999/planned.marmoset.patch"],
            ),
            # 4. All five groups + CLI/MCP legacy tissue/assay aliases
            (
                {"species": ["human"], "tissue_cell": ["putamen"], "data_type": ["single-nucleus-multiome"],
                 "disease": ["none"], "collection": ["bican-2026"]},
                ["--species", "human", "--tissue", "putamen", "--assay", "Single-nucleus multiome",
                 "--disease", "None (healthy donors)", "--collection", "bican-2026"],
                {"species": ["Human"], "tissues": ["Putamen"], "assays": ["Single-nucleus multiome"],
                 "disease": ["none"], "collection": ["BICAN basal ganglia 2026"]},
                [DOI],
            ),
            # 5. Custom registry vocab synonym ("Taeniopygia guttata") resolved via index.json on RemoteCatalog
            (
                {"query": "Taeniopygia"},
                ["Taeniopygia"],
                {"query": "Taeniopygia"},
                [doi_finch],
            ),
        ]

        httpd = site.serve(sdir, port=0, quiet=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            rcat = catalog.RemoteCatalog(url, cache_dir=self.tmp / "rcache-ac7")
            for page_kw, cli_args, mcp_args, expected_dois in cases:
                res_page = search.filter_search_index(sidx, **page_kw)
                page_dois = [e["doi"] for e in res_page["entries"]]
                self.assertEqual(page_dois, expected_dois, page_kw)

                # Facet counts in filter_search_index match visible results.
                for g in vocab.GROUPS:
                    for term in sidx["vocab"][g]:
                        slug = term["slug"]
                        want_n = sum(1 for e in res_page["entries"] if slug in e["tag_slugs"][g])
                        self.assertEqual(res_page["counts"][g][slug], want_n, (g, slug, page_kw))

                # Local CLI & Local MCP match page filter.
                self.assertEqual(self._cli_search_dois(cli_args), page_dois, cli_args)
                mcp_local = mcp_server.handle_tool_call(lcat, "search_papers", mcp_args)
                self.assertEqual([m["doi"] for m in mcp_local["structuredContent"]["matches"]], page_dois, mcp_args)

                # Standalone RemoteCatalog CLI & MCP (with RUNPAPERS_HOME unset) match page filter identically.
                saved_home = os.environ.pop("RUNPAPERS_HOME", None)
                old_cwd = os.getcwd()
                try:
                    os.chdir(self.tmp)
                    self.assertEqual(self._cli_search_dois([*cli_args, "--source", url]), page_dois, cli_args)
                    mcp_remote = mcp_server.handle_tool_call(rcat, "search_papers", mcp_args)
                    self.assertEqual([m["doi"] for m in mcp_remote["structuredContent"]["matches"]], page_dois, mcp_args)
                finally:
                    os.chdir(old_cwd)
                    if saved_home is not None:
                        os.environ["RUNPAPERS_HOME"] = saved_home
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_multi_pack_stats_and_stage_parity_across_cli_mcp_and_search_js(self):
        from runpapers.registry import write_json

        # Remove the default fixture pack so we control exact pack stages, timestamps, and titles.
        shutil.rmtree(self.dir)
        older_rel_doi = "10.9999/released.cross.2026"
        older_preprint = "10.1101/2025.01.01.111111"
        newer_runs_doi = "10.9999/unreleased.atlas.2026"

        pk_rel = self._add_pack(
            older_rel_doi,
            pmid="61000001",
            preprint_doi=older_preprint,
            title="Cross-species atlas of primate putamen",
            first_author="Nora Older",
            year=2026,
            key_genes=["SMYD2", "DRD2"],
            cell_types=["D2 SPN", "astrocyte"],
            tags_toml=(
                'species = ["Human", "Marmoset"]\n'
                'tissue_cell = ["Putamen"]\n'
                'data_type = ["Single-nucleus multiome", "Spatial transcriptomics"]\n'
                'disease = ["None (healthy donors)"]\n'
                'collection = ["BICAN basal ganglia 2026"]\n'
            ),
        )
        # Add PMCID on pk_rel to verify PMCID parity across search.py and search.js.
        (pk_rel.dir / "pack.toml").write_text(
            (pk_rel.dir / "pack.toml").read_text().replace('pmid = "61000001"\n', 'pmid = "61000001"\npmcid = "PMC11111111"\n')
        )
        pk_rel = self.reg.pack(older_rel_doi)
        self.assertTrue(verify.run_l1(pk_rel, ci=False, quiet=True, keep_out=ops.l1_out(self.reg, pk_rel))["pass"])
        verify.record_review(pk_rel, "pass", "critic")
        verify.record_signoff(pk_rel, "approve", "RunPapers")
        write_json(pk_rel.dir / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "pack_hash": pk_rel.content_hash(), "pass": True},
                {"agent": "agy", "pack_hash": pk_rel.content_hash(), "pass": True},
            ],
        })
        write_json(pk_rel.dir / "verify" / "release.json", {
            "releases": [{
                "version": "0.1.0",
                "pack_hash": pk_rel.content_hash(),
                "built": "2026-11-30T12:00:00Z",
                "published": {
                    "zenodo": {"at": "2026-11-30T12:00:00Z", "doi": "10.5281/zenodo.999001", "url": "https://zenodo.org/records/999001"},
                },
            }],
        })
        self.assertEqual(verify.status(pk_rel)["stage"], "released")

        # Title "Atlas of spatial..." sorts alphabetically BEFORE "Cross-species...", while stage="runs" is lower than "released".
        newer_runs_preprint = "10.1101/2025.11.22.688128"
        pk_runs = self._add_pack(
            newer_runs_doi,
            pmid="61000002",
            preprint_doi=newer_runs_preprint,
            title="Atlas of spatial organization in marmoset putamen",
            first_author="Maya Newer",
            year=2026,
            key_genes=["DRD1", "DRD2"],
            cell_types=["D1 SPN", "astrocyte"],
            tags_toml=(
                'species = ["Human", "Marmoset"]\n'
                'tissue_cell = ["Putamen"]\n'
                'data_type = ["Spatial transcriptomics"]\n'
                'disease = ["None (healthy donors)"]\n'
                'collection = ["BICAN basal ganglia 2026"]\n'
            ),
        )
        # Recipe title on pk_runs mentions "astrocyte" and PMCID is set only on the unreleased pack (not in collections/*.toml).
        (pk_runs.dir / "pack.toml").write_text(
            (pk_runs.dir / "pack.toml")
            .read_text()
            .replace('pmid = "61000002"\n', 'pmid = "61000002"\npmcid = "PMC22222222"\n')
            .replace('title = "Summary counts"', 'title = "Astrocyte spatial counts"')
        )
        pk_runs = self.reg.pack(newer_runs_doi)
        self.assertTrue(verify.run_l1(pk_runs, ci=False, quiet=True, keep_out=ops.l1_out(self.reg, pk_runs))["pass"])
        l1_runs_path = pk_runs.dir / "verify" / "l1.json"
        l1_runs = json.loads(l1_runs_path.read_text())
        l1_runs["at"] = "2026-12-04T15:00:00Z"
        write_json(l1_runs_path, l1_runs)
        self.assertEqual(verify.status(pk_runs)["stage"], "runs")

        (self.root / "collections" / "bican-2026.toml").write_text(
            '[[paper]]\ndoi = "10.9999/planned.marm.low"\ntitle = "Zeta planned marmoset putamen"\nyear = 2026\n'
            '[paper.tags]\nspecies = ["Marmoset"]\ntissue_cell = ["Putamen"]\n'
            '[[paper]]\ndoi = "10.9999/planned.marm.voted"\ntitle = "Beta planned marmoset putamen"\nyear = 2026\n'
            '[paper.tags]\nspecies = ["Marmoset"]\ntissue_cell = ["Putamen"]\n'
        )

        def assert_all_surfaces(sdir_cur, expected_marmoset_dois):
            sidx = json.loads((sdir_cur / "papers" / "search.json").read_text())
            lcat = catalog.LocalCatalog(self.reg)
            self.assertEqual(
                [e["doi"] for e in search.filter_search_index(sidx, species=["marmoset"])["entries"]],
                expected_marmoset_dois,
            )
            self.assertEqual(self._cli_search_dois(["--species", "marmoset"]), expected_marmoset_dois)
            mcp_marm = mcp_server.handle_tool_call(lcat, "search_papers", {"species": ["marmoset"]})
            self.assertEqual([m["doi"] for m in mcp_marm["structuredContent"]["matches"]], expected_marmoset_dois)

            # Query parity across released and unreleased packs (equal tag match, gene weight, recipe weight, PMCID/URLs/punctuation/%).
            query_expectations = [
                ("putamen", [newer_runs_doi, older_rel_doi, *expected_marmoset_dois[2:]]),
                ("MERFISH", [newer_runs_doi, older_rel_doi]),
                ("SMYD2", [older_rel_doi]),
                ("astrocyte", [newer_runs_doi, older_rel_doi]),
                ("PMC11111111", [older_rel_doi]),
                ("PMCID: PMC11111111", [older_rel_doi]),
                ("https://pmc.ncbi.nlm.nih.gov/articles/PMC11111111/", [older_rel_doi]),
                (f"https://www.doi.org/{older_rel_doi}", [older_rel_doi]),
                (f"doi.org/{older_rel_doi}", [older_rel_doi]),
                (f"{older_rel_doi}.", [older_rel_doi]),
                ("50%", []),
                ("10% striatal", []),
            ]
            for q_str, want_q_dois in query_expectations:
                self.assertEqual([e["doi"] for e in search.filter_search_index(sidx, query=q_str)["entries"]], want_q_dois, q_str)
                self.assertEqual(self._cli_search_dois([q_str]), want_q_dois, q_str)
                mcp_q = mcp_server.handle_tool_call(lcat, "search_papers", {"query": q_str})
                self.assertEqual([m["doi"] for m in mcp_q["structuredContent"]["matches"]], want_q_dois, q_str)

            if shutil.which("node"):
                js_check = (
                    "const assert = require('node:assert/strict');"
                    "const fs = require('node:fs');"
                    f"const S = require({json.dumps(str(sdir_cur / 'search.js'))});"
                    f"const data = JSON.parse(fs.readFileSync({json.dumps(str(sdir_cur / 'papers' / 'search.json'))}, 'utf8'));"
                    f"assert.deepEqual(S.filterSearchIndex(data, {{species: ['marmoset']}}).entries.map(e => e.doi), {json.dumps(expected_marmoset_dois)});"
                    + "".join(
                        f"assert.deepEqual(S.filterSearchIndex(data, {{query: {json.dumps(qs)}}}).entries.map(e => e.doi), {json.dumps(wd)});"
                        for qs, wd in query_expectations
                    )
                )
                proc = subprocess.run(["node", "-e", js_check], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

        # 1. No stats.json: zero usage ties break by published_at descending (newer_runs_doi ahead of older_rel_doi).
        sdir_nostats, _ = site.build(self.reg, out=self.tmp / "site-nostats", base_url="http://127.0.0.1", include_unreleased=True)
        assert_all_surfaces(
            sdir_nostats,
            [newer_runs_doi, older_rel_doi, "10.9999/planned.marm.voted", "10.9999/planned.marm.low"],
        )

        # 2. build/stats.json has non-zero usage on older_rel_doi (plus preprint alias merge) and omits newer_runs_doi,
        #    plus website_votes on planned.marm.low when intake.json is absent -> older_rel_doi ranks first!
        write_json(self.root / "build" / "stats.json", {
            "as_of": "2026-12-04",
            "papers": {
                older_rel_doi: {
                    "status": "Available",
                    "first_released": "2026-11-30",
                    "people_views": 100,
                    "human_views": 100,
                    "agent_views": 30,
                    "downloads": 20,
                    "downloads_breakdown": {"rp_get": 5, "zenodo": 10, "huggingface": 5, "github": 0},
                    "used_30d": 150,
                },
                older_preprint: {
                    "status": "Available",
                    "people_views": 10,
                    "human_views": 10,
                    "agent_views": 2,
                    "downloads": 0,
                    "downloads_breakdown": {"rp_get": 0, "zenodo": 0, "huggingface": 0, "github": 0},
                    "used_30d": 12,
                },
                "10.9999/planned.marm.low": {
                    "status": "Requested",
                    "website_votes": 4,
                    "github_votes": 0,
                    "votes": 4,
                    "used_30d": 0,
                },
            },
        })
        sdir_stats, _ = site.build(self.reg, out=self.tmp / "site-stats", base_url="http://127.0.0.1", include_unreleased=True)
        assert_all_surfaces(
            sdir_stats,
            [older_rel_doi, newer_runs_doi, "10.9999/planned.marm.low", "10.9999/planned.marm.voted"],
        )
        det_rel = catalog.LocalCatalog(self.reg).paper_detail(older_rel_doi)
        self.assertEqual(det_rel["usage"]["total_30d"], 162)
        det_runs = catalog.LocalCatalog(self.reg).paper_detail(newer_runs_doi)
        self.assertEqual(det_runs["usage"]["total_30d"], 0)

        # 3. RUNPAPERS_STATS pointing to a non-existent path overrides build/stats.json cleanly -> back to newest tie-break.
        os.environ["RUNPAPERS_STATS"] = str(self.tmp / "missing-override-stats.json")
        try:
            sdir_override, _ = site.build(self.reg, out=self.tmp / "site-override", base_url="http://127.0.0.1", include_unreleased=True)
            assert_all_surfaces(
                sdir_override,
                [newer_runs_doi, older_rel_doi, "10.9999/planned.marm.voted", "10.9999/planned.marm.low"],
            )
        finally:
            os.environ.pop("RUNPAPERS_STATS", None)

        # 4. Zero usage in stats.json on older_rel_doi and omitted newer_runs_doi still breaks ties by newest first.
        write_json(self.root / "build" / "stats.json", {
            "as_of": "2026-12-04",
            "papers": {
                older_rel_doi: {
                    "status": "Available",
                    "first_released": "2026-11-30",
                    "people_views": 0,
                    "human_views": 0,
                    "agent_views": 0,
                    "downloads": 0,
                    "downloads_breakdown": {"rp_get": 0, "zenodo": 0, "huggingface": 0, "github": 0},
                    "used_30d": 0,
                },
            },
        })
        sdir_zerostats, _ = site.build(self.reg, out=self.tmp / "site-zerostats", base_url="http://127.0.0.1", include_unreleased=True)
        assert_all_surfaces(
            sdir_zerostats,
            [newer_runs_doi, older_rel_doi, "10.9999/planned.marm.voted", "10.9999/planned.marm.low"],
        )

        # 5. Production build (`include_unreleased=False`) preserves unreleased pack preprint_doi, pmcid, and collections
        #    in `index.json["planned"]` so standalone RemoteCatalog matches `papers/search.json` / `search.js` 100%,
        #    without leaking unreleased `profile` or `recipes`.
        (self.root / "collections" / "bican-2026.toml").write_text(
            f'[[paper]]\ndoi = "{newer_runs_doi}"\ntitle = "Atlas of spatial organization in marmoset putamen"\nyear = 2026\n'
            '[[paper]]\ndoi = "10.9999/planned.marm.low"\ntitle = "Zeta planned marmoset putamen"\nyear = 2026\n'
            'summary = "Planned marmoset putamen summary."\n'
            '[paper.tags]\nspecies = ["Marmoset"]\ntissue_cell = ["Putamen"]\n'
        )
        sdir_prod, n_prod = site.build(self.reg, out=self.tmp / "site-prod", base_url="http://127.0.0.1", include_unreleased=False)
        self.assertEqual(n_prod, 1)
        sidx_prod = json.loads((sdir_prod / "papers" / "search.json").read_text())
        idx_prod = json.loads((sdir_prod / "index.json").read_text())
        unrel_planned = next(p for p in idx_prod["planned"] if p["doi"] == newer_runs_doi)
        self.assertEqual(unrel_planned["status"], "in_progress")
        self.assertEqual(unrel_planned["preprint_doi"], newer_runs_preprint)
        self.assertEqual(unrel_planned["pmcid"], "PMC22222222")
        self.assertNotIn("profile", unrel_planned)
        self.assertNotIn("recipes", unrel_planned)

        httpd = site.serve(sdir_prod, port=0, quiet=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            prod_url = f"http://127.0.0.1:{httpd.server_address[1]}"
            rcat_prod = catalog.RemoteCatalog(prod_url, cache_dir=self.tmp / "rcache-prod")
            saved_home = os.environ.pop("RUNPAPERS_HOME", None)
            old_cwd = os.getcwd()
            try:
                os.chdir(self.tmp)
                for prod_page_kw, prod_cli_args, prod_mcp_args in (
                    ({"query": newer_runs_preprint}, [newer_runs_preprint], {"query": newer_runs_preprint}),
                    ({"query": "PMCID: PMC22222222"}, ["PMCID: PMC22222222"], {"query": "PMCID: PMC22222222"}),
                    ({"collection": ["bican-2026"]}, ["--collection", "bican-2026"], {"collection": ["bican-2026"]}),
                    ({"query": "Planned marmoset putamen summary"}, ["Planned marmoset putamen summary"], {"query": "Planned marmoset putamen summary"}),
                ):
                    want_prod = [e["doi"] for e in search.filter_search_index(sidx_prod, **prod_page_kw)["entries"]]
                    self.assertTrue(want_prod, prod_page_kw)
                    self.assertEqual(self._cli_search_dois([*prod_cli_args, "--source", prod_url]), want_prod, prod_cli_args)
                    mcp_rem = mcp_server.handle_tool_call(rcat_prod, "search_papers", prod_mcp_args)
                    self.assertEqual([m["doi"] for m in mcp_rem["structuredContent"]["matches"]], want_prod, prod_mcp_args)
            finally:
                os.chdir(old_cwd)
                if saved_home is not None:
                    os.environ["RUNPAPERS_HOME"] = saved_home
        finally:
            httpd.shutdown()
            httpd.server_close()

        # 6. Emergency release hold (`active_hold`) routes the held pack to `in_progress` even when `include_unreleased=True`,
        #    maintaining 100% parity across `search.js`, `rp search --json`, and MCP `search_papers`.
        hold_reason = "Temporarily held while checking donor metadata."
        rel_doc = json.loads((pk_rel.dir / "verify" / "release.json").read_text())
        rel_doc["hold"] = {"active": True, "reason": hold_reason}
        write_json(pk_rel.dir / "verify" / "release.json", rel_doc)
        sdir_held, n_held_avail = site.build(self.reg, out=self.tmp / "site-held-unrel", base_url="http://127.0.0.1", include_unreleased=True)
        self.assertEqual(n_held_avail, 1)
        sidx_held = json.loads((sdir_held / "papers" / "search.json").read_text())
        held_entry = next(e for e in sidx_held["entries"] if e["doi"] == older_rel_doi)
        self.assertEqual(held_entry["status"], "in_progress")
        self.assertEqual(held_entry["status_reason"], hold_reason)
        self.assertIsNone(held_entry["url"])
        lcat_held = catalog.LocalCatalog(self.reg)
        for held_kw, held_cli, held_mcp in (
            ({"species": ["marmoset"]}, ["--species", "marmoset"], {"species": ["marmoset"]}),
            ({"query": "SMYD2"}, ["SMYD2"], {"query": "SMYD2"}),
            ({"query": "putamen"}, ["putamen"], {"query": "putamen"}),
        ):
            want_held = [e["doi"] for e in search.filter_search_index(sidx_held, **held_kw)["entries"]]
            self.assertEqual(self._cli_search_dois(held_cli), want_held, held_cli)
            mcp_held = mcp_server.handle_tool_call(lcat_held, "search_papers", held_mcp)
            self.assertEqual([m["doi"] for m in mcp_held["structuredContent"]["matches"]], want_held, held_mcp)
            if shutil.which("node"):
                js_held = (
                    "const assert = require('node:assert/strict');"
                    "const fs = require('node:fs');"
                    f"const S = require({json.dumps(str(sdir_held / 'search.js'))});"
                    f"const data = JSON.parse(fs.readFileSync({json.dumps(str(sdir_held / 'papers' / 'search.json'))}, 'utf8'));"
                    f"assert.deepEqual(S.filterSearchIndex(data, {json.dumps(held_kw)}).entries.map(e => e.doi), {json.dumps(want_held)});"
                )
                proc_h = subprocess.run(["node", "-e", js_held], capture_output=True, text=True)
                self.assertEqual(proc_h.returncode, 0, proc_h.stdout + "\n" + proc_h.stderr)

    # Real repository check: 10.1016/j.cell.2026.10.012 carries verified five-group tags without changing its content hash,
    # all 28 BICAN collection entries pass lint, /papers/ builds cleanly, and `node --test tests/search_ui.test.mjs` passes.
    def test_real_repo_bican_tags_and_papers_search_page(self):
        real_reg = Registry(ROOT)
        pk = real_reg.pack("10.1016/j.cell.2026.10.012")
        self.assertTrue(pk.has_tags_file)
        self.assertEqual(
            pk.tags,
            {
                "species": ["Human", "Macaque", "Marmoset"],
                "tissue_cell": [
                    "Caudate nucleus",
                    "Putamen",
                    "Nucleus accumbens",
                    "Globus pallidus",
                    "Subthalamic nucleus",
                    "Substantia nigra",
                ],
                "data_type": ["Single-nucleus multiome", "Spatial transcriptomics", "Patch-seq"],
                "disease": ["None (healthy donors)"],
                "collection": ["BICAN basal ganglia 2026"],
            },
        )
        # Editing or removing tags.toml on a copy of 10.1016/j.cell.2026.10.012 leaves content_hash and verify status unchanged.
        bg_copy = self.tmp / "bg-hash-check"
        shutil.copytree(real_reg.pack_dir(pk.doi), bg_copy)
        pk_copy = Pack(bg_copy)
        h_orig = pk.content_hash()
        st_orig = verify.status(pk)
        self.assertEqual(pk_copy.content_hash(), h_orig)
        (bg_copy / "tags.toml").write_text('species = ["Human"]\n')
        self.assertEqual(Pack(bg_copy).content_hash(), h_orig)
        self.assertEqual(verify.status(Pack(bg_copy))["badges"], st_orig["badges"])
        (bg_copy / "tags.toml").unlink()
        self.assertEqual(Pack(bg_copy).content_hash(), h_orig)

        pack_lint = spec.lint(pk, expected_dir=real_reg.pack_dir(pk.doi))
        self.assertEqual(spec.errors(pack_lint), [])
        self.assertFalse(any(code.startswith(("tags.", "vocab.")) for _, code, _ in pack_lint), pack_lint)
        self.assertEqual(spec.lint_collections(real_reg), {})
        self.assertEqual(len(real_reg.planned()), 28)

        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("real-repo unit test must stay offline")):
            sdir, _ = site.build(
                real_reg,
                out=self.tmp / "real-site",
                base_url="https://runpapers.com",
                include_unreleased=True,
                l1_dir=self.tmp / "empty-l1",
            )
        for rel in ("papers/index.html", "papers/index.md", "papers/search.json", "search.js"):
            p = sdir / rel
            self.assertTrue(p.is_file(), rel)
            txt = p.read_text()
            self.assertIsNone(
                re.search(r"\b(lite|full|tier|tiers|tiered|stage|badges|badge)\b", txt, re.I),
                f"forbidden token in {rel}",
            )

        if shutil.which("node"):
            r = subprocess.run(
                ["node", "--test", str(ROOT / "tests" / "search_ui.test.mjs")],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)


if __name__ == "__main__":
    unittest.main()
