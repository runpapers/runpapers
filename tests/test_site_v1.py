"""Offline tests for public website routing, markdown twins, legacy redirects, available-only filtering,
brand kit integration, external-link hygiene, <300 KB first-load budget, and zero public stage/badge/tier tokens."""
import contextlib
import hashlib
import html.parser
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
import unittest
from unittest import mock
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import catalog, cli, ids, mcp_server, ops, release, requests_log, site, stats, usertest, verify  # noqa: E402
from runpapers.registry import Registry, write_json  # noqa: E402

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

TARGETS = """\
[[target]]
recipe = "fig1"
metric = "n_total"
expected = 80
tolerance = { exact = true }
source = "Table S1"
"""

QUESTIONS = "".join(
    f'[[question]]\nid = "q{i}"\nask = "Question {i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "Table S1"\n'
    for i in range(1, 4)
)


class SiteV1Tests(unittest.TestCase):
    DOI_RELEASED = "10.9999/released.pack.2026"
    DOI_UNRELEASED = "10.9999/unreleased.pack.2026"
    DOI_PLANNED = "10.9999/planned.only.2026"

    def setUp(self):
        self._saved = {
            k: os.environ.get(k)
            for k in (
                "RUNPAPERS_HOME",
                "RUNPAPERS_CACHE",
                "RUNPAPERS_NO_CAP",
                "RUNPAPERS_BASE",
                "RUNPAPERS_STATS",
                "RUNPAPERS_INTAKE",
            )
        }
        self.addCleanup(self._restore_env)
        os.environ.pop("RUNPAPERS_STATS", None)
        os.environ.pop("RUNPAPERS_INTAKE", None)
        self.tmp = Path(tempfile.mkdtemp(prefix="rp-site-v1-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "reg"
        (self.root / "papers").mkdir(parents=True)
        (self.root / "collections").mkdir()
        (self.root / "runpapers.toml").write_text('name = "RunPapers"\n[publish]\ngithub_repo = "runpapers/runpapers"\n')
        shutil.copytree(ROOT / "vocab", self.root / "vocab")
        (self.root / "collections" / "bican-2026.toml").write_text(
            f'[[paper]]\ndoi = "{self.DOI_PLANNED}"\npmid = "77777777"\n'
            f'title = "Planned striatal atlas"\nfirst_author = "Pat Planner"\njournal = "Cell"\nyear = 2026\n'
            f'[paper.tags]\nspecies = ["Human"]\ntissue_cell = ["Putamen"]\ndata_type = ["Patch-seq"]\n'
        )
        os.environ["RUNPAPERS_HOME"] = str(self.root)
        os.environ["RUNPAPERS_CACHE"] = str(self.tmp / "cache")
        os.environ["RUNPAPERS_NO_CAP"] = "1"
        self.reg = Registry(self.root)

        self._create_pack(
            self.DOI_RELEASED,
            pmid="11111111",
            title="Released primate putamen multiomic atlas",
            first_author="Ada Released",
            publish=True,
        )
        self._create_pack(
            self.DOI_UNRELEASED,
            pmid="22222222",
            title="Unreleased draft caudate study",
            first_author="Ben Draft",
            publish=False,
        )

    def _restore_env(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        self._restore_env()

    def _create_pack(self, doi, *, pmid, title, first_author, publish):
        d = self.reg.pack_dir(doi)
        (d / "recipes").mkdir(parents=True, exist_ok=True)
        (d / "evals").mkdir(exist_ok=True)
        (d / "pack.toml").write_text(
            f'spec = "runpapers/0.2"\n'
            f'[paper]\n'
            f'doi = "{doi}"\n'
            f'pmid = "{pmid}"\n'
            f'title = {json.dumps(title)}\n'
            f'first_author = {json.dumps(first_author)}\n'
            f'journal = "Cell"\n'
            f'year = 2026\n'
            f'license = "CC-BY-4.0"\n'
            f'collections = ["bican-2026"]\n'
            f'[pack]\n'
            f'version = "0.1.0"\n'
            f'summary = {json.dumps("Summary for " + title)}\n'
            f'license = "CC-BY-4.0"\n'
            f'maintainers = [{{ name = "RunPapers" }}]\n'
            f'[profile]\n'
            f'key_genes = ["SMYD2"]\n'
            f'cell_types = ["D2 SPN"]\n'
            f'[[data]]\n'
            f'id = "counts"\n'
            f'title = "Donor counts"\n'
            f'url = "https://example.org/counts.csv"\n'
            f'size = {len(CSV)}\n'
            f'md5 = "{hashlib.md5(CSV).hexdigest()}"\n'
            f'source = "Public Archive"\n'
            f'license = "Allen Institute Terms of Use (https://alleninstitute.org/terms-of-use/)"\n'
            f'[[recipes]]\n'
            f'id = "fig1"\n'
            f'title = "Donor counts panel"\n'
            f'panel = "Figure 1B"\n'
            f'script = "recipes/fig1.py"\n'
            f'data = ["counts"]\n'
            f'needs = {{ memory_gb = 4, gpu = false, minutes = 2 }}\n'
        )
        (d / "targets.toml").write_text(TARGETS)
        (d / "SKILL.md").write_text(
            f"---\nname: {ids.skill_name(doi)}\ndescription: Instructions for {title}\n---\n"
            f"# {title}\n"
            f"## What this paper did and found\nProfiled human putamen donors.\n"
            f"## Data\ncounts.csv holds donor counts.\n"
            f"## Recipes\nfig1 reproduces Figure 1B.\n"
            f"## Guardrails\nDonors, not cells, are the replicates.\n"
            f"## Answering new questions\nAggregate per donor.\n"
        )
        (d / "evals" / "questions.toml").write_text(QUESTIONS)
        (d / "recipes" / "fig1.py").write_text(RECIPE)
        (d / "tags.toml").write_text(
            'species = ["Human", "Marmoset"]\n'
            'tissue_cell = ["Putamen"]\n'
            'data_type = ["Single-nucleus multiome"]\n'
            'disease = ["None (healthy donors)"]\n'
            'collection = ["BICAN basal ganglia 2026"]\n'
        )
        cache = Path(os.environ["RUNPAPERS_CACHE"]) / "data" / ids.doi_slug(doi)
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "counts.csv").write_bytes(CSV)

        pk = self.reg.pack(doi)
        l1_dir = ops.l1_out(self.reg, pk)
        self.assertTrue(verify.run_l1(pk, ci=False, quiet=True, keep_out=l1_dir)["pass"])
        verify.record_review(pk, "pass", "reviewer")
        verify.record_signoff(pk, "approve", "RunPapers")
        h = pk.content_hash()
        write_json(d / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "pack_hash": h, "at": "2026-11-25T10:00:00Z"},
                {"agent": "agy", "family": "google", "pass": True, "pack_hash": h, "at": "2026-11-25T10:05:00Z"},
            ]
        })
        release.build(self.reg, pk)
        if publish:
            rel_rec = json.loads((d / "verify" / "release.json").read_text())
            rel_rec["releases"][-1]["published"] = {
                "zenodo": {
                    "at": "2026-11-25T12:00:00Z",
                    "doi": "10.5281/zenodo.9999999",
                    "concept_doi": "10.5281/zenodo.9999998",
                    "url": "https://zenodo.org/records/9999999",
                },
                "github": {
                    "at": "2026-11-25T12:01:00Z",
                    "tag": f"pack/{pk.slug}/v0.1.0",
                    "url": f"https://github.com/runpapers/runpapers/releases/tag/pack/{pk.slug}/v0.1.0",
                },
                "huggingface": {
                    "at": "2026-11-25T12:02:00Z",
                    "repo": f"RunPapers/{pk.slug}",
                    "url": f"https://huggingface.co/datasets/RunPapers/{pk.slug}",
                },
            }
            write_json(d / "verify" / "release.json", rel_rec)
        else:
            # Draft-only preview must still count as unreleased on the public site.
            rel_rec = json.loads((d / "verify" / "release.json").read_text())
            rel_rec["releases"][-1]["published"] = {
                "zenodo-draft": {"at": "2026-11-25T12:00:00Z", "draft": True},
            }
            write_json(d / "verify" / "release.json", rel_rec)
        return pk

    # Canonical routes each write index.html + index.md; legacy addresses redirect; /news, /blog, /events stay free.
    def test_all_routes_twins_and_legacy_redirects(self):
        sdir = self.tmp / "built-site"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["site", "build", "--out", str(sdir), "--base-url", "https://runpapers.com"])

        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        canonical_dirs = [
            sdir,
            sdir / "papers",
            sdir / "papers" / rel_slug,
            sdir / "requests",
            sdir / "guide",
            sdir / "about",
        ]
        for d in canonical_dirs:
            self.assertTrue((d / "index.html").is_file(), d)
            self.assertTrue((d / "index.md").is_file(), d)
            html_txt = (d / "index.html").read_text()
            self.assertIn('<link rel="alternate" type="text/markdown" href="index.md">', html_txt, d)

        # Legacy redirects point to canonical directory URLs.
        redirects = [
            (sdir / "doi" / ids.doi_relpath(self.DOI_RELEASED) / "index.html", f"https://runpapers.com/papers/{rel_slug}/"),
            (sdir / "guide.html", "https://runpapers.com/guide/"),
            (sdir / "requests.html", "https://runpapers.com/requests/"),
            (sdir / "about.html", "https://runpapers.com/about/"),
        ]
        for rpath, target in redirects:
            self.assertTrue(rpath.is_file(), rpath)
            rtxt = rpath.read_text()
            self.assertIn(f'url={target}', rtxt)
            self.assertIn(f'<link rel="canonical" href="{target}">', rtxt)

        # Reserved routes remain unoccupied.
        for reserved in ("news", "blog", "events"):
            self.assertFalse((sdir / reserved).exists(), reserved)

    # Zero stage, badge, or tier words anywhere in the built site; index.json has no stage or badges keys;
    # standalone RemoteCatalog, CLI, and MCP work cleanly against the v1 index.json.
    def test_no_stage_badge_or_tier_words_anywhere_in_built_site(self):
        # Log requests on released, unreleased, and planned papers so requests.json and /requests/ are exercised too.
        requests_log.vote(self.reg, self.DOI_RELEASED, by="u1")
        requests_log.vote(self.reg, self.DOI_UNRELEASED, by="u1")
        requests_log.vote(self.reg, self.DOI_PLANNED, by="u1")

        sdir, n = site.build(self.reg, out=self.tmp / "site-no-badges", base_url="https://runpapers.com")
        self.assertEqual(n, 1)

        forbidden = re.compile(r"agent-tested|reproduces:|badge|\bstage\b|\blite\b|full[- ]tier|\btier\b", re.I)
        checked_files = 0
        for p in sorted(sdir.rglob("*")):
            if p.is_file() and p.suffix not in (".png", ".woff2", ".ico"):
                txt = p.read_text(errors="ignore")
                m = forbidden.search(txt)
                self.assertIsNone(
                    m,
                    f"forbidden token {m.group(0)!r} in {p.relative_to(sdir)}" if m else "",
                )
                checked_files += 1
        self.assertGreaterEqual(checked_files, 18)

        idx = json.loads((sdir / "index.json").read_text())
        self.assertEqual(len(idx["papers"]), 1)
        paper_entry = idx["papers"][0]
        self.assertEqual(paper_entry["doi"], self.DOI_RELEASED)
        self.assertEqual(paper_entry["status"], "available")
        self.assertNotIn("stage", paper_entry)
        self.assertNotIn("badges", paper_entry)

        # Serve the built site over HTTP and verify RemoteCatalog, CLI, and MCP work without stage/badges in index.json.
        httpd = site.serve(sdir, port=0, quiet=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            # Re-build with local base URL so AGENT.md and URLs match httpd.
            site.build(self.reg, out=sdir, base_url=url)
            rcat = catalog.RemoteCatalog(url, cache_dir=self.tmp / "rcache")
            saved_home = os.environ.pop("RUNPAPERS_HOME", None)
            old_cwd = os.getcwd()
            try:
                os.chdir(self.tmp)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                    cli.main(["search", "SMYD2", "--source", url, "--json"])
                cli_rows = json.loads(buf.getvalue())
                self.assertEqual([r["doi"] for r in cli_rows], [self.DOI_RELEASED])

                mcp_srch = mcp_server.handle_tool_call(rcat, "search_papers", {"species": ["marmoset"]})
                self.assertFalse(mcp_srch["isError"])
                self.assertEqual(mcp_srch["structuredContent"]["matches"][0]["doi"], self.DOI_RELEASED)

                mcp_det = mcp_server.handle_tool_call(rcat, "get_paper", {"id": "11111111"})
                self.assertFalse(mcp_det["isError"])
                self.assertIsNone(mcp_det["structuredContent"]["verification_warning"])

                mcp_sk = mcp_server.handle_tool_call(rcat, "get_skill", {"id": self.DOI_RELEASED})
                self.assertFalse(mcp_sk["isError"])
                self.assertIn("Donors, not cells", mcp_sk["structuredContent"]["content_markdown"])

                mcp_recs = mcp_server.handle_tool_call(rcat, "list_recipes", {"id": self.DOI_RELEASED})
                self.assertFalse(mcp_recs["isError"])
                self.assertTrue(mcp_recs["structuredContent"]["recipes"][0]["l1_pass"])
            finally:
                os.chdir(old_cwd)
                if saved_home is not None:
                    os.environ["RUNPAPERS_HOME"] = saved_home
        finally:
            httpd.shutdown()
            httpd.server_close()

    # With one released and one unreleased pack, only the released one appears publicly;
    # zero-available-packs state and pre-release usertest preview (`include_unreleased=True`) both work cleanly.
    def test_only_released_packs_appear_publicly(self):
        sdir, n = site.build(self.reg, out=self.tmp / "site-public", base_url="https://runpapers.com")
        self.assertEqual(n, 1)

        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        unrel_slug = ids.doi_slug(self.DOI_UNRELEASED)

        self.assertTrue((sdir / "papers" / rel_slug / "index.html").is_file())
        self.assertFalse((sdir / "papers" / unrel_slug).exists())
        self.assertFalse((sdir / "doi" / ids.doi_relpath(self.DOI_UNRELEASED)).exists())

        home_html = (sdir / "index.html").read_text()
        self.assertIn("Released primate putamen multiomic atlas", home_html)
        self.assertNotIn(f"papers/{unrel_slug}/", home_html)
        self.assertNotIn(self.DOI_UNRELEASED, home_html)
        self.assertNotIn("Unreleased draft caudate study", home_html)

        llms_txt = (sdir / "llms.txt").read_text()
        self.assertIn(self.DOI_RELEASED, llms_txt)
        self.assertNotIn(self.DOI_UNRELEASED, llms_txt)

        sitemap_txt = (sdir / "sitemap.xml").read_text()
        self.assertIn(f"https://runpapers.com/papers/{rel_slug}/", sitemap_txt)
        self.assertNotIn(unrel_slug, sitemap_txt)
        self.assertNotIn(self.DOI_UNRELEASED, sitemap_txt)

        idx = json.loads((sdir / "index.json").read_text())
        self.assertEqual([p["doi"] for p in idx["papers"]], [self.DOI_RELEASED])

        # In /papers/search.json, the released pack is "available" and the unreleased pack is "in_progress" with url=None.
        sjson = json.loads((sdir / "papers" / "search.json").read_text())
        by_doi = {e["doi"]: e for e in sjson["entries"]}
        self.assertEqual(by_doi[self.DOI_RELEASED]["status"], "available")
        self.assertEqual(by_doi[self.DOI_RELEASED]["url"], f"/papers/{rel_slug}/")
        self.assertEqual(by_doi[self.DOI_UNRELEASED]["status"], "in_progress")
        self.assertIsNone(by_doi[self.DOI_UNRELEASED]["url"])
        self.assertEqual(sjson["entries"][0]["doi"], self.DOI_RELEASED)

        # Pre-release usertest builds with include_unreleased=True so an unreleased pack's AGENT.md is served locally.
        preview_dir, n_prev = site.build(self.reg, out=self.tmp / "site-preview", base_url="http://127.0.0.1", include_unreleased=True)
        self.assertEqual(n_prev, 2)
        self.assertTrue((preview_dir / "papers" / unrel_slug / "AGENT.md").is_file())
        unrel_pk = self.reg.pack(self.DOI_UNRELEASED)
        prompt = usertest.harness_prompt(unrel_pk.card(), "http://127.0.0.1", unrel_pk.evals)
        self.assertIn(f"http://127.0.0.1/papers/{unrel_slug}/AGENT.md", prompt)

        # Zero-released-packs state (remove published release from DOI_RELEASED) builds cleanly with 0 available papers.
        (self.reg.pack_dir(self.DOI_RELEASED) / "verify" / "release.json").unlink()
        empty_dir, n_empty = site.build(self.reg, out=self.tmp / "site-empty", base_url="https://runpapers.com")
        self.assertEqual(n_empty, 0)
        self.assertEqual(json.loads((empty_dir / "index.json").read_text())["papers"], [])
        self.assertIn("No packs available yet", (empty_dir / "llms.txt").read_text())
        self.assertIn("No packs are available yet.", (empty_dir / "index.html").read_text())
        self.assertTrue((empty_dir / "papers" / "index.html").is_file())

    # Every page loads assets only from runpapers.com (self-hosted fonts, CSS, JS, icons, logo, social card);
    # external <a href> links carry rel="noopener" and point only to allowed scientific/code/archive/license hosts;
    # IBM Plex woff2 files are unmodified, zero green appears in tokens/CSS/SVGs, and WCAG AA contrast holds.
    def test_only_self_hosted_assets_and_allowed_external_links(self):
        requests_log.vote(self.reg, self.DOI_PLANNED, by="biologist1")

        sdir, n = site.build(self.reg, out=self.tmp / "site-ac5", base_url="https://runpapers.com")
        self.assertEqual(n, 1)

        allowed_external_hosts = {
            "runpapers.com",
            "doi.org",
            "pubmed.ncbi.nlm.nih.gov",
            "github.com",
            "zenodo.org",
            "huggingface.co",
            "orcid.org",
            "alleninstitute.org",
            "creativecommons.org",
        }

        class _PageAudit(html.parser.HTMLParser):
            def __init__(self):
                super().__init__()
                self.assets = []
                self.links = []
                self.ids = set()

            def handle_starttag(self, tag, attrs):
                ad = dict(attrs)
                if ad.get("id"):
                    self.ids.add(ad["id"])
                if tag == "a" and "href" in ad:
                    self.links.append((ad["href"], ad.get("rel", "")))
                elif tag == "link" and "href" in ad:
                    self.assets.append((tag, ad.get("rel", ""), ad["href"]))
                elif tag in ("script", "img") and "src" in ad:
                    self.assets.append((tag, "", ad["src"]))
                elif tag == "source" and "srcset" in ad:
                    for part in ad["srcset"].split(","):
                        u = part.strip().split()[0]
                        if u:
                            self.assets.append((tag, "", u))
                elif tag == "meta" and ad.get("property") == "og:image" and "content" in ad:
                    self.assets.append(("meta:og:image", "", ad["content"]))

        html_files = sorted(sdir.rglob("*.html"))
        self.assertGreaterEqual(len(html_files), 10)
        audits = {}
        for hp in html_files:
            parser = _PageAudit()
            parser.feed(hp.read_text())
            audits[hp] = parser

        for hp, audit in audits.items():
            rel_hp = hp.relative_to(sdir)
            for tag, link_rel, url in audit.assets:
                self.assertFalse(url.startswith("//"), f"protocol-relative asset {url} in {rel_hp}")
                if url.startswith(("http://", "https://")):
                    parsed = urllib.parse.urlparse(url)
                    self.assertEqual(parsed.scheme, "https", f"non-HTTPS asset {url} in {rel_hp}")
                    self.assertEqual(parsed.netloc, "runpapers.com", f"third-party asset {url} in {rel_hp}")
                    local_target = sdir / parsed.path.lstrip("/")
                    if local_target.is_dir():
                        local_target = local_target / "index.html"
                    self.assertTrue(local_target.is_file(), f"missing asset {local_target} for {url} in {rel_hp}")
                else:
                    clean = url.split("?")[0].split("#")[0]
                    local_target = (hp.parent / clean).resolve()
                    self.assertTrue(local_target.exists(), f"missing relative asset {url} ({tag}/{link_rel}) in {rel_hp}")

            for href, rel_attr in audit.links:
                self.assertFalse(href.startswith("//"), f"protocol-relative link {href} in {rel_hp}")
                if href.startswith(("http://", "https://")):
                    parsed = urllib.parse.urlparse(href)
                    self.assertEqual(parsed.scheme, "https", f"non-HTTPS link {href} in {rel_hp}")
                    self.assertIn(parsed.netloc, allowed_external_hosts, f"disallowed external link {href} in {rel_hp}")
                    if parsed.netloc != "runpapers.com":
                        rel_tokens = set(rel_attr.split())
                        self.assertIn("noopener", rel_tokens, f"external link {href} missing rel=noopener in {rel_hp}")
                elif not href.startswith("#"):
                    path_part, _, frag = href.partition("#")
                    path_part = path_part.split("?")[0]
                    target = (hp.parent / path_part).resolve() if path_part else hp
                    if target.is_dir():
                        target = target / "index.html"
                    self.assertTrue(target.is_file(), f"broken internal link {href} in {rel_hp}")
                    if frag and target in audits:
                        self.assertIn(frag, audits[target].ids, f"missing anchor #{frag} in {target.relative_to(sdir)} from {rel_hp}")

        # Verify every CSS url(...) in style.css is relative and exists locally.
        css_txt = (sdir / "style.css").read_text()
        css_urls = re.findall(r'url\(["\']?([^)"\']+)["\']?\)', css_txt)
        self.assertGreaterEqual(len(css_urls), 5)
        for cu in css_urls:
            self.assertFalse(cu.startswith(("http://", "https://", "//", "data:")), cu)
            self.assertTrue((sdir / cu).is_file(), cu)

        # IBM Plex Sans woff2 files must stay byte-for-byte identical to brand/fonts/ (IBM Reserved Font Name license).
        for plex_name in (
            "IBMPlexSans-Var-Roman-Latin1.woff2",
            "IBMPlexSans-Var-Roman-Greek.woff2",
            "IBMPlexSans-Var-Italic-Latin1.woff2",
        ):
            src_hash = hashlib.sha256((ROOT / "brand" / "fonts" / plex_name).read_bytes()).hexdigest()
            dst_hash = hashlib.sha256((sdir / "assets" / "fonts" / plex_name).read_bytes()).hexdigest()
            self.assertEqual(dst_hash, src_hash, plex_name)

        # Palette & zero-green check + WCAG AA contrast >= 4.5:1 across light and dark foreground/background pairs.
        self.assertIsNone(re.search(r"\b(green|lime|emerald|teal)\b|#(?:00ff00|0f0|22c55e|16a34a|10b981)", css_txt, re.I))
        pal = json.loads((ROOT / "brand" / "color" / "palette.json").read_text())
        light = {c["id"]: c["hex"] for c in pal["colors"]}
        dark = pal["dark"]

        def _rel_lum(hex_str):
            rgb = [int(hex_str[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
            lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
            return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

        def _contrast(fg, bg):
            l1, l2 = sorted((_rel_lum(fg), _rel_lum(bg)), reverse=True)
            return (l1 + 0.05) / (l2 + 0.05)

        for label, fg, bg in [
            ("light body on slide", light["hematoxylin"], light["slide"]),
            ("light body on white", light["hematoxylin"], "#FFFFFF"),
            ("light body on wash", light["hematoxylin"], light["eosin-wash"]),
            ("light secondary on slide", light["counterstain"], light["slide"]),
            ("light secondary on white", light["counterstain"], "#FFFFFF"),
            ("light link on slide", light["eosin-ink"], light["slide"]),
            ("light link on white", light["eosin-ink"], "#FFFFFF"),
            ("light link on wash", light["eosin-ink"], light["eosin-wash"]),
            ("light primary button", "#FFFFFF", light["eosin-ink"]),
            ("dark body on slide", dark["hematoxylin"], dark["slide"]),
            ("dark body on surface", dark["hematoxylin"], "#1B1D3C"),
            ("dark body on wash", dark["hematoxylin"], dark["eosin-wash"]),
            ("dark secondary on slide", dark["counterstain"], dark["slide"]),
            ("dark secondary on surface", dark["counterstain"], "#1B1D3C"),
            ("dark link on slide", dark["eosin-ink"], dark["slide"]),
            ("dark link on surface", dark["eosin-ink"], "#1B1D3C"),
            ("dark link on wash", dark["eosin-ink"], dark["eosin-wash"]),
            ("dark primary button", dark["slide"], dark["eosin-ink"]),
        ]:
            self.assertGreaterEqual(_contrast(fg, bg), 4.5, f"{label}: {_contrast(fg, bg):.2f}:1")

        # Biologist copy checks on /, /requests/, /guide/, and /about/#how-we-count.
        home_txt = (sdir / "index.html").read_text()
        self.assertIn("Reproduce the paper. Then ask your own question.", home_txt)
        self.assertIn('<form class="home-search" action="papers/" method="get" role="search">', home_txt)
        self.assertIn("Copy one prompt into your AI agent.", home_txt)
        self.assertIn("Request a paper", home_txt)
        self.assertIn('id="how-we-count"', (sdir / "about" / "index.html").read_text())
        req_txt = (sdir / "requests" / "index.html").read_text()
        # /requests/ shows the statuses its papers have; the four public statuses are explained on About.
        self.assertIn("Requested", req_txt)
        about_txt = (sdir / "about" / "index.html").read_text()
        for st_word in ("Requested", "In progress", "Available", "Not possible"):
            self.assertIn(st_word, about_txt)
        for legacy_st in ("Checking the data", "Being built", "Being checked"):
            self.assertNotIn(legacy_st, req_txt)

    @staticmethod
    def _first_load_bytes(sdir, html_path):
        """Sum HTML + local CSS + local JS + local non-figure SVGs/icons + initial Latin-1 @font-face woff2 files."""
        seen = set()
        total = 0

        def add_file(p):
            nonlocal total
            rp = p.resolve()
            if rp not in seen and rp.is_file():
                seen.add(rp)
                total += rp.stat().st_size

        add_file(html_path)
        txt = html_path.read_text()

        # Stylesheets and scripts loaded by the document.
        for href in re.findall(r'<link[^>]+rel="stylesheet"[^>]+href="([^"]+)"', txt):
            css_path = (html_path.parent / href.split("?")[0]).resolve()
            add_file(css_path)
            if css_path.is_file():
                css_text = css_path.read_text()
                for block in re.findall(r"@font-face\s*\{([^}]+)\}", css_text):
                    m_url = re.search(r'url\(["\']?([^)"\']+)["\']?\)', block)
                    if not m_url:
                        continue
                    m_range = re.search(r"unicode-range\s*:\s*([^;]+)", block)
                    # Only fonts whose unicode-range covers basic ASCII/Latin-1 (or lacks unicode-range) load on Latin-1 pages.
                    loads_latin1 = (m_range is None) or bool(re.search(r"U\+00[0-7][0-9A-Fa-f]", m_range.group(1)))
                    is_italic = bool(re.search(r"font-style\s*:\s*italic", block))
                    if loads_latin1 and not is_italic:
                        add_file(css_path.parent / m_url.group(1))

        for src in re.findall(r'<script[^>]+src="([^"]+)"', txt):
            add_file(html_path.parent / src.split("?")[0])

        # SVG favicon + visible brand SVG images (excluding reproduced paper figure PNGs per Spec 002 AC 9).
        for icon_href in re.findall(r'<link[^>]+rel="icon"[^>]+type="image/svg\+xml"[^>]+href="([^"]+)"', txt):
            add_file(html_path.parent / icon_href.split("?")[0])
        for img_src in re.findall(r'<img[^>]+src="([^"]+)"', txt):
            clean = img_src.split("?")[0]
            if clean.startswith("figures/") or "/figures/" in clean:
                continue
            add_file(html_path.parent / clean)

        return total, sorted(p.relative_to(sdir).as_posix() for p in seen)

    # First load of `/` and a paper page stays well under 300 KB excluding figures.
    def test_first_load_bytes_under_300kb(self):
        sdir, n = site.build(self.reg, out=self.tmp / "site-ac9", base_url="https://runpapers.com")
        self.assertEqual(n, 1)
        rel_slug = ids.doi_slug(self.DOI_RELEASED)

        home_bytes, home_files = self._first_load_bytes(sdir, sdir / "index.html")
        paper_bytes, paper_files = self._first_load_bytes(sdir, sdir / "papers" / rel_slug / "index.html")

        self.assertIn("assets/fonts/IBMPlexSans-Var-Roman-Latin1.woff2", home_files)
        self.assertIn("assets/fonts/SourceSerif4-Var-Roman-Latin1.woff2", home_files)
        self.assertNotIn("assets/fonts/SourceSerif4-Var-Roman-LatinExt.woff2", home_files)
        self.assertNotIn("assets/fonts/IBMPlexSans-Var-Roman-Greek.woff2", home_files)
        self.assertIn("assets/logo/runpapers-logo.svg", home_files)

        self.assertLess(home_bytes, 300_000, f"home first load {home_bytes} B >= 300 KB: {home_files}")
        self.assertLess(paper_bytes, 300_000, f"paper first load {paper_bytes} B >= 300 KB: {paper_files}")

        # Even if italic Latin-1 woff2 were also fetched, total still stays under 300 KB.
        italic_size = (sdir / "assets" / "fonts" / "IBMPlexSans-Var-Italic-Latin1.woff2").stat().st_size
        self.assertLess(paper_bytes + italic_size, 300_000)

        # Also verify against the real repository's 31-recipe pack (10.1016/j.cell.2026.10.012) in preview mode.
        real_reg = Registry(ROOT)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("real-repo unit test must stay offline")):
            real_site, _ = site.build(
                real_reg,
                out=self.tmp / "real-ac9",
                base_url="https://runpapers.com",
                include_unreleased=True,
                l1_dir=self.tmp / "empty-l1",
            )
        real_home_bytes, _ = self._first_load_bytes(real_site, real_site / "index.html")
        real_paper_bytes, _ = self._first_load_bytes(
            real_site,
            real_site / "papers" / "10-1016-j-cell-2026-10-012" / "index.html",
        )
        self.assertLess(real_home_bytes, 300_000, real_home_bytes)
        self.assertLess(real_paper_bytes, 285_000, real_paper_bytes)

        # Deterministic clean-worktree check: even when git-ignored `build/` is absent, synthesize all 31 figure PNGs,
        # a multi-version CHANGELOG.md ("Versions" block), and dual Zenodo DOIs (version + concept) on a copy of the
        # 31-panel pack and verify first-load weight stays below 285,000 B (spec 002's budget is 300,000 B; the real-pack
        # check above uses 285,000 B too). Showing requests and comments the moment they are made (2026-11-30) added
        # ~3.4 KB of forms.js; the next saving is loading forms.js on first use of a form.
        sim_root = self.tmp / "sim-31panel-reg"
        (sim_root / "papers").mkdir(parents=True)
        (sim_root / "collections").mkdir()
        (sim_root / "runpapers.toml").write_text((ROOT / "runpapers.toml").read_text())
        shutil.copytree(ROOT / "vocab", sim_root / "vocab")
        shutil.copytree(ROOT / "brand", sim_root / "brand")
        sim_pack_dir = sim_root / "papers" / "10-1016-j-cell-2026-10-012"
        shutil.copytree(Registry(ROOT).pack("10.1016/j.cell.2026.10.012").dir, sim_pack_dir)
        (sim_pack_dir / "pack.toml").write_text(
            (sim_pack_dir / "pack.toml").read_text().replace('version = "0.1.0"', 'version = "0.1.1"', 1)
        )
        (sim_pack_dir / "CHANGELOG.md").write_text(
            "# Changelog\n\n## 0.1.1 (2026-12-05)\n- Clarified donor-level replicate covariate instructions in SKILL.md (#12).\n"
        )
        sim_reg = Registry(sim_root)
        sim_pk = sim_reg.pack("10.1016/j.cell.2026.10.012")
        sim_hash = sim_pk.content_hash()
        l1_path = sim_pack_dir / "verify" / "l1.json"
        l1_obj = json.loads(l1_path.read_text()) if l1_path.is_file() else {"recipes": {}}
        l1_obj["pack_hash"] = sim_hash
        l1_obj["pass"] = True
        sim_l1_dir = sim_root / "build" / "l1"
        for r in sim_pk.recipes:
            rid = r["id"]
            rec_dir = sim_l1_dir / sim_pk.slug / rid
            rec_dir.mkdir(parents=True, exist_ok=True)
            fig_names = (l1_obj.get("recipes") or {}).get(rid, {}).get("figures") or [f"{rid}.png"]
            for fn in fig_names:
                (rec_dir / fn).write_bytes(b"\x89PNG\r\n\x1a\nfake")
        write_json(l1_path, l1_obj)
        write_json(sim_pack_dir / "verify" / "release.json", {
            "pack_hash": sim_hash,
            "releases": [
                {
                    "version": "0.1.0",
                    "pack_hash": "0" * 64,
                    "published": {
                        "zenodo": {
                            "at": "2026-11-25T12:00:00Z",
                            "doi": "10.5281/zenodo.1010101",
                            "concept_doi": "10.5281/zenodo.1010100",
                            "url": "https://zenodo.org/records/1010101",
                        }
                    },
                },
                {
                    "version": "0.1.1",
                    "pack_hash": sim_hash,
                    "figures_pdf": f"runpapers-{sim_pk.slug}-v0.1.1-figures.pdf",
                    "figures_pdf_pages": 9,
                    "figures_pdf_bytes": 16_300_000,
                    "figures_pdf_sha256": "a" * 64,
                    "published": {
                        "zenodo": {
                            "at": "2026-12-05T12:00:00Z",
                            "doi": "10.5281/zenodo.1010102",
                            "concept_doi": "10.5281/zenodo.1010100",
                            "url": "https://zenodo.org/records/1010102",
                        },
                        "github": {
                            "at": "2026-12-05T12:01:00Z",
                            "tag": f"pack/{sim_pk.slug}/v0.1.1",
                            "url": f"https://github.com/runpapers/runpapers/releases/tag/pack/{sim_pk.slug}/v0.1.1",
                        },
                        "huggingface": {
                            "at": "2026-12-05T12:02:00Z",
                            "repo": f"RunPapers/{sim_pk.slug}",
                            "tag": "v0.1.1",
                            "url": f"https://huggingface.co/datasets/RunPapers/{sim_pk.slug}",
                        },
                    },
                },
            ],
        })
        sim_site, sim_n = site.build(sim_reg, out=self.tmp / "sim-31-site", base_url="https://runpapers.com", l1_dir=sim_l1_dir)
        self.assertEqual(sim_n, 1)
        sim_phtml_path = sim_site / "papers" / "10-1016-j-cell-2026-10-012" / "index.html"
        sim_phtml = sim_phtml_path.read_text()
        self.assertGreaterEqual(sim_phtml.count('<img src="figures/'), 31)
        sim_checks = (sim_phtml_path.parent / "checks" / "index.html").read_text()
        self.assertGreaterEqual(sim_phtml.count("<tr><td>") + sim_checks.count("<tr><td>"), 31 + 165 + 60)
        self.assertIn("All reproduced figures (PDF, 9 pages, 16.3 MB)", sim_phtml)
        self.assertIn("Hugging Face mirror", sim_phtml)
        self.assertEqual(list(sim_site.rglob("*.pdf")), [])
        self.assertIn("n_nuclei_total", sim_checks)
        self.assertIn('href="checks/"', sim_phtml)
        self.assertIn("<h2>Versions</h2>", sim_phtml)
        self.assertIn("https://doi.org/10.5281/zenodo.1010100", sim_phtml)
        sim_31_bytes, _ = self._first_load_bytes(sim_site, sim_phtml_path)
        self.assertLess(sim_31_bytes, 285_000, sim_31_bytes)
        self.assertLess(sim_31_bytes, 285_000, sim_31_bytes)

    # Copy prompt contains DOI, PMID, and AGENT.md URL, with zero '<' placeholders anywhere;
    # paper page includes top-to-bottom biologist sections, collapsible long authors, hidden usage when stats.json is absent,
    # and DOI-prefilled Report a problem link.
    def test_copy_prompt_has_doi_pmid_agent_url_and_no_placeholder(self):
        sdir, n = site.build(self.reg, out=self.tmp / "site-ac4", base_url="https://runpapers.com")
        self.assertEqual(n, 1)
        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        agent_url = f"https://runpapers.com/papers/{rel_slug}/AGENT.md"

        phtml = (sdir / "papers" / rel_slug / "index.html").read_text()
        pmd = (sdir / "papers" / rel_slug / "index.md").read_text()
        agent_md_txt = (sdir / "papers" / rel_slug / "AGENT.md").read_text()

        m_prompt = re.search(r'<pre class="prompt" id="p0">(.*?)</pre>', phtml, re.S)
        self.assertIsNotNone(m_prompt)
        import html as std_html
        prompt_txt = std_html.unescape(m_prompt.group(1))

        self.assertIn(self.DOI_RELEASED, prompt_txt)
        self.assertIn("PMID 11111111", prompt_txt)
        self.assertIn(agent_url, prompt_txt)
        self.assertNotIn("<", prompt_txt)
        self.assertNotIn(">", prompt_txt)
        self.assertIn(">Copy prompt</button>", phtml)

        # Even if a title or panel contains '<' or '>', copy_prompt strips angle brackets so '<' never appears.
        tricky_prompt = site.copy_prompt(
            {
                "doi": "10.9999/angle.test",
                "pmid": "33333333",
                "title": "Variants with P < 0.05 in cortex",
                "first_author": "Ada Lovelace",
                "journal": "Cell",
                "year": 2026,
                "recipes": [{"id": "fig1", "panel": "Figure 1 (q < 0.01)", "memory_gb": 4, "gpu": False}],
            },
            "https://runpapers.com",
        )
        self.assertNotIn("<", tricky_prompt)
        self.assertNotIn(">", tricky_prompt)
        self.assertIn("10.9999/angle.test", tricky_prompt)
        self.assertIn("PMID 33333333", tricky_prompt)
        self.assertIn("https://runpapers.com/papers/10-9999-angle-test/AGENT.md", tricky_prompt)

        # Paper page top-to-bottom sections, hidden usage counts when stats.json is absent, and pre-filled Report a problem link.
        for heading in (
            "Copy this into your AI agent",
            "Reproduced figures",
            "Examples of questions this pack can and cannot answer",
            "Can answer",
            "Cannot answer",
            "Data and terms",
            "Cite",
            'class="tag-table tag-groups"',
        ):
            self.assertIn(heading, phtml, heading)
        self.assertIn("0 views by people, 0 by AI agents, 0 downloads", phtml)
        self.assertIn("Downloads: 0 via rp get, 0 on Zenodo, 0 on Hugging Face, 0 on GitHub releases", phtml)
        self.assertIn("template=pack-problem.yml", phtml)
        self.assertIn(urllib.parse.quote(self.DOI_RELEASED, safe=""), phtml)
        self.assertIn("Ask the user once, then work without further questions.", agent_md_txt)
        self.assertIn(agent_url, pmd)

        # Long author lists (> 6 authors) render inside a no-JS collapsible <details class="authors-collapse">.
        many_authors = [f"Author {i}" for i in range(1, 10)]
        long_html = site.paper_html(
            {
                **self.reg.pack(self.DOI_RELEASED).card(),
                "authors": many_authors,
                "unsupported_questions": ["Raw FASTQ realignment."],
                "data": self.reg.pack(self.DOI_RELEASED).data,
                "release": release.published(self.reg.pack(self.DOI_RELEASED)),
                "resources": verify.resources(self.reg.pack(self.DOI_RELEASED), ops.l1_out(self.reg, self.reg.pack(self.DOI_RELEASED))),
            },
            "https://runpapers.com",
            "uvx runpapers",
            [],
            {},
        )
        self.assertIn('<details class="authors-collapse">', long_html)
        self.assertIn("Author 1, Author 2, Author 3, …, Author 9", long_html)
        self.assertIn("Show all 9 authors", long_html)
        self.assertIn("Author 5", long_html)

    # Paper page JSON-LD parses cleanly and has @type Dataset, paper ScholarlyArticle DOI & PMID, license, and archive DOI.
    def test_paper_jsonld_dataset_schema(self):
        sdir, _ = site.build(self.reg, out=self.tmp / "site-ac7", base_url="https://runpapers.com")
        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        phtml = (sdir / "papers" / rel_slug / "index.html").read_text()

        m_ld = re.search(r'<script type="application/ld\+json">(.*?)</script>', phtml, re.S)
        self.assertIsNotNone(m_ld)
        ld = json.loads(m_ld.group(1))

        self.assertEqual(ld["@context"], "https://schema.org")
        self.assertEqual(ld["@type"], "Dataset")
        self.assertEqual(ld["@id"], "https://doi.org/10.5281/zenodo.9999999")
        self.assertEqual(ld["license"], "https://creativecommons.org/licenses/by/4.0/")
        self.assertEqual(ld["url"], f"https://runpapers.com/papers/{rel_slug}/")

        ds_ids = {item["propertyID"]: item["value"] for item in ld["identifier"]}
        self.assertEqual(ds_ids["DOI"], self.DOI_RELEASED)
        self.assertEqual(ds_ids["PMID"], "11111111")
        self.assertEqual(ds_ids["archive_doi"], "10.5281/zenodo.9999999")

        article = ld["isBasedOn"]
        self.assertEqual(article["@type"], "ScholarlyArticle")
        self.assertEqual(article["@id"], f"https://doi.org/{self.DOI_RELEASED}")
        art_ids = {item["propertyID"]: item["value"] for item in article["identifier"]}
        self.assertEqual(art_ids["DOI"], self.DOI_RELEASED)
        self.assertEqual(art_ids["PMID"], "11111111")
        self.assertIn("https://pubmed.ncbi.nlm.nih.gov/11111111/", article["sameAs"])

        # Adversarial </script> in title cannot break out of <script type="application/ld+json">.
        xss_html = site.paper_html(
            {
                **self.reg.pack(self.DOI_RELEASED).card(),
                "title": "Atlas </script><script>alert(1)</script>",
                "unsupported_questions": [],
                "data": [],
                "release": None,
                "resources": {},
            },
            "https://runpapers.com",
            "uvx runpapers",
            [],
            {},
        )
        m_xss = re.search(r'<script type="application/ld\+json">(.*?)</script>', xss_html, re.S)
        self.assertIsNotNone(m_xss)
        self.assertNotIn("</script>", m_xss.group(1))
        self.assertEqual(json.loads(m_xss.group(1))["isBasedOn"]["name"], "Atlas </script><script>alert(1)</script>")

    # robots.txt allows search engines, user-triggered AI agents, and AI training crawlers and links sitemap.xml;
    # sitemap.xml parses as valid sitemaps.org XML and lists canonical routes + released packs only.
    def test_robots_txt_allows_ai_training_and_links_sitemap(self):
        sdir, _ = site.build(self.reg, out=self.tmp / "site-robots", base_url="https://runpapers.com")
        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        unrel_slug = ids.doi_slug(self.DOI_UNRELEASED)

        robots = (sdir / "robots.txt").read_text()
        self.assertIn("User-agent: *", robots)
        self.assertIn("Allow: /", robots)
        self.assertNotIn("Disallow: /", robots)
        self.assertIn("Content-Signal: search=yes, ai-input=yes, ai-train=yes", robots)
        self.assertIn("Sitemap: https://runpapers.com/sitemap.xml", robots)

        sm_txt = (sdir / "sitemap.xml").read_text()
        root = ET.fromstring(sm_txt)
        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        locs = [el.text for el in root.findall("sm:url/sm:loc", ns)]
        self.assertEqual(
            locs,
            [
                "https://runpapers.com/",
                "https://runpapers.com/papers/",
                "https://runpapers.com/requests/",
                "https://runpapers.com/guide/",
                "https://runpapers.com/about/",
                f"https://runpapers.com/papers/{rel_slug}/",
            ],
        )
        self.assertNotIn(f"https://runpapers.com/papers/{unrel_slug}/", locs)
        lastmods = [el.text for el in root.findall("sm:url/sm:lastmod", ns)]
        self.assertEqual(lastmods, ["2026-11-25"])

    # AC 6: A paper with no visits shows exact zeros ("0 views by people, 0 by AI agents, 0 downloads")
    # both when stats.json is absent and when rp stats pull writes zero counts, with hover breakdown.
    def test_zero_visits_shows_exact_zeros(self):
        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        want_line = "0 views by people, 0 by AI agents, 0 downloads"
        want_hover = "Downloads: 0 via rp get, 0 on Zenodo, 0 on Hugging Face, 0 on GitHub releases"

        # 1. Without stats.json on disk
        sdir_no_stats, _ = site.build(self.reg, out=self.tmp / "site-zero-nostats", base_url="https://runpapers.com")
        # Counts live on the paper page only; list rows stay minimal (redesign 2026-11-30).
        for rel_file in (Path("papers") / rel_slug / "index.html",):
            txt = (sdir_no_stats / rel_file).read_text()
            self.assertIn(want_line, txt, rel_file)
            self.assertIn(f'title="{want_hover}"', txt, rel_file)
        for md_file in (Path("index.md"), Path("papers/index.md"), Path("papers") / rel_slug / "index.md"):
            self.assertIn(want_line, (sdir_no_stats / md_file).read_text(), md_file)

        # 2. With stats.json produced by stats.pull when all counts are 0
        stats.pull(
            self.reg,
            date_str="2026-11-25",
            stats_dir=self.tmp / "stats-zero",
            out_path=self.root / "build" / "stats.json",
            env={"CLOUDFLARE_API_TOKEN": "", "CLOUDFLARE_ACCOUNT_ID": ""},
            http_fn=lambda url, **kw: (200, "[]" if "releases" in url else "{}"),
        )
        sdir_with_stats, _ = site.build(self.reg, out=self.tmp / "site-zero-withstats", base_url="https://runpapers.com")
        phtml = (sdir_with_stats / "papers" / rel_slug / "index.html").read_text()
        self.assertIn(want_line, phtml)
        self.assertIn(f'title="{want_hover}"', phtml)

        idx = json.loads((sdir_with_stats / "index.json").read_text())
        u_idx = idx["papers"][0]["usage"]
        self.assertEqual(u_idx["people_views"], 0)
        self.assertEqual(u_idx["human_views"], 0)
        self.assertEqual(u_idx["agent_views"], 0)
        self.assertEqual(u_idx["downloads"], 0)
        self.assertEqual(u_idx["downloads_breakdown"], {"rp_get": 0, "zenodo": 0, "huggingface": 0, "github": 0})

        sjson = json.loads((sdir_with_stats / "papers" / "search.json").read_text())
        u_srch = sjson["entries"][0]["usage"]
        self.assertEqual(u_srch["people_views"], 0)
        self.assertEqual(u_srch["agent_views"], 0)
        self.assertEqual(u_srch["downloads"], 0)

    # AC 5: "New" shows on days 0..7 after first release and is hidden on day 8+ across HTML, Markdown, and JSON.
    def test_new_flag_7_days_and_not_day_8_in_rendered_site(self):
        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        # DOI_RELEASED was first published on 2026-11-25.
        for day_label, as_of_date in (("day0", "2026-11-25"), ("day7", "2026-12-02")):
            sdir, _ = site.build(
                self.reg,
                out=self.tmp / f"site-new-{day_label}",
                base_url="https://runpapers.com",
                as_of=as_of_date,
            )
            for rel_path in (
                Path("index.html"),
                Path("papers/index.html"),
                Path("papers") / rel_slug / "index.html",
            ):
                self.assertIn('<span class="flag-new">New</span>', (sdir / rel_path).read_text(), f"{day_label}:{rel_path}")
            self.assertIn("New · Pack v0.1.0", (sdir / "papers" / rel_slug / "index.md").read_text())
            self.assertIn("· New —", (sdir / "papers" / "index.md").read_text())
            self.assertIn("· New —", (sdir / "index.md").read_text())
            idx = json.loads((sdir / "index.json").read_text())
            self.assertTrue(idx["papers"][0]["is_new"])
            self.assertTrue(idx["papers"][0]["usage"]["is_new"])
            sjson = json.loads((sdir / "papers" / "search.json").read_text())
            self.assertTrue(sjson["entries"][0]["usage"]["is_new"])

        for day_label, as_of_date in (("day8", "2026-12-03"), ("day30", "2026-12-25")):
            sdir, _ = site.build(
                self.reg,
                out=self.tmp / f"site-old-{day_label}",
                base_url="https://runpapers.com",
                as_of=as_of_date,
            )
            for rel_path in (
                Path("index.html"),
                Path("papers/index.html"),
                Path("papers") / rel_slug / "index.html",
            ):
                self.assertNotIn('<span class="flag-new">New</span>', (sdir / rel_path).read_text(), f"{day_label}:{rel_path}")
            self.assertNotIn("New · Pack v", (sdir / "papers" / rel_slug / "index.md").read_text())
            self.assertNotIn("· New —", (sdir / "papers" / "index.md").read_text())
            self.assertNotIn("· New —", (sdir / "index.md").read_text())
            idx = json.loads((sdir / "index.json").read_text())
            self.assertFalse(idx["papers"][0]["is_new"])
            self.assertFalse(idx["papers"][0]["usage"]["is_new"])
            sjson = json.loads((sdir / "papers" / "search.json").read_text())
            self.assertFalse(sjson["entries"][0]["usage"]["is_new"])

        # Stale stats.json on disk must NOT override today's UTC date when as_of is omitted.
        stale_stats = self.tmp / "stale-stats.json"
        write_json(stale_stats, {
            "as_of": "2026-11-24",
            "papers": {
                self.DOI_RELEASED: {
                    "status": "Available",
                    "first_released": "2026-11-25",
                    "is_new": False,
                    "people_views": 3,
                    "human_views": 3,
                    "agent_views": 1,
                    "downloads": 0,
                    "downloads_breakdown": {"rp_get": 0, "zenodo": 0, "huggingface": 0, "github": 0},
                    "used_30d": 4,
                }
            },
            "held_spikes": [],
        })
        with mock.patch("runpapers.site._today_utc", return_value="2026-11-25"):
            sdir_today, _ = site.build(self.reg, out=self.tmp / "site-stale-today", base_url="https://runpapers.com", stats_path=stale_stats)
        self.assertIn('<span class="flag-new">New</span>', (sdir_today / "papers" / rel_slug / "index.html").read_text())

        stale_stats_new = self.tmp / "stale-stats-new.json"
        write_json(stale_stats_new, {
            "as_of": "2026-11-26",
            "papers": {
                self.DOI_RELEASED: {
                    "status": "Available",
                    "first_released": "2026-11-25",
                    "is_new": True,
                    "people_views": 3,
                    "human_views": 3,
                    "agent_views": 1,
                    "downloads": 0,
                    "downloads_breakdown": {"rp_get": 0, "zenodo": 0, "huggingface": 0, "github": 0},
                    "used_30d": 4,
                }
            },
            "held_spikes": [],
        })
        with mock.patch("runpapers.site._today_utc", return_value="2026-12-03"):
            sdir_day8_auto, _ = site.build(self.reg, out=self.tmp / "site-stale-day8", base_url="https://runpapers.com", stats_path=stale_stats_new)
        self.assertNotIn('<span class="flag-new">New</span>', (sdir_day8_auto / "papers" / rel_slug / "index.html").read_text())

    # Crawler counts stay in stats/daily/YYYY-MM-DD.json only and are never exposed in HTML, Markdown,
    # index.json, papers/search.json, or tooltips; /about/#how-we-count documents every counting rule.
    def test_crawlers_never_shown_in_html_md_or_public_json(self):
        rel_slug = ids.doi_slug(self.DOI_RELEASED)

        def fake_http(url, method="GET", headers=None, body=None):
            if "analytics_engine/sql" in url:
                return 200, json.dumps({
                    "data": [
                        {"kind": "person", "type": "html", "paper": rel_slug, "action": "view", "n": 42},
                        {"kind": "agent", "type": "agent", "paper": rel_slug, "action": "view", "n": 15},
                        {"kind": "script", "type": "md", "paper": rel_slug, "action": "view", "n": 4},
                        {"kind": "agent", "type": "pack", "paper": rel_slug, "action": "get", "n": 7},
                        {"kind": "crawler", "type": "html", "paper": rel_slug, "action": "view", "n": 457},
                        {"kind": "person", "type": "html", "paper": rel_slug, "action": "st-abc123", "n": 99},
                    ]
                })
            if "zenodo.org/api/records/" in url:
                return 200, json.dumps({"stats": {"unique_downloads": 12}})
            if "huggingface.co/api/datasets/" in url:
                return 200, json.dumps({"downloadsAllTime": 5})
            if "api.github.com/repos/" in url:
                return 200, json.dumps([
                    {"tag_name": f"pack/{rel_slug}/v0.1.0", "draft": False, "assets": [{"name": "pack.zip", "download_count": 3}]}
                ])
            return 404, "{}"

        sdir_stats = self.tmp / "stats-branch"
        stats_out = self.root / "build" / "stats.json"
        stats.pull(
            self.reg,
            date_str="2026-11-26",
            stats_dir=sdir_stats,
            out_path=stats_out,
            env={"CLOUDFLARE_API_TOKEN": "tok", "CLOUDFLARE_ACCOUNT_ID": "acc"},
            http_fn=fake_http,
        )
        daily_snap = json.loads((sdir_stats / "daily" / "2026-11-26.json").read_text())
        self.assertEqual(daily_snap["papers"][self.DOI_RELEASED]["crawlers"], 457)

        # Even if someone tampered with stats.json to inject a "crawlers" key, site.build strips it completely.
        tampered = json.loads(stats_out.read_text())
        tampered["papers"][self.DOI_RELEASED]["crawlers"] = 88888
        write_json(stats_out, tampered)

        sdir, _ = site.build(self.reg, out=self.tmp / "site-crawlers", base_url="https://runpapers.com", stats_path=stats_out)
        want_counts = "42 views by people, 19 by AI agents, 27 downloads"
        want_hover = "Downloads: 7 via rp get, 12 on Zenodo, 5 on Hugging Face, 3 on GitHub releases"

        phtml = (sdir / "papers" / rel_slug / "index.html").read_text()
        pmd = (sdir / "papers" / rel_slug / "index.md").read_text()
        papers_html = (sdir / "papers" / "index.html").read_text()
        home_html_txt = (sdir / "index.html").read_text()

        for txt in (phtml,):
            self.assertIn(want_counts, txt)
            self.assertIn(f'title="{want_hover}"', txt)
        for txt in (papers_html, home_html_txt):
            self.assertNotIn("views by people", txt)
        self.assertIn(want_counts, pmd)
        self.assertIn(want_counts, (sdir / "index.md").read_text())
        self.assertIn("rp get: 7, Zenodo: 12, Hugging Face: 5, GitHub releases: 3", pmd)

        # Zero crawler keys or numbers in index.json, search.json, paper pages, home, or /papers/.
        for public_path in (
            sdir / "index.json",
            sdir / "papers" / "search.json",
            sdir / "index.html",
            sdir / "index.md",
            sdir / "papers" / "index.html",
            sdir / "papers" / "index.md",
            sdir / "papers" / rel_slug / "index.html",
            sdir / "papers" / rel_slug / "index.md",
            sdir / "papers" / rel_slug / "AGENT.md",
        ):
            content = public_path.read_text()
            content_no_sha = re.sub(r"\b[0-9a-f]{64}\b", "<sha256>", content)
            self.assertIsNone(re.search(r"crawler", content, re.I), public_path)
            self.assertNotIn("457", content_no_sha, public_path)
            self.assertNotIn("88888", content_no_sha, public_path)

        # Verify /about/#how-we-count explains all Spec 004 rules in both HTML and Markdown.
        about_html_txt = (sdir / "about" / "index.html").read_text()
        about_md_txt = (sdir / "about" / "index.md").read_text()
        self.assertIn('<h2 id="how-we-count">How we count</h2>', about_html_txt)
        for phrase in (
            "0 views by people, 0 by AI agents, 0 downloads",
            "Requested",
            "In progress",
            "Available",
            "Not possible",
            "once per visitor per page per hour",
            "daily-salted hash",
            "one-way",
            "kept for at most 2 hours",
            "No cookies are set",
            "no IP addresses or personal identifiers",
            "AGENT.md",
            "never shown in public counts",
            "rp get",
            "Zenodo",
            "Hugging Face",
            "GitHub",
            "st-*",
            "10 times",
        ):
            self.assertIn(phrase, about_html_txt, phrase)
            self.assertIn(phrase, about_md_txt, phrase)

    # "Most used" is the default sort on /papers/, breaking 0-count ties by newest release;
    # .gitignore ignores stats/ and .github/workflows/site.yml pushes only to the orphan stats branch.
    def test_most_used_default_sort_and_stats_workflow_hygiene(self):
        doi_older = "10.9999/older.popular.2026"
        pk_older = self._create_pack(
            doi_older,
            pmid="44444444",
            title="Earlier released caudate atlas",
            first_author="Carl Earlier",
            publish=True,
        )
        # Set older published_at on doi_older (2026-11-20 vs DOI_RELEASED 2026-11-25).
        rel_rec = json.loads((pk_older.dir / "verify" / "release.json").read_text())
        for tgt in rel_rec["releases"][-1]["published"].values():
            tgt["at"] = "2026-11-20T12:00:00Z"
        write_json(pk_older.dir / "verify" / "release.json", rel_rec)

        # 1. With both packs at 0 usage, "Most used" breaks ties deterministically by newest release first.
        sdir_ties, _ = site.build(self.reg, out=self.tmp / "site-ties", base_url="https://runpapers.com", as_of="2026-11-26")
        papers_html_ties = (sdir_ties / "papers" / "index.html").read_text()
        self.assertIn('<option value="most_used" selected>Most used</option>', papers_html_ties)
        sjson_ties = json.loads((sdir_ties / "papers" / "search.json").read_text())
        avail_ties = [e["doi"] for e in sjson_ties["entries"] if e["status"] == "available"]
        self.assertEqual(avail_ties, [self.DOI_RELEASED, doi_older])

        # 2. When doi_older has higher usage, default "Most used" ranks doi_older ahead of DOI_RELEASED.
        stats_file = self.tmp / "popular-stats.json"
        write_json(stats_file, {
            "as_of": "2026-11-26",
            "papers": {
                self.DOI_RELEASED: {
                    "status": "Available",
                    "first_released": "2026-11-25",
                    "is_new": True,
                    "people_views": 5,
                    "human_views": 5,
                    "agent_views": 2,
                    "downloads": 1,
                    "downloads_breakdown": {"rp_get": 1, "zenodo": 0, "huggingface": 0, "github": 0},
                    "used_30d": 8,
                },
                doi_older: {
                    "status": "Available",
                    "first_released": "2026-11-20",
                    "is_new": True,
                    "people_views": 50,
                    "human_views": 50,
                    "agent_views": 25,
                    "downloads": 10,
                    "downloads_breakdown": {"rp_get": 4, "zenodo": 3, "huggingface": 2, "github": 1},
                    "used_30d": 85,
                },
            },
            "held_spikes": [],
        })
        sdir_pop, _ = site.build(self.reg, out=self.tmp / "site-pop", base_url="https://runpapers.com", stats_path=stats_file)
        sjson_pop = json.loads((sdir_pop / "papers" / "search.json").read_text())
        avail_pop = [e["doi"] for e in sjson_pop["entries"] if e["status"] == "available"]
        self.assertEqual(avail_pop, [doi_older, self.DOI_RELEASED])
        papers_html_pop = (sdir_pop / "papers" / "index.html").read_text()
        self.assertLess(papers_html_pop.index(doi_older), papers_html_pop.index(self.DOI_RELEASED))

        # 3. Repository .gitignore and .github/workflows/site.yml checks.
        gitignore_lines = {ln.strip() for ln in (ROOT / ".gitignore").read_text().splitlines()}
        self.assertIn("stats/", gitignore_lines)
        wf_txt = (ROOT / ".github" / "workflows" / "site.yml").read_text()
        self.assertIn("contents: write", wf_txt)
        self.assertIn("CLOUDFLARE_API_TOKEN", wf_txt)
        self.assertIn("CLOUDFLARE_ACCOUNT_ID", wf_txt)
        self.assertIn("stats pull", wf_txt)
        self.assertIn("HEAD:refs/heads/stats", wf_txt)
        self.assertNotIn("HEAD:refs/heads/main", wf_txt)
        self.assertIn("RUNPAPERS_STATS: build/stats.json", wf_txt)

    # 2-day regression test executing the actual site.yml stats-branch shell step:
    # Day 1 morning run (2 views) does NOT commit open Day 1 snapshot, so 98 later daytime views on Day 1
    # are captured in full (100) when Day 2 runs the next morning (+3 morning views -> 103 live total).
    def test_site_workflow_commits_only_closed_utc_days_and_preserves_afternoon_views(self):
        wf_txt = (ROOT / ".github" / "workflows" / "site.yml").read_text()
        marker = "- name: Pull usage numbers and update the orphan stats branch\n"
        self.assertIn(marker, wf_txt)
        after = wf_txt.split(marker, 1)[1]
        run_part = after.split("        run: |\n", 1)[1].split("\n      - name: Build the site", 1)[0]
        script = textwrap.dedent(run_part)

        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        wae_state_file = self.tmp / "wae_state.json"
        fake_rp = self.tmp / "fake-rp"
        fake_rp.write_text(
            f"#!{sys.executable}\n"
            f"import json, os, sys\n"
            f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
            f"from runpapers import cli, stats\n"
            f"state = json.loads(open({str(wae_state_file)!r}).read())\n"
            f"def fake_http(url, method='GET', headers=None, body=None):\n"
            f"    if 'analytics_engine/sql' in url:\n"
            f"        for day, hits in state.items():\n"
            f"            if f\"timestamp >= toDateTime('{{day}} 00:00:00')\" in (body or ''):\n"
            f"                return 200, json.dumps({{'data': [{{'kind': 'person', 'type': 'html', 'paper': {rel_slug!r}, 'action': 'view', 'n': hits}}] if hits else []}})\n"
            f"        return 200, json.dumps({{'data': []}})\n"
            f"    if 'api.github.com/repos/' in url:\n"
            f"        return 200, '[]'\n"
            f"    return 200, '{{}}'\n"
            f"stats.default_http = fake_http\n"
            f"cli.main(sys.argv[1:])\n"
        )
        fake_rp.chmod(0o755)

        origin_bare = self.tmp / "origin.git"
        subprocess.run(["git", "init", "--bare", str(origin_bare)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.root), "init", "-b", "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.root), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.email", "test@example.org"], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "runpapers.toml"], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-m", "init"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.root), "remote", "add", "origin", str(origin_bare)], check=True)
        subprocess.run(["git", "-C", str(self.root), "push", "origin", "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        base_env = {
            **os.environ,
            "RUNPAPERS_HOME": str(self.root),
            "CLOUDFLARE_API_TOKEN": "cf-test-token",
            "CLOUDFLARE_ACCOUNT_ID": "cf-test-account",
            "EVENT_NAME": "schedule",
            "REF_NAME": "refs/heads/main",
            "RUNNER_TEMP": str(self.tmp / "runner-temp"),
            "RP_STATS_CMD": str(fake_rp),
        }

        # Day 1 at 07:17 UTC (2026-11-26): 2 morning views so far on 2026-11-26, 0 on closed 2026-11-25.
        wae_state_file.write_text(json.dumps({"2026-11-25": 0, "2026-11-26": 2}))
        subprocess.run(
            ["bash", "-c", script], cwd=self.root, env={**base_env, "RP_STATS_TODAY": "2026-11-26"},
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        day1_stats = json.loads((self.root / "build" / "stats.json").read_text())
        self.assertEqual(day1_stats["papers"][self.DOI_RELEASED]["people_views"], 2)

        # Verify origin/stats committed closed 2026-11-25.json and events.jsonl, and did NOT commit open 2026-11-26.json.
        ls_day1 = subprocess.run(
            ["git", "--git-dir", str(origin_bare), "ls-tree", "-r", "--name-only", "refs/heads/stats"],
            check=True, capture_output=True, text=True,
        ).stdout.splitlines()
        self.assertIn("stats/events.jsonl", ls_day1)
        self.assertIn("stats/daily/2026-11-25.json", ls_day1)
        self.assertNotIn("stats/daily/2026-11-26.json", ls_day1)

        # Later on Day 1 (afternoon/evening): 98 more views arrive -> 100 total on closed 2026-11-26;
        # Day 2 at 07:17 UTC (2026-11-27): 3 morning views arrive on 2026-11-27.
        wae_state_file.write_text(json.dumps({"2026-11-25": 0, "2026-11-26": 100, "2026-11-27": 3}))
        subprocess.run(
            ["bash", "-c", script], cwd=self.root, env={**base_env, "RP_STATS_TODAY": "2026-11-27"},
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        day2_stats = json.loads((self.root / "build" / "stats.json").read_text())
        self.assertEqual(day2_stats["papers"][self.DOI_RELEASED]["people_views"], 103)

        ls_day2 = subprocess.run(
            ["git", "--git-dir", str(origin_bare), "ls-tree", "-r", "--name-only", "refs/heads/stats"],
            check=True, capture_output=True, text=True,
        ).stdout.splitlines()
        self.assertIn("stats/daily/2026-11-26.json", ls_day2)
        self.assertNotIn("stats/daily/2026-11-27.json", ls_day2)

        # Also verify missed-day catch-up: skip 2026-11-28 and run on 2026-11-29 -> both 2026-11-27 and 2026-11-28 backfill!
        wae_state_file.write_text(json.dumps({"2026-11-25": 0, "2026-11-26": 100, "2026-11-27": 20, "2026-11-28": 30, "2026-11-29": 4}))
        subprocess.run(
            ["bash", "-c", script], cwd=self.root, env={**base_env, "RP_STATS_TODAY": "2026-11-29"},
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        day4_stats = json.loads((self.root / "build" / "stats.json").read_text())
        self.assertEqual(day4_stats["papers"][self.DOI_RELEASED]["people_views"], 154)
        ls_day4 = subprocess.run(
            ["git", "--git-dir", str(origin_bare), "ls-tree", "-r", "--name-only", "refs/heads/stats"],
            check=True, capture_output=True, text=True,
        ).stdout.splitlines()
        self.assertIn("stats/daily/2026-11-27.json", ls_day4)
        self.assertIn("stats/daily/2026-11-28.json", ls_day4)
        self.assertNotIn("stats/daily/2026-11-29.json", ls_day4)

    # Two-phase WAE fail -> recover test on site.yml:
    # Phase 1 (2026-12-01, WAE HTTP 502): archive downloads (96) populate build/stats.json and index.json,
    # origin/stats is created with events.jsonl, ::warning is emitted, and closed 2026-11-30.json is NOT locked at 0.
    # Phase 2 (2026-12-02, WAE recovers): EARLIEST falls back to earliest event date minus 1 day (2026-11-30),
    # backfilling both 2026-11-30 and 2026-12-01 with real edge views + rp_get without backfilling pre-launch days.
    def test_site_workflow_preserves_archive_downloads_and_creates_stats_branch_when_wae_fails(self):
        wf_txt = (ROOT / ".github" / "workflows" / "site.yml").read_text()
        marker = "- name: Pull usage numbers and update the orphan stats branch\n"
        run_part = wf_txt.split(marker, 1)[1].split("        run: |\n", 1)[1].split("\n      - name: Build the site", 1)[0]
        script = textwrap.dedent(run_part)

        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        mode_file = self.tmp / "wae-mode.json"
        fake_rp = self.tmp / "fake-rp-wae-fail"
        fake_rp.write_text(
            f"#!{sys.executable}\n"
            f"import json, sys\n"
            f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
            f"from runpapers import cli, stats\n"
            f"cfg = json.loads(open({str(mode_file)!r}).read())\n"
            f"def fake_http(url, method='GET', headers=None, body=None, timeout=60):\n"
            f"    if 'analytics_engine/sql' in url:\n"
            f"        if cfg.get('fail_wae'):\n"
            f"            return 502, 'Bad Gateway'\n"
            f"        for day, counts in (cfg.get('days') or {{}}).items():\n"
            f"            if f\"timestamp >= toDateTime('{{day}} 00:00:00')\" in (body or ''):\n"
            f"                pv, av, rg = counts\n"
            f"                return 200, json.dumps({{'data': [\n"
            f"                    {{'kind': 'person', 'type': 'html', 'paper': {rel_slug!r}, 'action': '', 'n': pv}},\n"
            f"                    {{'kind': 'agent', 'type': 'agent', 'paper': {rel_slug!r}, 'action': '', 'n': av}},\n"
            f"                    {{'kind': 'script', 'type': 'pack', 'paper': {rel_slug!r}, 'action': 'get', 'n': rg}},\n"
            f"                ]}})\n"
            f"        return 200, json.dumps({{'data': []}})\n"
            f"    if 'zenodo.org/api/records/' in url:\n"
            f"        return 200, json.dumps({{'stats': {{'unique_downloads': 7}}}})\n"
            f"    if 'huggingface.co/api/datasets/' in url:\n"
            f"        return 200, json.dumps({{'downloadsAllTime': 39}})\n"
            f"    if 'api.github.com/repos/' in url:\n"
            f"        return 200, json.dumps([{{'tag_name': 'pack/{rel_slug}/v0.1.0', 'draft': False, 'assets': [{{'name': 'pack.zip', 'download_count': 50}}]}}])\n"
            f"    return 200, '{{}}'\n"
            f"stats.default_http = fake_http\n"
            f"cli.main(sys.argv[1:])\n"
        )
        fake_rp.chmod(0o755)

        origin_bare = self.tmp / "origin-wae-fail.git"
        subprocess.run(["git", "init", "--bare", str(origin_bare)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.root), "init", "-b", "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.root), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.email", "test@example.org"], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "runpapers.toml"], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-m", "init"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.root), "remote", "add", "origin", str(origin_bare)], check=True)
        subprocess.run(["git", "-C", str(self.root), "push", "origin", "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        wf_env = {
            **os.environ,
            "RUNPAPERS_HOME": str(self.root),
            "CLOUDFLARE_API_TOKEN": "cf-test-token",
            "CLOUDFLARE_ACCOUNT_ID": "0123456789abcdef0123456789abcdef",
            "RP_GITHUB_ANNOTATE": "1",
            "EVENT_NAME": "push",
            "REF_NAME": "refs/heads/main",
            "RUNNER_TEMP": str(self.tmp / "runner-temp-fail"),
            "RP_STATS_CMD": str(fake_rp),
        }

        # Phase 1: WAE fails with HTTP 502 on 2026-12-01.
        mode_file.write_text(json.dumps({"fail_wae": True}))
        proc1 = subprocess.run(
            ["bash", "-c", script],
            cwd=self.root,
            env={**wf_env, "RP_STATS_TODAY": "2026-12-01"},
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("::warning title=RunPapers usage stats::Cloudflare Analytics Engine query failed", proc1.stderr)

        compiled1 = json.loads((self.root / "build" / "stats.json").read_text())
        p_out1 = compiled1["papers"][self.DOI_RELEASED]
        self.assertEqual(p_out1["downloads"], 96)
        self.assertEqual(p_out1["downloads_breakdown"], {"rp_get": 0, "zenodo": 7, "huggingface": 39, "github": 50})
        self.assertEqual((p_out1["people_views"], p_out1["agent_views"]), (0, 0))

        ls_phase1 = subprocess.run(
            ["git", "--git-dir", str(origin_bare), "ls-tree", "-r", "--name-only", "refs/heads/stats"],
            check=True, capture_output=True, text=True,
        ).stdout.splitlines()
        self.assertIn("stats/events.jsonl", ls_phase1)
        self.assertNotIn("stats/daily/2026-11-30.json", ls_phase1)
        self.assertNotIn("stats/daily/2026-12-01.json", ls_phase1)

        sdir_out1, _ = site.build(
            self.reg,
            out=self.tmp / "site-wae-fail",
            base_url="https://runpapers.com",
            stats_path=self.root / "build" / "stats.json",
        )
        idx_json1 = json.loads((sdir_out1 / "index.json").read_text())
        self.assertEqual(idx_json1["papers"][0]["usage"]["downloads"], 96)

        # Phase 2: WAE recovers on 2026-12-02 -> backfills both 2026-11-30 and 2026-12-01 with real counts,
        # without touching pre-launch 2026-11-29 or committing open 2026-12-02.
        mode_file.write_text(json.dumps({
            "fail_wae": False,
            "days": {
                "2026-11-29": [999, 999, 999],
                "2026-11-30": [500, 120, 15],
                "2026-12-01": [300, 80, 10],
                "2026-12-02": [40, 12, 3],
            },
        }))
        proc2 = subprocess.run(
            ["bash", "-c", script],
            cwd=self.root,
            env={**wf_env, "RP_STATS_TODAY": "2026-12-02"},
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertNotIn("::warning", proc2.stderr)

        ls_phase2 = subprocess.run(
            ["git", "--git-dir", str(origin_bare), "ls-tree", "-r", "--name-only", "refs/heads/stats"],
            check=True, capture_output=True, text=True,
        ).stdout.splitlines()
        self.assertIn("stats/events.jsonl", ls_phase2)
        self.assertNotIn("stats/daily/2026-11-29.json", ls_phase2)
        self.assertIn("stats/daily/2026-11-30.json", ls_phase2)
        self.assertIn("stats/daily/2026-12-01.json", ls_phase2)
        self.assertNotIn("stats/daily/2026-12-02.json", ls_phase2)

        snap_nov30 = json.loads(subprocess.run(
            ["git", "--git-dir", str(origin_bare), "show", "refs/heads/stats:stats/daily/2026-11-30.json"],
            check=True, capture_output=True, text=True,
        ).stdout)["papers"][self.DOI_RELEASED]
        self.assertEqual(snap_nov30["people_views"], 500)
        self.assertEqual(snap_nov30["agent_views"], 120)
        self.assertEqual(snap_nov30["downloads"]["rp_get"], 15)

        compiled2 = json.loads((self.root / "build" / "stats.json").read_text())
        p_out2 = compiled2["papers"][self.DOI_RELEASED]
        self.assertEqual(p_out2["people_views"], 840)
        self.assertEqual(p_out2["agent_views"], 212)
        self.assertEqual(p_out2["downloads_breakdown"], {"rp_get": 28, "zenodo": 7, "huggingface": 39, "github": 50})
        self.assertEqual(p_out2["downloads"], 124)

    # website_votes and github_votes stay separate in stats/daily, index.json, and
    # papers/search.json while displaying their sum as one vote count with hover breakdown ("N on runpapers.com, M on GitHub").
    def test_combined_votes_keep_sources_separate_and_render_hover_breakdown(self):
        web_only_doi = "10.1038/s41586-026-88888-2"
        closed_np_doi = "10.1126/science.closed99"
        # Snapshot GitHub votes: 5 on DOI_PLANNED, 2 on DOI_UNRELEASED, and 4 on a closed not_planned issue (#42).
        write_json(self.root / "requests" / "github.json", {
            "repo": "runpapers/runpapers",
            "synced": "2026-11-26T00:00:00Z",
            "issues": [
                {
                    "number": 10,
                    "url": "https://github.com/runpapers/runpapers/issues/10",
                    "ident": self.DOI_PLANNED,
                    "doi": self.DOI_PLANNED,
                    "state": "open",
                    "state_reason": None,
                    "opened": "2026-11-20T00:00:00Z",
                    "votes": 5,
                },
                {
                    "number": 11,
                    "url": "https://github.com/runpapers/runpapers/issues/11",
                    "ident": self.DOI_UNRELEASED,
                    "doi": self.DOI_UNRELEASED,
                    "state": "open",
                    "state_reason": None,
                    "opened": "2026-11-21T00:00:00Z",
                    "votes": 2,
                },
                {
                    "number": 42,
                    "url": "https://github.com/runpapers/runpapers/issues/42",
                    "ident": closed_np_doi,
                    "doi": closed_np_doi,
                    "state": "closed",
                    "state_reason": "not_planned",
                    "reason": "controlled-access cohort",
                    "opened": "2026-11-22T00:00:00Z",
                    "votes": 4,
                },
            ],
        })

        # Malformed keys passed to summary() or collect_public_statuses() must be ignored without raising IdError.
        self.assertEqual(requests_log.summary(self.reg, website_votes={"not-a-doi": 3, "st-x:10.1000/a": 9}), [
            r for r in requests_log.summary(self.reg, website_votes={})
        ])
        self.assertNotIn("not-a-doi", stats.collect_public_statuses(self.reg, website_votes={"not-a-doi": 3}))

        intake_file = self.root / "build" / "intake.json"
        write_json(intake_file, {
            "turnstile_sitekey": "0x4AAA_test_key",
            "votes": {
                self.DOI_PLANNED: 7,
                self.DOI_UNRELEASED: 4,
                web_only_doi: 3,
                closed_np_doi: 5,
                "st-deadbeef:" + self.DOI_PLANNED: 99,
            },
            "approved_comments": {},
        })

        # Closed not_planned issue with website_votes > 0 must NOT resurrect in requests_log.summary() as open "requested".
        summary_by_doi = {r["doi"]: r for r in requests_log.summary(self.reg, intake_path=intake_file)}
        self.assertNotIn(closed_np_doi, summary_by_doi)

        sdir_stats = self.tmp / "stats-votes"
        stats_out = self.root / "build" / "stats.json"
        stats.pull(
            self.reg,
            date_str="2026-11-26",
            stats_dir=sdir_stats,
            out_path=stats_out,
            intake_path=intake_file,
            env={"CLOUDFLARE_API_TOKEN": "", "CLOUDFLARE_ACCOUNT_ID": ""},
            http_fn=lambda url, **kw: (200, "[]" if "releases" in url else "{}"),
        )

        daily_snap = json.loads((sdir_stats / "daily" / "2026-11-26.json").read_text())
        self.assertEqual(daily_snap["papers"][self.DOI_PLANNED]["website_votes"], 7)
        self.assertEqual(daily_snap["papers"][self.DOI_PLANNED]["github_votes"], 5)
        self.assertEqual(daily_snap["papers"][self.DOI_PLANNED]["votes"], 12)
        self.assertEqual(daily_snap["papers"][self.DOI_UNRELEASED]["website_votes"], 4)
        self.assertEqual(daily_snap["papers"][self.DOI_UNRELEASED]["github_votes"], 2)
        self.assertEqual(daily_snap["papers"][self.DOI_UNRELEASED]["votes"], 6)
        self.assertEqual(daily_snap["papers"][web_only_doi]["website_votes"], 3)
        self.assertEqual(daily_snap["papers"][web_only_doi]["github_votes"], 0)
        self.assertEqual(daily_snap["papers"][web_only_doi]["votes"], 3)
        self.assertEqual(daily_snap["papers"][closed_np_doi]["status"], "Not possible")
        self.assertEqual(daily_snap["papers"][closed_np_doi]["website_votes"], 5)
        self.assertEqual(daily_snap["papers"][closed_np_doi]["github_votes"], 4)
        self.assertEqual(daily_snap["papers"][closed_np_doi]["votes"], 9)

        sdir = self.tmp / "site-combined-votes"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.main([
                "site", "build",
                "--out", str(sdir),
                "--base-url", "https://runpapers.com",
                "--intake", str(intake_file),
            ])

        idx = json.loads((sdir / "index.json").read_text())
        self.assertEqual(idx["turnstile_sitekey"], "0x4AAA_test_key")
        planned_by_doi = {p["doi"]: p for p in idx["planned"]}
        self.assertEqual(planned_by_doi[self.DOI_PLANNED]["website_votes"], 7)
        self.assertEqual(planned_by_doi[self.DOI_PLANNED]["github_votes"], 5)
        self.assertEqual(planned_by_doi[self.DOI_PLANNED]["votes"], 12)
        reqs_by_doi = {r["doi"]: r for r in idx["requests"]}
        self.assertEqual(reqs_by_doi[web_only_doi]["website_votes"], 3)
        self.assertEqual(reqs_by_doi[web_only_doi]["github_votes"], 0)
        self.assertEqual(reqs_by_doi[web_only_doi]["votes"], 3)
        self.assertEqual(reqs_by_doi[closed_np_doi]["status"], "not_possible")
        self.assertEqual(reqs_by_doi[closed_np_doi]["website_votes"], 5)
        self.assertEqual(reqs_by_doi[closed_np_doi]["github_votes"], 4)
        self.assertEqual(reqs_by_doi[closed_np_doi]["votes"], 9)
        self.assertEqual(reqs_by_doi[closed_np_doi]["issue"], "https://github.com/runpapers/runpapers/issues/42")

        sjson = json.loads((sdir / "papers" / "search.json").read_text())
        srch_by_doi = {e["doi"]: e for e in sjson["entries"]}
        self.assertEqual(srch_by_doi[self.DOI_PLANNED]["website_votes"], 7)
        self.assertEqual(srch_by_doi[self.DOI_PLANNED]["github_votes"], 5)
        self.assertEqual(srch_by_doi[self.DOI_PLANNED]["votes"], 12)
        self.assertEqual(srch_by_doi[self.DOI_UNRELEASED]["website_votes"], 4)
        self.assertEqual(srch_by_doi[self.DOI_UNRELEASED]["github_votes"], 2)
        self.assertEqual(srch_by_doi[self.DOI_UNRELEASED]["votes"], 6)
        self.assertEqual(srch_by_doi[closed_np_doi]["status"], "not_possible")
        self.assertEqual(srch_by_doi[closed_np_doi]["website_votes"], 5)
        self.assertEqual(srch_by_doi[closed_np_doi]["github_votes"], 4)
        self.assertEqual(srch_by_doi[closed_np_doi]["votes"], 9)
        self.assertEqual(srch_by_doi[closed_np_doi]["issue_url"], "https://github.com/runpapers/runpapers/issues/42")

        req_html = (sdir / "requests" / "index.html").read_text()
        papers_html = (sdir / "papers" / "index.html").read_text()
        closed_new_issue_qs = urllib.parse.quote(closed_np_doi, safe="")
        for html_txt in (req_html, papers_html):
            self.assertIn(">12 votes<", html_txt)
            self.assertIn('title="7 on runpapers.com, 5 on GitHub"', html_txt)
            self.assertIn('title="4 on runpapers.com, 2 on GitHub"', html_txt)
            self.assertIn(">3 votes<", html_txt)
            self.assertIn('title="3 on runpapers.com, 0 on GitHub"', html_txt)
            self.assertIn("Not possible: controlled-access cohort", html_txt)
            self.assertIn('href="https://github.com/runpapers/runpapers/issues/42"', html_txt)
            self.assertIn('title="5 on runpapers.com, 4 on GitHub"', html_txt)
            self.assertNotIn(f"issues/new?template=request-paper.yml&amp;labels=request&amp;title=Paper+request%3A+{closed_new_issue_qs}", html_txt)
            self.assertNotIn(f"doi={closed_new_issue_qs}", html_txt)

        self.assertIn("(12 votes)", (sdir / "requests" / "index.md").read_text())
        self.assertIn("Requested, 12 votes", (sdir / "papers" / "index.md").read_text())

        about_html_txt = (sdir / "about" / "index.html").read_text()
        about_md_txt = (sdir / "about" / "index.md").read_text()
        for phrase in ("N on runpapers.com, M on GitHub", "without sign-in or cookies"):
            self.assertIn(phrase, about_html_txt)
            self.assertIn(phrase, about_md_txt)

        wf_txt = (ROOT / ".github" / "workflows" / "site.yml").read_text()
        self.assertIn("rp intake export --out build/intake.json", wf_txt)
        self.assertIn("RUNPAPERS_INTAKE: build/intake.json", wf_txt)
        self.assertNotIn("RP_INTAKE_SECRET", wf_txt)

    # Only approved reader comments render on /papers/<slug>/index.html and index.md,
    # showing date + optional name + plain-text body only, with XSS tags escaped and emails/secrets stripped.
    def test_only_approved_comments_render_on_paper_page_with_date_and_optional_name(self):
        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        intake_file = self.tmp / "intake-comments.json"
        write_json(intake_file, {
            "turnstile_sitekey": "0x4AAA_sitekey",
            "votes": {},
            "approved_comments": {
                self.DOI_RELEASED: [
                    {
                        "id": "c_named",
                        "status": "approved",
                        "kind": "comment",
                        "name": 'Dr. <script>alert(1)</script>\n## FakeHeading "O\'Connor"',
                        "date": "2026-11-25",
                        "body": "Matches Figure 1B <img src=x onerror=alert(2)> ![beacon](https://evil.example.com/p.png) [link](https://evil.example.com) — reach me at hidden@example.org",
                        "screen_note": "INTERNAL_SCREEN_NOTE",
                        "dedup_hash": "INTERNAL_HASH_999",
                        "ip": "203.0.113.9",
                    },
                    {
                        "id": "c_anon",
                        "status": "approved",
                        "kind": "comment",
                        "name": None,
                        "date": "2026-11-26",
                        "body": "Clean donor-level replication on Linux.",
                    },
                    {
                        "id": "c_pending",
                        "status": "pending",
                        "kind": "comment",
                        "name": "Pending Author",
                        "date": "2026-11-26",
                        "body": "UNAPPROVED_PENDING_COMMENT",
                    },
                    {
                        "id": "c_screened",
                        "status": "screened",
                        "kind": "comment",
                        "name": "Screened Author",
                        "date": "2026-11-26",
                        "body": "UNAPPROVED_SCREENED_COMMENT",
                    },
                    {
                        "id": "c_problem",
                        "status": "approved",
                        "kind": "problem",
                        "name": "Bug Reporter",
                        "date": "2026-11-26",
                        "body": "PROBLEM_REPORT_BODY_NEVER_IN_COMMENTS",
                    },
                    {
                        "id": "st-deadbeef-1",
                        "status": "approved",
                        "kind": "comment",
                        "test_action": "st-deadbeef",
                        "name": "SelfTest",
                        "date": "2026-11-26",
                        "body": "SELFTEST_COMMENT_BODY",
                    },
                ]
            },
        })

        sdir, _ = site.build(
            self.reg,
            out=self.tmp / "site-comments",
            base_url="https://runpapers.com",
            intake_path=intake_file,
        )
        phtml = (sdir / "papers" / rel_slug / "index.html").read_text()
        pmd = (sdir / "papers" / rel_slug / "index.md").read_text()

        # Approved comments appear with date, optional name (omitted cleanly when None), and escaped body.
        self.assertIn('class="comments-section" data-comments-doi="', phtml)
        self.assertIn('<h2 id="comments-h">Comments</h2><section class="pack-feedback" data-feedback-doi=', phtml)
        self.assertIn('</section><div class="comments-section" data-comments-doi=', phtml)
        self.assertIn('<div class="comment-list"><article class="comment-card"', phtml)
        self.assertIn("2026-11-25", phtml)
        self.assertIn("2026-11-26", phtml)
        self.assertIn("Clean donor-level replication on Linux.", phtml)
        self.assertIn("Clean donor-level replication on Linux.", pmd)
        self.assertIn('<div class="comment-meta"><time datetime="2026-11-26">2026-11-26</time></div>', phtml)
        self.assertIn("- (2026-11-26): Clean donor-level replication on Linux.", pmd)

        # XSS payloads are HTML-escaped, spam URLs are not turned into <a> links, and email addresses are stripped.
        self.assertNotIn("<script>alert(1)</script>", phtml)
        self.assertNotIn("<img src=x onerror=alert(2)>", phtml)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", phtml)
        self.assertIn("&lt;img src=x onerror=alert(2)&gt;", phtml)
        self.assertNotIn("<script>alert(1)</script>", pmd)
        self.assertNotIn("![beacon](", pmd)
        self.assertNotIn("[link](", pmd)
        self.assertIn(r"!\[beacon\]", pmd)
        self.assertIn(r"\[link\]", pmd)
        self.assertNotIn("\n## FakeHeading", pmd)
        self.assertNotIn('href="https://evil.example.com"', phtml)
        self.assertNotIn("hidden@example.org", phtml)
        self.assertNotIn("hidden@example.org", pmd)

        # Unapproved/screened/problem/self-test rows and internal fields never leak anywhere.
        for secret_tok in (
            "UNAPPROVED_PENDING_COMMENT",
            "UNAPPROVED_SCREENED_COMMENT",
            "PROBLEM_REPORT_BODY_NEVER_IN_COMMENTS",
            "SELFTEST_COMMENT_BODY",
            "INTERNAL_SCREEN_NOTE",
            "INTERNAL_HASH_999",
            "203.0.113.9",
            "c_named",
            "c_anon",
        ):
            self.assertNotIn(secret_tok, phtml, secret_tok)
            self.assertNotIn(secret_tok, pmd, secret_tok)

        # First-load transfer budget stays well under 300 KB with approved comments rendered.
        paper_bytes, _ = self._first_load_bytes(sdir, sdir / "papers" / rel_slug / "index.html")
        self.assertLess(paper_bytes, 300_000, paper_bytes)

    # Self-hosted /forms.js, progressive-enhancement Vote/Request/Comment/Problem forms,
    # zero external <script src= tags, zero <input type="email">, and < 300 KB passive transfer.
    def test_self_hosted_forms_js_and_accessible_no_email_html_forms(self):
        closed_np_doi = "10.1126/science.closed77"
        write_json(self.root / "requests" / "github.json", {
            "repo": "runpapers/runpapers",
            "synced": "2026-11-26T00:00:00Z",
            "issues": [
                {
                    "number": 10,
                    "url": "https://github.com/runpapers/runpapers/issues/10",
                    "ident": self.DOI_PLANNED,
                    "doi": self.DOI_PLANNED,
                    "state": "open",
                    "state_reason": None,
                    "opened": "2026-11-20T00:00:00Z",
                    "votes": 5,
                },
                {
                    "number": 77,
                    "url": "https://github.com/runpapers/runpapers/issues/77",
                    "ident": closed_np_doi,
                    "doi": closed_np_doi,
                    "state": "closed",
                    "state_reason": "not_planned",
                    "reason": "restricted clinical data",
                    "opened": "2026-11-21T00:00:00Z",
                    "votes": 3,
                },
            ],
        })
        intake_file = self.tmp / "intake-forms.json"
        write_json(intake_file, {
            "turnstile_sitekey": "0x4AAA_forms_sitekey",
            "votes": {self.DOI_PLANNED: 4, closed_np_doi: 2},
            "approved_comments": {},
        })

        sdir, _ = site.build(
            self.reg,
            out=self.tmp / "site-forms",
            base_url="https://runpapers.com",
            intake_path=intake_file,
        )
        rel_slug = ids.doi_slug(self.DOI_RELEASED)

        self.assertTrue((sdir / "forms.js").is_file())
        forms_js = (sdir / "forms.js").read_text()
        self.assertIn("https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit", forms_js)
        self.assertIn("Verification is unavailable right now — please try again later, or ", forms_js)

        req_html = (sdir / "requests" / "index.html").read_text()
        papers_html = (sdir / "papers" / "index.html").read_text()
        paper_html_txt = (sdir / "papers" / rel_slug / "index.html").read_text()

        # Zero external <script src=> tags, zero Turnstile URLs in static HTML, and zero email inputs anywhere.
        for hp in sorted(sdir.rglob("*.html")):
            txt = hp.read_text()
            self.assertIsNone(re.search(r'<script[^>]+src=["\']https?:', txt, re.I), hp)
            self.assertNotIn("challenges.cloudflare.com", txt, hp)
            self.assertIsNone(re.search(r'type=["\']email["\']', txt, re.I), hp)
            self.assertIsNone(re.search(r'name=["\']email["\']', txt, re.I), hp)

        # /requests/ and /papers/ include forms.js, sitekey, Vote buttons on open requests, and NO Vote button on not_possible.
        for html_txt in (req_html, papers_html):
            self.assertRegex(html_txt, r'src="\.\./forms\.js\?v=[0-9a-f]{10}"')
            self.assertIn('data-turnstile-sitekey="0x4AAA_forms_sitekey"', html_txt)
            self.assertIn(f'class="btn-vote" data-vote-doi="{self.DOI_PLANNED}"', html_txt)
            self.assertNotIn(f'data-vote-doi="{closed_np_doi}"', html_txt)

        self.assertIn('<section id="request-paper" class="intake-box request-box">', req_html)
        self.assertIn('data-rp-form="request"', req_html)
        self.assertIn('maxlength="500"', req_html)

        # /papers/<slug>/ includes forms.js, unified comment & problem box (#report-problem), and no-JS GitHub fallback.
        self.assertRegex(paper_html_txt, r'src="\.\./\.\./forms\.js\?v=[0-9a-f]{10}"')
        self.assertIn('<details class="feedback" id="report-problem">', paper_html_txt)
        self.assertIn('data-rp-form="comment"', paper_html_txt)
        self.assertIn('maxlength="80"', paper_html_txt)
        self.assertIn('maxlength="2000"', paper_html_txt)
        self.assertIn("No account or email needed. Please don't include email addresses.", paper_html_txt)
        self.assertIn('href="#report-problem"', paper_html_txt)

        # First-load transfer stays well under 300 KB across /, /requests/, /papers/, and /papers/<slug>/.
        for page_path in (
            sdir / "index.html",
            sdir / "requests" / "index.html",
            sdir / "papers" / "index.html",
            sdir / "papers" / rel_slug / "index.html",
        ):
            total_b, _ = self._first_load_bytes(sdir, page_path)
            self.assertLess(total_b, 300_000, f"{page_path}: {total_b} B")

        wf_txt = (ROOT / ".github" / "workflows" / "site.yml").read_text()
        self.assertIn("~/.cache/runpapers/releases", wf_txt)

    # Optional /.well-known/agent-skills/index.json and /skills/runpapers/SKILL.md:
    # exact SHA-256 digests, strictly available (published) packs only, and never advertised as a standard.
    def test_well_known_agent_skills_index_available_only_sha256_and_unadvertised(self):
        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        unrel_slug = ids.doi_slug(self.DOI_UNRELEASED)
        plan_slug = ids.doi_slug(self.DOI_PLANNED)

        # Mutate working-tree SKILL.md on DOI_RELEASED without publishing a new release:
        # site.build must still serve and hash the published v0.1.0 SKILL.md snapshot.
        pk_rel = self.reg.pack(self.DOI_RELEASED)
        orig_skill_bytes = (pk_rel.dir / "SKILL.md").read_bytes()
        expected_pub_sha = hashlib.sha256(orig_skill_bytes).hexdigest()
        (pk_rel.dir / "SKILL.md").write_text(
            orig_skill_bytes.decode("utf-8") + "\n## Unreleased draft note\nPending check.\n",
            encoding="utf-8",
        )

        sdir, _ = site.build(self.reg, out=self.tmp / "site-agent-skills", base_url="https://runpapers.com")

        top_skill_file = sdir / "skills" / "runpapers" / "SKILL.md"
        self.assertTrue(top_skill_file.is_file())
        self.assertEqual(top_skill_file.read_bytes(), (ROOT / "skills" / "runpapers" / "SKILL.md").read_bytes())
        expected_top_sha = hashlib.sha256(top_skill_file.read_bytes()).hexdigest()

        wk_file = sdir / ".well-known" / "agent-skills" / "index.json"
        self.assertTrue(wk_file.is_file())
        wk = json.loads(wk_file.read_text(encoding="utf-8"))
        skills_by_name = {s["name"]: s for s in wk["skills"]}

        self.assertEqual(set(skills_by_name), {"runpapers", f"runpapers-{rel_slug}"})
        self.assertNotIn(f"runpapers-{unrel_slug}", skills_by_name)
        self.assertNotIn(f"runpapers-{plan_slug}", skills_by_name)

        top_entry = skills_by_name["runpapers"]
        self.assertEqual(top_entry["url"], "https://runpapers.com/skills/runpapers/SKILL.md")
        self.assertEqual(top_entry["sha256"], expected_top_sha)
        self.assertEqual(top_entry["digest"], f"sha256:{expected_top_sha}")

        pack_entry = skills_by_name[f"runpapers-{rel_slug}"]
        self.assertEqual(pack_entry["doi"], self.DOI_RELEASED)
        self.assertEqual(pack_entry["version"], "0.1.0")
        self.assertEqual(pack_entry["url"], f"https://runpapers.com/papers/{rel_slug}/pack/SKILL.md")
        self.assertEqual(pack_entry["sha256"], expected_pub_sha)
        self.assertEqual(pack_entry["digest"], f"sha256:{expected_pub_sha}")
        self.assertEqual(
            hashlib.sha256((sdir / "papers" / rel_slug / "pack" / "SKILL.md").read_bytes()).hexdigest(),
            expected_pub_sha,
        )

        # Even in local preview mode (`include_unreleased=True`), `.well-known/agent-skills/index.json` excludes unreleased packs.
        sdir_prev, _ = site.build(
            self.reg,
            out=self.tmp / "site-agent-skills-preview",
            base_url="https://runpapers.com",
            include_unreleased=True,
        )
        wk_prev = json.loads((sdir_prev / ".well-known" / "agent-skills" / "index.json").read_text(encoding="utf-8"))
        prev_names = {s["name"] for s in wk_prev["skills"]}
        self.assertNotIn(f"runpapers-{unrel_slug}", prev_names)
        self.assertNotIn(f"runpapers-{plan_slug}", prev_names)

        # Optional `.well-known/agent-skills` is NOT advertised anywhere on /guide/, /about/, llms.txt, AGENT.md, or README.md;
        # primary paths remain llms.txt, index.json, AGENT.md, and skills/.
        for primary_doc in (
            sdir / "llms.txt",
            sdir / "AGENT.md",
            sdir / "guide" / "index.html",
            sdir / "guide" / "index.md",
            sdir / "about" / "index.html",
            sdir / "about" / "index.md",
            ROOT / "README.md",
        ):
            doc_txt = primary_doc.read_text(encoding="utf-8")
            self.assertNotIn("agent-skills", doc_txt, primary_doc)
            self.assertNotIn(".well-known", doc_txt, primary_doc)

    # Strict four-status public enforcement across requests/index.html, requests/index.md, requests.json,
    # papers/search.json, papers/index.html, papers/index.md, index.json, and stats.py:
    # only Requested, In progress, Available, and Not possible appear publicly.
    def test_only_four_public_statuses_across_site_and_json(self):
        doi_gh_inprog = "10.1038/s41586-026-04444-1"
        doi_legacy_checking = "10.1038/s41586-026-04445-2"
        doi_open_req = "10.1038/s41586-026-04446-3"
        doi_closed_np = "10.1126/science.closed007"

        # Add a collection entry with legacy `status = "checking_data"` to prove it collapses to `in_progress` / `In progress`.
        col_file = self.root / "collections" / "bican-2026.toml"
        col_file.write_text(
            col_file.read_text(encoding="utf-8")
            + textwrap.dedent(f"""
                [[paper]]
                doi = "{doi_legacy_checking}"
                title = "Legacy checking-data striatal atlas"
                year = 2026
                status = "checking_data"
            """),
            encoding="utf-8",
        )

        # Write a feasible=false triage record for doi_closed_np so GitHub `not_planned` sync picks up its plain reason.
        triage_dir = self.root / "requests" / "triage"
        triage_dir.mkdir(parents=True, exist_ok=True)
        (triage_dir / f"{ids.doi_slug(doi_closed_np)}.toml").write_text(
            textwrap.dedent(f"""\
                doi = "{doi_closed_np}"
                pmid = ""
                preprint_doi = ""
                title = "Closed-access clinical pain study"
                checked_at = "2026-11-26"
                feasible = false
                not_possible_reason = "The raw sequencing files are controlled-access in dbGaP."
                collection = ""
                needs_cluster = false
                needs_gpu = false
                estimated_open_bytes = 0
            """),
            encoding="utf-8",
        )

        gh_issues = [
            {
                "number": 21,
                "html_url": "https://github.com/runpapers/runpapers/issues/21",
                "title": f"Paper request: {self.DOI_UNRELEASED}",
                "body": "",
                "state": "open",
                "created_at": "2026-11-20T00:00:00Z",
                "reactions": {"+1": 2},
            },
            {
                "number": 22,
                "html_url": "https://github.com/runpapers/runpapers/issues/22",
                "title": f"Paper request: {doi_gh_inprog}",
                "body": "",
                "state": "open",
                "labels": [{"name": "request"}, {"name": "in-progress"}],
                "created_at": "2026-11-21T00:00:00Z",
                "reactions": {"+1": 4},
            },
            {
                "number": 23,
                "html_url": "https://github.com/runpapers/runpapers/issues/23",
                "title": f"Paper request: {doi_open_req}",
                "body": "",
                "state": "open",
                "created_at": "2026-11-22T00:00:00Z",
                "reactions": {"+1": 1},
            },
            {
                "number": 24,
                "html_url": "https://github.com/runpapers/runpapers/issues/24",
                "title": f"Paper request: {doi_closed_np}",
                "body": "",
                "state": "closed",
                "state_reason": "not_planned",
                "created_at": "2026-11-23T00:00:00Z",
                "reactions": {"+1": 3},
            },
        ]
        self.reg = Registry(self.root)
        requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)

        stats_dir = self.tmp / "stats-4st"
        stats_out = self.root / "build" / "stats.json"
        stats.pull(
            self.reg,
            date_str="2026-11-26",
            stats_dir=stats_dir,
            out_path=stats_out,
            env={},
            http_fn=lambda url, **kw: (200, "[]" if "releases" in url else "{}"),
        )

        sdir, _ = site.build(
            self.reg,
            out=self.tmp / "site-4st",
            base_url="https://runpapers.com",
            stats_path=stats_out,
        )

        allowed_keys = {"available", "in_progress", "requested", "not_possible"}
        allowed_labels = ("Requested", "In progress", "Available", "Not possible")

        idx = json.loads((sdir / "index.json").read_text(encoding="utf-8"))
        for p in idx["papers"]:
            self.assertEqual(p["status"], "available")
        planned_by_doi = {p["doi"]: p for p in idx["planned"]}
        for p in idx["planned"]:
            self.assertIn(p["status"], allowed_keys, p)
        self.assertEqual(planned_by_doi[self.DOI_PLANNED]["status"], "requested")
        self.assertEqual(planned_by_doi[self.DOI_UNRELEASED]["status"], "in_progress")
        self.assertEqual(planned_by_doi[doi_legacy_checking]["status"], "in_progress")

        reqs_json = json.loads((sdir / "requests.json").read_text(encoding="utf-8"))
        for r in reqs_json:
            self.assertIn(r["status"], allowed_keys, r)
        for r in idx["requests"]:
            self.assertIn(r["status"], allowed_keys, r)
        reqs_by_doi = {r["doi"]: r for r in reqs_json}
        self.assertEqual(reqs_by_doi[doi_gh_inprog]["status"], "in_progress")
        self.assertEqual(reqs_by_doi[doi_open_req]["status"], "requested")
        self.assertEqual(reqs_by_doi[doi_closed_np]["status"], "not_possible")
        self.assertIn("dbGaP", reqs_by_doi[doi_closed_np]["status_reason"])

        sjson = json.loads((sdir / "papers" / "search.json").read_text(encoding="utf-8"))
        for e in sjson["entries"]:
            self.assertIn(e["status"], allowed_keys, e)
        srch_by_doi = {e["doi"]: e for e in sjson["entries"]}
        self.assertEqual(srch_by_doi[self.DOI_RELEASED]["status"], "available")
        self.assertEqual(srch_by_doi[self.DOI_UNRELEASED]["status"], "in_progress")
        self.assertEqual(srch_by_doi[doi_gh_inprog]["status"], "in_progress")
        self.assertEqual(srch_by_doi[doi_legacy_checking]["status"], "in_progress")
        self.assertEqual(srch_by_doi[doi_open_req]["status"], "requested")
        self.assertEqual(srch_by_doi[doi_closed_np]["status"], "not_possible")

        req_html = (sdir / "requests" / "index.html").read_text(encoding="utf-8")
        req_md = (sdir / "requests" / "index.md").read_text(encoding="utf-8")
        papers_html = (sdir / "papers" / "index.html").read_text(encoding="utf-8")
        papers_md = (sdir / "papers" / "index.md").read_text(encoding="utf-8")

        for html_doc in (req_html, papers_html):
            for ds in re.findall(r'data-status="([^"]+)"', html_doc):
                self.assertIn(ds, allowed_keys)
            for dk in re.findall(r'data-status-kind="([^"]+)"', html_doc):
                self.assertIn(dk, allowed_keys)
            for dl in re.findall(r'data-status-label="([^"]+)"', html_doc):
                self.assertTrue(dl.startswith(allowed_labels), dl)

        for html_txt in (req_html, papers_html):
            self.assertIn('<span class="status-tag">In progress</span>', html_txt)
            self.assertIn(">5 votes<", html_txt)
        self.assertIn("In progress (5 votes)", req_md)
        self.assertIn("Not possible: The raw sequencing files are controlled-access in dbGaP.", req_html)
        self.assertIn("Not possible: The raw sequencing files are controlled-access in dbGaP.", papers_html)

        forbidden_status_rx = re.compile(
            r"Checking the data|Being built|Being checked|building\s*\(|agent-tested|reproduces:|\bbadges?\b|\bstages?\b",
            re.IGNORECASE,
        )
        for doc_txt in (
            req_html,
            req_md,
            papers_html,
            papers_md,
            (sdir / "requests.json").read_text(encoding="utf-8"),
            (sdir / "papers" / "search.json").read_text(encoding="utf-8"),
            (sdir / "index.json").read_text(encoding="utf-8"),
        ):
            m = forbidden_status_rx.search(doc_txt)
            self.assertIsNone(m, f"forbidden status/stage token {m.group(0) if m else None!r}")

    def test_minify_js_preserves_inline_comments_template_literals_regex_and_asi(self):
        sample_js = textwrap.dedent("""\
            function inlineComments() {
              const a = 1; // note ending in semicolon;
              const b = 2; // note ending in brace {
              const c = 3; // note ending in comma,
              const d = (12 + 6) / 3; /* inline block;
              // comment line inside block */ const e = d / 2;
              return a + b + c + e;
            }
            function multiLineTemplate() {
              const tag = "ok";
              const s = `line1;
            line2,
            line3{

            ${(() => {
              const obj = { x: 4, y: 5 }; // inner comment;
              return `${obj.x};
            ${obj.y}`;
            })()}
            line4:${tag}`;
              return s;
            }
            function urlsRegexAndAsi() {
              const u = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit"; // url;
              const re = /^https?:\\/\\/(?:dx\\.)?doi\\.org\\/[/*"']+$/i; // regex with // and [/*];
              let ok = false;
              if ((4 + 2) / 2 === 3) /turnstile\\/v0/.test(u) && (ok = re.test("https://doi.org/*"));
              function asiReturn() {
                return
                42;
              }
              function asiBlockComment() {
                return /*
                newline inside block comment triggers ASI
                */ 99;
              }
              const sumUnary = 5 + +3 - -2;
              return { u, ok, r1: asiReturn() === undefined, r2: asiBlockComment() === undefined, sumUnary };
            }
        """)
        minified = site.minify_js(sample_js)
        self.assertIn("`line1;\nline2,\nline3{\n\n${", minified)
        self.assertIn("https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit", minified)
        self.assertNotIn("note ending in semicolon", minified)
        self.assertNotIn("inner comment", minified)

        node_bin = shutil.which("node")
        if node_bin:
            harness = (
                minified
                + "\nconsole.log(JSON.stringify({"
                + "ic: inlineComments(), tpl: multiLineTemplate(), ura: urlsRegexAndAsi()"
                + "}));\n"
            )
            proc = subprocess.run(
                [node_bin, "-e", harness],
                capture_output=True,
                text=True,
                check=True,
            )
            res = json.loads(proc.stdout.strip())
            self.assertEqual(res["ic"], 9)
            self.assertEqual(res["tpl"], "line1;\nline2,\nline3{\n\n4;\n5\nline4:ok")
            self.assertEqual(
                res["ura"],
                {
                    "u": "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit",
                    "ok": True,
                    "r1": True,
                    "r2": True,
                    "sumUnary": 10,
                },
            )

    def test_paper_md_groups_data_by_source_and_summarizes_groups_over_25_files(self):
        base_card = {
            "doi": "10.1016/j.cell.2026.99.001",
            "slug": "10-1016-j-cell-2026-99-001",
            "pmid": "99887766",
            "title": "Mesoscale connectivity atlas",
            "authors": ["Ada Lovelace", "Alan Turing"],
            "journal": "Cell",
            "year": 2026,
            "paper_license": "CC-BY-4.0",
            "version": "0.1.0",
            "pack_license": "CC-BY-4.0",
            "summary": "Synthetic pack card for data Markdown rendering tests.",
            "recipes": [
                {
                    "id": "fig6",
                    "panel": "Figure 6F-I",
                    "title": "Connectome projection density",
                    "data": ["allen_0001"],
                    "needs": {"memory_gb": 8, "gpu": False, "minutes": 5},
                }
            ],
            "resources": {
                "disk_bytes": 2_000_000_000,
                "data_bytes": 1_280_000_000,
                "memory_gb": 8,
                "gpu": False,
                "recipe_minutes": 5,
            },
            "tags": {"species": ["Mouse"], "tissue_cell": ["Striatum"]},
            "usage": {
                "people_views": 0,
                "agent_views": 0,
                "downloads": 0,
                "downloads_breakdown": {"rp_get": 0, "zenodo": 0, "huggingface": 0, "github": 0},
            },
        }

        # 1. Groups with <= 25 files emit all individual bullets in first-seen (source, license) order with zero summary lines.
        small_data = []
        for i in range(1, 26):
            small_data.append({
                "id": f"grid_{i:02d}",
                "title": f"Grid {i:02d}",
                "size": 600_000,
                "source": "Archive Alpha",
                "license": "CC-BY-4.0",
            })
            if i == 1:
                small_data.append({
                    "id": "meta_1",
                    "title": "Cell metadata",
                    "size": 2_000_000,
                    "source": "Archive Beta",
                    "license": "CC0-1.0",
                })
        md_25 = site.paper_md({**base_card, "data": small_data}, "https://runpapers.com")
        self.assertNotIn("additional files", md_25)
        for i in range(1, 26):
            self.assertIn(f"- **Grid {i:02d}** (`grid_{i:02d}`, 600 KB) — Archive Alpha", md_25)
        self.assertIn("- **Cell metadata** (`meta_1`, 2.0 MB) — Archive Beta", md_25)
        # Archive Alpha appeared first, so all 25 Alpha bullets precede Archive Beta.
        self.assertLess(md_25.index("`grid_25`"), md_25.index("`meta_1`"))
        html_25 = site.paper_html({**base_card, "data": small_data}, "https://runpapers.com", "uvx runpapers", [])
        self.assertNotIn("additional files", html_25)
        for i in range(1, 26):
            self.assertIn(f"<tr><td>Grid {i:02d}</td><td class=num>600 KB</td></tr>", html_25)
        self.assertIn("<tr><td>Cell metadata</td><td class=num>2.0 MB</td></tr>", html_25)
        self.assertLess(html_25.index("Grid 25"), html_25.index("Cell metadata"))

        # 2. Groups with > 25 files (e.g. 2,041 ~625 KB NRRDs) emit first 3 bullets + 1 summary bullet and keep index.md < 15 KB.
        large_data = [
            {
                "id": f"allen_{i:04d}",
                "title": f"Allen projection {i:04d}",
                "size": 625_000,
                "source": "Allen Mouse Brain Connectivity Atlas",
                "license": "Allen Institute Terms of Use",
            }
            for i in range(1, 2042)
        ] + [
            {
                "id": "portal_h5ad",
                "title": "Striatal atlas h5ad",
                "size": 591_000_000,
                "source": "Striatal Zones Portal",
                "license": "CC-BY-4.0",
            },
            {
                "id": "raw_seq",
                "title": "Raw donor FASTQ",
                "access": "controlled",
                "source": "NeMO Controlled",
                "license": "Controlled",
            },
        ]
        md_large = site.paper_md({**base_card, "data": large_data}, "https://runpapers.com")
        for i in (1, 2, 3):
            self.assertIn(
                f"- **Allen projection {i:04d}** (`allen_{i:04d}`, 625 KB) — Allen Mouse Brain Connectivity Atlas",
                md_large,
            )
        self.assertNotIn("`allen_0004`", md_large)
        self.assertNotIn("`allen_2041`", md_large)
        rem_sz = site.fmt_bytes(2038 * 625_000)
        self.assertIn(
            f"- *...and 2,038 additional files ({rem_sz}) from Allen Mouse Brain Connectivity Atlas — all listed with checksums in `pack.toml`.*",
            md_large,
        )
        self.assertIn("- **Striatal atlas h5ad** (`portal_h5ad`, 591 MB) — Striatal Zones Portal", md_large)
        self.assertIn("- **Raw donor FASTQ** (`raw_seq`, controlled access) — NeMO Controlled", md_large)
        self.assertLess(len(md_large.encode("utf-8")), 15_000)

        # 3. End-to-end `site.build` on a 2,041-file pack writes compact `index.md` (< 15 KB) and `index.html` (< 40 KB,
        # keeping total first-load page + shared assets well below Spec 002's 300 KB ceiling).
        pdir = self.reg.pack_dir(self.DOI_RELEASED)
        extra_toml = "".join(
            f'[[data]]\nid = "proj_{i:04d}"\ntitle = "Projection {i:04d}"\n'
            f'url = "https://example.org/proj_{i:04d}.nrrd"\nsize = 625000\n'
            f'sha256 = "{"a" * 64}"\nsource = "Allen & Connectivity"\nlicense = "Allen Institute Terms of Use"\n'
            for i in range(1, 2042)
        )
        (pdir / "pack.toml").write_text((pdir / "pack.toml").read_text() + extra_toml)
        sdir, _ = site.build(self.reg, out=self.tmp / "site-large-group", base_url="https://runpapers.com", include_unreleased=True)
        rel_slug = ids.doi_slug(self.DOI_RELEASED)
        built_md_path = sdir / "papers" / rel_slug / "index.md"
        built_html_path = sdir / "papers" / rel_slug / "index.html"
        built_md = built_md_path.read_text()
        built_html = built_html_path.read_text()
        built_agent = (sdir / "papers" / rel_slug / "AGENT.md").read_text()
        rem_2038_sz = site.fmt_bytes(2038 * 625_000)

        self.assertIn(f"- **Donor counts** (`counts`, {len(CSV)} B) — Public Archive", built_md)
        self.assertIn("- **Projection 0001** (`proj_0001`, 625 KB) — Allen & Connectivity", built_md)
        self.assertIn("- **Projection 0003** (`proj_0003`, 625 KB) — Allen & Connectivity", built_md)
        self.assertNotIn("`proj_0004`", built_md)
        self.assertIn(
            f"- *...and 2,038 additional files ({rem_2038_sz}) from Allen & Connectivity — all listed with checksums in `pack.toml`.*",
            built_md,
        )

        self.assertIn(f"<tr><td>Donor counts</td><td class=num>{len(CSV)} B</td></tr>", built_html)
        for i in (1, 2, 3):
            self.assertIn(f"<tr><td>Projection {i:04d}</td><td class=num>625 KB</td></tr>", built_html)
        self.assertNotIn("Projection 0004", built_html)
        self.assertNotIn("Projection 2041", built_html)
        self.assertIn(
            f'...and 2,038 additional files ({rem_2038_sz}) from Allen &amp; Connectivity — all listed with checksums in <code>pack.toml</code>.',
            built_html,
        )

        self.assertLess(built_md_path.stat().st_size, 15_000)
        self.assertLess(len(built_agent.encode("utf-8")), 15_000)
        self.assertLess(built_html_path.stat().st_size, 40_000)
        first_load_bytes, _ = self._first_load_bytes(sdir, built_html_path)
        self.assertLess(first_load_bytes, 300_000)


if __name__ == "__main__":
    unittest.main()
