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
import sys
import tempfile
import textwrap
import threading
import unittest
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from runpapers import catalog, cli, ids, mcp_server, ops, release, requests_log, site, usertest, verify  # noqa: E402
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
        self._saved = {k: os.environ.get(k) for k in ("RUNPAPERS_HOME", "RUNPAPERS_CACHE", "RUNPAPERS_NO_CAP", "RUNPAPERS_BASE")}
        self.tmp = Path(tempfile.mkdtemp(prefix="rp-site-v1-"))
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

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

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
        cache = Path(os.environ["RUNPAPERS_CACHE"]) / "data" / ids.doi_relpath(doi)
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
        self.assertIn('<form class="home-search" action="papers/" method="get">', home_txt)
        self.assertIn("Copy its prompt into your AI agent, in an empty folder.", home_txt)
        self.assertIn("Request a paper", home_txt)
        self.assertIn('id="how-we-count"', (sdir / "about" / "index.html").read_text())
        req_txt = (sdir / "requests" / "index.html").read_text()
        for st_word in ("Requested", "Checking the data", "Being built", "Being checked", "Available", "Not possible"):
            self.assertIn(st_word, req_txt)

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
        real_site, _ = site.build(Registry(ROOT), out=self.tmp / "real-ac9", base_url="https://runpapers.com", include_unreleased=True)
        real_home_bytes, _ = self._first_load_bytes(real_site, real_site / "index.html")
        real_paper_bytes, _ = self._first_load_bytes(
            real_site,
            real_site / "papers" / "10-1016-j-cell-2026-10-012" / "index.html",
        )
        self.assertLess(real_home_bytes, 300_000, real_home_bytes)
        self.assertLess(real_paper_bytes, 300_000, real_paper_bytes)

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
            "What you can do with this pack",
            "Copy this into your AI agent",
            "Figures it reproduces",
            "Questions this data can answer",
            "Questions it can't answer",
            "Data and terms",
            "Cite",
            "Tags",
        ):
            self.assertIn(heading, phtml, heading)
        self.assertNotIn("views by people", phtml)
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
        self.assertIn("Author 1 … Author 9 (9 authors)", long_html)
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


if __name__ == "__main__":
    unittest.main()
