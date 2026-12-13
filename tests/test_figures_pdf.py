"""Offline tests for `figures.toml`, `rp figures`, `review.pdf`, and release PDF integration (Spec 013)."""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
from unittest import mock
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import catalog, cli, data, figures, ids, mcp_server, ops, papers_page, release, site, spec, verify  # noqa: E402
from runpapers.registry import Pack, Registry, sha256_file, write_json  # noqa: E402

CELL_DOI = "10.1016/j.cell.2026.10.012"
CELL_SLUG = "10-1016-j-cell-2026-10-012"

SAMPLE_CELL_FIGURES_TOML = textwrap.dedent("""\
    [titles]
    "1" = "Cross-species single-nucleus and spatial taxonomy of the primate basal ganglia"
    "2" = "Evolutionary conservation and divergence of striatal projection neurons"
    "3" = "Primate-mouse basal ganglia homology and peri-striatal interneuron conservation"
    "4" = "Conserved and human-accelerated cis-regulatory elements across basal ganglia cell types"
    "5" = "Sequence-based deep learning of cell-type chromatin accessibility and enhancer specificity"
    "6" = "Molecular, epigenomic, spatial, and physiological profile of eccentric D2 projection neurons"
    "7" = "Complex-trait heritability enrichment and variant motif disruption in basal ganglia cCREs"

    [[not_reproduced]]
    panels = "1A top artwork"
    reason = "Schematic anatomical illustration"

    [[not_reproduced]]
    panels = "1E bottom"
    reason = "Microscopy image not regenerated from tabular coordinates"

    [[not_reproduced]]
    panels = "4A"
    reason = "Schematic overview of multi-species epigenomic profiling"

    [[not_reproduced]]
    panels = "4B"
    reason = "Whole-genome Cactus alignment schematic"

    [[not_reproduced]]
    panels = "4C"
    reason = "Whole-genome alignment conservation schematic"

    [[not_reproduced]]
    panels = "5A"
    reason = "Schematic neural network architecture diagram"

    [[not_reproduced]]
    panels = "6D DAPI"
    reason = "Raw DAPI fluorescence microscopy image"

    [[not_reproduced]]
    panels = "6E"
    reason = "Fluorescence microscopy image"

    [[not_reproduced]]
    panels = "the mouse columns of 6F"
    reason = "Mouse Patch-seq raw traces not included in the primate open release"

    [[not_reproduced]]
    panels = "7A"
    reason = "Schematic overview of trait-heritability prioritization"
""")


def make_valid_png(width=320, height=200, rgb=(42, 44, 107)) -> bytes:
    """Create a valid, deterministic RGB PNG image using stdlib `zlib` + `struct` only."""
    r, g, b = rgb
    row = b"\x00" + bytes([r, g, b]) * width
    raw = row * height

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def inspect_pdf(pdf_path: Path) -> dict:
    """Inspect a generated PDF (page sizes, per-page text, clickable URI links, XObject count) via `uv run` + `pypdf`."""
    helper = textwrap.dedent("""\
        import json, sys
        from pypdf import PdfReader
        r = PdfReader(sys.argv[1])
        pages = []
        for p in r.pages:
            mb = p.mediabox
            uris = []
            for a in (p.get("/Annots") or []):
                obj = a.get_object()
                act = obj.get("/A")
                if act and act.get("/URI"):
                    uris.append(str(act.get("/URI")))
            res = p.get("/Resources") or {}
            xobj = (res.get("/XObject") or {})
            img_count = 0
            for k in xobj:
                xo = xobj[k].get_object()
                if xo.get("/Subtype") == "/Image":
                    img_count += 1
            pages.append({
                "width": round(float(mb.width), 2),
                "height": round(float(mb.height), 2),
                "text": p.extract_text() or "",
                "uris": uris,
                "images": img_count,
            })
        meta = {str(k): str(v) for k, v in (r.metadata or {}).items()}
        print(json.dumps({"num_pages": len(pages), "pages": pages, "metadata": meta}))
    """)
    cmd = ["uv", "run", "--quiet", "--offline", "--with", "pypdf", "python3", "-c", helper, str(pdf_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        cmd_online = ["uv", "run", "--quiet", "--with", "pypdf", "python3", "-c", helper, str(pdf_path)]
        proc = subprocess.run(cmd_online, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


class FiguresPdfTests(unittest.TestCase):
    def setUp(self):
        self.saved_env = {
            k: os.environ.get(k)
            for k in ("RUNPAPERS_HOME", "RUNPAPERS_CACHE", "RUNPAPERS_REFS", "RUNPAPERS_NO_CAP", "RUNPAPERS_FONT_CACHE")
        }
        self.addCleanup(self._restore_env)
        self._tmp = tempfile.TemporaryDirectory(prefix="rp-fig-test-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        os.environ["RUNPAPERS_CACHE"] = str(self.tmp / "cache")
        os.environ["RUNPAPERS_NO_CAP"] = "1"
        os.environ.pop("RUNPAPERS_REFS", None)
        os.environ.pop("RUNPAPERS_FONT_CACHE", None)

    def _restore_env(self):
        for k, v in self.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def tearDown(self):
        self._restore_env()
        self._tmp.cleanup()

    def _setup_registry_with_cell_pack(self) -> tuple[Registry, Pack]:
        reg_root = self.tmp / "reg"
        (reg_root / "papers").mkdir(parents=True)
        shutil.copy2(ROOT / "runpapers.toml", reg_root / "runpapers.toml")
        shutil.copytree(ROOT / "vocab", reg_root / "vocab")
        shutil.copytree(ROOT / "collections", reg_root / "collections")
        shutil.copytree(ROOT / "brand", reg_root / "brand")
        shutil.copytree(ROOT / "papers" / CELL_SLUG, reg_root / "papers" / CELL_SLUG)
        os.environ["RUNPAPERS_HOME"] = str(reg_root)
        reg = Registry(reg_root)
        pk = reg.pack(CELL_DOI)

        # Populate build/l1/<slug>/<rid>/ from the recorded l1 verification ledger using deterministic synthetic PNGs
        l1_rec = verify.record(pk, "l1")
        l1_base = reg.root / "build" / "l1" / pk.slug
        for idx, r in enumerate(pk.recipes):
            rid = r["id"]
            rdir = l1_base / rid
            rdir.mkdir(parents=True, exist_ok=True)
            entry = (l1_rec.get("recipes") or {}).get(rid) or {}
            fname = (entry.get("figures") or [f"{rid}.png"])[0]
            w = 480 if idx % 2 == 0 else 320
            h = 260 if idx % 3 != 0 else 420
            (rdir / fname).write_bytes(make_valid_png(w, h, rgb=(42 + idx, 50 + idx, 115)))
            write_json(rdir / "result.json", {
                "recipe": rid,
                "panel": r.get("panel", ""),
                "pack_hash": pk.content_hash(),
                "pass": True,
                "status": "ok",
                "where": entry.get("where", "hpc"),
                "seconds": entry.get("seconds"),
                "checks": entry.get("checks", []),
                "figures": [fname],
            })
        return reg, pk

    def _create_mini_pack(self, reg_root: Path, doi: str, *, paper_license: str = "CC-BY-4.0") -> tuple[Registry, Pack]:
        (reg_root / "papers").mkdir(parents=True, exist_ok=True)
        if not (reg_root / "runpapers.toml").is_file():
            (reg_root / "runpapers.toml").write_text('name = "test"\n', encoding="utf-8")
        if not (reg_root / "vocab").is_dir():
            shutil.copytree(ROOT / "vocab", reg_root / "vocab")
        if not (reg_root / "brand").is_dir():
            shutil.copytree(ROOT / "brand", reg_root / "brand")
        os.environ["RUNPAPERS_HOME"] = str(reg_root)
        reg = Registry(reg_root)
        d = reg.pack_dir(doi)
        (d / "recipes").mkdir(parents=True, exist_ok=True)
        (d / "evals").mkdir(exist_ok=True)
        csv_bytes = b"donor,val\nd1,10\nd2,20\n"
        (d / "pack.toml").write_text(textwrap.dedent(f"""\
            spec = "runpapers/0.2"
            [paper]
            doi = "{doi}"
            pmid = "41234567"
            pmcid = "PMC9876543"
            title = "Single-cell atlas test paper for deterministic PDF generation"
            first_author = "Ada Lovelace"
            senior_author = "Alan Turing"
            journal = "Cell"
            year = 2026
            license = "{paper_license}"
            [pack]
            version = "0.1.0"
            summary = "Test pack."
            license = "CC-BY-4.0"
            maintainers = [{{ name = "RunPapers" }}]
            [[data]]
            id = "counts"
            url = "https://example.org/counts.csv"
            size = {len(csv_bytes)}
            md5 = "{hashlib.md5(csv_bytes).hexdigest()}"
            source = "Zenodo v1"
            license = "CC0-1.0"
            [[recipes]]
            id = "fig1a"
            title = "Donor count summary"
            panel = "Figure 1A"
            script = "recipes/fig1a.py"
            data = ["counts"]
            needs = {{ memory_gb = 2, gpu = false, minutes = 1 }}
            [[recipes]]
            id = "fig1bc"
            title = "Combined regional breakdown"
            panel = "Figure 1B-C"
            script = "recipes/fig1bc.py"
            data = ["counts"]
            needs = {{ memory_gb = 2, gpu = false, minutes = 1 }}
        """), encoding="utf-8")
        (d / "targets.toml").write_text(textwrap.dedent("""\
            [[target]]
            recipe = "fig1a"
            metric = "total"
            expected = 30
            tolerance = { exact = true }
            source = "Fig 1A"
            [[target]]
            recipe = "fig1bc"
            metric = "mean_val"
            expected = 15.0
            tolerance = { abs = 0.1 }
            source = "Fig 1B"
            [[target]]
            recipe = "fig1bc"
            metric = "alt_reported"
            expected = 18.0
            tolerance = { abs = 0.1 }
            source = "Table S1"
            kind = "discrepancy"
            required = false
            note = "Table S1 includes two excluded pilot samples"
        """), encoding="utf-8")
        (d / "SKILL.md").write_text(textwrap.dedent(f"""\
            ---
            name: {ids.skill_name(doi)}
            description: Test skill
            ---
            # Test
            ## What this paper did and found
            Summary.
            ## Data
            counts.csv.
            ## Recipes
            fig1a and fig1bc.
            ## Guardrails
            Donors are replicates.
            ## Answering new questions
            Group by donor.
        """), encoding="utf-8")
        (d / "evals" / "questions.toml").write_text(
            "".join(
                f'[[question]]\nid = "q{i}"\nask = "Question {i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "p.{i}"\n'
                for i in range(1, 4)
            ),
            encoding="utf-8",
        )
        png_hex_1 = make_valid_png(300, 180, (55, 65, 130)).hex()
        png_hex_2 = make_valid_png(320, 180, (70, 80, 145)).hex()
        (d / "recipes" / "fig1a.py").write_text(textwrap.dedent(f"""\
            import json, os
            from pathlib import Path
            out = Path(os.environ["RP_OUT_DIR"])
            (out / "metrics.json").write_text(json.dumps({{"total": 30}}))
            (out / "fig1a.png").write_bytes(bytes.fromhex("{png_hex_1}"))
        """), encoding="utf-8")
        (d / "recipes" / "fig1bc.py").write_text(textwrap.dedent(f"""\
            import json, os
            from pathlib import Path
            out = Path(os.environ["RP_OUT_DIR"])
            (out / "metrics.json").write_text(json.dumps({{"mean_val": 15.0, "alt_reported": 15.0}}))
            (out / "fig1bc.png").write_bytes(bytes.fromhex("{png_hex_2}"))
        """), encoding="utf-8")
        (d / "tags.toml").write_text(
            'species = ["Human"]\ntissue_cell = ["Putamen"]\ndata_type = ["Single-nucleus multiome"]\n'
            'disease = ["None (healthy donors)"]\ncollection = ["BICAN basal ganglia 2026"]\n',
            encoding="utf-8",
        )
        cdir = data.data_dir(doi)
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "counts.csv").write_bytes(csv_bytes)

        pk = reg.pack(doi)
        l1_dir = ops.l1_out(reg, pk)
        rec_l1 = verify.run_l1(pk, ci=False, quiet=True, keep_out=l1_dir)
        self.assertTrue(rec_l1["pass"], rec_l1)
        verify.record_review(pk, "pass", "reviewer")
        verify.record_signoff(pk, "approve", "RunPapers")
        h = pk.content_hash()
        write_json(d / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "pack_hash": h, "at": "2026-11-28T10:00:00Z"},
                {"agent": "agy", "family": "google", "pass": True, "pack_hash": h, "at": "2026-11-28T10:05:00Z"},
            ]
        })
        return reg, reg.pack(doi)

    def test_core_modules_remain_stdlib_only_under_python_no_site(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
                "import runpapers.registry, runpapers.figures, runpapers.spec, runpapers.release, runpapers.site, "
                "runpapers.catalog, runpapers.mcp_server, runpapers.cli; "
                "print('STDLIB_OK')",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "STDLIB_OK")

    def test_figures_toml_outside_content_hash_and_lint_rules(self):
        reg, pk_before = self._setup_registry_with_cell_pack()
        hash_before = pk_before.content_hash()
        files_before = pk_before.files()
        self.assertNotIn("figures.toml", files_before)

        fg_path = pk_before.dir / "figures.toml"
        fg_path.write_text(SAMPLE_CELL_FIGURES_TOML, encoding="utf-8")
        pk_with = reg.pack(CELL_DOI)
        self.assertEqual(pk_with.content_hash(), hash_before)
        self.assertEqual(pk_with.files(), files_before)
        self.assertEqual(spec.lint(pk_with, expected_dir=pk_with.dir), [])

        # Manifest counts all 34 lettered panels reproduced + 6 whole un-reproduced panels = 40 main-figure panels
        manifest = figures.build_manifest(reg, pk_with)
        self.assertEqual(manifest["reproduced_panels_count"], 34)
        self.assertEqual(manifest["total_main_panels_count"], 40)
        self.assertEqual(manifest["panels_headline"], "34 of 40 main-figure panels reproduced")

        # Invalid cases caught by `rp lint`
        bad_cases = [
            # 1. Non-existent Figure 8
            ('[[not_reproduced]]\npanels = "8A"\nreason = "Schematic"\n', "figures.unknown_figure"),
            # 2. Non-existent Figure 99 in [titles]
            ('[titles]\n"99" = "Ghost figure"\n', "figures.unknown_figure"),
            # 3. Missing / empty reason
            ('[[not_reproduced]]\npanels = "4A"\nreason = "   "\n', "figures.reason"),
            # 4. Unqualified whole panel overlapping single-panel recipe fig2a
            ('[[not_reproduced]]\npanels = "2A"\nreason = "Schematic"\n', "figures.overlap"),
            # 5. Unqualified whole panel overlapping multi-letter recipe fig2de (Figure 2D-E)
            ('[[not_reproduced]]\npanels = "Figure 2D"\nreason = "Schematic"\n', "figures.overlap"),
            # 6. Duplicate unqualified panel
            ('[[not_reproduced]]\npanels = "4A"\nreason = "Schematic"\n[[not_reproduced]]\npanels = "4A"\nreason = "Again"\n', "figures.duplicate"),
            # 7. Published figure declared on CC-BY-NC-ND-4.0 paper
            ('[[figure]]\nnumber = 1\npublished = "fig1.png"\n', "figures.license"),
            # 8. Malformed TOML
            ('[[not_reproduced]\npanels = "4A"\n', "figures.format"),
        ]
        for bad_toml, expected_code in bad_cases:
            with self.subTest(expected_code=expected_code, snippet=bad_toml[:32]):
                fg_path.write_text(bad_toml, encoding="utf-8")
                pk_bad = Pack(pk_before.dir)
                self.assertEqual(pk_bad.content_hash(), hash_before)
                findings = spec.lint(pk_bad, expected_dir=pk_bad.dir)
                codes = [c for s, c, _ in findings if s == "error"]
                self.assertIn(expected_code, codes, findings)

    def test_check_1_and_3_cell_pack_pages_panel_order_links_and_deterministic_sha256(self):
        reg, pk = self._setup_registry_with_cell_pack()
        (pk.dir / "figures.toml").write_text(SAMPLE_CELL_FIGURES_TOML, encoding="utf-8")
        pk = reg.pack(CELL_DOI)

        out_1 = self.tmp / "out1.pdf"
        out_2 = self.tmp / "out2.pdf"
        fcache = self.tmp / "isolated-font-cache"
        os.environ["RUNPAPERS_FONT_CACHE"] = str(fcache)
        try:
            shutil.rmtree(fcache, ignore_errors=True)
            buf_cli = io.StringIO()
            with contextlib.redirect_stdout(buf_cli):
                cli.main(["figures", CELL_DOI, "--out", str(out_1), "--json"])
            res_1 = json.loads(buf_cli.getvalue())

            # Wipe the static-font cache AND advance the wall-clock Unix second to verify true cold-cache TTF determinism
            shutil.rmtree(fcache, ignore_errors=True)
            time.sleep(1.2)
            res_2 = figures.build_pdf(reg, pk, out=out_2)
        finally:
            os.environ.pop("RUNPAPERS_FONT_CACHE", None)

        # Check 3: Building twice on cold font caches at different wall-clock seconds gives the exact same SHA-256
        self.assertEqual(res_1["sha256"], res_2["sha256"])
        self.assertEqual(sha256_file(out_1), sha256_file(out_2))
        self.assertEqual(out_1.read_bytes(), out_2.read_bytes())

        # Check 1: Pages = Cover + Figures 1..7 + Closing = 9 pages, printable on both A4 and US Letter
        info = inspect_pdf(out_1)
        self.assertEqual(info["num_pages"], 9)
        for p in info["pages"]:
            self.assertLessEqual(p["width"], 595.30)   # fits A4 width (595.28) and Letter width (612)
            self.assertLessEqual(p["height"], 792.05)  # fits Letter height (792) and A4 height (841.89)

        # Page 1: Cover content & clickable links
        cover_txt = info["pages"][0]["text"]
        self.assertIn(pk.title[:40], cover_txt)
        self.assertIn("34 of 40 main-figure panels reproduced", cover_txt)
        self.assertIn(pk.content_hash()[:12], cover_txt)
        self.assertIn("v0.1.0", cover_txt)
        self.assertIn(f"https://doi.org/{CELL_DOI}", info["pages"][0]["uris"])
        self.assertIn("https://pubmed.ncbi.nlm.nih.gov/43020019/", info["pages"][0]["uris"])
        for n in range(1, 8):
            self.assertIn(f"Figure {n}", cover_txt)

        # Pages 2..8: Figure 1..7 — each recipe appears exactly once, on its figure's page, with its letter
        expected_by_fig = {}
        for idx, r in enumerate(pk.recipes):
            pi = figures.parse_recipe_panel(r["panel"], fallback_id=r["id"], index=idx)
            expected_by_fig.setdefault(pi["figure"], []).append((pi["label"], r["title"][:28]))

        for fig_num in range(1, 8):
            page = info["pages"][fig_num]
            ptxt = page["text"]
            self.assertIn(f"Figure {fig_num}", ptxt)
            self.assertIn(f"Compare with Figure {fig_num} in the paper", ptxt)
            self.assertIn(f"https://pmc.ncbi.nlm.nih.gov/articles/PMC13786409/#fig{fig_num}", page["uris"])
            for letter, title_prefix in expected_by_fig[fig_num]:
                self.assertIn(letter, ptxt)
                self.assertIn(title_prefix, ptxt)
                # Ensure this recipe title does NOT appear on any other figure page
                for other_fig in range(1, 8):
                    if other_fig != fig_num:
                        self.assertNotIn(title_prefix, info["pages"][other_fig]["text"])

        # Page 9: Closing page (copy-prompt, uvx command, citations, data terms including >10 unique sources)
        closing_txt = info["pages"][8]["text"]
        self.assertIn(f"Use RunPapers to work with the data of DOI {CELL_DOI}", closing_txt)
        self.assertIn(f"uvx runpapers get {CELL_DOI}", closing_txt)
        self.assertIn("CC-BY-NC-ND-4.0", closing_txt)
        self.assertGreaterEqual(closing_txt.count("• "), 11)

        # Verify `_trim_clause` never leaves dangling unclosed parentheses inside discrepancy notes
        trimmed_note = figures._trim_clause(
            "Per-dorsal-Group method-of-moments binomial/Poisson shot-noise correction (q = 0.07, raw mean >= 0.07, |r| > 0.1)",
            limit=82,
        )
        self.assertEqual(trimmed_note.count("("), trimmed_note.count(")"), trimmed_note)

    def test_vector_pdf_and_svg_panels_embedded_as_vectors(self):
        reg, pk = self._create_mini_pack(self.tmp / "vec-reg", "10.9999/vec.2026.01")
        l1_dir = ops.l1_out(reg, pk)

        # Save a vector PDF for fig1a (containing selectable vector text) and a vector SVG for fig1bc
        vec_pdf = l1_dir / "fig1a" / "fig1a.pdf"
        gen_vec = textwrap.dedent("""\
            import sys
            from reportlab.pdfgen import canvas
            c = canvas.Canvas(sys.argv[1], pagesize=(240, 140), invariant=1)
            c.rect(10, 10, 220, 120)
            c.drawString(24, 70, "VECTOR_PANEL_SELECTABLE_MARKER_99")
            c.showPage()
            c.save()
        """)
        subprocess.run(
            ["uv", "run", "--quiet", "--offline", "--with", "reportlab", "python3", "-c", gen_vec, str(vec_pdf)],
            check=True,
        )
        svg_path = l1_dir / "fig1bc" / "fig1bc.svg"
        svg_path.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="160">'
            '<rect x="5" y="5" width="290" height="150" fill="#F7F7FB" stroke="#2A2C6B"/>'
            '<text x="20" y="80" font-size="14">SVG_VECTOR_MARKER</text>'
            '</svg>\n',
            encoding="utf-8",
        )

        out_pdf = self.tmp / "vec-out.pdf"
        figures.build_pdf(reg, pk, out=out_pdf)
        info = inspect_pdf(out_pdf)
        fig1_page = info["pages"][1]
        # Vector PDF panel text is selectable (not rasterized), and raster image count on Figure 1 page is 0!
        self.assertIn("VECTOR_PANEL_SELECTABLE_MARKER_99", fig1_page["text"])
        self.assertEqual(fig1_page["images"], 0)

    def test_check_4_licenses_review_pdf_refs_isolation_and_prepublish_scan(self):
        # 1. Non-open license (`CC-BY-NC-ND-4.0`): never embeds published figures even if files exist in both refs/ and build/published/
        reg_nd, pk_nd = self._create_mini_pack(self.tmp / "nd-reg", "10.9999/nd.2026.01", paper_license="CC-BY-NC-ND-4.0")
        refs_nd = reg_nd.root / "refs" / pk_nd.slug
        refs_nd.mkdir(parents=True)
        ref_crop_bytes = make_valid_png(260, 180, (190, 40, 80))
        (refs_nd / "fig1a-published.png").write_bytes(ref_crop_bytes)
        (refs_nd / "fig1bc-published.png").write_bytes(make_valid_png(260, 180, (180, 50, 90)))
        pub_nd = reg_nd.root / "build" / "published" / pk_nd.slug
        pub_nd.mkdir(parents=True)
        (pub_nd / "fig1.png").write_bytes(make_valid_png(500, 600, (100, 100, 100)))

        pub_pdf_nd = self.tmp / "nd-public.pdf"
        figures.build_pdf(reg_nd, pk_nd, out=pub_pdf_nd)
        info_nd = inspect_pdf(pub_pdf_nd)
        self.assertEqual(info_nd["num_pages"], 3)  # Cover + Figure 1 + Closing (no published page!)
        self.assertNotIn("published in the paper", info_nd["pages"][1]["text"])
        self.assertIn("https://pmc.ncbi.nlm.nih.gov/articles/PMC9876543/#fig1", info_nd["pages"][1]["uris"])

        # `--review` writes `build/gallery/<slug>/review.pdf` with side-by-side `refs/` crops beside reproductions
        buf_rev = io.StringIO()
        with contextlib.redirect_stdout(buf_rev):
            cli.main(["figures", pk_nd.doi, "--review", "--json"])
        rev_res = json.loads(buf_rev.getvalue())
        rev_path = Path(rev_res["path"])
        self.assertEqual(rev_path, reg_nd.root / "build" / "gallery" / pk_nd.slug / "review.pdf")
        info_rev = inspect_pdf(rev_path)
        self.assertEqual(info_rev["num_pages"], 2)
        self.assertIn("PRIVATE SIGN-OFF REVIEW COPY", info_rev["pages"][0]["text"])
        self.assertIn("Published (refs/)", info_rev["pages"][1]["text"])
        self.assertIn("Reproduced (build/l1/)", info_rev["pages"][1]["text"])
        self.assertEqual(info_rev["pages"][1]["images"], 4)  # 2 published crops + 2 reproduced panels

        # 2. Open license (`CC-BY-4.0`): NEVER reads `refs/`, and DOES include published figure page from `build/published/`
        reg_cc, pk_cc = self._create_mini_pack(self.tmp / "cc-reg", "10.9999/ccby.2026.01", paper_license="CC-BY-4.0")
        refs_cc = reg_cc.root / "refs" / pk_cc.slug
        refs_cc.mkdir(parents=True)
        (refs_cc / "fig1a-published.png").write_bytes(ref_crop_bytes)

        # With only `refs/` populated, public PDF still has 3 pages (never takes images from `refs/`)
        cc_no_pub = self.tmp / "cc-only-refs.pdf"
        figures.build_pdf(reg_cc, pk_cc, out=cc_no_pub)
        self.assertEqual(inspect_pdf(cc_no_pub)["num_pages"], 3)
        with self.assertRaises(SystemExit):
            figures.build_pdf(reg_cc, pk_cc, out=self.tmp / "forbid.pdf", published_dir=refs_cc)

        # With open published figure in `build/published/<slug>/fig1.png`, public PDF has 4 pages (Cover + Published Fig 1 + Reproduced Fig 1 + Closing)
        pub_cc = reg_cc.root / "build" / "published" / pk_cc.slug
        pub_cc.mkdir(parents=True)
        (pub_cc / "fig1.png").write_bytes(make_valid_png(480, 620, (80, 90, 140)))
        cc_with_pub = self.tmp / "cc-with-pub.pdf"
        figures.build_pdf(reg_cc, pk_cc, out=cc_with_pub)
        info_cc = inspect_pdf(cc_with_pub)
        self.assertEqual(info_cc["num_pages"], 4)
        self.assertIn("Figure 1 (published in the paper)", info_cc["pages"][1]["text"])
        self.assertEqual(info_cc["pages"][1]["images"], 1)
        self.assertIn("Figure 1", info_cc["pages"][2]["text"])

        # Adversarial confinement checks: unlinted `figures.toml` cannot escape `build/published/<slug>/` via absolute path, `..`, or symlink
        outside_secret = self.tmp / "outside_secret.png"
        outside_secret.write_bytes(make_valid_png(400, 300, (220, 20, 20)))
        fg_cc = pk_cc.dir / "figures.toml"
        for bad_pub in (str(outside_secret), "../../../outside_secret.png", f"../{pk_cc.slug}/fig1.png"):
            fg_cc.write_text(f'[[figure]]\nnumber = 1\npublished = "{bad_pub}"\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                figures.build_pdf(reg_cc, Pack(pk_cc.dir), out=self.tmp / "escape.pdf")
        fg_cc.unlink(missing_ok=True)

        # Symlink inside `build/published/<slug>/` is rejected both with and without `figures.toml`
        (pub_cc / "fig1.png").unlink()
        (pub_cc / "fig1.png").symlink_to(outside_secret)
        with self.assertRaises(SystemExit):
            figures.build_pdf(reg_cc, Pack(pk_cc.dir), out=self.tmp / "sym1.pdf")
        fg_cc.write_text('[[figure]]\nnumber = 1\npublished = "fig1.png"\n', encoding="utf-8")
        with self.assertRaises(SystemExit):
            figures.build_pdf(reg_cc, Pack(pk_cc.dir), out=self.tmp / "sym2.pdf")
        fg_cc.unlink(missing_ok=True)
        (pub_cc / "fig1.png").unlink()

        # Symlink inside `build/l1/<slug>/<rid>/` is rejected by `verify_l1_outputs` and `build_pdf`
        l1_f1a = ops.l1_out(reg_cc, pk_cc) / "fig1a" / "fig1a.png"
        saved_f1a = l1_f1a.read_bytes()
        l1_f1a.unlink()
        l1_f1a.symlink_to(outside_secret)
        self.assertFalse(figures.verify_l1_outputs(reg_cc, pk_cc)[0])
        with self.assertRaises(SystemExit):
            figures.build_pdf(reg_cc, pk_cc, out=self.tmp / "sym-l1.pdf")
        l1_f1a.unlink()
        l1_f1a.write_bytes(saved_f1a)

        # 3. `prepublish_scan` blocks `refs/` images and `review.pdf` from git, `build/release/`, and `build/site/`
        subprocess.run(["git", "init", "-q", "-b", "main", str(reg_nd.root)], check=True)
        subprocess.run(["git", "-C", str(reg_nd.root), "config", "user.name", "RunPapers"], check=True)
        subprocess.run(["git", "-C", str(reg_nd.root), "config", "user.email", "noreply@runpapers.com"], check=True)
        (reg_nd.root / ".gitignore").write_text("build/\nrefs/\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(reg_nd.root), "add", ".gitignore", "runpapers.toml", "papers"], check=True)
        subprocess.run(["git", "-C", str(reg_nd.root), "commit", "-q", "-m", "Initial clean tree"], check=True)

        # Clean when `refs/` and `build/gallery/<slug>/review.pdf` stay private
        os.environ["CI"] = "1"
        try:
            self.assertEqual(release.prepublish_scan(reg_nd), [])

            # Leak A: `review.pdf` copied into `build/release/` (even under a renamed filename!)
            rel_leak = reg_nd.root / "build" / "release" / pk_nd.slug / "0.1.0" / "renamed-figures.pdf"
            rel_leak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(rev_path, rel_leak)
            scan_a = release.prepublish_scan(reg_nd)
            self.assertTrue(any(sev == "error" and "renamed-figures.pdf" in where for sev, where, _ in scan_a), scan_a)
            rel_leak.unlink()

            # Leak B: `refs/` image copied into `build/site/`
            site_leak = reg_nd.root / "build" / "site" / "assets" / "leaked.png"
            site_leak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(refs_nd / "fig1a-published.png", site_leak)
            scan_b = release.prepublish_scan(reg_nd)
            self.assertTrue(any(sev == "error" and "leaked.png" in where for sev, where, _ in scan_b), scan_b)
            site_leak.unlink()

            # Leak C: `refs/` image placed inside a release `.zip`
            zip_leak = reg_nd.root / "build" / "release" / pk_nd.slug / "0.1.0" / "test.zip"
            with zipfile.ZipFile(zip_leak, "w") as zf:
                zf.write(refs_nd / "fig1a-published.png", "pkg/extra/crop.png")
            scan_c = release.prepublish_scan(reg_nd)
            self.assertTrue(any(sev == "error" and "test.zip" in where for sev, where, _ in scan_c), scan_c)
            zip_leak.unlink()

            # Leak D: renamed `review.pdf` inside a release `.zip` AFTER `build/gallery/*/review.pdf` was deleted
            rev_bytes = rev_path.read_bytes()
            rev_path.unlink()
            with zipfile.ZipFile(zip_leak, "w") as zf:
                zf.writestr("pkg/extra/innocent.pdf", rev_bytes)
            scan_d = release.prepublish_scan(reg_nd)
            self.assertTrue(any(sev == "error" and "innocent.pdf" in where for sev, where, _ in scan_d), scan_d)
            zip_leak.unlink()
        finally:
            os.environ.pop("CI", None)

    def test_check_5_release_check_stale_l1_and_release_build_records_figures_pdf(self):
        reg, pk = self._create_mini_pack(self.tmp / "rel-reg", "10.9999/rel.2026.01", paper_license="CC-BY-NC-ND-4.0")

        # Ready initially
        r_ok = release.readiness(reg, pk)
        self.assertTrue(r_ok["ready"], r_ok)
        self.assertTrue(r_ok["checks"]["reproduced figure outputs in build/l1 on this content"])

        # Stale `result.json` in `build/l1/<slug>/fig1a/result.json` makes `rp release check` fail
        rjson = ops.l1_out(reg, pk) / "fig1a" / "result.json"
        saved_rjson = rjson.read_text(encoding="utf-8")
        stale_obj = json.loads(saved_rjson)
        stale_obj["pack_hash"] = "0" * 64
        rjson.write_text(json.dumps(stale_obj), encoding="utf-8")
        r_stale = release.readiness(reg, pk)
        self.assertFalse(r_stale["ready"])
        self.assertFalse(r_stale["checks"]["reproduced figure outputs in build/l1 on this content"])
        with self.assertRaises(SystemExit):
            release.build(reg, pk)
        rjson.write_text(saved_rjson, encoding="utf-8")

        # Missing PNG in `build/l1/<slug>/fig1a/` also makes `rp release check` and `rp release build` fail
        png_file = ops.l1_out(reg, pk) / "fig1a" / "fig1a.png"
        saved_png = png_file.read_bytes()
        png_file.unlink()
        self.assertFalse(release.readiness(reg, pk)["ready"])
        with self.assertRaises(SystemExit):
            release.build(reg, pk, force=True)
        png_file.write_bytes(saved_png)

        # Clean `rp release build` writes `...-v0.1.0-figures.pdf` next to `.zip` (and inside it, next to README.md) and records SHA-256
        entry = release.build(reg, pk)
        rdir = release.release_dir(reg, pk, "0.1.0")
        expected_pdf_name = f"runpapers-{pk.slug}-v0.1.0-figures.pdf"
        pdf_on_disk = rdir / expected_pdf_name
        zip_on_disk = rdir / entry["zip"]
        self.assertTrue(pdf_on_disk.is_file())
        self.assertTrue(zip_on_disk.is_file())
        self.assertEqual(entry["figures_pdf"], expected_pdf_name)
        self.assertEqual(entry["figures_pdf_sha256"], sha256_file(pdf_on_disk))
        self.assertEqual(entry["figures_pdf_pages"], 3)
        self.assertEqual(entry["figures_pdf_bytes"], pdf_on_disk.stat().st_size)

        with zipfile.ZipFile(zip_on_disk, "r") as zf:
            # The PI (2026-11-30): the same PDF also sits in the zip's folder, next to README.md
            pdfs = [n for n in zf.namelist() if n.endswith(".pdf")]
            self.assertEqual(pdfs, [f"{Path(entry['zip']).stem}/{entry['figures_pdf']}"], zf.namelist())
            self.assertEqual(hashlib.sha256(zf.read(pdfs[0])).hexdigest(), entry["figures_pdf_sha256"])

        rel_ledger = verify.record(pk, "release")
        self.assertEqual(rel_ledger["releases"][-1]["figures_pdf"], expected_pdf_name)
        self.assertEqual(rel_ledger["releases"][-1]["figures_pdf_sha256"], sha256_file(pdf_on_disk))

    def test_check_2_primate_atlas_panel_inventory_completeness(self):
        reg, pk = self._setup_registry_with_cell_pack()
        live_fg = ROOT / "papers" / CELL_SLUG / "figures.toml"
        candidates = [("sample", SAMPLE_CELL_FIGURES_TOML)]
        if live_fg.is_file():
            candidates.insert(0, ("live", live_fg.read_text(encoding="utf-8")))

        for label, fg_toml in candidates:
            with self.subTest(source=label):
                (pk.dir / "figures.toml").write_text(fg_toml, encoding="utf-8")
                pk_cur = reg.pack(CELL_DOI)
                self.assertEqual(spec.lint(pk_cur, expected_dir=pk_cur.dir), [])

                reproduced_by_fig: dict[int, set[str]] = {}
                for idx, r in enumerate(pk_cur.recipes):
                    pi = figures.parse_recipe_panel(r["panel"], fallback_id=r["id"], index=idx)
                    reproduced_by_fig.setdefault(pi["figure"], set()).update(pi["letters"])

                fg = figures.parse_figures_toml(pk_cur)
                whole_unreproduced_by_fig: dict[int, set[str]] = fg["whole_not_reproduced_by_fig"]
                all_nr_panels = []
                for entries in fg["not_reproduced_by_fig"].values():
                    for nr in entries:
                        self.assertTrue(nr["reason"].strip())
                        all_nr_panels.append(nr["panels"].lower())

                # Figures 1..7: every contiguous letter A..max_letter is accounted for by either a recipe or figures.toml
                self.assertEqual(sorted(reproduced_by_fig), [1, 2, 3, 4, 5, 6, 7])
                for fig_num in range(1, 8):
                    rep_set = reproduced_by_fig.get(fig_num, set())
                    nr_set = whole_unreproduced_by_fig.get(fig_num, set())
                    self.assertEqual(rep_set & nr_set, set(), f"Figure {fig_num} overlap")
                    combined = rep_set | nr_set
                    max_ord = max(ord(ch) for ch in combined)
                    expected_letters = {chr(code) for code in range(ord("A"), max_ord + 1)}
                    self.assertEqual(combined, expected_letters, f"Figure {fig_num} missing letters")

                # Verify whole un-reproduced panels (4A, 4B, 4C, 5A, 6E, 7A) and partial sub-panels (1A, 1E, 6D, 6F)
                self.assertEqual(whole_unreproduced_by_fig.get(4), {"A", "B", "C"})
                self.assertEqual(whole_unreproduced_by_fig.get(5), {"A"})
                self.assertEqual(whole_unreproduced_by_fig.get(6), {"E"})
                self.assertEqual(whole_unreproduced_by_fig.get(7), {"A"})
                joined_nr = " | ".join(all_nr_panels)
                for partial_tok in ("1a", "1e", "6d", "6f"):
                    self.assertIn(partial_tok, joined_nr)

    def test_check_6_zenodo_preview_stale_draft_recovery_and_hand_published(self):
        # 1. Verify live primate pack release record dropped legacy draft 24521555 while keeping hash & all 4 badges intact
        live_reg = Registry(ROOT)
        live_pk = live_reg.pack(CELL_DOI)
        self.assertEqual(
            live_pk.content_hash(),
            "52bc4a92d1e48a2ff0e7a9c4e29c96744a9adae3211dbbf2df61162a848e9ec1",
        )
        live_st = verify.status(live_pk)
        for b_key in ("runs", "checked", "reproduces", "agent-tested"):
            self.assertEqual(live_st["badges"][b_key], "pass")
        live_rel = verify.record(live_pk, "release") or {}
        # the old account's draft is gone; a new draft from the PI's own account may be recorded (DECISIONS 27)
        self.assertNotIn("24521555", json.dumps(live_rel))

        # 2. Build a verified pack release and test stale recorded draft (HTTP 404 & HTTP 403), preview upload, and hand-publish
        reg, pk = self._create_mini_pack(self.tmp / "zen-reg", "10.9999/zen.2026.01", paper_license="CC-BY-NC-ND-4.0")
        entry = release.build(reg, pk)
        pdf_name = entry["figures_pdf"]
        zip_name = entry["zip"]

        cfg_dir = self.tmp / "zen-cfg"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "zenodo_token").write_text("zen-test-token\n", encoding="utf-8")

        # 2a. Stale draft from another account returning HTTP 404 (via HTTPError) drops draft cleanly with exact 1-sentence message
        for status_code, via_system_exit in ((404, False), (403, True)):
            rel_seed = verify.record(pk, "release")
            rel_seed["zenodo"] = {"zenodo": {"draft_id": 24521555, "reserved_doi": "10.5281/zenodo.24521555"}}
            rel_seed["releases"][-1]["published"] = {
                "zenodo-draft": {"draft_id": 24521555, "reserved_doi": "10.5281/zenodo.24521555", "draft": True},
                "huggingface-preview": {"repo": f"RunPapers/{pk.slug}", "private": True},
            }
            write_json(pk.dir / "verify" / "release.json", rel_seed)

            def stale_http(method, url, tok, data=None, ctype="application/json", raw=None):
                if via_system_exit:
                    raise SystemExit(f"GET {url}: HTTP {status_code} b'{{\"message\":\"Permission denied\"}}'")
                err = urllib.error.HTTPError(url, status_code, "Not Found", {}, io.BytesIO(b""))
                err.close()
                raise err

            with mock.patch.object(release, "CONFIG", cfg_dir):
                with self.assertRaises(SystemExit) as ctx:
                    release.publish_zenodo(reg, pk, publish=False, http_fn=stale_http)
            self.assertEqual(
                str(ctx.exception),
                "the recorded Zenodo draft 24521555 is not in this account; it was dropped, run again",
            )
            after_drop = verify.record(pk, "release")
            self.assertNotIn("zenodo", after_drop)
            self.assertNotIn("zenodo-draft", after_drop["releases"][-1]["published"])
            self.assertIn("huggingface-preview", after_drop["releases"][-1]["published"])

        # 2b. Fresh draft upload uploads BOTH files (PDF first, zip second) and sets `files.default_preview` to the PDF
        zen_calls = []

        def fresh_zenodo_http(method, url, tok, data=None, ctype="application/json", raw=None):
            self.assertEqual(tok, "zen-test-token")
            zen_calls.append((method, url, data, hashlib.sha256(raw).hexdigest() if raw is not None else None))
            if method == "POST" and url == "https://zenodo.org/api/deposit/depositions":
                return {
                    "id": 330011,
                    "files": [],
                    "links": {
                        "bucket": "https://zenodo.org/api/files/bucket-330011",
                        "html": "https://zenodo.org/deposit/330011",
                    },
                    "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.330011"}},
                }
            if method == "PUT" and url.startswith("https://zenodo.org/api/files/bucket-330011/"):
                return {"key": url.rsplit("/", 1)[-1]}
            if method == "PUT" and url == "https://zenodo.org/api/deposit/depositions/330011":
                return {
                    "id": 330011,
                    "links": {
                        "bucket": "https://zenodo.org/api/files/bucket-330011",
                        "html": "https://zenodo.org/deposit/330011",
                    },
                    "metadata": {**data["metadata"], "prereserve_doi": {"doi": "10.5281/zenodo.330011"}},
                }
            if method == "GET" and url == "https://zenodo.org/api/records/330011/draft":
                return {
                    "id": "330011",
                    "pids": {"doi": {"identifier": "10.5281/zenodo.330011"}},
                    "metadata": {"title": "Draft"},
                    "access": {"record": "public", "files": "public"},
                    "files": {"enabled": True, "default_preview": None, "entries": {}},
                }
            if method == "PUT" and url == "https://zenodo.org/api/records/330011/draft":
                return {"id": "330011", "files": data["files"]}
            raise AssertionError(f"unexpected call {method} {url}")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            draft_out = release.publish_zenodo(reg, pk, publish=False, http_fn=fresh_zenodo_http)

        self.assertTrue(draft_out["draft"])
        self.assertEqual(draft_out["draft_id"], 330011)
        self.assertEqual(draft_out["preview_file"], pdf_name)
        self.assertEqual(draft_out["files"], [pdf_name, zip_name])
        self.assertEqual(
            [(m, u) for m, u, _, _ in zen_calls],
            [
                ("POST", "https://zenodo.org/api/deposit/depositions"),
                ("PUT", f"https://zenodo.org/api/files/bucket-330011/{pdf_name}"),
                ("PUT", f"https://zenodo.org/api/files/bucket-330011/{zip_name}"),
                ("PUT", "https://zenodo.org/api/deposit/depositions/330011"),
                ("GET", "https://zenodo.org/api/records/330011/draft"),
                ("PUT", "https://zenodo.org/api/records/330011/draft"),
            ],
        )
        # Verify exact SHA-256 of uploaded bytes and `default_preview` payload
        self.assertEqual(zen_calls[1][3], entry["figures_pdf_sha256"])
        self.assertEqual(zen_calls[2][3], entry["zip_sha256"])
        draft_put_body = zen_calls[5][2]
        self.assertEqual(draft_put_body["files"]["default_preview"], pdf_name)
        self.assertEqual(draft_put_body["files"]["order"], [pdf_name, zip_name])
        self.assertIn("pids", draft_put_body)

        # 2b'. Zenodo answering the draft GET in its legacy deposit format (2026-11-30, the real BG-03 draft): writing
        # that back wiped creators, license, resource type and community. Stop before the PUT instead.
        legacy_calls = []

        def legacy_draft_http(method, url, tok, data=None, ctype="application/json", raw=None):
            legacy_calls.append((method, url))
            if method == "GET" and url == "https://zenodo.org/api/deposit/depositions/330011":
                return {"id": 330011, "submitted": False, "files": [{"id": "f1"}],
                        "links": {"bucket": "https://zenodo.org/api/files/bucket-330011", "html": "https://zenodo.org/deposit/330011"},
                        "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.330011"}}}
            if method in ("DELETE", "PUT") and "/api/records/" not in url:
                return {"id": 330011, "links": {"bucket": "https://zenodo.org/api/files/bucket-330011"},
                        "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.330011"}}}
            if method == "GET" and url == "https://zenodo.org/api/records/330011/draft":
                return {"id": 330011, "conceptrecid": "330010", "owners": [1], "submitted": False, "state": "unsubmitted",
                        "metadata": {"title": "Draft", "upload_type": "software", "access_right": "open"}}
            raise AssertionError(f"unexpected call {method} {url}")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            legacy_out = release.publish_zenodo(reg, pk, publish=False, http_fn=legacy_draft_http)
        self.assertTrue(legacy_out["draft"])
        self.assertEqual(legacy_out["draft_id"], 330011)
        self.assertEqual(legacy_out["reserved_doi"], "10.5281/zenodo.330011")
        self.assertEqual(legacy_out["url"], "https://zenodo.org/deposit/330011")
        self.assertIsNone(legacy_out["preview_file"])
        self.assertEqual(len(legacy_out.get("warnings") or []), 1)
        self.assertIn("legacy format", legacy_out["warnings"][0])
        self.assertNotIn(("PUT", "https://zenodo.org/api/records/330011/draft"), legacy_calls)

        legacy_pub_calls = []

        def legacy_publish_http(method, url, tok, data=None, ctype="application/json", raw=None):
            legacy_pub_calls.append((method, url))
            return legacy_draft_http(method, url, tok, data=data, ctype=ctype, raw=raw)

        with mock.patch.object(release, "CONFIG", cfg_dir):
            with self.assertRaises(SystemExit) as cm:
                release.publish_zenodo(reg, pk, publish=True, http_fn=legacy_publish_http)
        self.assertIn("legacy format", str(cm.exception))
        self.assertNotIn(("PUT", "https://zenodo.org/api/records/330011/draft"), legacy_pub_calls)
        self.assertNotIn(("POST", "https://zenodo.org/api/deposit/depositions/330011/actions/publish"), legacy_pub_calls)

        # The real HTTP client asks Zenodo's records API for InvenioRDM JSON, and only that API.
        seen = {}

        class _Resp:
            def __init__(self, req):
                seen[req.full_url] = req.get_header("Accept")

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b"{}"

        with mock.patch.object(release.urllib.request, "urlopen", lambda req, timeout=None: _Resp(req)):
            release._http("GET", "https://zenodo.org/api/records/330011/draft", "t")
            release._http("PUT", "https://zenodo.org/api/deposit/depositions/330011", "t", {"metadata": {}})
        self.assertEqual(seen["https://zenodo.org/api/records/330011/draft"], release.RDM_JSON)
        self.assertIsNone(seen["https://zenodo.org/api/deposit/depositions/330011"])

        # 2c. Hand-published draft on zenodo.org (`submitted: True`): `rp publish zenodo <doi>` records result without re-publishing
        hand_calls = []

        def hand_published_http(method, url, tok, data=None, ctype="application/json", raw=None):
            hand_calls.append((method, url))
            if method == "GET" and url == "https://zenodo.org/api/deposit/depositions/330011":
                return {
                    "id": 330011,
                    "submitted": True,
                    "doi": "10.5281/zenodo.330011",
                    "conceptdoi": "10.5281/zenodo.330010",
                    "links": {"record_html": "https://zenodo.org/records/330011"},
                }
            raise AssertionError(f"should not upload or publish when already submitted: {method} {url}")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            done_out = release.publish_zenodo(reg, pk, publish=True, http_fn=hand_published_http)

        self.assertEqual(hand_calls, [("GET", "https://zenodo.org/api/deposit/depositions/330011")])
        self.assertFalse(done_out["draft"])
        self.assertEqual(done_out["doi"], "10.5281/zenodo.330011")
        self.assertEqual(done_out["concept_doi"], "10.5281/zenodo.330010")
        self.assertEqual(done_out["preview_file"], pdf_name)
        self.assertNotIn("draft_id", verify.record(pk, "release")["zenodo"]["zenodo"])

    def test_hf_card_cites_the_pack_zenodo_doi_once_published(self):
        from types import SimpleNamespace
        pk = SimpleNamespace(doi="10.1016/j.cell.2026.10.012")
        self.assertEqual(release._hf_cite(pk, "0.1.0", {"published": {}}), "")   # before Zenodo: no pack DOI yet
        cite = release._hf_cite(pk, "0.1.0", {"published": {"zenodo": {"doi": "10.5281/zenodo.24697861",
                                                                         "concept_doi": "10.5281/zenodo.24697860"}}})
        self.assertIn("**Cite:**", cite)
        self.assertIn("[10.5281/zenodo.24697861](https://doi.org/10.5281/zenodo.24697861)", cite)
        self.assertIn("all versions: [10.5281/zenodo.24697860]", cite)

    def test_check_6_zenodo_draft_is_a_community_submission(self):
        # InvenioRDM ignores the legacy `communities` field (2026-11-30, the real BG-03 draft had none): the draft must
        # carry a community-submission review, or the PI's Publish on zenodo.org lands outside the community.
        calls = []

        def http(method, url, tok, data=None, ctype="application/json", raw=None):
            calls.append((method, url, data))
            if method == "GET" and url == "https://zenodo.org/api/communities/runpapers":
                return {"id": "com-uuid-1", "slug": "runpapers"}
            if method == "PUT" and url == "https://zenodo.org/api/records/42/draft/review":
                return {"receiver": data["receiver"]}
            if method == "GET" and url == "https://zenodo.org/api/communities/missing":
                return {}
            raise AssertionError(f"unexpected call {method} {url}")

        self.assertEqual(release._zenodo_attach_community(http, "https://zenodo.org", "t", 42, "runpapers"), "com-uuid-1")
        self.assertEqual(calls[-1], ("PUT", "https://zenodo.org/api/records/42/draft/review",
                                     {"receiver": {"community": "com-uuid-1"}, "type": "community-submission"}))
        with self.assertRaises(SystemExit) as cm:
            release._zenodo_attach_community(http, "https://zenodo.org", "t", 42, "missing")
        self.assertIn("pick the community", str(cm.exception))

    def test_zenodo_early_draft_id_persistence_reuse_and_submitted_recovery(self):
        reg_root = self.tmp / "zen-early-reg"
        reg_root.mkdir(parents=True, exist_ok=True)
        (reg_root / "runpapers.toml").write_text(
            'name = "test"\n[publish]\nzenodo_community = "runpapers"\n',
            encoding="utf-8",
        )
        reg, pk = self._create_mini_pack(reg_root, "10.9999/zen.early.2026.01", paper_license="CC-BY-4.0")
        entry = release.build(reg, pk)
        pdf_name = entry["figures_pdf"]
        zip_name = entry["zip"]

        cfg_dir = self.tmp / "zen-early-cfg"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "zenodo_token").write_text("zen-early-token\n", encoding="utf-8")

        # 1. Initial POST creates deposition 440001; draft_id + reserved_doi must be persisted BEFORE upload starts.
        calls_fail = []
        persisted_during_upload = {}

        def fail_on_upload_http(method, url, tok, data=None, ctype="application/json", raw=None):
            calls_fail.append((method, url))
            if method == "POST" and url == "https://zenodo.org/api/deposit/depositions":
                return {
                    "id": 440001,
                    "files": [],
                    "links": {
                        "bucket": "https://zenodo.org/api/files/bucket-440001",
                        "html": "https://zenodo.org/deposit/440001",
                    },
                    "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.440001"}},
                }
            if method == "PUT" and url.startswith("https://zenodo.org/api/files/bucket-440001/"):
                persisted_during_upload["rel"] = verify.record(pk, "release")
                raise SystemExit("simulated upload failure")
            raise AssertionError(f"unexpected call {method} {url}")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            with self.assertRaises(SystemExit) as cm:
                release.publish_zenodo(reg, pk, publish=False, http_fn=fail_on_upload_http)
        self.assertIn("simulated upload failure", str(cm.exception))
        self.assertEqual(
            persisted_during_upload["rel"]["zenodo"]["zenodo"],
            {"draft_id": 440001, "reserved_doi": "10.5281/zenodo.440001"},
        )
        self.assertEqual(
            verify.record(pk, "release")["zenodo"]["zenodo"],
            {"draft_id": 440001, "reserved_doi": "10.5281/zenodo.440001"},
        )

        # 2. Retry reuses draft_id 440001 instead of calling POST /api/deposit/depositions again.
        calls_retry = []

        def retry_reuse_http(method, url, tok, data=None, ctype="application/json", raw=None):
            calls_retry.append((method, url))
            if method == "GET" and url == "https://zenodo.org/api/deposit/depositions/440001":
                return {
                    "id": 440001,
                    "submitted": False,
                    "files": [{"id": "partial-pdf"}],
                    "links": {
                        "bucket": "https://zenodo.org/api/files/bucket-440001",
                        "html": "https://zenodo.org/deposit/440001",
                    },
                    "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.440001"}},
                }
            if method == "DELETE" and url == "https://zenodo.org/api/deposit/depositions/440001/files/partial-pdf":
                return {}
            if method == "PUT" and url.startswith("https://zenodo.org/api/files/bucket-440001/"):
                return {"key": url.rsplit("/", 1)[-1]}
            if method == "PUT" and url == "https://zenodo.org/api/deposit/depositions/440001":
                return {"id": 440001, "metadata": data["metadata"]}
            if method == "GET" and url == "https://zenodo.org/api/records/440001/draft":
                return {"id": "440001", "pids": {}, "metadata": {"title": "Draft"}, "access": {}}
            if method == "PUT" and url == "https://zenodo.org/api/records/440001/draft":
                return {"id": "440001", "files": data["files"]}
            if method == "GET" and url == "https://zenodo.org/api/communities/runpapers":
                return {"id": "com-uuid-rp", "slug": "runpapers"}
            if method == "PUT" and url == "https://zenodo.org/api/records/440001/draft/review":
                return {"receiver": data["receiver"]}
            raise AssertionError(f"unexpected call {method} {url}")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            retry_out = release.publish_zenodo(reg, pk, publish=False, http_fn=retry_reuse_http)
        self.assertNotIn(("POST", "https://zenodo.org/api/deposit/depositions"), calls_retry)
        self.assertEqual(calls_retry[0], ("GET", "https://zenodo.org/api/deposit/depositions/440001"))
        self.assertEqual(calls_retry[1], ("DELETE", "https://zenodo.org/api/deposit/depositions/440001/files/partial-pdf"))
        self.assertTrue(retry_out["draft"])
        self.assertEqual(retry_out["draft_id"], 440001)
        self.assertEqual(retry_out["reserved_doi"], "10.5281/zenodo.440001")
        self.assertEqual(retry_out["url"], "https://zenodo.org/deposit/440001")
        self.assertEqual(retry_out["preview_file"], pdf_name)
        self.assertEqual(retry_out["files"], [pdf_name, zip_name])
        self.assertEqual(retry_out["community"], "runpapers")
        self.assertNotIn("warnings", retry_out)

        # 3. Newversion -> GET latest_draft persists draft_id + reserved_doi + prior_concept_doi before DELETE/PUT,
        # and if published on zenodo.org meanwhile (`submitted: True`), retry completes via `_zenodo_done`.
        rel_pub = verify.record(pk, "release")
        rel_pub["zenodo"] = {
            "zenodo": {"deposition_id": 440001, "concept_doi": "10.5281/zenodo.440000"}
        }
        rel_pub["releases"][-1]["published"] = {
            "zenodo": {
                "deposition_id": 440001,
                "doi": "10.5281/zenodo.440001",
                "concept_doi": "10.5281/zenodo.440000",
                "draft": False,
            }
        }
        write_json(pk.dir / "verify" / "release.json", rel_pub)

        pack_toml = pk.dir / "pack.toml"
        pack_toml.write_text(
            pack_toml.read_text(encoding="utf-8").replace('version = "0.1.0"', 'version = "0.1.1"'),
            encoding="utf-8",
        )
        (pk.dir / "CHANGELOG.md").write_text(
            "# Changelog\n\n## 0.1.1 (2026-11-28)\n- Clarified donor grouping note.\n",
            encoding="utf-8",
        )
        pk_011 = reg.pack(pk.doi)
        l1_011 = verify.run_l1(pk_011, ci=False, quiet=True, keep_out=ops.l1_out(reg, pk_011))
        self.assertTrue(l1_011["pass"])
        verify.record_review(pk_011, "pass", "reviewer")
        verify.record_signoff(pk_011, "approve", "RunPapers")
        h_011 = pk_011.content_hash()
        write_json(pk_011.dir / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "pack_hash": h_011, "at": "2026-11-28T11:00:00Z"},
                {"agent": "agy", "family": "google", "pass": True, "pack_hash": h_011, "at": "2026-11-28T11:05:00Z"},
            ]
        })
        pk_011 = reg.pack(pk.doi)
        release.build(reg, pk_011)

        nv_persisted = {}

        def newversion_fail_midway_http(method, url, tok, data=None, ctype="application/json", raw=None):
            if method == "POST" and url == "https://zenodo.org/api/deposit/depositions/440001/actions/newversion":
                return {
                    "id": 440001,
                    "conceptdoi": "10.5281/zenodo.440000",
                    "links": {"latest_draft": "https://zenodo.org/api/deposit/depositions/440002"},
                }
            if method == "GET" and url == "https://zenodo.org/api/deposit/depositions/440002":
                return {
                    "id": 440002,
                    "files": [{"id": "old-file-1"}],
                    "links": {
                        "bucket": "https://zenodo.org/api/files/bucket-440002",
                        "html": "https://zenodo.org/deposit/440002",
                    },
                    "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.440002"}},
                }
            if method == "DELETE" and url == "https://zenodo.org/api/deposit/depositions/440002/files/old-file-1":
                nv_persisted["before_delete"] = verify.record(pk_011, "release")["zenodo"]["zenodo"]
                return {}
            if method == "PUT" and url.startswith("https://zenodo.org/api/files/bucket-440002/"):
                return {"key": url.rsplit("/", 1)[-1]}
            if method == "PUT" and url == "https://zenodo.org/api/deposit/depositions/440002":
                raise SystemExit("simulated metadata PUT failure")
            raise AssertionError(f"unexpected call {method} {url}")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            with self.assertRaises(SystemExit):
                release.publish_zenodo(reg, pk_011, publish=False, http_fn=newversion_fail_midway_http)

        self.assertEqual(
            nv_persisted["before_delete"],
            {
                "deposition_id": 440001,
                "concept_doi": "10.5281/zenodo.440000",
                "draft_id": 440002,
                "reserved_doi": "10.5281/zenodo.440002",
            },
        )

        # User publishes 440002 on zenodo.org meanwhile (`submitted: True`); retry completes via `_zenodo_done`.
        submitted_calls = []

        def submitted_meanwhile_http(method, url, tok, data=None, ctype="application/json", raw=None):
            submitted_calls.append((method, url))
            if method == "GET" and url == "https://zenodo.org/api/deposit/depositions/440002":
                return {
                    "id": 440002,
                    "submitted": True,
                    "doi": "10.5281/zenodo.440002",
                    "links": {"record_html": "https://zenodo.org/records/440002"},
                }
            raise AssertionError(f"unexpected call when draft already submitted: {method} {url}")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            done_011 = release.publish_zenodo(reg, pk_011, publish=False, http_fn=submitted_meanwhile_http)

        self.assertEqual(submitted_calls, [("GET", "https://zenodo.org/api/deposit/depositions/440002")])
        self.assertFalse(done_011["draft"])
        self.assertEqual(done_011["deposition_id"], 440002)
        self.assertEqual(done_011["doi"], "10.5281/zenodo.440002")
        self.assertEqual(done_011["concept_doi"], "10.5281/zenodo.440000")
        self.assertEqual(
            verify.record(pk_011, "release")["zenodo"]["zenodo"],
            {"deposition_id": 440002, "concept_doi": "10.5281/zenodo.440000"},
        )

    def test_zenodo_http_bounded_retries_and_token_redaction(self):
        class _JsonResp:
            def __init__(self, payload: bytes):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return self._payload

        def _http_err(url: str, code: int, body: bytes = b"upstream error"):
            return urllib.error.HTTPError(url, code, f"HTTP {code}", {}, io.BytesIO(body))

        # 1. Transient HTTP 500 -> 502 -> 200 on GET /api/records/{id}/draft succeeds with [1, 3] backoff.
        sleeps = []
        get_attempts = []
        seq_get = [
            _http_err("https://zenodo.org/api/records/24728515/draft", 500, b'{"status":500}'),
            _http_err("https://zenodo.org/api/records/24728515/draft", 502, b"Bad Gateway"),
            _JsonResp(b'{"id":"24728515","metadata":{"title":"Recovered"}}'),
        ]

        def urlopen_get(req, timeout=None):
            get_attempts.append((req.get_method(), req.full_url, req.get_header("Accept")))
            nxt = seq_get.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with mock.patch.object(release.urllib.request, "urlopen", urlopen_get):
            res = release._http(
                "GET",
                "https://zenodo.org/api/records/24728515/draft",
                "zen-secret-token-alpha",
                sleep_fn=sleeps.append,
            )
        self.assertEqual(res["id"], "24728515")
        self.assertEqual(sleeps, [1, 3])
        self.assertEqual(len(get_attempts), 3)
        self.assertTrue(all(a[2] == release.RDM_JSON for a in get_attempts))

        # 2. PUT (with binary raw payload) retries URLError -> TimeoutError -> HTTP 503 -> 200 with [1, 3, 7];
        # DELETE retries HTTP 504 -> 200 with [1].
        sleeps.clear()
        put_bodies = []
        seq_put = [
            urllib.error.URLError("temporary DNS failure"),
            TimeoutError("socket read timed out"),
            _http_err("https://zenodo.org/api/files/b/file.pdf", 503, b"Service Unavailable"),
            _JsonResp(b'{"key":"file.pdf"}'),
        ]

        def urlopen_put(req, timeout=None):
            put_bodies.append(bytes(req.data or b""))
            nxt = seq_put.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with mock.patch.object(release.urllib.request, "urlopen", urlopen_put):
            put_res = release._http(
                "PUT",
                "https://zenodo.org/api/files/b/file.pdf",
                "zen-secret-token-alpha",
                ctype="application/octet-stream",
                raw=b"PDF-BYTES-123",
                sleep_fn=sleeps.append,
            )
        self.assertEqual(put_res, {"key": "file.pdf"})
        self.assertEqual(sleeps, [1, 3, 7])
        self.assertEqual(put_bodies, [b"PDF-BYTES-123"] * 4)

        sleeps.clear()
        seq_del = [
            _http_err("https://zenodo.org/api/deposit/depositions/1/files/f1", 504, b"Gateway Timeout"),
            _JsonResp(b""),
        ]

        def urlopen_del(req, timeout=None):
            nxt = seq_del.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with mock.patch.object(release.urllib.request, "urlopen", urlopen_del):
            self.assertEqual(
                release._http(
                    "DELETE",
                    "https://zenodo.org/api/deposit/depositions/1/files/f1",
                    "zen-secret-token-alpha",
                    sleep_fn=sleeps.append,
                ),
                {},
            )
        self.assertEqual(sleeps, [1])

        # 3. Exhausting all 3 retries on persistent HTTP 500 raises SystemExit after [1, 3, 7], and redacts token
        # BEFORE 400-byte slicing so boundary-straddling secrets never leak.
        sleeps.clear()
        secret_tok = "zen-secret-token-boundary-98765"
        boundary_body = b"x" * 388 + secret_tok.encode("utf-8") + b"-tail"

        def urlopen_always_500(req, timeout=None):
            raise _http_err(req.full_url, 500, boundary_body)

        with mock.patch.object(release.urllib.request, "urlopen", urlopen_always_500):
            with self.assertRaises(SystemExit) as cm_500:
                release._http(
                    "GET",
                    "https://zenodo.org/api/records/24728515/draft",
                    secret_tok,
                    sleep_fn=sleeps.append,
                )
        self.assertEqual(sleeps, [1, 3, 7])
        self.assertIn("HTTP 500", str(cm_500.exception))
        self.assertNotIn("zen-secret", str(cm_500.exception))
        self.assertIn("[REDACTED]", str(cm_500.exception))

        # 4. Non-idempotent POST is NEVER retried on HTTP 5xx or URLError/TimeoutError; HTTP 404 on GET is NEVER retried.
        for method, url, err_factory in (
            ("POST", "https://zenodo.org/api/deposit/depositions", lambda u: _http_err(u, 500, b"err")),
            ("POST", "https://zenodo.org/api/deposit/depositions", lambda u: urllib.error.URLError("reset")),
            ("POST", "https://zenodo.org/api/deposit/depositions/1/actions/publish", lambda u: TimeoutError("timed out")),
            ("GET", "https://zenodo.org/api/deposit/depositions/99", lambda u: _http_err(u, 404, b"not found")),
        ):
            sleeps.clear()
            attempts = 0

            def urlopen_no_retry(req, timeout=None):
                nonlocal attempts
                attempts += 1
                raise err_factory(req.full_url)

            with mock.patch.object(release.urllib.request, "urlopen", urlopen_no_retry):
                with self.assertRaises(SystemExit):
                    release._http(method, url, secret_tok, data={} if method == "POST" else None, sleep_fn=sleeps.append)
            self.assertEqual(attempts, 1)
            self.assertEqual(sleeps, [])

        # Invalid header credentials (embedded newline) are caught without retry and redacted.
        bad_tok = "zen-bad-secret\ninjected"
        with self.assertRaises(SystemExit) as cm_val:
            release._http("GET", "https://zenodo.org/api/records/1/draft", bad_tok, sleep_fn=sleeps.append)
        self.assertNotIn("zen-bad-secret", str(cm_val.exception))

    def test_zenodo_draft_persistent_rdm_500_attaches_community_and_exits_zero(self):
        reg_root = self.tmp / "zen-rdm500-reg"
        reg_root.mkdir(parents=True, exist_ok=True)
        (reg_root / "runpapers.toml").write_text(
            'name = "test"\n[publish]\nzenodo_community = "runpapers"\n',
            encoding="utf-8",
        )
        reg, pk = self._create_mini_pack(reg_root, "10.9999/zen.rdm500.2026.01", paper_license="CC-BY-4.0")
        entry = release.build(reg, pk)
        pdf_name = entry["figures_pdf"]
        zip_name = entry["zip"]

        cfg_dir = self.tmp / "zen-rdm500-cfg"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "zenodo_token").write_text("zen-rdm500-token\n", encoding="utf-8")

        class _JsonResp:
            def __init__(self, payload_obj):
                self._raw = json.dumps(payload_obj).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return self._raw

        seen_requests = []
        sleeps = []

        def urlopen_persistent_draft_500(req, timeout=None):
            method = req.get_method()
            url = req.full_url
            seen_requests.append((method, url))
            if method == "POST" and url == "https://zenodo.org/api/deposit/depositions":
                return _JsonResp({
                    "id": 24728515,
                    "files": [],
                    "links": {
                        "bucket": "https://zenodo.org/api/files/bucket-24728515",
                        "html": "https://zenodo.org/deposit/24728515",
                    },
                    "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.24728515"}},
                })
            if method == "PUT" and url.startswith("https://zenodo.org/api/files/bucket-24728515/"):
                return _JsonResp({"key": url.rsplit("/", 1)[-1]})
            if method == "PUT" and url == "https://zenodo.org/api/deposit/depositions/24728515":
                body = json.loads((req.data or b"{}").decode("utf-8"))
                return _JsonResp({"id": 24728515, "metadata": body.get("metadata") or {}})
            if method == "GET" and url == "https://zenodo.org/api/records/24728515/draft":
                raise urllib.error.HTTPError(
                    url, 500, "Internal Server Error", {}, io.BytesIO(b'{"status": 500, "message": "Internal Server Error"}')
                )
            if method == "GET" and url == "https://zenodo.org/api/communities/runpapers":
                return _JsonResp({"id": "com-runpapers-id", "slug": "runpapers"})
            if method == "PUT" and url == "https://zenodo.org/api/records/24728515/draft/review":
                return _JsonResp({"status": "created"})
            raise AssertionError(f"unexpected urlopen {method} {url}")

        # Invoke via CLI (`rp publish zenodo <doi> --draft --json`) to verify exit 0 and clean JSON stdout for callers.
        stdout_buf = io.StringIO()
        cwd_before = Path.cwd()
        try:
            os.chdir(reg_root)
            with (
                mock.patch.object(release, "CONFIG", cfg_dir),
                mock.patch.object(release.urllib.request, "urlopen", urlopen_persistent_draft_500),
                mock.patch.object(release.time, "sleep", sleeps.append),
                contextlib.redirect_stdout(stdout_buf),
            ):
                cli.main(["publish", "zenodo", pk.doi, "--draft", "--json"])
        finally:
            os.chdir(cwd_before)

        cli_out = json.loads(stdout_buf.getvalue())
        self.assertTrue(cli_out["draft"])
        self.assertEqual(cli_out["draft_id"], 24728515)
        self.assertEqual(cli_out["reserved_doi"], "10.5281/zenodo.24728515")
        self.assertEqual(cli_out["url"], "https://zenodo.org/deposit/24728515")
        self.assertIsNone(cli_out["preview_file"])
        self.assertEqual(cli_out["files"], [pdf_name, zip_name])
        self.assertEqual(cli_out["community"], "runpapers")
        self.assertEqual(len(cli_out.get("warnings") or []), 1)
        self.assertIn("HTTP 500", cli_out["warnings"][0])
        self.assertIn("default_preview", cli_out["warnings"][0])

        # Verify GET /api/records/24728515/draft was attempted 4 times (initial + 3 retries: 1s, 3s, 7s),
        # PUT /api/records/24728515/draft was skipped, and community submission still ran independently.
        self.assertEqual(sleeps, [1, 3, 7])
        self.assertEqual(
            seen_requests.count(("GET", "https://zenodo.org/api/records/24728515/draft")),
            4,
        )
        self.assertNotIn(("PUT", "https://zenodo.org/api/records/24728515/draft"), seen_requests)
        self.assertIn(("GET", "https://zenodo.org/api/communities/runpapers"), seen_requests)
        self.assertIn(("PUT", "https://zenodo.org/api/records/24728515/draft/review"), seen_requests)

        rel_saved = verify.record(pk, "release")
        self.assertEqual(
            rel_saved["zenodo"]["zenodo"],
            {"draft_id": 24728515, "reserved_doi": "10.5281/zenodo.24728515"},
        )
        draft_mark = rel_saved["releases"][-1]["published"]["zenodo-draft"]
        self.assertEqual(draft_mark["draft_id"], 24728515)
        self.assertEqual(draft_mark["reserved_doi"], "10.5281/zenodo.24728515")
        self.assertTrue(draft_mark["draft"])
        self.assertEqual(draft_mark["community"], "runpapers")
        self.assertEqual(len(draft_mark["warnings"]), 1)

        # Also verify that if BOTH `default_preview` AND `_zenodo_attach_community` fail on RDM endpoints in `--draft`
        # mode, `publish_zenodo` still returns `draft_id` + both warnings cleanly without claiming community attachment.
        def both_rdm_fail_http(method, url, tok, data=None, ctype="application/json", raw=None):
            if method == "GET" and url == "https://zenodo.org/api/deposit/depositions/24728515":
                return {
                    "id": 24728515,
                    "submitted": False,
                    "files": [],
                    "links": {
                        "bucket": "https://zenodo.org/api/files/bucket-24728515",
                        "html": "https://zenodo.org/deposit/24728515",
                    },
                    "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.24728515"}},
                }
            if method == "PUT" and "/api/records/" not in url:
                return {"id": 24728515, "metadata": (data or {}).get("metadata") or {}}
            if "/api/records/" in url or "/api/communities/" in url:
                raise SystemExit(f"{method} {url}: HTTP 500 b'RDM down'")
            raise AssertionError(f"unexpected call {method} {url}")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            both_out = release.publish_zenodo(reg, pk, publish=False, http_fn=both_rdm_fail_http)
        self.assertTrue(both_out["draft"])
        self.assertEqual(both_out["draft_id"], 24728515)
        self.assertNotIn("community", both_out)
        self.assertEqual(len(both_out["warnings"]), 2)

    def test_check_6_github_assets_and_huggingface_card_and_main_cleanup(self):
        reg, pk = self._create_mini_pack(self.tmp / "gh-hf-reg", "10.9999/ghhf.2026.01", paper_license="CC-BY-NC-ND-4.0")
        entry_010 = release.build(reg, pk)
        pdf_010 = entry_010["figures_pdf"]
        zip_010 = entry_010["zip"]

        # 1. GitHub release: set up local git + bare origin so git push runs offline and verify `gh release create`
        bare_origin = self.tmp / "origin.git"
        subprocess.run(["git", "init", "-q", "--bare", str(bare_origin)], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(reg.root)], check=True)
        subprocess.run(["git", "-C", str(reg.root), "config", "user.name", "RunPapers"], check=True)
        subprocess.run(["git", "-C", str(reg.root), "config", "user.email", "noreply@runpapers.com"], check=True)
        (reg.root / ".gitignore").write_text("build/\nrefs/\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(reg.root), "remote", "add", "origin", str(bare_origin)], check=True)
        subprocess.run(["git", "-C", str(reg.root), "add", ".gitignore", "runpapers.toml", "vocab", "brand", "papers"], check=True)
        subprocess.run(["git", "-C", str(reg.root), "commit", "-q", "-m", "Initial pack"], check=True)

        gh_cmds = []

        def fake_gh_run(cmd, **kwargs):
            if cmd[0] == "gh":
                gh_cmds.append(list(cmd))
                tag = f"pack/{pk.slug}/v0.1.0"
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f"https://github.com/runpapers/runpapers/releases/tag/{tag}\n", stderr=""
                )
            return subprocess.run(cmd, **kwargs)

        os.environ["CI"] = "1"
        try:
            gh_out = release.publish_github(reg, pk, run_fn=fake_gh_run)
        finally:
            os.environ.pop("CI", None)

        # The PI (2026-11-30): a pack version on GitHub is its git tag only, never a release with assets.
        self.assertEqual(gh_cmds, [])
        tag = f"pack/{pk.slug}/v0.1.0"
        self.assertEqual(gh_out["tag"], tag)
        self.assertEqual(gh_out["url"], f"https://github.com/runpapers/runpapers/tree/{tag}")
        self.assertNotIn("assets", gh_out)
        remote_tags = subprocess.run(["git", "-C", str(bare_origin), "tag"], capture_output=True, text=True, check=True).stdout.split()
        self.assertIn(tag, remote_tags)
        # A tag-only version downloads its zip from Zenodo, and its figures PDF has no GitHub copy.
        tag_only = {"version": "0.1.0", "zip": zip_010, "figures_pdf": pdf_010,
                    "published": {"github": {"tag": tag, "url": gh_out["url"]},
                                  "zenodo": {"deposition_id": 4242, "doi": "10.5281/zenodo.4242"}}}
        self.assertEqual(release.zip_urls(tag_only, slug=pk.slug),
                         [f"https://zenodo.org/records/4242/files/{zip_010}?download=1"])
        self.assertIsNone(release.figures_pdf_meta(tag_only, slug=pk.slug)["github_url"])
        legacy = {**tag_only, "published": {**tag_only["published"],
                                            "github": {"tag": tag, "assets": [pdf_010, zip_010],
                                                       "url": f"https://github.com/runpapers/runpapers/releases/tag/{tag}"}}}
        self.assertEqual(len(release.zip_urls(legacy, slug=pk.slug)), 2)
        self.assertIn("/releases/download/", release.zip_urls(legacy, slug=pk.slug)[0])
        # Never committed to git
        tracked = subprocess.run(
            ["git", "-C", str(reg.root), "ls-files"], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        self.assertFalse(any(f.endswith(".pdf") for f in tracked), tracked)

        # 2. Hugging Face dataset: top-level PDF, linked FIRST in README.md, and older version PDFs removed from `main`
        cfg_dir = self.tmp / "hf-cfg"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "hf_token").write_text("hf-test-token\n", encoding="utf-8")

        hf_snapshots = []

        def fake_hf_run(cmd, **kwargs):
            script_src = cmd[cmd.index("-c") + 1]
            rid, folder, tok_file, ver, priv_flag = cmd[cmd.index("-c") + 2:]
            f_path = Path(folder)
            pdfs = sorted(p.name for p in f_path.glob("*.pdf"))
            readme_txt = (f_path / "README.md").read_text(encoding="utf-8")
            hf_snapshots.append({
                "repo_id": rid,
                "version": ver,
                "script": script_src,
                "top_pdfs": pdfs,
                "pdf_sha256": {p.name: sha256_file(p) for p in f_path.glob("*.pdf")},
                "readme": readme_txt,
            })
            return subprocess.CompletedProcess(cmd, 0, stdout=f"https://huggingface.co/datasets/{rid}/commit/c-{ver}\n", stderr="")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            release.publish_hf(reg, pk, repo_id=f"RunPapers/{pk.slug}", run_fn=fake_hf_run)

        snap_010 = hf_snapshots[-1]
        self.assertEqual(snap_010["top_pdfs"], [pdf_010])
        self.assertEqual(snap_010["pdf_sha256"][pdf_010], entry_010["figures_pdf_sha256"])
        self.assertIn("delete_patterns=['*']", snap_010["script"])
        self.assertIn("api.create_tag(rid, tag='v'+ver, repo_type='dataset', exist_ok=True)", snap_010["script"])
        # Verify the figures PDF link is the VERY FIRST link in the dataset card body
        card_body_010 = snap_010["readme"].split("---", 2)[-1]
        card_links_010 = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", card_body_010)
        self.assertGreaterEqual(len(card_links_010), 2)
        self.assertIn("All reproduced figures (PDF, 3 pages,", card_links_010[0][0])
        self.assertEqual(
            card_links_010[0][1],
            f"https://huggingface.co/datasets/RunPapers/{pk.slug}/resolve/v0.1.0/{pdf_010}",
        )

        # Bump to v0.1.1 -> rebuild -> publish_hf removes v0.1.0 PDF from staged `main` (while `v0.1.0` tag retains it)
        ptoml = pk.dir / "pack.toml"
        ptoml.write_text(ptoml.read_text(encoding="utf-8").replace('version = "0.1.0"', 'version = "0.1.1"'), encoding="utf-8")
        (pk.dir / "CHANGELOG.md").write_text(
            "## 0.1.1 (2026-11-29)\n- Updated test.\n\n## 0.1.0 (2026-11-28)\n- Initial release.\n",
            encoding="utf-8",
        )
        pk_011 = reg.pack(pk.doi)
        l1_dir = ops.l1_out(reg, pk_011)
        verify.run_l1(pk_011, ci=False, quiet=True, keep_out=l1_dir)
        verify.record_review(pk_011, "pass", "reviewer")
        verify.record_signoff(pk_011, "approve", "RunPapers")
        h_011 = pk_011.content_hash()
        write_json(pk_011.dir / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "pack_hash": h_011, "at": "2026-11-29T10:00:00Z"},
                {"agent": "agy", "family": "google", "pass": True, "pack_hash": h_011, "at": "2026-11-29T10:05:00Z"},
            ]
        })
        entry_011 = release.build(reg, pk_011)
        pdf_011 = entry_011["figures_pdf"]
        self.assertEqual(pdf_011, f"runpapers-{pk.slug}-v0.1.1-figures.pdf")

        with mock.patch.object(release, "CONFIG", cfg_dir):
            release.publish_hf(reg, pk_011, repo_id=f"RunPapers/{pk.slug}", run_fn=fake_hf_run)

        snap_011 = hf_snapshots[-1]
        self.assertEqual(snap_011["top_pdfs"], [pdf_011])
        self.assertNotIn(pdf_010, snap_011["top_pdfs"])
        self.assertIn("delete_patterns=['*']", snap_011["script"])
        card_body_011 = snap_011["readme"].split("---", 2)[-1]
        card_links_011 = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", card_body_011)
        self.assertEqual(
            card_links_011[0][1],
            f"https://huggingface.co/datasets/RunPapers/{pk.slug}/resolve/v0.1.1/{pdf_011}",
        )

    def test_check_7_site_paper_page_spec002_budget_and_agent_mcp_links(self):
        reg, pk = self._create_mini_pack(self.tmp / "site-reg", "10.9999/site.2026.01", paper_license="CC-BY-NC-ND-4.0")
        entry = release.build(reg, pk)
        pdf_name = entry["figures_pdf"]
        pdf_sha = entry["figures_pdf_sha256"]
        pdf_bytes = entry["figures_pdf_bytes"]
        pdf_pages = entry["figures_pdf_pages"]
        pdf_mb = release.fmt_pdf_mb(pdf_bytes)

        # Record Zenodo + Hugging Face + GitHub publication
        release._mark(pk, "0.1.0", "zenodo", {
            "deposition_id": 555666,
            "doi": "10.5281/zenodo.555666",
            "concept_doi": "10.5281/zenodo.555665",
            "url": "https://zenodo.org/records/555666",
            "preview_file": pdf_name,
            "draft": False,
        })
        release._mark(pk, "0.1.0", "huggingface", {
            "repo": f"RunPapers/{pk.slug}",
            "url": f"https://huggingface.co/datasets/RunPapers/{pk.slug}",
            "tag": "v0.1.0",
            "figures_pdf": pdf_name,
            "private": False,
        })
        release._mark(pk, "0.1.0", "github", {
            "tag": f"pack/{pk.slug}/v0.1.0",
            "url": f"https://github.com/runpapers/runpapers/releases/tag/pack/{pk.slug}/v0.1.0",
        })

        sdir = self.tmp / "built-site"
        site.build(reg, out=sdir, base_url="https://runpapers.com")

        # 1. Website `/papers/<name>/index.html` and `index.md`
        pdir = sdir / "papers" / pk.slug
        phtml = (pdir / "index.html").read_text(encoding="utf-8")
        pmd = (pdir / "index.md").read_text(encoding="utf-8")

        expected_zenodo_pdf = f"https://zenodo.org/records/555666/files/{pdf_name}?download=1"
        expected_hf_pdf = f"https://huggingface.co/datasets/RunPapers/{pk.slug}/resolve/v0.1.0/{pdf_name}"
        expected_label = f"All reproduced figures (PDF, {pdf_pages} pages, {pdf_mb})"

        # "Reproduced figures" opens with its one-line summary, then "All reproduced figures (PDF, N pages, X MB)" -> Zenodo + HF mirror
        m_sec = re.search(r'<h2 id="figures-h">Reproduced figures</h2>\s*<p class="sec-lead">.*?</p>\s*(<p[^>]*>.*?</p>)', phtml, re.S)
        self.assertIsNotNone(m_sec, phtml)
        opening_p = m_sec.group(1)
        self.assertIn(expected_label, opening_p)
        self.assertIn(f'href="{expected_zenodo_pdf}" rel="noopener"', opening_p)
        self.assertIn(f'href="{expected_hf_pdf}" rel="noopener">Hugging Face mirror</a>', opening_p)

        # Markdown twin opens `## Figures it reproduces` with the same links
        self.assertIn(
            f"## Figures it reproduces\n\n**[{expected_label}]({expected_zenodo_pdf})** · [Hugging Face mirror]({expected_hf_pdf})",
            pmd,
        )

        # Never copy or host PDFs inside `build/site/`
        self.assertEqual(list(sdir.rglob("*.pdf")), [])

        # Spec 002 checks: < 300 KB first-load budget (excluding reproduced figures), zero external assets, rel="noopener", zero forbidden words
        seen_first_load = set()
        total_bytes = 0

        def add_first_load(p: Path):
            nonlocal total_bytes
            rp = p.resolve()
            if rp not in seen_first_load and rp.is_file():
                seen_first_load.add(rp)
                total_bytes += rp.stat().st_size

        phtml_path = pdir / "index.html"
        add_first_load(phtml_path)
        for href in re.findall(r'<link[^>]+rel="stylesheet"[^>]+href="([^"]+)"', phtml):
            css_p = (pdir / href.split("?")[0]).resolve()
            add_first_load(css_p)
            if css_p.is_file():
                for block in re.findall(r"@font-face\s*\{([^}]+)\}", css_p.read_text(encoding="utf-8")):
                    m_url = re.search(r'url\(["\']?([^)"\']+)["\']?\)', block)
                    m_range = re.search(r"unicode-range\s*:\s*([^;]+)", block)
                    loads_latin1 = (m_range is None) or bool(re.search(r"U\+00[0-7][0-9A-Fa-f]", m_range.group(1)))
                    is_italic = bool(re.search(r"font-style\s*:\s*italic", block))
                    if m_url and loads_latin1 and not is_italic:
                        add_first_load(css_p.parent / m_url.group(1))
        for src in re.findall(r'<script[^>]+src="([^"]+)"', phtml):
            add_first_load(pdir / src.split("?")[0])
        for icon_href in re.findall(r'<link[^>]+rel="icon"[^>]+type="image/svg\+xml"[^>]+href="([^"]+)"', phtml):
            add_first_load(pdir / icon_href.split("?")[0])
        for rel_img in set(re.findall(r'<img[^>]+src="([^"]+)"', phtml)):
            self.assertFalse(rel_img.startswith(("http://", "https://", "//")), rel_img)
            clean_img = rel_img.split("?")[0]
            if not (clean_img.startswith("figures/") or "/figures/" in clean_img):
                add_first_load(pdir / clean_img)
        self.assertLess(total_bytes, 275_000, total_bytes)
        self.assertLess(total_bytes, 300_000, total_bytes)

        for ext_asset in re.findall(r'<(?:script|link|img|iframe|embed|object)\b[^>]+(?:src|href)="([^"]+)"', phtml):
            if ext_asset == "index.md":
                continue
            self.assertFalse(ext_asset.startswith(("http://", "https://", "//")), f"external asset {ext_asset}")
        for a_tag in re.findall(r'<a\b[^>]+href="https?://[^"]+"[^>]*>', phtml):
            self.assertIn('rel="noopener"', a_tag, a_tag)
        forbidden = re.compile(r"agent-tested|reproduces:|badge|\bstage\b|\blite\b|full[- ]tier|\btier\b", re.I)
        for sf in sorted(sdir.rglob("*")):
            if sf.is_file() and sf.suffix not in (".png", ".woff2", ".ico"):
                self.assertIsNone(forbidden.search(sf.read_text(errors="ignore")), str(sf))

        # 2. Agent files (`pack.json`, `index.json`, `AGENT.md`) and MCP `get_paper` (LocalCatalog + RemoteCatalog)
        pack_json = json.loads((pdir / "pack.json").read_text(encoding="utf-8"))
        idx_json = json.loads((sdir / "index.json").read_text(encoding="utf-8"))
        agent_txt = (pdir / "AGENT.md").read_text(encoding="utf-8")

        for src_name, fpdf_obj in (
            ("pack.json", pack_json.get("figures_pdf")),
            ("index.json", idx_json["papers"][0].get("figures_pdf")),
        ):
            with self.subTest(agent_file=src_name):
                self.assertIsInstance(fpdf_obj, dict)
                self.assertEqual(fpdf_obj["url"], expected_zenodo_pdf)
                self.assertEqual(fpdf_obj["mirror_url"], expected_hf_pdf)
                self.assertEqual(fpdf_obj["hf_url"], expected_hf_pdf)
                self.assertEqual(fpdf_obj["pages"], pdf_pages)
                self.assertEqual(fpdf_obj["bytes"], pdf_bytes)
                self.assertEqual(fpdf_obj["sha256"], pdf_sha)

        self.assertIn("figures_pdf", agent_txt)
        self.assertIn(expected_zenodo_pdf, agent_txt)
        self.assertIn(expected_hf_pdf, agent_txt)
        self.assertIn(pdf_sha, agent_txt)
        self.assertIn(f"{pdf_pages} pages", agent_txt)

        # LocalCatalog MCP `get_paper`
        lcat = catalog.LocalCatalog(reg)
        mcp_local = mcp_server.handle_tool_call(lcat, "get_paper", {"id": pk.doi})
        self.assertFalse(mcp_local["isError"])
        self.assertEqual(mcp_local["structuredContent"]["figures_pdf"]["url"], expected_zenodo_pdf)
        self.assertEqual(mcp_local["structuredContent"]["figures_pdf"]["mirror_url"], expected_hf_pdf)
        self.assertEqual(mcp_local["structuredContent"]["figures_pdf"]["pages"], pdf_pages)
        self.assertEqual(mcp_local["structuredContent"]["figures_pdf"]["bytes"], pdf_bytes)
        self.assertEqual(mcp_local["structuredContent"]["figures_pdf"]["sha256"], pdf_sha)
        self.assertIn(expected_zenodo_pdf, mcp_local["content"][0]["text"])

        # RemoteCatalog MCP `get_paper` over local HTTP server
        httpd = site.serve(sdir, port=0, quiet=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            srv_url = f"http://127.0.0.1:{httpd.server_address[1]}"
            site.build(reg, out=sdir, base_url=srv_url)
            rcat = catalog.RemoteCatalog(srv_url, cache_dir=self.tmp / "remote-cache")
            mcp_remote = mcp_server.handle_tool_call(rcat, "get_paper", {"id": pk.doi})
            self.assertFalse(mcp_remote["isError"])
            self.assertEqual(mcp_remote["structuredContent"]["figures_pdf"]["url"], expected_zenodo_pdf)
            self.assertEqual(mcp_remote["structuredContent"]["figures_pdf"]["mirror_url"], expected_hf_pdf)
            self.assertEqual(mcp_remote["structuredContent"]["figures_pdf"]["pages"], pdf_pages)
            self.assertEqual(mcp_remote["structuredContent"]["figures_pdf"]["bytes"], pdf_bytes)
            self.assertEqual(mcp_remote["structuredContent"]["figures_pdf"]["sha256"], pdf_sha)
            self.assertIn(expected_zenodo_pdf, mcp_remote["content"][0]["text"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_wholly_not_reproduced_main_figures_lint_pdf_and_site_cards(self):
        # 1. Verify exact 41-of-62 accounting across 28 coupled multi-panel recipes (Figures 1-3, 5-7)
        #    plus wholly wet-lab Figure 4 (4A-K, 11 panels) and wide letter spans.
        reg_root = self.tmp / "wholly-nr-reg"
        (reg_root / "papers").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "runpapers.toml", reg_root / "runpapers.toml")
        shutil.copytree(ROOT / "vocab", reg_root / "vocab")
        shutil.copytree(ROOT / "collections", reg_root / "collections")
        shutil.copytree(ROOT / "brand", reg_root / "brand")
        os.environ["RUNPAPERS_HOME"] = str(reg_root)

        doi_62 = "10.9999/atlas.62panels.2023"
        d62 = reg_root / "papers" / ids.doi_slug(doi_62)
        (d62 / "recipes").mkdir(parents=True)
        (d62 / "evals").mkdir()
        csv_b = b"donor,val\nd1,1\nd2,2\n"
        cdir62 = data.data_dir(doi_62)
        cdir62.mkdir(parents=True, exist_ok=True)
        (cdir62 / "counts.csv").write_bytes(csv_b)

        coupled_panels = [
            ("fig1bcd", "Figure 1B-D"), ("fig1e", "Figure 1E"), ("fig1fg", "Figure 1F-G"), ("fig1h", "Figure 1H"),
            ("fig2a", "Figure 2A"), ("fig2bc", "Figure 2B-C"), ("fig2d", "Figure 2D"),
            ("fig3ab", "Figure 3A-B"), ("fig3cd", "Figure 3C-D"),
            ("fig5b", "Figure 5B"), ("fig5de", "Figure 5D-E"), ("fig5f", "Figure 5F"), ("fig5gh", "Figure 5G-H"),
            ("fig5i", "Figure 5I"), ("fig5j", "Figure 5J"), ("fig5k", "Figure 5K"), ("fig5l", "Figure 5L"), ("fig5m", "Figure 5M"),
            ("fig6a", "Figure 6A"), ("fig6b", "Figure 6B"), ("fig6c", "Figure 6C"), ("fig6d", "Figure 6D"), ("fig6f", "Figure 6F"),
            ("fig7a", "Figure 7A"), ("fig7bc", "Figure 7B-C"), ("fig7d", "Figure 7D"), ("fig7efghi", "Figure 7E-I"), ("fig7j", "Figure 7J"),
        ]
        self.assertEqual(len(coupled_panels), 28)

        rec_blocks = []
        tgt_blocks = []
        for rid, p_lbl in coupled_panels:
            (d62 / "recipes" / f"{rid}.py").write_text(
                'import json, os\nfrom pathlib import Path\n(Path(os.environ["RP_OUT_DIR"]) / "metrics.json").write_text(json.dumps({"ok": 1}))\n',
                encoding="utf-8",
            )
            rec_blocks.append(
                f'[[recipes]]\nid = "{rid}"\ntitle = "Panel {p_lbl}"\npanel = "{p_lbl}"\n'
                f'script = "recipes/{rid}.py"\ndata = ["counts"]\nneeds = {{ memory_gb = 2, gpu = false, minutes = 1 }}\n'
            )
            tgt_blocks.append(
                f'[[target]]\nrecipe = "{rid}"\nmetric = "ok"\nexpected = 1\ntolerance = {{ exact = true }}\nsource = "{p_lbl}"\n'
            )

        (d62 / "pack.toml").write_text(
            textwrap.dedent(f"""\
                spec = "runpapers/0.2"
                [paper]
                doi = "{doi_62}"
                pmid = "36608654"
                pmcid = "PMC10344468"
                title = "Directed differentiation transcription factor atlas"
                first_author = "Julia Joung"
                senior_author = "Feng Zhang"
                journal = "Cell"
                year = 2023
                license = "CC-BY-4.0"
                [pack]
                version = "0.1.0"
                summary = "Synthetic 62-panel layout pack."
                license = "CC-BY-4.0"
                maintainers = [{{ name = "RunPapers" }}]
                [[data]]
                id = "counts"
                url = "https://example.org/counts.csv"
                size = {len(csv_b)}
                md5 = "{hashlib.md5(csv_b).hexdigest()}"
                source = "GEO"
                license = "CC0-1.0"
            """)
            + "".join(rec_blocks),
            encoding="utf-8",
        )
        (d62 / "targets.toml").write_text("".join(tgt_blocks), encoding="utf-8")
        (d62 / "SKILL.md").write_text(
            f"---\nname: {ids.skill_name(doi_62)}\ndescription: Test\n---\n# Test\n"
            "## What this paper did and found\nSummary.\n## Data\ncounts.csv.\n## Recipes\nAll.\n"
            "## Guardrails\nReplicates.\n## Answering new questions\nGroup by donor.\n",
            encoding="utf-8",
        )
        (d62 / "evals" / "questions.toml").write_text(
            "".join(
                f'[[question]]\nid = "q{i}"\nask = "Question {i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "p.{i}"\n'
                for i in range(1, 4)
            ),
            encoding="utf-8",
        )
        (d62 / "tags.toml").write_text(
            'species = ["Human"]\ntissue_cell = ["Cerebral cortex"]\ndata_type = ["Single-cell RNA-seq"]\n'
            'disease = ["None (healthy donors)"]\n',
            encoding="utf-8",
        )
        valid_figures_62 = textwrap.dedent("""\
            [titles]
            "1" = "Single-cell screening across transcription factor isoforms"
            "2" = "Gene program modules across perturbations"
            "3" = "Reference mapping of differentiated states"
            "4" = "Experimental qPCR and immunostaining characterization"
            "5" = "Targeted neural progenitor screen and chromatin binding"
            "6" = "Joint chromatin accessibility and expression regulatory networks"
            "7" = "Combinatorial transcription factor modeling"

            [[not_reproduced]]
            panels = "1A"
            reason = "Schematic illustration of screening library design"

            [[not_reproduced]]
            panels = "4A–4K"
            reason = "All 11 panels of Figure 4 are wet-lab qPCR and immunostaining microscopy without deposited raw measurements"

            [[not_reproduced]]
            panels = "5A"
            reason = "Experimental schematic of targeted progenitor screening"

            [[not_reproduced]]
            panels = "5C"
            reason = "Fluorescence immunostaining microscopy image"

            [[not_reproduced]]
            panels = "5N–Q"
            reason = "Wet-lab flow cytometry and immunostaining validation"

            [[not_reproduced]]
            panels = "6E"
            reason = "Conceptual overlap diagram"

            [[not_reproduced]]
            panels = "7K-L"
            reason = "Wet-lab qPCR and immunostaining validation"
        """)
        (d62 / "figures.toml").write_text(valid_figures_62, encoding="utf-8")

        reg = Registry(reg_root)
        pk62 = reg.pack(doi_62)
        self.assertEqual(spec.lint(pk62, expected_dir=pk62.dir), [])
        inv62 = figures.summarize_panel_inventory(pk62)
        self.assertEqual(inv62["figure_numbers"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(inv62["reproduced_figure_numbers"], [1, 2, 3, 5, 6, 7])
        self.assertEqual(inv62["reproduced_panels_count"], 41)
        self.assertEqual(inv62["total_main_panels_count"], 62)
        self.assertEqual(inv62["per_figure"][4], {"reproduced": 0, "total": 11})
        self.assertEqual(
            papers_page._panel_count({"panels": [p for _, p in coupled_panels]}),
            41,
        )

        # Wide 16-letter span (4A-P) and consecutive trailing wholly non-reproduced Figure 8 also lint cleanly
        trailing_fig8 = valid_figures_62.replace('panels = "4A–4K"', 'panels = "4A-P"') + (
            '\n[[figure]]\nnumber = 8\ntitle = "In vivo validation"\n'
            '[[not_reproduced]]\npanels = "8A-D"\nreason = "Wet-lab histology"\n'
        )
        (d62 / "figures.toml").write_text(trailing_fig8, encoding="utf-8")
        pk62_8 = reg.pack(doi_62)
        self.assertEqual(spec.lint(pk62_8, expected_dir=pk62_8.dir), [])
        inv62_8 = figures.summarize_panel_inventory(pk62_8)
        self.assertEqual(inv62_8["figure_numbers"], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(inv62_8["total_main_panels_count"], 62 - 11 + 16 + 4)

        # Invalid wholly-non-reproduced cases remain caught by `rp lint`
        invalid_cases = [
            # Title for Figure 4 with no [[not_reproduced]] whole panels
            ('[titles]\n"4" = "Unaccounted missing figure"\n', "figures.unknown_figure"),
            # Qualified sub-panel callout on a figure with 0 recipes
            ('[[not_reproduced]]\npanels = "4A top inset"\nreason = "Schematic"\n', "figures.unknown_figure"),
            # Trailing Figure 8 without [titles] / [[figure]] declaration
            ('[[not_reproduced]]\npanels = "8A-C"\nreason = "Wet-lab"\n', "figures.unknown_figure"),
            # Non-contiguous Figure 99 even with [titles] + [[not_reproduced]]
            ('[titles]\n"99" = "Ghost"\n[[not_reproduced]]\npanels = "99A"\nreason = "Wet-lab"\n', "figures.unknown_figure"),
            # Cross-figure span 4A-5C
            ('[[not_reproduced]]\npanels = "4A-5C"\nreason = "Invalid span"\n', "figures.panels"),
        ]
        for bad_toml, expected_code in invalid_cases:
            with self.subTest(bad_toml=bad_toml):
                (d62 / "figures.toml").write_text(bad_toml, encoding="utf-8")
                bad_pk = reg.pack(doi_62)
                codes = [c for sev, c, _ in spec.lint(bad_pk, expected_dir=bad_pk.dir) if sev == "error"]
                self.assertIn(expected_code, codes, bad_toml)
        shutil.rmtree(d62)

        # 2. Build public `figures.pdf`, private `review.pdf`, and full `site.build` for a verified pack with
        #    coupled multi-panel recipes (Figures 1, 2, 3, 5 = 9 panels across 4 recipes) and wholly non-reproduced
        #    Figure 4 (4A-K = 11 wet-lab panels; total 24 main-figure panels across 5 main figures).
        doi_pdf = "10.9999/wholly.nr.pdf.2026"
        d_pdf = reg_root / "papers" / ids.doi_slug(doi_pdf)
        (d_pdf / "recipes").mkdir(parents=True)
        (d_pdf / "evals").mkdir()
        cdir_pdf = data.data_dir(doi_pdf)
        cdir_pdf.mkdir(parents=True, exist_ok=True)
        (cdir_pdf / "counts.csv").write_bytes(csv_b)

        png_hex = make_valid_png(320, 200, (48, 56, 128)).hex()
        pdf_recipes = [
            ("fig1bcd", "Figure 1B-D", "Screening UMAPs"),
            ("fig2ab", "Figure 2A-B", "Module heatmaps"),
            ("fig3a", "Figure 3A", "Reference projection"),
            ("fig5abc", "Figure 5A-C", "Chromatin tracks"),
        ]
        r_toml = []
        t_toml = []
        for rid, p_lbl, r_title in pdf_recipes:
            (d_pdf / "recipes" / f"{rid}.py").write_text(
                textwrap.dedent(f"""\
                    import json, os
                    from pathlib import Path
                    out = Path(os.environ["RP_OUT_DIR"])
                    (out / "metrics.json").write_text(json.dumps({{"n": 10}}))
                    (out / "{rid}.png").write_bytes(bytes.fromhex("{png_hex}"))
                """),
                encoding="utf-8",
            )
            r_toml.append(
                f'[[recipes]]\nid = "{rid}"\ntitle = "{r_title}"\npanel = "{p_lbl}"\n'
                f'script = "recipes/{rid}.py"\ndata = ["counts"]\nneeds = {{ memory_gb = 2, gpu = false, minutes = 1 }}\n'
            )
            t_toml.append(
                f'[[target]]\nrecipe = "{rid}"\nmetric = "n"\nexpected = 10\ntolerance = {{ exact = true }}\nsource = "{p_lbl}"\n'
            )

        (d_pdf / "pack.toml").write_text(
            textwrap.dedent(f"""\
                spec = "runpapers/0.2"
                [paper]
                doi = "{doi_pdf}"
                pmid = "39990001"
                pmcid = "PMC9990001"
                title = "Multi-panel pack with a wholly wet-lab main figure"
                first_author = "Clara Barton"
                senior_author = "Oswald Avery"
                journal = "Cell"
                year = 2026
                license = "CC-BY-4.0"
                [pack]
                version = "0.1.0"
                summary = "Tests wholly non-reproduced Figure 4 across PDF and website."
                license = "CC-BY-4.0"
                maintainers = [{{ name = "RunPapers" }}]
                [[data]]
                id = "counts"
                url = "https://example.org/counts.csv"
                size = {len(csv_b)}
                md5 = "{hashlib.md5(csv_b).hexdigest()}"
                source = "GEO"
                license = "CC0-1.0"
            """)
            + "".join(r_toml),
            encoding="utf-8",
        )
        (d_pdf / "targets.toml").write_text("".join(t_toml), encoding="utf-8")
        (d_pdf / "SKILL.md").write_text(
            f"---\nname: {ids.skill_name(doi_pdf)}\ndescription: Test\n---\n# Test\n"
            "## What this paper did and found\nSummary.\n## Data\ncounts.csv.\n## Recipes\nAll.\n"
            "## Guardrails\nReplicates.\n## Answering new questions\nGroup by donor.\n",
            encoding="utf-8",
        )
        (d_pdf / "evals" / "questions.toml").write_text(
            "".join(
                f'[[question]]\nid = "q{i}"\nask = "Question {i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "p.{i}"\n'
                for i in range(1, 4)
            ),
            encoding="utf-8",
        )
        (d_pdf / "tags.toml").write_text(
            'species = ["Human"]\ntissue_cell = ["Cerebral cortex"]\ndata_type = ["Single-cell RNA-seq"]\n'
            'disease = ["None (healthy donors)"]\n',
            encoding="utf-8",
        )
        (d_pdf / "figures.toml").write_text(
            textwrap.dedent("""\
                [titles]
                "1" = "Perturbation screen overview"
                "2" = "Transcriptional module programs"
                "3" = "Differentiated cell states"
                "4" = "Wet-lab qPCR and immunostaining validation"
                "5" = "Chromatin binding profiles"

                [[not_reproduced]]
                panels = "1A"
                reason = "Experimental workflow schematic"

                [[not_reproduced]]
                panels = "4A-K"
                reason = "All 11 panels of Figure 4 are wet-lab qPCR and immunostaining microscopy; raw measurements not deposited"

                [[not_reproduced]]
                panels = "5D-F"
                reason = "Wet-lab EdU flow cytometry and microscopy"
            """),
            encoding="utf-8",
        )

        reg = Registry(reg_root)
        pk_pdf = reg.pack(doi_pdf)
        self.assertEqual(spec.lint(pk_pdf, expected_dir=pk_pdf.dir), [])
        l1_res = verify.run_l1(pk_pdf, ci=False, quiet=True, keep_out=ops.l1_out(reg, pk_pdf))
        self.assertTrue(l1_res["pass"], l1_res)
        verify.record_review(pk_pdf, "pass", "reviewer")
        verify.record_signoff(pk_pdf, "approve", "RunPapers")
        h_pdf = pk_pdf.content_hash()
        write_json(d_pdf / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "pack_hash": h_pdf, "at": "2026-11-28T10:00:00Z"},
                {"agent": "agy", "family": "google", "pass": True, "pack_hash": h_pdf, "at": "2026-11-28T10:05:00Z"},
            ]
        })
        pk_pdf = reg.pack(doi_pdf)

        out_pub_1 = self.tmp / "wholly-nr-1.pdf"
        out_pub_2 = self.tmp / "wholly-nr-2.pdf"
        res_pub_1 = figures.build_pdf(reg, pk_pdf, out=out_pub_1)
        res_pub_2 = figures.build_pdf(reg, pk_pdf, out=out_pub_2)
        self.assertEqual(res_pub_1["sha256"], res_pub_2["sha256"])
        # Cover + Figures 1, 2, 3, 4, 5 + Closing = 7 pages
        self.assertEqual(res_pub_1["pages"], 7)

        pub_info = inspect_pdf(out_pub_1)
        cover_txt = pub_info["pages"][0]["text"]
        self.assertIn("9 of 24 main-figure panels reproduced", cover_txt)
        self.assertIn("Figure 4", cover_txt)
        self.assertIn("4A-K", cover_txt)
        self.assertNotIn("0 of 0 checks", cover_txt)

        fig4_page = pub_info["pages"][4]
        fig4_text_norm = " ".join(fig4_page["text"].split())
        self.assertIn("Figure 4", fig4_text_norm)
        self.assertIn("Panels not reproduced in this pack", fig4_text_norm)
        self.assertIn("4A-K", fig4_text_norm)
        self.assertIn("wet-lab qPCR", fig4_text_norm)
        self.assertIn("raw measurements not deposited", fig4_text_norm)
        self.assertIn("https://pmc.ncbi.nlm.nih.gov/articles/PMC9990001/#fig4", fig4_page["uris"])

        out_rev = self.tmp / "wholly-nr-review.pdf"
        res_rev = figures.build_pdf(reg, pk_pdf, out=out_rev, review=True)
        rev_info = inspect_pdf(out_rev)
        self.assertEqual(res_rev["pages"], 1 + 2)  # 1 overview + 2 pages for 4 recipes (2 per page)
        self.assertIn("9 of 24 main-figure panels reproduced", rev_info["pages"][0]["text"])
        self.assertIn("Figure 4: reproduced [—]", rev_info["pages"][0]["text"])

        # 3. Verify site build: `/papers/` + `/` site cards show `9` figure panels (not `4` recipes),
        #    and `/papers/<slug>/` renders `Figure 4` in order with "All panels of this figure not reproduced".
        sdir = self.tmp / "wholly-nr-site"
        site.build(reg, out=sdir, base_url="https://runpapers.com", include_unreleased=True)
        papers_html = (sdir / "papers" / "index.html").read_text(encoding="utf-8")
        home_html = (sdir / "index.html").read_text(encoding="utf-8")
        paper_page_html = (sdir / "papers" / pk_pdf.slug / "index.html").read_text(encoding="utf-8")
        paper_page_md = (sdir / "papers" / pk_pdf.slug / "index.md").read_text(encoding="utf-8")

        self.assertIn('<span class="panel-count"><b>9</b>figure panels</span>', papers_html)
        self.assertIn('<span class="panel-count"><b>9</b>figure panels</span>', home_html)
        self.assertIn("for all 9 panels", paper_page_html)
        self.assertNotIn("for all 4 panels", paper_page_html)
        self.assertIn(
            "9 of 24 main-figure panels (4 of 5 main figures), each rebuilt from the original data.",
            paper_page_html,
        )
        self.assertIn("4 recipes (9 panels), shared files counted once", paper_page_html)
        pos_f3 = paper_page_html.index("<b>Figure 3</b>")
        pos_f4 = paper_page_html.index("<b>Figure 4</b>Wet-lab qPCR and immunostaining validation")
        pos_f5 = paper_page_html.index("<b>Figure 5</b>")
        self.assertLess(pos_f3, pos_f4)
        self.assertLess(pos_f4, pos_f5)
        self.assertIn(
            '<details class="not-repro" open><summary>All panels of this figure not reproduced</summary>',
            paper_page_html,
        )
        self.assertNotIn("1 part of this figure not reproduced</summary><ul><li><b>4A-K</b>", paper_page_html)
        self.assertIn("reproduce 9 of 24 main-figure panels from the original public data", paper_page_md)
        self.assertIn("- **Figure 4 (not reproduced):** 4A-K (", paper_page_md)

        # Verify `_needs_html` uses "recipes" (not "panels") for laptop/GPU runtime counts when n_recipes != n_panels
        needs_mixed = site._needs_html(
            {
                "recipes": [
                    {"id": "fig1bcd", "panel": "Figure 1B-D", "gpu": False},
                    {"id": "fig2ab", "panel": "Figure 2A-B", "gpu": True},
                    {"id": "fig3a", "panel": "Figure 3A", "gpu": False},
                ],
                "reproduced_panels_count": 6,
            },
            {"disk_bytes": 1024, "memory_gb": 32, "hpc_recipes": ["fig2ab"], "recipe_minutes": 25},
        )
        self.assertIn("for all 6 panels", needs_mixed)
        self.assertIn("2 of 3 recipes run on a laptop; 1 need a GPU", needs_mixed)

        # 4. Spec 010 `update_in_progress` isolation: publish `v0.1.0` (9 panels), then add an unreleased
        #    `Figure 6A-D` recipe (+4 panels) and `figures.toml` edits on `main` (`pk`). Public `site.build`
        #    (`include_unreleased=False`) must NOT leak `main`'s 13-panel count or Figure 6 onto published `v0.1.0`.
        rel_010 = release.build(reg, pk_pdf, version="0.1.0")
        rel_rec = verify.record(pk_pdf, "release")
        rel_rec["releases"][-1]["published"] = {
            "zenodo": {
                "at": "2026-11-29T12:00:00Z",
                "doi": "10.5281/zenodo.9990001",
                "url": "https://zenodo.org/records/9990001",
            }
        }
        write_json(pk_pdf.dir / "verify" / "release.json", rel_rec)

        # First check when `main` still matches `v0.1.0`: public build retains 9 of 24 from `figures.toml`.
        sdir_pub_cur = self.tmp / "wholly-nr-site-pub-cur"
        site.build(reg, out=sdir_pub_cur, base_url="https://runpapers.com", include_unreleased=False)
        pub_cur_html = (sdir_pub_cur / "papers" / pk_pdf.slug / "index.html").read_text(encoding="utf-8")
        self.assertIn("9 of 24 main-figure panels (4 of 5 main figures)", pub_cur_html)

        # Mutate `main` (`pk_pdf.dir`) with unreleased `v0.1.1` recipe `fig6abcd` + updated `figures.toml`
        (d_pdf / "recipes" / "fig6abcd.py").write_text(
            'import json, os\nfrom pathlib import Path\n(Path(os.environ["RP_OUT_DIR"]) / "metrics.json").write_text(json.dumps({"n": 10}))\n',
            encoding="utf-8",
        )
        (d_pdf / "pack.toml").write_text(
            (d_pdf / "pack.toml").read_text(encoding="utf-8").replace('version = "0.1.0"', 'version = "0.1.1"')
            + '[[recipes]]\nid = "fig6abcd"\ntitle = "Unreleased network"\npanel = "Figure 6A-D"\n'
            'script = "recipes/fig6abcd.py"\ndata = ["counts"]\nneeds = { memory_gb = 2, gpu = false, minutes = 1 }\n',
            encoding="utf-8",
        )
        (d_pdf / "targets.toml").write_text(
            (d_pdf / "targets.toml").read_text(encoding="utf-8")
            + '[[target]]\nrecipe = "fig6abcd"\nmetric = "n"\nexpected = 10\ntolerance = { exact = true }\nsource = "Figure 6A-D"\n',
            encoding="utf-8",
        )
        (d_pdf / "CHANGELOG.md").write_text("# Changelog\n\n## 0.1.1 (2026-12-01)\n- Added Figure 6.\n", encoding="utf-8")
        (d_pdf / "figures.toml").write_text(
            (d_pdf / "figures.toml").read_text(encoding="utf-8").replace(
                '[titles]\n',
                '[titles]\n"6" = "Unreleased network module"\n',
            )
            + '\n[[not_reproduced]]\npanels = "6E"\nreason = "Unreleased schematic"\n',
            encoding="utf-8",
        )

        reg_uip = Registry(reg_root)
        sdir_uip = self.tmp / "wholly-nr-site-uip"
        site.build(reg_uip, out=sdir_uip, base_url="https://runpapers.com", include_unreleased=False)
        uip_html = (sdir_uip / "papers" / pk_pdf.slug / "index.html").read_text(encoding="utf-8")
        uip_md = (sdir_uip / "papers" / pk_pdf.slug / "index.md").read_text(encoding="utf-8")
        uip_papers_html = (sdir_uip / "papers" / "index.html").read_text(encoding="utf-8")
        self.assertIn("An update is being checked.", uip_html)
        self.assertIn("for all 9 panels", uip_html)
        self.assertIn("9 panels from 4 main figures, each rebuilt from the original data.", uip_html)
        self.assertNotIn("13", uip_papers_html.split(pk_pdf.slug)[1][:500])
        self.assertNotIn("Unreleased network", uip_html)
        self.assertNotIn("Figure 6", uip_html)
        self.assertIn("reproduce 9 published figure panels", uip_md)
        self.assertNotIn("Figure 6", uip_md)
        self.assertTrue(Path(rel_010["zip"]).name.endswith(".zip"))

        # 5. Repeated-figure-prefix and concatenated-letter recipe `panel` strings parse identically and do not
        #    trigger false `figures.overlap` errors when recipe `id` does not follow `fig<N><letters>`.
        for raw_p, exp_fig, exp_letters, exp_label in (
            ("Figure 1B-1D", 1, ["B", "C", "D"], "B-D"),
            ("Figure 1B–1D", 1, ["B", "C", "D"], "B-D"),
            ("Figure 5D, 5E", 5, ["D", "E"], "D, E"),
            ("Figure 5D and 5E", 5, ["D", "E"], "D, E"),
            ("Figure 1BC", 1, ["B", "C"], "B-C"),
            ("Figure 4BCD", 4, ["B", "C", "D"], "B-D"),
            ("Figure 1B, 1D–1F", 1, ["B", "D", "E", "F"], "B, D-F"),
        ):
            p_parsed = figures.parse_recipe_panel(raw_p, fallback_id="custom_umap")
            self.assertEqual(p_parsed["figure"], exp_fig, raw_p)
            self.assertEqual(p_parsed["letters"], exp_letters, raw_p)
            self.assertEqual(p_parsed["label"], exp_label, raw_p)
            self.assertEqual(figures.count_panel_strings([raw_p]), len(exp_letters), raw_p)
        # Cross-figure span on a single recipe string is not expanded across figures
        self.assertEqual(figures.count_panel_strings(["Figure 1B-2D"]), 1)

        # Non-fig* recipe IDs with repeated-prefix / concatenated panel strings do NOT falsely overlap `1A`
        doi_rep = "10.9999/repeated.prefix.2026"
        d_rep = reg_root / "papers" / ids.doi_slug(doi_rep)
        (d_rep / "recipes").mkdir(parents=True)
        (d_rep / "evals").mkdir()
        cdir_rep = data.data_dir(doi_rep)
        cdir_rep.mkdir(parents=True, exist_ok=True)
        (cdir_rep / "counts.csv").write_bytes(csv_b)
        for rid in ("umap_screen", "pair_plot", "dot_summary"):
            (d_rep / "recipes" / f"{rid}.py").write_text("pass\n", encoding="utf-8")
        (d_rep / "pack.toml").write_text(
            textwrap.dedent(f"""\
                spec = "runpapers/0.2"
                [paper]
                doi = "{doi_rep}"
                pmid = "38880001"
                title = "Repeated prefix panel parsing test"
                first_author = "Rosalind Franklin"
                senior_author = "Maurice Wilkins"
                journal = "Nature"
                year = 2026
                license = "CC-BY-4.0"
                [pack]
                version = "0.1.0"
                summary = "Tests repeated-prefix recipe panel labels."
                license = "CC-BY-4.0"
                maintainers = [{{ name = "RunPapers" }}]
                [[data]]
                id = "counts"
                url = "https://example.org/counts.csv"
                size = {len(csv_b)}
                md5 = "{hashlib.md5(csv_b).hexdigest()}"
                source = "GEO"
                license = "CC0-1.0"
                [[recipes]]
                id = "umap_screen"
                title = "Screen UMAPs"
                panel = "Figure 1B–1D"
                script = "recipes/umap_screen.py"
                data = ["counts"]
                needs = {{ memory_gb = 2, gpu = false, minutes = 1 }}
                [[recipes]]
                id = "pair_plot"
                title = "Pairwise comparison"
                panel = "Figure 1BC"
                script = "recipes/pair_plot.py"
                data = ["counts"]
                needs = {{ memory_gb = 2, gpu = false, minutes = 1 }}
                [[recipes]]
                id = "dot_summary"
                title = "Selected dotplots"
                panel = "Figure 5D, 5E"
                script = "recipes/dot_summary.py"
                data = ["counts"]
                needs = {{ memory_gb = 2, gpu = false, minutes = 1 }}
            """),
            encoding="utf-8",
        )
        (d_rep / "targets.toml").write_text(
            '[[target]]\nrecipe = "umap_screen"\nmetric = "x"\nexpected = 1\ntolerance = { exact = true }\nsource = "Figure 1B"\n'
            '[[target]]\nrecipe = "pair_plot"\nmetric = "x"\nexpected = 1\ntolerance = { exact = true }\nsource = "Figure 1C"\n'
            '[[target]]\nrecipe = "dot_summary"\nmetric = "x"\nexpected = 1\ntolerance = { exact = true }\nsource = "Figure 5D"\n',
            encoding="utf-8",
        )
        (d_rep / "SKILL.md").write_text(
            f"---\nname: {ids.skill_name(doi_rep)}\ndescription: Test\n---\n# Test\n"
            "## What this paper did and found\nSummary.\n## Data\ncounts.csv.\n## Recipes\nAll.\n"
            "## Guardrails\nReplicates.\n## Answering new questions\nGroup by donor.\n",
            encoding="utf-8",
        )
        (d_rep / "evals" / "questions.toml").write_text(
            "".join(
                f'[[question]]\nid = "q{i}"\nask = "Question {i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "p.{i}"\n'
                for i in range(1, 4)
            ),
            encoding="utf-8",
        )
        (d_rep / "tags.toml").write_text(
            'species = ["Human"]\ntissue_cell = ["Cerebral cortex"]\ndata_type = ["Single-cell RNA-seq"]\n'
            'disease = ["None (healthy donors)"]\n',
            encoding="utf-8",
        )
        (d_rep / "figures.toml").write_text(
            '[[not_reproduced]]\npanels = "1A"\nreason = "Schematic"\n'
            '[[not_reproduced]]\npanels = "2A-C"\nreason = "Wholly wet-lab figure"\n'
            '[[not_reproduced]]\npanels = "5A-C"\nreason = "Upstream schematics"\n',
            encoding="utf-8",
        )
        reg_rep = Registry(reg_root)
        pk_rep = reg_rep.pack(doi_rep)
        self.assertEqual(spec.lint(pk_rep, expected_dir=pk_rep.dir), [])
        inv_rep = figures.summarize_panel_inventory(pk_rep)
        self.assertEqual(inv_rep["reproduced_panels_count"], 5)  # 1B,1C,1D + 5D,5E
        self.assertEqual(inv_rep["total_main_panels_count"], 5 + 1 + 3 + 3)
        # Listing overlapping `1C` MUST still trigger `figures.overlap`
        (d_rep / "figures.toml").write_text(
            '[[not_reproduced]]\npanels = "1C"\nreason = "Overlaps Figure 1B-1D"\n',
            encoding="utf-8",
        )
        pk_rep_bad = reg_rep.pack(doi_rep)
        bad_codes = [c for sev, c, _ in spec.lint(pk_rep_bad, expected_dir=pk_rep_bad.dir) if sev == "error"]
        self.assertIn("figures.overlap", bad_codes)

    def test_wholly_not_reproduced_multi_bullet_and_bold_prefix_not_clipped(self):
        """Multi-bullet and multi-line wholly-unreproduced figure cards preserve every wrapped line and wrap bold prefixes accurately."""
        reg_root = self.tmp / "multi-nr-reg"
        (reg_root / "papers").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "runpapers.toml", reg_root / "runpapers.toml")
        shutil.copytree(ROOT / "vocab", reg_root / "vocab")
        shutil.copytree(ROOT / "collections", reg_root / "collections")
        shutil.copytree(ROOT / "brand", reg_root / "brand")
        os.environ["RUNPAPERS_HOME"] = str(reg_root)

        doi = "10.9999/wholly.nr.wrap.2026"
        d_pk = reg_root / "papers" / ids.doi_slug(doi)
        (d_pk / "recipes").mkdir(parents=True)
        (d_pk / "evals").mkdir()
        csv_b = b"cell,val\nc1,1\n"
        cdir = data.data_dir(doi)
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "counts.csv").write_bytes(csv_b)
        png_hex = make_valid_png(320, 200, rgb=(42, 44, 107)).hex()
        for rid in ("fig1ab", "fig3ab"):
            (d_pk / "recipes" / f"{rid}.py").write_text(
                textwrap.dedent(f"""\
                    import json, os
                    from pathlib import Path
                    out = Path(os.environ["RP_OUT_DIR"])
                    (out / "{rid}.png").write_bytes(bytes.fromhex("{png_hex}"))
                    (out / "metrics.json").write_text(json.dumps({{"n": 2}}))
                """),
                encoding="utf-8",
            )
        (d_pk / "pack.toml").write_text(
            textwrap.dedent(f"""\
                spec = "runpapers/0.2"
                [paper]
                doi = "{doi}"
                pmid = "39990002"
                pmcid = "PMC9990002"
                title = "Multi-bullet wholly wet-lab figure card regression test"
                first_author = "Barbara McClintock"
                senior_author = "Evelyn Witkin"
                journal = "Cell"
                year = 2026
                license = "CC-BY-4.0"
                [pack]
                version = "0.1.0"
                summary = "Verifies multi-bullet and bold-prefix wrapping on wholly wet-lab figure pages."
                license = "CC-BY-4.0"
                maintainers = [{{ name = "RunPapers" }}]
                [[data]]
                id = "counts"
                url = "https://example.org/counts.csv"
                size = {len(csv_b)}
                md5 = "{hashlib.md5(csv_b).hexdigest()}"
                source = "GEO"
                license = "CC0-1.0"
                [[recipes]]
                id = "fig1ab"
                title = "Overview UMAP"
                panel = "Figure 1A-B"
                script = "recipes/fig1ab.py"
                data = ["counts"]
                needs = {{ memory_gb = 2, gpu = false, minutes = 1 }}
                [[recipes]]
                id = "fig3ab"
                title = "Lineage trajectories"
                panel = "Figure 3A-B"
                script = "recipes/fig3ab.py"
                data = ["counts"]
                needs = {{ memory_gb = 2, gpu = false, minutes = 1 }}
            """),
            encoding="utf-8",
        )
        (d_pk / "targets.toml").write_text(
            '[[target]]\nrecipe = "fig1ab"\nmetric = "n"\nexpected = 2\ntolerance = { exact = true }\nsource = "Figure 1A-B"\n'
            '[[target]]\nrecipe = "fig3ab"\nmetric = "n"\nexpected = 2\ntolerance = { exact = true }\nsource = "Figure 3A-B"\n',
            encoding="utf-8",
        )
        (d_pk / "SKILL.md").write_text(
            f"---\nname: {ids.skill_name(doi)}\ndescription: Test\n---\n# Test\n"
            "## What this paper did and found\nSummary.\n## Data\ncounts.csv.\n## Recipes\nAll.\n"
            "## Guardrails\nReplicates.\n## Answering new questions\nGroup by donor.\n",
            encoding="utf-8",
        )
        (d_pk / "evals" / "questions.toml").write_text(
            "".join(
                f'[[question]]\nid = "q{i}"\nask = "Question {i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "p.{i}"\n'
                for i in range(1, 4)
            ),
            encoding="utf-8",
        )
        (d_pk / "tags.toml").write_text(
            'species = ["Human"]\ntissue_cell = ["Cerebral cortex"]\ndata_type = ["Single-cell RNA-seq"]\n'
            'disease = ["None (healthy donors)"]\n',
            encoding="utf-8",
        )
        # Figure 2 has two multi-line bullets; the second bullet's bold prefix + tail sits right across the
        # sans-vs-bold wrap boundary (502.01 pt under regular sans <= 503.28 pt < 503.44 pt with bold prefix),
        # so "lineages" must wrap cleanly onto a continuation line at x = 54.0 pt rather than overflowing or clipping.
        # Figure 4 has three multi-line bullets including a 3-line reason to stress-test vertical card padding.
        (d_pk / "figures.toml").write_text(
            textwrap.dedent("""\
                [titles]
                "1" = "Overview UMAP"
                "2" = "Wet-lab qPCR and immunostaining validation"
                "3" = "Lineage trajectories"
                "4" = "Electrophysiology and confocal z-stack imaging"

                [[not_reproduced]]
                panels = "2A-C"
                reason = "Wet-lab qPCR expression assays across differentiated cohorts; raw cycle-threshold amplification curves were not deposited"

                [[not_reproduced]]
                panels = "2D, 2E, 2F, 2G, 2H, 2I, 2J, 2K"
                reason = "Immunostaining microscopy images and CellProfiler colony quantifications across all three lineages"

                [[not_reproduced]]
                panels = "4A-B"
                reason = "Whole-cell patch-clamp current-clamp recordings; raw electrophysiology sweep files were not deposited"

                [[not_reproduced]]
                panels = "4C-E"
                reason = "Western blot densitometry across biological replicates; uncropped chemiluminescence exposures remain unarchived"

                [[not_reproduced]]
                panels = "4F-K"
                reason = "Three-dimensional spinning-disk confocal microscopy across organoid timepoints, manual neurite-outgrowth tracing, and unreleased single-cell z-stack segmentation masks"
            """),
            encoding="utf-8",
        )

        reg = Registry(reg_root)
        pk = reg.pack(doi)
        self.assertEqual(spec.lint(pk, expected_dir=pk.dir), [])
        l1_res = verify.run_l1(pk, ci=False, quiet=True, keep_out=ops.l1_out(reg, pk))
        self.assertTrue(l1_res["pass"], l1_res)
        verify.record_review(pk, "pass", "reviewer")
        verify.record_signoff(pk, "approve", "RunPapers")
        h_pk = pk.content_hash()
        write_json(d_pk / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "pack_hash": h_pk, "at": "2026-11-28T10:00:00Z"},
                {"agent": "agy", "family": "google", "pass": True, "pack_hash": h_pk, "at": "2026-11-28T10:05:00Z"},
            ]
        })
        pk = reg.pack(doi)

        out_1 = self.tmp / "multi-nr-1.pdf"
        out_2 = self.tmp / "multi-nr-2.pdf"
        res_1 = figures.build_pdf(reg, pk, out=out_1)
        res_2 = figures.build_pdf(reg, pk, out=out_2)
        self.assertEqual(res_1["sha256"], res_2["sha256"])
        # Cover + Figures 1, 2, 3, 4 + Closing = 6 pages
        self.assertEqual(res_1["pages"], 6)

        info = inspect_pdf(out_1)
        fig2_txt = " ".join(info["pages"][2]["text"].split())
        fig4_txt = " ".join(info["pages"][4]["text"].split())

        # Every bullet prefix and terminal wrapped phrase must be present (zero dropped final lines)
        self.assertIn("2A-C:", fig2_txt)
        self.assertIn("raw cycle-threshold amplification curves were not deposited", fig2_txt)
        self.assertIn("2D, 2E, 2F, 2G, 2H, 2I, 2J, 2K:", fig2_txt)
        self.assertIn("Immunostaining microscopy images and CellProfiler colony quantifications across all three lineages", fig2_txt)

        self.assertIn("4A-B:", fig4_txt)
        self.assertIn("raw electrophysiology sweep files were not deposited", fig4_txt)
        self.assertIn("4C-E:", fig4_txt)
        self.assertIn("uncropped chemiluminescence exposures remain unarchived", fig4_txt)
        self.assertIn("4F-K:", fig4_txt)
        self.assertIn("unreleased single-cell z-stack segmentation masks", fig4_txt)

        # Verify via pypdf visitor_text that "lineages" wrapped onto an indented continuation line (x = 54.0 pt)
        pos_script = textwrap.dedent("""\
            import json, sys
            from pypdf import PdfReader
            r = PdfReader(sys.argv[1])
            spans = []
            def vis(text, cm, tm, font_dict, font_size):
                if text and text.strip():
                    spans.append({"text": text.strip(), "x": round(float(tm[4]), 2), "y": round(float(tm[5]), 2)})
            r.pages[2].extract_text(visitor_text=vis)
            print(json.dumps(spans))
        """)
        proc = subprocess.run(
            ["uv", "run", "--quiet", "--offline", "--with", "pypdf", "python3", "-c", pos_script, str(out_1)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            proc = subprocess.run(
                ["uv", "run", "--quiet", "--with", "pypdf", "python3", "-c", pos_script, str(out_1)],
                capture_output=True,
                text=True,
                check=True,
            )
        fig2_spans = json.loads(proc.stdout)
        lineage_spans = [s for s in fig2_spans if s["text"] == "lineages"]
        self.assertEqual(len(lineage_spans), 1, fig2_spans)
        self.assertEqual(lineage_spans[0]["x"], 54.0)

        # Also verify non-uniwidth fallback fonts (Helvetica-Bold wider than Helvetica: 502.01 pt sans <= 503.28 pt < 503.44 pt bold+sans)
        shutil.rmtree(reg_root / "brand" / "fonts")
        out_fb = self.tmp / "multi-nr-fallback.pdf"
        figures.build_pdf(reg, pk, out=out_fb)
        fb_info = inspect_pdf(out_fb)
        self.assertIn("Immunostaining microscopy images and CellProfiler colony quantifications across all three lineages", " ".join(fb_info["pages"][2]["text"].split()))
        proc_fb = subprocess.run(
            ["uv", "run", "--quiet", "--offline", "--with", "pypdf", "python3", "-c", pos_script, str(out_fb)],
            capture_output=True,
            text=True,
            check=True,
        )
        fb_spans = json.loads(proc_fb.stdout)
        fb_lineage_spans = [s for s in fb_spans if s["text"] == "lineages"]
        self.assertEqual(len(fb_lineage_spans), 1, fb_spans)
        self.assertEqual(fb_lineage_spans[0]["x"], 54.0)

    def test_18_overflow_continuation_pages_preserve_final_words_across_public_and_review_pdfs(self):
        """Overflowing non-reproduced figure cards, closing-page repository lists, and review-PDF overview pages
        emit continuation pages with exact page totals and preserve every final word (zero silent `break` truncation)."""
        script_path = ROOT / "src" / "runpapers" / "_pdf_builder.py"
        uv_bin = shutil.which("uv")
        if not uv_bin:
            self.skipTest("uv not installed")

        img_p = self.tmp / "overflow-panel.png"
        img_p.write_bytes(make_valid_png(320, 200))
        fonts_dir = str(ROOT / "brand" / "fonts") if (ROOT / "brand" / "fonts").is_dir() else None

        # 1. Public PDF with:
        #    - Figure 1: 1 reproduced panel + 32 verbose not_reproduced items (spills to Figure 1 (continued) card)
        #    - Figure 2: wholly non-reproduced with 36 bullets (including an 80-line mega-bullet + 35 multi-line bullets)
        #    - Closing page: 38 multi-line data_sources entries (spills to How to reproduce, cite, and reuse (continued))
        partial_nr = [
            {
                "panels": f"1{chr(66 + (i % 20))}{i}",
                "reason": (
                    f"Fluorescence z-stack confocal image series and manual segmentation overlay for developmental cohort {i} "
                    f"not deposited in open tabular form PARTIAL_END_{i:02d}"
                ),
            }
            for i in range(1, 33)
        ]
        partial_nr[-1]["reason"] += " PARTIALFIG_FINAL_WORD_SIGMA"

        mega_reason = " ".join(f"unarchived cryogenic tomogram subvolume slice {k}" for k in range(1, 95)) + " MEGABULLET_FINAL_WORD_OMEGA"
        wholly_nr = [{"panels": "2A", "reason": mega_reason}] + [
            {
                "panels": f"2B-{i}",
                "reason": (
                    f"Whole-mount clearing light-sheet microscopy volume and manual axon-tracing annotation for specimen {i} "
                    f"were archived only as rendered movie frames WHOLLY_END_{i:02d}"
                ),
            }
            for i in range(1, 36)
        ]
        wholly_nr[-1]["reason"] += " WHOLLYCARD_FINAL_WORD_ZETA"

        data_sources = [
            {
                "source": (
                    f"Gene Expression Omnibus SuperSeries GSE900{i:02d} multi-modal single-nucleus chromatin and transcriptomic "
                    f"archive cohort {i} REPO_END_{i:02d}"
                    + (" DATASOURCE_FINAL_WORD_UPSILON" if i == 38 else "")
                ),
                "license": "CC-BY-4.0",
                "access": "open",
            }
            for i in range(1, 39)
        ]

        pub_manifest = {
            "mode": "public",
            "doi": "10.1234/overflow.test",
            "doi_url": "https://doi.org/10.1234/overflow.test",
            "pmid": "39999999",
            "pmid_url": "https://pubmed.ncbi.nlm.nih.gov/39999999/",
            "pmcid": "PMC9999999",
            "pmcid_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9999999/",
            "title": (
                "Comprehensive multi-species cellular and regulatory atlas across thirty-eight developmental "
                "stages and anatomical subdivisions PUBLICTITLE_FINAL_WORD_ALPHA"
            ),
            "authors": "Ada Lovelace, Grace Hopper, Barbara Liskov, Frances Allen",
            "journal": "Cell",
            "year": 2026,
            "paper_license": "CC-BY-4.0",
            "open_figure_license": False,
            "pack_license": "CC-BY-4.0",
            "code_license": "MIT",
            "pack_version": "0.1.0",
            "pack_hash": "a" * 64,
            "pack_hash_short": "aaaaaaaaaaaa",
            "build_date": "2026-12-02",
            "pdf_date": "D:20261202000000Z",
            "panels_headline": "1 of 69 main-figure panels reproduced across 1 of 2 main figures",
            "copy_prompt": "Use https://runpapers.com/papers/10-1234-overflow-test/AGENT.md to reproduce Figure 1A.",
            "get_command": "uvx runpapers get 10.1234/overflow.test",
            "paper_citation": "Lovelace et al. (2026). Comprehensive atlas. Cell.",
            "pack_citation": {"text": "RunPapers pack v0.1.0 for 10.1234/overflow.test.", "url": "https://runpapers.com/papers/10-1234-overflow-test/"},
            "fonts_dir": fonts_dir,
            "data_sources": data_sources,
            "figures": [
                {
                    "number": "1",
                    "heading": "Figure 1",
                    "title": (
                        "Long multi-clause figure subtitle describing cross-species transcriptomic integration and "
                        "lineage trajectories across cortical and subcortical zones FIG1SUBTITLE_FINAL_WORD_BETA"
                    ),
                    "compare_label": "Compare with Figure 1 in the paper",
                    "compare_url": "https://doi.org/10.1234/overflow.test",
                    "reproduced_labels": "1A",
                    "not_reproduced_short": "1B1–1V32 (32 sub-panels)",
                    "match_summary": "3/3 targets matched",
                    "panels": [
                        {
                            "id": "fig1a",
                            "label": "1A",
                            "panel_display": "Figure 1A",
                            "title": "Taxonomy UMAP across donors",
                            "runtime": "CPU · 2 GB · 1 min",
                            "match_short": "3/3 paper numbers matched",
                            "discrepancy": "",
                            "image_path": str(img_p),
                        }
                    ],
                    "not_reproduced": partial_nr,
                },
                {
                    "number": "2",
                    "heading": "Figure 2",
                    "title": "Wholly wet-lab imaging and electrophysiology validation panels",
                    "compare_label": "Compare with Figure 2 in the paper",
                    "compare_url": "https://doi.org/10.1234/overflow.test",
                    "reproduced_labels": "none",
                    "not_reproduced_short": "2A, 2B-1..2B-35",
                    "match_summary": "wet-lab microscopy",
                    "panels": [],
                    "not_reproduced": wholly_nr,
                },
            ],
        }

        pub_manifest_p = self.tmp / "overflow-pub-manifest.json"
        pub_pdf_p = self.tmp / "overflow-pub.pdf"
        pub_meta_p = self.tmp / "overflow-pub-meta.json"
        pub_manifest_p.write_text(json.dumps(pub_manifest, indent=1), encoding="utf-8")

        cmd = [uv_bin, "run", "--quiet", "--offline", "--script", str(script_path), str(pub_manifest_p), str(pub_pdf_p), str(pub_meta_p)]
        r_pub = subprocess.run(cmd, capture_output=True, text=True)
        if r_pub.returncode != 0:
            subprocess.run([uv_bin, "run", "--quiet", "--script", str(script_path), str(pub_manifest_p), str(pub_pdf_p), str(pub_meta_p)], check=True)

        pub_meta = json.loads(pub_meta_p.read_text(encoding="utf-8"))
        self.assertEqual(pub_meta["pages"], pub_meta["expected_pages"])
        pub_info = inspect_pdf(pub_pdf_p)
        self.assertEqual(len(pub_info["pages"]), pub_meta["pages"])
        full_pub_txt = " ".join(" ".join(pg["text"].split()) for pg in pub_info["pages"])

        for sentinel in (
            "PUBLICTITLE_FINAL_WORD_ALPHA",
            "FIG1SUBTITLE_FINAL_WORD_BETA",
            "PARTIALFIG_FINAL_WORD_SIGMA",
            "MEGABULLET_FINAL_WORD_OMEGA",
            "WHOLLYCARD_FINAL_WORD_ZETA",
            "DATASOURCE_FINAL_WORD_UPSILON",
            "Figure 2 (continued)",
            "Panels not reproduced in this pack (continued)",
            "How to reproduce, cite, and reuse (continued)",
            f"Page {pub_meta['pages']} of {pub_meta['pages']}",
        ):
            self.assertIn(sentinel, full_pub_txt, f"missing sentinel {sentinel!r} in public PDF")
        self.assertNotIn("more repository source(s) listed in pack.toml", full_pub_txt)
        for i in range(1, 36):
            self.assertIn(f"WHOLLY_END_{i:02d}", full_pub_txt)
        for i in range(1, 39):
            self.assertIn(f"REPO_END_{i:02d}", full_pub_txt)

        # 2. Review PDF with 34 figures (including a 4-line title, 4-line figure summary, and long slot discrepancy)
        rev_figures = []
        for idx_f in range(1, 35):
            long_sum = (
                "12/12 targets matched; documented upstream threshold sensitivity across batches one through eight "
                "with full donor-level concordance LONGSUMMARY_FINAL_WORD_KAPPA"
                if idx_f == 1
                else f"4/4 targets matched for figure {idx_f}" + (" OVERVIEW_FIG34_FINAL_WORD_THETA" if idx_f == 34 else "")
            )
            rev_figures.append({
                "number": str(idx_f),
                "heading": f"Figure {idx_f}",
                "title": f"Overview test figure {idx_f}",
                "compare_label": f"Compare with Figure {idx_f}",
                "compare_url": "https://doi.org/10.1234/overflow.test",
                "reproduced_labels": f"{idx_f}A, {idx_f}B, {idx_f}C",
                "not_reproduced_short": f"{idx_f}D schematic illustration",
                "match_summary": long_sum,
                "panels": (
                    [{
                        "id": "fig1a",
                        "label": "1A",
                        "panel_display": "Figure 1A",
                        "title": (
                            "Extended multi-line panel header verifying cross-donor reproducibility across twelve "
                            "independent biological replicates PANELHDR_FINAL_WORD_GAMMA"
                        ),
                        "runtime": "CPU · 4 GB · 3 min",
                        "match_short": "12/12 targets matched",
                        "discrepancy": (
                            "documented minor upstream rounding difference in supplementary table column four across "
                            "three held-out validation donors SLOTDISC_FINAL_WORD_LAMBDA"
                        ),
                        "image_path": str(img_p),
                        "ref_crop_path": str(img_p),
                    }]
                    if idx_f == 1
                    else []
                ),
                "not_reproduced": [],
            })

        rev_manifest = {
            **pub_manifest,
            "mode": "review",
            "title": (
                "Extremely long four-line manuscript title for private sign-off review testing across heterogeneous "
                "single-cell transcriptomic, chromatin accessibility, spatial transcriptomic, and perturbation cohorts "
                "spanning thirty-four main and supplemental figure groups REVIEWTITLE_FINAL_WORD_DELTA"
            ),
            "figures": rev_figures,
        }
        rev_manifest_p = self.tmp / "overflow-rev-manifest.json"
        rev_pdf_p = self.tmp / "overflow-rev.pdf"
        rev_meta_p = self.tmp / "overflow-rev-meta.json"
        rev_manifest_p.write_text(json.dumps(rev_manifest, indent=1), encoding="utf-8")

        cmd_rev = [uv_bin, "run", "--quiet", "--offline", "--script", str(script_path), str(rev_manifest_p), str(rev_pdf_p), str(rev_meta_p)]
        r_rev = subprocess.run(cmd_rev, capture_output=True, text=True)
        if r_rev.returncode != 0:
            subprocess.run([uv_bin, "run", "--quiet", "--script", str(script_path), str(rev_manifest_p), str(rev_pdf_p), str(rev_meta_p)], check=True)

        rev_meta = json.loads(rev_meta_p.read_text(encoding="utf-8"))
        self.assertEqual(rev_meta["pages"], rev_meta["expected_pages"])
        self.assertGreaterEqual(rev_meta["pages"], 3)
        rev_info = inspect_pdf(rev_pdf_p)
        full_rev_txt = " ".join(" ".join(pg["text"].split()) for pg in rev_info["pages"])

        for sentinel in (
            "REVIEWTITLE_FINAL_WORD_DELTA",
            "LONGSUMMARY_FINAL_WORD_KAPPA",
            "OVERVIEW_FIG34_FINAL_WORD_THETA",
            "PANELHDR_FINAL_WORD_GAMMA",
            "SLOTDISC_FINAL_WORD_LAMBDA",
            "Overview (continued)",
            f"Page {rev_meta['pages']} of {rev_meta['pages']}",
        ):
            self.assertIn(sentinel, full_rev_txt, f"missing sentinel {sentinel!r} in review PDF")

    def test_19_supplemental_figures_s1_to_s9_parsing_lint_inventory_pdf_gallery_and_site(self):
        """Supplemental Figures S1-S99 parse, lint, inventory, sort after Main Figures 1..N, pair 1:1 with
        `refs/<slug>/<rid>-published.png` in `review.pdf` and `gallery/index.html`, and render cleanly on the website."""
        # 1. `parse_recipe_panel` and `count_panel_strings` across supplemental and main-figure panel forms
        panel_cases = (
            ("Figure S2B", "custom", "S2", ["B"], "B", False, "Figure S2B"),
            ("Figure S2A-C", "custom", "S2", ["A", "B", "C"], "A-C", False, "Figure S2A-C"),
            ("Figure S2A–S2C", "custom", "S2", ["A", "B", "C"], "A-C", False, "Figure S2A-C"),
            ("Fig. S8C, D", "custom", "S8", ["C", "D"], "C, D", False, "Figure S8C, D"),
            ("Figure S8C and S8D", "custom", "S8", ["C", "D"], "C, D", False, "Figure S8C, D"),
            ("Figure S8R, S", "custom", "S8", ["R", "S"], "R, S", False, "Figure S8R, S"),
            ("Figure S3BC", "custom", "S3", ["B", "C"], "B-C", False, "Figure S3B-C"),
            ("Supplementary Figure 2B", "custom", "S2", ["B"], "B", False, "Figure S2B"),
            ("Supplemental Figure S4A-B", "custom", "S4", ["A", "B"], "A-B", False, "Figure S4A-B"),
            ("Figure S1", "figs1", "S1", [], "", True, "Figure S1"),
            ("Supplementary Figure 2B (left)", "custom_id", "S2", ["B"], "B", False, "Figure S2B"),
            ("Supplementary Figure 2B (left)", "fig2", "S2", ["B"], "B", False, "Figure S2B"),
            ("Figure S3B(i-ii)", "figs3b_fov", "S3", ["B"], "B", False, "Figure S3B"),
            ("Figure 2A(ii)", "fig2aii", 2, ["A", "I"], "A, I, I", False, "Figure 2A, I, I"),
            ("Supplemental Figs. 8C, 8D", "custom", "S8", ["C", "D"], "C, D", False, "Figure S8C, D"),
            ("", "figs2b", "S2", ["B"], "B", False, "Figure S2B"),
            ("", "fig_s2b", "S2", ["B"], "B", False, "Figure S2B"),
            ("", "figures2b", "S2", ["B"], "B", False, "Figure S2B"),
            ("", "figs1", "S1", [], "", True, "Figure S1"),
            ("", "fig_s1", "S1", [], "", True, "Figure S1"),
            ("Figure 1S", "fig1s", 1, ["S"], "S", False, "Figure 1S"),
            ("", "fig1s", 1, ["S"], "S", False, "Figure 1S"),
        )
        for raw_p, fb_id, exp_fig, exp_letters, exp_lbl, exp_unlet, exp_disp in panel_cases:
            got = figures.parse_recipe_panel(raw_p, fallback_id=fb_id)
            self.assertEqual(got["figure"], exp_fig, (raw_p, fb_id))
            self.assertEqual(got["letters"], exp_letters, (raw_p, fb_id))
            self.assertEqual(got["label"], exp_lbl, (raw_p, fb_id))
            self.assertEqual(got["unlettered_whole"], exp_unlet, (raw_p, fb_id))
            self.assertEqual(got["panel_display"], exp_disp, (raw_p, fb_id))

        self.assertEqual(
            figures.count_panel_strings(["Figure 2A-D", "Figure S1", "Figure S2B-C", "Fig. S8C, D"]),
            4 + 1 + 2 + 2,
        )
        self.assertEqual(figures.count_panel_strings(["Figure 2A-S2B"]), 1)
        self.assertEqual(figures.count_panel_strings(["Figure S2A-S3B"]), 1)
        self.assertEqual(
            figures.classify_not_reproduced_panels("S2A-B"),
            {"ok": True, "error": None, "is_qualified": False, "figures": ["S2"], "whole_panels": [("S2", "A"), ("S2", "B")]},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("Channel 1 raw polyT micrograph", explicit_fig="S3"),
            {"ok": True, "error": None, "is_qualified": True, "figures": ["S3"], "whole_panels": []},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("Supplemental Fig. 8C and 8D insets"),
            {"ok": True, "error": None, "is_qualified": True, "figures": ["S8"], "whole_panels": []},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("Supplemental Figs. 3C and 3D insets"),
            {"ok": True, "error": None, "is_qualified": True, "figures": ["S3"], "whole_panels": []},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("S3B 3D rendering", explicit_fig="S3"),
            {"ok": True, "error": None, "is_qualified": True, "figures": ["S3"], "whole_panels": []},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("3D rendering of S3B"),
            {"ok": True, "error": None, "is_qualified": True, "figures": ["S3"], "whole_panels": []},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("3D rendering", explicit_fig="S3"),
            {"ok": True, "error": None, "is_qualified": True, "figures": ["S3"], "whole_panels": []},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("4D(ii-iii)"),
            {"ok": True, "error": None, "is_qualified": True, "figures": [4], "whole_panels": []},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("2D (left-side mFISH microscopy images)"),
            {"ok": True, "error": None, "is_qualified": True, "figures": [2], "whole_panels": []},
        )
        self.assertEqual(
            figures.classify_not_reproduced_panels("S1 left 40X gel micrograph"),
            {"ok": True, "error": None, "is_qualified": True, "figures": ["S1"], "whole_panels": []},
        )
        mismatch_cls = figures.classify_not_reproduced_panels("S3B 5A rendering", explicit_fig="S3")
        self.assertFalse(mismatch_cls["ok"])
        self.assertIn("references Figure 5 but entry sets figure = S3", mismatch_cls["error"])
        self.assertEqual(figures.normalize_figure_id(1), 1)
        self.assertEqual(figures.normalize_figure_id("1"), 1)
        self.assertEqual(figures.normalize_figure_id("s9"), "S9")

        # 2. Build a verified CC-BY-4.0 pack covering Main Figures 1-2 + Supplemental Figures S1-S9
        #    (intentionally listing recipes out of order in `pack.toml` to verify canonical sort everywhere).
        reg_root = self.tmp / "supp-reg"
        (reg_root / "papers").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "runpapers.toml", reg_root / "runpapers.toml")
        shutil.copytree(ROOT / "vocab", reg_root / "vocab")
        shutil.copytree(ROOT / "collections", reg_root / "collections")
        shutil.copytree(ROOT / "brand", reg_root / "brand")
        os.environ["RUNPAPERS_HOME"] = str(reg_root)

        doi = "10.9999/supp.s1.s9.2026"
        d_pk = reg_root / "papers" / ids.doi_slug(doi)
        (d_pk / "recipes").mkdir(parents=True)
        (d_pk / "evals").mkdir()
        csv_b = b"sample,val\ns1,12\ns2,18\n"
        cdir = data.data_dir(doi)
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "counts.csv").write_bytes(csv_b)
        png_hex = make_valid_png(320, 200, rgb=(48, 60, 128)).hex()

        # Deliberately unsorted order in pack.toml: S9, S2, 2, S3..S8
        recipe_defs = [
            ("figs9a", "Figure S9A-D", "Hippocampal isoform controls"),
            ("figs2b", "Figure S2B", "Transcript length distribution"),
            ("figs2c", "Figure S2C", "Transcript GC content"),
            ("fig2ab", "Figure 2A-B", "Whole-transcriptome replicate reproducibility"),
            ("figs3a", "Figure S3A", "CCF registration landmarks"),
            ("figs3b", "Figure S3B", "Nissl anatomical overlay"),
            ("figs4ac", "Figure S4A-C", "Anterior Hotspot module robustness"),
            ("figs5ad", "Figure S5A-D", "Single-cell reference integration"),
            ("figs6ac", "Figure S6A-C", "Ligand-receptor permutation controls"),
            ("figs7ac", "Figure S7A-C", "Posterior Hotspot isoform modules"),
            ("figs8cd", "Fig. S8C, D", "Cortical IT pseudotime trajectories"),
            ("figs8ab", "Figure S8A-B", "Cortical layer isoform gradients"),
        ]
        r_blocks, t_blocks = [], []
        for idx_r, (rid, p_lbl, r_title) in enumerate(recipe_defs, 1):
            rec_png_hex = make_valid_png(320, 200, rgb=(40 + idx_r * 6, 55 + idx_r * 4, 128)).hex()
            (d_pk / "recipes" / f"{rid}.py").write_text(
                textwrap.dedent(f"""\
                    import json, os
                    from pathlib import Path
                    out = Path(os.environ["RP_OUT_DIR"])
                    (out / "{rid}.png").write_bytes(bytes.fromhex("{rec_png_hex}"))
                    (out / "metrics.json").write_text(json.dumps({{"val": {idx_r}}}))
                """),
                encoding="utf-8",
            )
            r_blocks.append(
                f'[[recipes]]\nid = "{rid}"\ntitle = "{r_title}"\npanel = "{p_lbl}"\n'
                f'script = "recipes/{rid}.py"\ndata = ["counts"]\nneeds = {{ memory_gb = 2, gpu = false, minutes = 1 }}\n'
            )
            t_blocks.append(
                f'[[target]]\nrecipe = "{rid}"\nmetric = "val"\nexpected = {idx_r}\n'
                f'tolerance = {{ exact = true }}\nsource = "{p_lbl}"\n'
            )

        (d_pk / "pack.toml").write_text(
            textwrap.dedent(f"""\
                spec = "runpapers/0.2"
                [paper]
                doi = "{doi}"
                pmid = "42462710"
                pmcid = "PMC12345678"
                title = "Isoform-resolved spatial atlas with Supplemental Figures S1-S9"
                first_author = "Limor Cohen"
                senior_author = "Xiaowei Zhuang"
                journal = "Cell"
                year = 2026
                license = "CC-BY-4.0"
                [pack]
                version = "0.1.0"
                summary = "Tests main Figures 1-2 plus Supplemental Figures S1-S9 end to end."
                license = "CC-BY-4.0"
                maintainers = [{{ name = "RunPapers" }}]
                [[data]]
                id = "counts"
                url = "https://example.org/counts.csv"
                size = {len(csv_b)}
                md5 = "{hashlib.md5(csv_b).hexdigest()}"
                source = "Zenodo"
                license = "CC-BY-4.0"
            """)
            + "".join(r_blocks),
            encoding="utf-8",
        )
        (d_pk / "targets.toml").write_text("".join(t_blocks), encoding="utf-8")
        (d_pk / "SKILL.md").write_text(
            f"---\nname: {ids.skill_name(doi)}\ndescription: Test\n---\n# Test\n"
            "## What this paper did and found\nSummary.\n## Data\ncounts.csv.\n## Recipes\nAll.\n"
            "## Guardrails\nAnimals are replicates.\n## Answering new questions\nGroup by animal.\n",
            encoding="utf-8",
        )
        (d_pk / "evals" / "questions.toml").write_text(
            "".join(
                f'[[question]]\nid = "q{i}"\nask = "Question {i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "p.{i}"\n'
                for i in range(1, 4)
            ),
            encoding="utf-8",
        )
        (d_pk / "tags.toml").write_text(
            'species = ["Mouse"]\ntissue_cell = ["Cerebral cortex"]\ndata_type = ["Spatial transcriptomics"]\n'
            'disease = ["None (healthy donors)"]\n',
            encoding="utf-8",
        )

        valid_supp_toml = textwrap.dedent("""\
            [titles]
            "1" = "RT&T-AMP chemistry overview"
            "2" = "Whole-transcriptome MERFISH in mouse brain"
            "S1" = "Unlettered gel and probe validation"
            "s2" = "Bulk amplification length and GC bias"
            "S4" = "Anterior Hotspot sensitivity"
            "S5" = "Reference cell-type alignment"
            "S6" = "Ligand-receptor colocalization controls"
            "S7" = "Posterior Hotspot isoform modules"
            "S8" = "Cortical layer isoform gradients"
            "S9" = "Choroid plexus and hippocampal controls"

            [[figure]]
            number = "S3"
            title = "CCF registration and Allen ISH correlation"

            [[not_reproduced]]
            panels = "1A-B"
            reason = "Schematic and un-deposited smFISH micrographs"

            [[not_reproduced]]
            panels = "S1"
            reason = "Unlettered wet-lab gel image; raw exposure not deposited"

            [[not_reproduced]]
            panels = "S2A"
            reason = "Amplified bulk RNA-seq raw FASTQ files were not deposited"

            [[not_reproduced]]
            panels = "S3B Channel 1 raw polyT micrograph"
            reason = "Raw polyT fluorescence micrograph not deposited"
        """)
        (d_pk / "figures.toml").write_text(valid_supp_toml, encoding="utf-8")

        reg = Registry(reg_root)
        pk = reg.pack(doi)
        self.assertEqual(spec.lint(pk, expected_dir=pk.dir), [])

        # Verify canonical order & exact panel counts:
        # Reproduced: Fig 2 (2) + S2 (2) + S3 (2) + S4 (3) + S5 (4) + S6 (3) + S7 (3) + S8 (4) + S9 (4) = 27
        # Not reproduced whole: Fig 1 (2: 1A-B) + S1 (1: unlettered S1) + S2 (1: S2A) = 4 -> total = 31
        inv = figures.summarize_panel_inventory(pk)
        expected_figs = [1, 2, "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"]
        self.assertEqual(inv["figure_numbers"], expected_figs)
        self.assertEqual(inv["reproduced_figure_numbers"], [2, "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"])
        self.assertEqual(inv["reproduced_panels_count"], 27)
        self.assertEqual(inv["total_main_panels_count"], 31)
        self.assertEqual(inv["per_figure"][1], {"reproduced": 0, "total": 2})
        self.assertEqual(inv["per_figure"]["S1"], {"reproduced": 0, "total": 1})
        self.assertEqual(inv["per_figure"]["S2"], {"reproduced": 2, "total": 3})
        self.assertEqual(inv["per_figure"]["S3"], {"reproduced": 2, "total": 2})

        # Trailing contiguous wholly non-reproduced `S10` passes when declared, and sorts AFTER `S9` (not after `S1`)
        trailing_s10 = valid_supp_toml + (
            '\n[[figure]]\nnumber = "S10"\ntitle = "Trailing histology validation"\n'
            '[[not_reproduced]]\npanels = "S10A-B"\nreason = "Wet-lab histology"\n'
        )
        (d_pk / "figures.toml").write_text(trailing_s10, encoding="utf-8")
        pk_s10 = reg.pack(doi)
        self.assertEqual(spec.lint(pk_s10, expected_dir=pk_s10.dir), [])
        inv_s10 = figures.summarize_panel_inventory(pk_s10)
        self.assertEqual(inv_s10["figure_numbers"], [*expected_figs, "S10"])
        self.assertEqual(inv_s10["total_main_panels_count"], 33)

        # Negative lint cases for supplemental figures
        bad_supp_cases = (
            ('[titles]\n"S0" = "Zero"\n', "figures.format"),
            ('[titles]\n"01" = "Leading zero"\n', "figures.format"),
            ('[titles]\n"S01" = "Leading zero supp"\n', "figures.format"),
            ('[titles]\n"s2" = "Lower"\n"S2" = "Upper"\n', "figures.duplicate"),
            ('[[figure]]\nnumber = "S0"\ntitle = "Bad"\n', "figures.format"),
            ('[[not_reproduced]]\npanels = "S10A-B"\nreason = "Undeclared trailing S10"\n', "figures.unknown_figure"),
            ('[titles]\n"S12" = "Non-contiguous"\n[[not_reproduced]]\npanels = "S12A"\nreason = "Skipped S10-S11"\n', "figures.unknown_figure"),
            ('[titles]\n"S1" = "Missing NR"\n', "figures.unknown_figure"),
            ('[[not_reproduced]]\npanels = "S1 Channel 1 micrograph"\nreason = "Qualified on 0-recipe S1"\n', "figures.unknown_figure"),
            ('[[not_reproduced]]\npanels = "S2B"\nreason = "Overlaps figs2b"\n', "figures.overlap"),
            ('[[not_reproduced]]\npanels = "S3"\nreason = "Unlettered S3 overlaps lettered figs3a"\n', "figures.overlap"),
            ('[[not_reproduced]]\npanels = "S2A"\nreason = "First"\n[[not_reproduced]]\npanels = "Figure S2A"\nreason = "Dup"\n', "figures.duplicate"),
            ('[[not_reproduced]]\npanels = "2A-S2B"\nreason = "Cross-sequence span"\n', "figures.panels"),
            ('[[not_reproduced]]\npanels = "S2A-S3B"\nreason = "Cross-supp-figure span"\n', "figures.panels"),
            ('[[not_reproduced]]\npanels = "S2A"\nfigure = "S3"\nreason = "Conflicting explicit figure"\n', "figures.panels"),
        )
        for bad_toml, exp_code in bad_supp_cases:
            with self.subTest(exp_code=exp_code, bad_toml=bad_toml[:36]):
                (d_pk / "figures.toml").write_text(bad_toml, encoding="utf-8")
                pk_bad = reg.pack(doi)
                err_codes = [c for sev, c, _ in spec.lint(pk_bad, expected_dir=pk_bad.dir) if sev == "error"]
                self.assertIn(exp_code, err_codes, (bad_toml, err_codes))

        # Restore valid S1-S9 `figures.toml` and run full L1 verification
        (d_pk / "figures.toml").write_text(valid_supp_toml, encoding="utf-8")
        pk = reg.pack(doi)
        l1_dir = ops.l1_out(reg, pk)
        l1_res = verify.run_l1(pk, ci=False, quiet=True, keep_out=l1_dir)
        self.assertTrue(l1_res["pass"], l1_res)

        # Populate private `refs/<slug>/` including `figs2b-published.png` AND near-prefix decoys (`figs2bc-published.png`, `figs10a-published.png`)
        refs_slug = reg.root / "refs" / pk.slug
        refs_slug.mkdir(parents=True, exist_ok=True)
        (refs_slug / "figs2b-published.png").write_bytes(make_valid_png(260, 180, (190, 40, 80)))
        (refs_slug / "figs2bc-published.png").write_bytes(make_valid_png(260, 180, (40, 190, 80)))
        (refs_slug / "figs1-published.png").write_bytes(make_valid_png(260, 180, (80, 40, 190)))
        (refs_slug / "figs10a-published.png").write_bytes(make_valid_png(260, 180, (120, 120, 40)))
        self.assertEqual(
            [p.name for p in figures.match_ref_crops(refs_slug, "figs2b")],
            ["figs2b-published.png"],
        )
        self.assertEqual(
            [p.name for p in figures.match_ref_crops(refs_slug, "figs1")],
            ["figs1-published.png"],
        )

        # Open-license published figure `build/published/<slug>/figs2.png` resolves case-insensitively on Linux
        pub_slug = reg.root / "build" / "published" / pk.slug
        pub_slug.mkdir(parents=True, exist_ok=True)
        (pub_slug / "figs2.png").write_bytes(make_valid_png(440, 560, (90, 100, 140)))

        # 3. Build public `figures.pdf` (twice for SHA-256 determinism) and private `review.pdf` + `ops.gallery`
        pub_pdf_1 = self.tmp / "supp-pub-1.pdf"
        pub_pdf_2 = self.tmp / "supp-pub-2.pdf"
        res_1 = figures.build_pdf(reg, pk, out=pub_pdf_1)
        res_2 = figures.build_pdf(reg, pk, out=pub_pdf_2)
        self.assertEqual(res_1["sha256"], res_2["sha256"])

        pub_info = inspect_pdf(pub_pdf_1)
        # Cover (1) + Fig 1..2 (2) + Published Fig S2 (1) + Fig S1..S9 (9) + Closing (1) = 14 pages
        self.assertEqual(pub_info["num_pages"], 14)
        cover_norm = " ".join(pub_info["pages"][0]["text"].split())
        self.assertIn("27 of 31 figure panels reproduced", cover_norm)
        cov_positions = [cover_norm.index(f"Figure {fn}") for fn in expected_figs]
        self.assertEqual(cov_positions, sorted(cov_positions))

        figs1_txt = " ".join(pub_info["pages"][3]["text"].split())
        self.assertIn("Figure S1", figs1_txt)
        self.assertIn("All panels of this figure are accounted for below:", figs1_txt)
        self.assertIn("https://pmc.ncbi.nlm.nih.gov/articles/PMC12345678/#figs1", pub_info["pages"][3]["uris"])
        self.assertIn("Figure S2 (published in the paper)", pub_info["pages"][4]["text"])
        self.assertIn("Compare with Figure S2 in the paper", pub_info["pages"][5]["text"])
        self.assertIn("https://pmc.ncbi.nlm.nih.gov/articles/PMC12345678/#figs2", pub_info["pages"][5]["uris"])

        # Verify `review.pdf` manifest & PDF pair `figs2b-published.png` 1:1 with `figs2b.png` in canonical order
        rev_manifest = figures.build_manifest(reg, pk, review=True)
        self.assertEqual([f["number"] for f in rev_manifest["figures"]], expected_figs)
        rev_rids = [p["id"] for f in rev_manifest["figures"] for p in f["panels"]]
        self.assertEqual(
            rev_rids,
            ["fig2ab", "figs2b", "figs2c", "figs3a", "figs3b", "figs4ac", "figs5ad", "figs6ac", "figs7ac", "figs8ab", "figs8cd", "figs9a"],
        )
        figs2b_panel = next(p for f in rev_manifest["figures"] for p in f["panels"] if p["id"] == "figs2b")
        self.assertTrue(str(figs2b_panel["ref_crop_path"]).endswith("/figs2b-published.png"), figs2b_panel)

        rev_res = figures.build_pdf(reg, pk, review=True)
        rev_info = inspect_pdf(Path(rev_res["path"]))
        rev_p2_txt = " ".join(rev_info["pages"][1]["text"].split())
        self.assertLess(rev_p2_txt.index("Figure 2A-B (fig2ab)"), rev_p2_txt.index("Figure S2B (figs2b)"))
        # Page 2 holds fig2ab (no ref crop -> 1 image) + figs2b (ref crop + l1 -> 2 images) = 3 distinct XObject images
        self.assertEqual(rev_p2_txt.count("No published crop in refs/"), 1)
        self.assertEqual(rev_info["pages"][1]["images"], 3)

        gal_dir = ops.gallery(reg, pk)
        gal_json = json.loads((gal_dir / "gallery.json").read_text(encoding="utf-8"))
        self.assertEqual([p["recipe"] for p in gal_json["panels"]], rev_rids)
        gal_s2b = next(p for p in gal_json["panels"] if p["recipe"] == "figs2b")
        self.assertEqual([Path(x).name for x in gal_s2b["published"]], ["figs2b-published.png"])
        self.assertEqual([Path(x).name for x in gal_s2b["ours"]], ["figs2b.png"])
        gal_html = (gal_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("figs2b-published.png", gal_html)
        self.assertNotIn("figs2bc-published.png", gal_html)
        self.assertLess(gal_html.index("<code>fig2ab</code>"), gal_html.index("<code>figs2b</code>"))
        self.assertLess(gal_html.index("<code>figs8ab</code>"), gal_html.index("<code>figs8cd</code>"))
        self.assertLess(gal_html.index("<code>figs8cd</code>"), gal_html.index("<code>figs9a</code>"))

        # 4. Verify `site.build` renders Figure 1..2 then Figure S1..S9 in canonical order on HTML, Markdown, and checks
        sdir = self.tmp / "supp-site"
        site.build(reg, out=sdir, base_url="https://runpapers.com", include_unreleased=True)
        p_html = (sdir / "papers" / pk.slug / "index.html").read_text(encoding="utf-8")
        p_md = (sdir / "papers" / pk.slug / "index.md").read_text(encoding="utf-8")
        p_checks_html = (sdir / "papers" / pk.slug / "checks" / "index.html").read_text(encoding="utf-8")
        papers_idx_html = (sdir / "papers" / "index.html").read_text(encoding="utf-8")

        self.assertIn('<span class="panel-count"><b>27</b>figure panels</span>', papers_idx_html)
        self.assertNotIn("Other panels", p_html)
        self.assertIn(
            "27 of 31 figure panels (9 of 11 main and supplemental figures), each rebuilt from the original data.",
            p_html,
        )
        # Starter copy-prompt keeps raw `pack.toml` order (`Figure S9A-D` first here) for exact `usertest.py` parity
        self.assertIn("Then reproduce Figure S9A-D and show it to me", p_html)
        self.assertIn("Then reproduce Figure S9A-D and show it to me", p_md)

        html_headings = [p_html.index(f"<h3><b>Figure {fn}</b>") for fn in expected_figs]
        self.assertEqual(html_headings, sorted(html_headings))
        self.assertIn("<b>Figure S2</b>Bulk amplification length and GC bias</h3>", p_html)
        self.assertIn("<b>Figure S3</b>CCF registration and Allen ISH correlation</h3>", p_html)
        self.assertIn("<b>S2B</b>Transcript length distribution", p_html)
        self.assertIn("<b>S8C, D</b>Cortical IT pseudotime trajectories", p_html)
        # Within Figure S8, S8A-B renders ahead of S8C, D even though figs8cd preceded figs8ab in pack.toml
        self.assertLess(p_html.index("<b>S8A-B</b>"), p_html.index("<b>S8C, D</b>"))
        # Per-panel compute table (`rec_rows`) orders main before supplemental and S8A-B before S8C, D before S9A-D
        rec_tbl_positions = [p_html.index(f"<tr><td>{rid}</td>") for rid in rev_rids]
        self.assertEqual(rec_tbl_positions, sorted(rec_tbl_positions))

        # Markdown twin `## Figures it reproduces` and `checks/index.html` follow identical canonical recipe order
        md_rec_positions = [p_md.index(f"- `{rid}` (") for rid in rev_rids]
        self.assertEqual(md_rec_positions, sorted(md_rec_positions))
        chk_rec_positions = [p_checks_html.index(f'<section id="{rid}"') for rid in rev_rids]
        self.assertEqual(chk_rec_positions, sorted(chk_rec_positions))

        self.assertIn("reproduce 27 of 31 figure panels from the original public data", p_md)
        pos_md_f1 = p_md.index("- **Figure 1 (not reproduced):** 1A-B (")
        pos_md_s1 = p_md.index("- **Figure S1 (not reproduced):** S1 (")
        self.assertLess(pos_md_f1, pos_md_s1)

        # Suffixed recipe ID with qualified panel string (`panel = "Figure S3B(i-ii)"`, `id = "figs3b_fov"`) still triggers `figures.overlap` on `S3B`
        (d_pk / "recipes" / "figs3b_fov.py").write_text("pass\n", encoding="utf-8")
        (d_pk / "pack.toml").write_text(
            (d_pk / "pack.toml").read_text(encoding="utf-8").replace(
                'id = "figs3b"\ntitle = "Nissl anatomical overlay"\npanel = "Figure S3B"\nscript = "recipes/figs3b.py"',
                'id = "figs3b_fov"\ntitle = "Nissl anatomical overlay"\npanel = "Figure S3B(i-ii)"\nscript = "recipes/figs3b_fov.py"',
            ),
            encoding="utf-8",
        )
        (d_pk / "targets.toml").write_text(
            (d_pk / "targets.toml").read_text(encoding="utf-8").replace('recipe = "figs3b"', 'recipe = "figs3b_fov"'),
            encoding="utf-8",
        )
        (d_pk / "figures.toml").write_text('[[not_reproduced]]\npanels = "S3B"\nreason = "Overlaps figs3b_fov"\n', encoding="utf-8")
        pk_qual_ov = reg.pack(doi)
        ov_codes = [c for sev, c, _ in spec.lint(pk_qual_ov, expected_dir=pk_qual_ov.dir) if sev == "error"]
        self.assertIn("figures.overlap", ov_codes, ov_codes)


if __name__ == "__main__":
    unittest.main()
