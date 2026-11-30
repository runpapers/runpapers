"""Offline tests for `figures.toml`, `rp figures`, `review.pdf`, and release PDF integration (Spec 013)."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from runpapers import cli, data, figures, ids, ops, release, spec, verify  # noqa: E402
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
        self._tmp = tempfile.TemporaryDirectory(prefix="rp-fig-test-")
        self.tmp = Path(self._tmp.name)
        self.saved_env = {
            k: os.environ.get(k)
            for k in ("RUNPAPERS_HOME", "RUNPAPERS_CACHE", "RUNPAPERS_REFS", "RUNPAPERS_NO_CAP", "RUNPAPERS_FONT_CACHE")
        }
        os.environ["RUNPAPERS_CACHE"] = str(self.tmp / "cache")
        os.environ["RUNPAPERS_NO_CAP"] = "1"
        os.environ.pop("RUNPAPERS_REFS", None)
        os.environ.pop("RUNPAPERS_FONT_CACHE", None)

    def tearDown(self):
        for k, v in self.saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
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
                "import runpapers.registry, runpapers.figures, runpapers.spec, runpapers.release, runpapers.cli; "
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

        # Clean `rp release build` writes `...-v0.1.0-figures.pdf` next to `.zip` (NOT inside `.zip`) and records SHA-256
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
            self.assertFalse(any(n.endswith(".pdf") for n in zf.namelist()), zf.namelist())

        rel_ledger = verify.record(pk, "release")
        self.assertEqual(rel_ledger["releases"][-1]["figures_pdf"], expected_pdf_name)
        self.assertEqual(rel_ledger["releases"][-1]["figures_pdf_sha256"], sha256_file(pdf_on_disk))


if __name__ == "__main__":
    unittest.main()
