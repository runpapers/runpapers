"""Tests for published-snapshot continuity across main edits, archive/tag materialization, and rp get version pinning."""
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
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from runpapers import cli, ids, ops, release, site, spec, stats, usertest, verify, workspace  # noqa: E402
from runpapers.registry import Registry, write_json  # noqa: E402

CSV_BYTES = b"donor,group,n\nd1,A,10\nd1,B,30\nd2,A,20\nd2,B,20\n"
PNG_V010 = b"\x89PNG\r\n\x1a\nV010_PUBLISHED_FIGURE_BYTES"
PNG_HPC_V010 = b"\x89PNG\r\n\x1a\nV010_PUBLISHED_HPC_CLUSTER_PNG"

RECIPE_V010 = textwrap.dedent(f"""\
    import csv, json, os
    from pathlib import Path
    rows = list(csv.DictReader(open(Path(os.environ["RP_DATA_DIR"]) / "counts.csv")))
    tot = sum(int(r["n"]) for r in rows)
    out = Path(os.environ["RP_OUT_DIR"])
    (out / "metrics.json").write_text(json.dumps({{"n_total": tot}}))
    (out / "figure.png").write_bytes({PNG_V010!r})
""")

TARGETS_TOML = """\
[[target]]
recipe = "fig1"
metric = "n_total"
expected = 80
tolerance = { exact = true }
source = "Table S1"
"""


class ReleasesV2SnapshotTests(unittest.TestCase):
    DOI_PUB = "10.9999/released.snapshot.2026"
    DOI_DRAFT = "10.9999/draft.unpublished.2026"

    def setUp(self):
        self._saved = {
            k: os.environ.get(k)
            for k in (
                "RUNPAPERS_HOME",
                "RUNPAPERS_CACHE",
                "RUNPAPERS_CONFIG",
                "RUNPAPERS_NO_CAP",
                "RUNPAPERS_BASE",
                "RUNPAPERS_STATS",
                "RUNPAPERS_INTAKE",
                "RUNPAPERS_RP_CMD",
            )
        }
        for k in ("RUNPAPERS_STATS", "RUNPAPERS_INTAKE", "RUNPAPERS_BASE", "RUNPAPERS_RP_CMD"):
            os.environ.pop(k, None)

        self.tmp = Path(tempfile.mkdtemp(prefix="rp-rel-v2-"))
        self.root = self.tmp / "reg"
        (self.root / "papers").mkdir(parents=True)
        (self.root / "collections").mkdir()
        (self.root / "runpapers.toml").write_text(
            'name = "RunPapers"\n[publish]\ngithub_repo = "runpapers/runpapers"\n'
        )
        shutil.copytree(ROOT / "vocab", self.root / "vocab")

        os.environ["RUNPAPERS_HOME"] = str(self.root)
        os.environ["RUNPAPERS_CACHE"] = str(self.tmp / "cache")
        os.environ["RUNPAPERS_CONFIG"] = str(self.tmp / "config")
        os.environ["RUNPAPERS_NO_CAP"] = "1"
        self.reg = Registry(self.root)

        self._create_pack(
            self.DOI_PUB,
            pmid="12121212",
            title="Published primate striatal atlas",
            publish=True,
        )
        self._create_pack(
            self.DOI_DRAFT,
            pmid="34343434",
            title="Unpublished caudate draft",
            publish=False,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _pack_toml_text(self, doi, pmid, title, version="0.1.0", summary=None, extra_recipes=""):
        use_sum = summary or f"Published summary v{version} for {title}"
        return (
            f'spec = "runpapers/0.2"\n'
            f'[paper]\n'
            f'doi = "{doi}"\n'
            f'pmid = "{pmid}"\n'
            f'title = {json.dumps(title)}\n'
            f'first_author = "Ada Lovelace"\n'
            f'journal = "Cell"\n'
            f'year = 2026\n'
            f'license = "CC-BY-4.0"\n'
            f'[pack]\n'
            f'version = "{version}"\n'
            f'summary = {json.dumps(use_sum)}\n'
            f'license = "CC-BY-4.0"\n'
            f'maintainers = [{{ name = "RunPapers" }}]\n'
            f'[profile]\n'
            f'key_genes = ["DRD2"]\n'
            f'cell_types = ["D2 SPN"]\n'
            f'[[data]]\n'
            f'id = "counts"\n'
            f'title = "Donor counts"\n'
            f'url = "https://example.org/counts.csv"\n'
            f'size = {len(CSV_BYTES)}\n'
            f'md5 = "{hashlib.md5(CSV_BYTES).hexdigest()}"\n'
            f'source = "Public Archive"\n'
            f'license = "CC-BY-4.0"\n'
            f'[[recipes]]\n'
            f'id = "fig1"\n'
            f'title = "Donor counts panel"\n'
            f'panel = "Figure 1B"\n'
            f'script = "recipes/fig1.py"\n'
            f'data = ["counts"]\n'
            f'needs = {{ memory_gb = 4, gpu = false, minutes = 2 }}\n'
            f'{extra_recipes}'
        )

    def _skill_text(self, doi, title, extra_guardrail="Aggregate counts per donor."):
        return (
            f"---\nname: {ids.skill_name(doi)}\ndescription: Instructions for {title}\n---\n"
            f"# {title}\n"
            f"## What this paper did and found\nProfiled human striatal donors.\n"
            f"## Data\ncounts.csv holds donor counts.\n"
            f"## Recipes\nfig1 reproduces Figure 1B.\n"
            f"## Guardrails\nDonors, not cells, are the replicates. {extra_guardrail}\n"
            f"## Answering new questions\nCheck per-donor variance.\n"
        )

    def _questions_text(self, prefix="Published question"):
        return "".join(
            f'[[question]]\nid = "q{i}"\nask = "{prefix} {i}?"\nanswer = {i}\n'
            f'tolerance = {{ exact = true }}\nsource = "Table S1"\n'
            for i in range(1, 4)
        )

    def _create_pack(self, doi, *, pmid, title, publish):
        d = self.reg.pack_dir(doi)
        (d / "recipes").mkdir(parents=True, exist_ok=True)
        (d / "evals").mkdir(exist_ok=True)
        (d / "pack.toml").write_text(self._pack_toml_text(doi, pmid, title, version="0.1.0"))
        (d / "targets.toml").write_text(TARGETS_TOML)
        (d / "SKILL.md").write_text(self._skill_text(doi, title, extra_guardrail="PUBLISHED_V010_GUARDRAIL."))
        (d / "evals" / "questions.toml").write_text(self._questions_text("Published v0.1.0 question"))
        (d / "recipes" / "fig1.py").write_text(RECIPE_V010)
        (d / "tags.toml").write_text(
            'species = ["Human"]\n'
            'tissue_cell = ["Putamen"]\n'
            'data_type = ["Single-nucleus multiome"]\n'
        )

        cache = Path(os.environ["RUNPAPERS_CACHE"]) / "data" / ids.doi_relpath(doi)
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "counts.csv").write_bytes(CSV_BYTES)

        pk = self.reg.pack(doi)
        l1_dir = ops.l1_out(self.reg, pk)
        self.assertTrue(verify.run_l1(pk, ci=False, quiet=True, keep_out=l1_dir)["pass"])
        verify.record_review(pk, "pass", "reviewer")
        verify.record_signoff(pk, "approve", "RunPapers")
        h = pk.content_hash()
        write_json(d / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "seconds": 180, "version": "0.1.0", "pack_hash": h, "at": "2026-11-25T10:00:00Z"},
                {"agent": "agy", "family": "google", "pass": True, "seconds": 240, "version": "0.1.0", "pack_hash": h, "at": "2026-11-25T10:05:00Z"},
            ]
        })
        if publish:
            release.build(self.reg, pk)
            rel_rec = json.loads((d / "verify" / "release.json").read_text())
            rel_rec["releases"][-1]["published"] = {
                "zenodo": {
                    "at": "2026-11-25T12:00:00Z",
                    "deposition_id": 1010101,
                    "doi": "10.5281/zenodo.1010101",
                    "concept_doi": "10.5281/zenodo.1010100",
                    "url": "https://zenodo.org/records/1010101",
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
        return pk

    def _edit_pack_on_main_to_unreleased_v011(self):
        d = self.reg.pack_dir(self.DOI_PUB)
        extra_rec = (
            '[[recipes]]\n'
            'id = "draft_fig2"\n'
            'title = "Unreleased panel"\n'
            'panel = "Figure 2A"\n'
            'script = "recipes/draft_fig2.py"\n'
            'data = ["counts"]\n'
            'needs = { memory_gb = 4, gpu = false, minutes = 2 }\n'
        )
        (d / "pack.toml").write_text(
            self._pack_toml_text(
                self.DOI_PUB,
                "12121212",
                "Published primate striatal atlas",
                version="0.1.1",
                summary="UNRELEASED_V011_DRAFT_SUMMARY",
                extra_recipes=extra_rec,
            )
        )
        (d / "recipes" / "draft_fig2.py").write_text("# unreleased draft recipe\n")
        (d / "SKILL.md").write_text(
            self._skill_text(
                self.DOI_PUB,
                "Published primate striatal atlas",
                extra_guardrail="UNRELEASED_V011_DRAFT_SKILL_LINE.",
            )
        )
        (d / "evals" / "questions.toml").write_text(self._questions_text("UNRELEASED_V011_QUESTION"))
        # Overwrite build/l1 figure on main to prove site.build reads the frozen 0.1.0 release zip, not live build/l1.
        l1_fig = ops.l1_out(self.reg, self.reg.pack(self.DOI_PUB)) / "fig1" / "figure.png"
        l1_fig.write_bytes(b"\x89PNG\r\n\x1a\nUNRELEASED_L1_WORKING_TREE_PNG")
        # Also update tags.toml (outside content_hash) to confirm live tag curation still flows through.
        (d / "tags.toml").write_text(
            'species = ["Human", "Marmoset"]\n'
            'tissue_cell = ["Putamen"]\n'
            'data_type = ["Single-nucleus multiome"]\n'
        )

    def test_editing_skill_md_on_main_keeps_released_pack_available_with_published_files_and_doi(self):
        pk_v010 = self.reg.pack(self.DOI_PUB)
        h_v010 = pk_v010.content_hash()
        lp_before = release.latest_published(pk_v010)
        self.assertIsNotNone(lp_before)
        self.assertTrue(lp_before["is_current"])
        self.assertFalse(lp_before["update_in_progress"])
        self.assertEqual(lp_before["version"], "0.1.0")

        # Edit SKILL.md, pack.toml, evals, and build/l1 figure on main without publishing 0.1.1 yet.
        self._edit_pack_on_main_to_unreleased_v011()
        pk_edited = self.reg.pack(self.DOI_PUB)
        self.assertNotEqual(pk_edited.content_hash(), h_v010)

        # Readiness and current() remain bound to current content_hash() so 0.1.1 still needs full verification & sign-off.
        self.assertIsNone(release.current(pk_edited))
        self.assertIsNone(release.published(pk_edited))
        self.assertFalse(release.readiness(self.reg, pk_edited)["ready"])

        # latest_published() still returns 0.1.0 with update_in_progress=True.
        lp_after = release.latest_published(pk_edited)
        self.assertIsNotNone(lp_after)
        self.assertEqual(lp_after["version"], "0.1.0")
        self.assertEqual(lp_after["pack_hash"], h_v010)
        self.assertEqual(lp_after["doi"], "10.5281/zenodo.1010101")
        self.assertEqual(lp_after["concept_doi"], "10.5281/zenodo.1010100")
        self.assertFalse(lp_after["is_current"])
        self.assertTrue(lp_after["update_in_progress"])

        # Public status in stats stays Available (never flips to In progress when main moves ahead) and pulls Zenodo stats.
        pub_statuses = stats.collect_public_statuses(self.reg)
        self.assertEqual(pub_statuses[self.DOI_PUB]["status"], "Available")
        self.assertEqual(pub_statuses[self.DOI_DRAFT]["status"], "In progress")

        stats_res = stats.pull(
            self.reg,
            date_str="2026-11-26",
            stats_dir=self.tmp / "stats-dir",
            out_path=self.root / "build" / "stats.json",
            env={"CLOUDFLARE_API_TOKEN": "", "CLOUDFLARE_ACCOUNT_ID": ""},
            http_fn=lambda url, **kw: (
                (200, json.dumps({"stats": {"unique_downloads": 17}}))
                if "zenodo.org/api/records/1010101" in url
                else (200, "[]" if "releases" in url else "{}")
            ),
        )
        compiled = json.loads(Path(stats_res["stats_file"]).read_text())
        self.assertEqual(compiled["papers"][self.DOI_PUB]["status"], "Available")
        self.assertEqual(compiled["papers"][self.DOI_PUB]["downloads_breakdown"]["zenodo"], 17)

        # Build the public website: the pack stays Available serving 0.1.0's exact files, figures, and Zenodo DOI.
        sdir, n = site.build(self.reg, out=self.tmp / "site-after-edit", base_url="https://runpapers.com")
        self.assertEqual(n, 1)
        slug = ids.doi_slug(self.DOI_PUB)
        pdir = sdir / "papers" / slug

        shipped_skill = (pdir / "pack" / "SKILL.md").read_text()
        self.assertIn("PUBLISHED_V010_GUARDRAIL.", shipped_skill)
        self.assertNotIn("UNRELEASED_V011_DRAFT_SKILL_LINE", shipped_skill)
        self.assertFalse((pdir / "pack" / "recipes" / "draft_fig2.py").exists())

        pack_json = json.loads((pdir / "pack.json").read_text())
        self.assertEqual(pack_json["version"], "0.1.0")
        self.assertEqual(pack_json["pack_hash"], h_v010)
        self.assertFalse(any(f["path"].startswith("evals/") for f in pack_json["files"]))

        fig_path = pdir / "figures" / "fig1-figure.png"
        self.assertTrue(fig_path.is_file())
        self.assertEqual(fig_path.read_bytes(), PNG_V010)

        phtml = (pdir / "index.html").read_text()
        pmd = (pdir / "index.md").read_text()
        agent_md = (pdir / "AGENT.md").read_text()
        idx_json = json.loads((sdir / "index.json").read_text())
        srch_json = json.loads((sdir / "papers" / "search.json").read_text())

        self.assertIn("10.5281/zenodo.1010101", phtml)
        self.assertIn("10.5281/zenodo.1010101", pmd)
        self.assertIn("Version v0.1.0 (an update is being checked).", phtml)
        self.assertIn("Version v0.1.0 (an update is being checked).", pmd)
        self.assertIn("Matches 1 of 1 number checked from the paper.", phtml)
        self.assertIn("Published v0.1.0 question 1?", phtml)
        self.assertIn("version 0.1.0", agent_md)

        # Live tags.toml curation outside content_hash() still updates index.json and search.json.
        self.assertEqual(idx_json["papers"][0]["version"], "0.1.0")
        self.assertEqual(idx_json["papers"][0]["tags"]["species"], ["Human", "Marmoset"])
        self.assertEqual(idx_json["papers"][0]["releases"][0]["version"], "0.1.0")
        self.assertEqual(idx_json["papers"][0]["releases"][0]["pack_hash"], h_v010)
        srch_avail = [e for e in srch_json["entries"] if e["doi"] == self.DOI_PUB][0]
        self.assertEqual(srch_avail["status"], "available")
        self.assertIn("Marmoset", srch_avail["tags"]["species"])

        # Zero unreleased strings or forbidden stage/badge/tier tokens leak anywhere in the built site.
        forbidden = re.compile(r"UNRELEASED_|agent-tested|reproduces:|badge|\bstage\b|\blite\b|\btier\b", re.I)
        for p in sorted(sdir.rglob("*")):
            if p.is_file() and p.suffix not in (".png", ".woff2", ".ico"):
                m = forbidden.search(p.read_text(errors="ignore"))
                self.assertIsNone(m, f"unexpected {m.group(0)!r} in {p.relative_to(sdir)}" if m else "")

    def test_clean_published_pack_on_fresh_ci_runner_fetches_hpc_figures_and_survives_transient_l1_failure(self):
        # Build a clean published pack (`is_current == True`) containing a GPU/HPC recipe whose figure lives only in the release zip.
        doi_hpc = "10.9999/clean.hpc.launch.2026"
        d = self.reg.pack_dir(doi_hpc)
        (d / "recipes").mkdir(parents=True, exist_ok=True)
        (d / "evals").mkdir(exist_ok=True)
        hpc_extra = (
            '[[recipes]]\n'
            'id = "fig_hpc"\n'
            'title = "Cluster GPU integration panel"\n'
            'panel = "Figure 4C"\n'
            'script = "recipes/fig_hpc.py"\n'
            'data = ["counts"]\n'
            'needs = { memory_gb = 64, gpu = true, minutes = 90 }\n'
        )
        (d / "pack.toml").write_text(self._pack_toml_text(doi_hpc, "56565656", "Clean HPC launch atlas", extra_recipes=hpc_extra))
        (d / "targets.toml").write_text(
            TARGETS_TOML
            + '\n[[target]]\nrecipe = "fig_hpc"\nmetric = "cluster_score"\nexpected = 42\ntolerance = { exact = true }\nsource = "Fig 4C"\n'
        )
        (d / "SKILL.md").write_text(self._skill_text(doi_hpc, "Clean HPC launch atlas"))
        (d / "evals" / "questions.toml").write_text(self._questions_text("HPC question"))
        (d / "recipes" / "fig1.py").write_text(RECIPE_V010)
        (d / "recipes" / "fig_hpc.py").write_text("# runs on GPU cluster\n")
        (d / "tags.toml").write_text('species = ["Human"]\n')

        cache_data = Path(os.environ["RUNPAPERS_CACHE"]) / "data" / ids.doi_relpath(doi_hpc)
        cache_data.mkdir(parents=True, exist_ok=True)
        (cache_data / "counts.csv").write_bytes(CSV_BYTES)

        pk = self.reg.pack(doi_hpc)
        l1_out_dir = ops.l1_out(self.reg, pk)
        verify.run_l1(pk, ci=True, quiet=True, keep_out=l1_out_dir)

        # Record HPC output for fig_hpc, earn review + signoff + usertest, and freeze + publish 0.1.0.
        ext_hpc = self.tmp / "hpc-out" / "fig_hpc"
        ext_hpc.mkdir(parents=True)
        (ext_hpc / "metrics.json").write_text(json.dumps({"cluster_score": 42}))
        (ext_hpc / "hpc_umap.png").write_bytes(PNG_HPC_V010)
        self.assertTrue(verify.record_run(pk, ext_hpc.parent, where="hpc", keep_out=l1_out_dir)["pass"])
        verify.record_review(pk, "pass", "reviewer")
        verify.record_signoff(pk, "approve", "RunPapers")
        h_clean = pk.content_hash()
        write_json(d / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "seconds": 120, "version": "0.1.0", "pack_hash": h_clean, "at": "2026-11-25T10:00:00Z"},
                {"agent": "codex", "family": "openai", "pass": True, "seconds": 150, "version": "0.1.0", "pack_hash": h_clean, "at": "2026-11-25T10:05:00Z"},
            ]
        })
        pub_pk = self.reg.pack(self.DOI_PUB)
        pub_zip_bytes = (release.release_dir(self.reg, pub_pk, "0.1.0") / f"runpapers-{pub_pk.slug}-v0.1.0.zip").read_bytes()
        rel_entry = release.build(self.reg, pk)
        zip_bytes = (release.release_dir(self.reg, pk, "0.1.0") / rel_entry["zip"]).read_bytes()
        rel_rec = json.loads((d / "verify" / "release.json").read_text())
        rel_rec["releases"][-1]["published"] = {
            "github": {"at": "2026-11-25T12:00:00Z", "tag": f"pack/{pk.slug}/v0.1.0", "url": f"https://github.com/runpapers/runpapers/releases/tag/pack/{pk.slug}/v0.1.0"},
            "zenodo": {"at": "2026-11-25T12:01:00Z", "doi": "10.5281/zenodo.2020202", "url": "https://zenodo.org/records/2020202"},
        }
        write_json(d / "verify" / "release.json", rel_rec)

        # Simulate a fresh CI runner: `is_current` is STILL True (`pack.toml`/`SKILL.md` untouched!),
        # git-ignored `build/` (`build/l1/` and `build/release/`) is completely absent, AND a transient upstream
        # timeout during `rp verify` overwrote working-tree `verify/l1.json` with `"pass": False`!
        shutil.rmtree(self.root / "build")
        write_json(d / "verify" / "l1.json", {"level": "L1", "pack_hash": h_clean, "version": "0.1.0", "pass": False, "recipes": {}})

        pk_ci = self.reg.pack(doi_hpc)
        lp_ci = release.latest_published(pk_ci)
        self.assertTrue(lp_ci["is_current"])
        self.assertFalse(lp_ci["update_in_progress"])

        with mock.patch(
            "runpapers.release._default_asset_get",
            side_effect=lambda u: zip_bytes if pk.slug in u else pub_zip_bytes,
        ):
            ci_site, _ = site.build(self.reg, out=self.tmp / "ci-clean-site", base_url="https://runpapers.com")

        pdir_ci = ci_site / "papers" / pk_ci.slug
        self.assertEqual((pdir_ci / "figures" / "fig1-figure.png").read_bytes(), PNG_V010)
        self.assertEqual((pdir_ci / "figures" / "fig_hpc-hpc_umap.png").read_bytes(), PNG_HPC_V010)
        phtml_ci = (pdir_ci / "index.html").read_text()
        self.assertIn("cluster_score", phtml_ci)
        self.assertIn("Matches 1 of 1 number checked from the paper.", phtml_ci)
        # Because is_current is True (no unpublished edits on main), the update-in-progress banner is NOT shown.
        self.assertNotIn("an update is being checked", phtml_ci)

    def test_rp_get_without_version_fetches_latest_published_never_unreleased_main(self):
        pk_v010 = self.reg.pack(self.DOI_PUB)
        h_v010 = pk_v010.content_hash()
        zip_v010_bytes = (release.release_dir(self.reg, pk_v010, "0.1.0") / f"runpapers-{pk_v010.slug}-v0.1.0.zip").read_bytes()
        self._edit_pack_on_main_to_unreleased_v011()

        # Simulate clean CI/user PATH where `rp` binary is NOT installed (`shutil.which("rp") -> None`).
        real_which = shutil.which
        with mock.patch("shutil.which", side_effect=lambda cmd: None if cmd == "rp" else real_which(cmd)):
            # 1. Inside a local registry checkout, `rp get <doi>` without --unreleased gets published 0.1.0, never main!
            ws_local = self.tmp / "ws-local-default"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                cli.main(["get", "--json", self.DOI_PUB, "--dir", str(ws_local)])
            self.assertIn("PUBLISHED_V010_GUARDRAIL.", (ws_local / "SKILL.md").read_text())
            self.assertNotIn("UNRELEASED_V011", (ws_local / "SKILL.md").read_text())
            self.assertFalse((ws_local / "recipes" / "draft_fig2.py").exists())
            self.assertIn("uvx runpapers run", (ws_local / "AGENTS.md").read_text())
            ws_local_meta = json.loads((ws_local / ".runpapers.json").read_text())
            self.assertEqual(ws_local_meta["version"], "0.1.0")
            self.assertEqual(ws_local_meta["pack_hash"], h_v010)
            self.assertFalse((ws_local / "evals").exists())

            # Pinned `--version 0.1.0` and `<doi>@0.1.0` also fetch 0.1.0 cleanly.
            ws_pinned, _ = workspace.get(f"{self.DOI_PUB}@0.1.0", dest=self.tmp / "ws-pinned", quiet=True)
            self.assertEqual(json.loads((ws_pinned / ".runpapers.json").read_text())["pack_hash"], h_v010)
            self.assertIn("uvx runpapers run", (ws_pinned / "AGENTS.md").read_text())

            # 2. Remote HTTP `rp get` (outside registry) against built site also gets published 0.1.0 with identical canonical pack_hash.
            sdir, _ = site.build(self.reg, out=self.tmp / "site-http", base_url="http://127.0.0.1")
            httpd = site.serve(sdir, port=0, quiet=True)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{httpd.server_address[1]}"
                saved_home = os.environ.pop("RUNPAPERS_HOME", None)
                old_cwd = os.getcwd()
                try:
                    os.chdir(self.tmp)
                    ws_remote, _ = workspace.get("12121212", dest=self.tmp / "ws-remote", source=url, quiet=True)
                    self.assertIn("PUBLISHED_V010_GUARDRAIL.", (ws_remote / "SKILL.md").read_text())
                    self.assertNotIn("UNRELEASED_V011", (ws_remote / "SKILL.md").read_text())
                    ws_remote_meta = json.loads((ws_remote / ".runpapers.json").read_text())
                    self.assertEqual(ws_remote_meta["version"], "0.1.0")
                    self.assertEqual(ws_remote_meta["pack_hash"], h_v010)
                    self.assertEqual(ws_remote_meta["pack_hash"], ws_local_meta["pack_hash"])

                    # Remote pinned `<doi>@<historical_ver>` verifies `zip_sha256` from index.json["papers"][0]["releases"]
                    # and rejects tampered/corrupted zip bytes or unknown versions!
                    idx_path = sdir / "index.json"
                    idx_obj = json.loads(idx_path.read_text())
                    idx_obj["papers"][0]["version"] = "0.2.0"
                    idx_path.write_text(json.dumps(idx_obj, indent=1))

                    real_fetch = workspace._fetch_bytes

                    def tampered_fetch(fetch_url, action=None):
                        if fetch_url.startswith("https://github.com/"):
                            return b"TAMPERED_GITHUB_RELEASE_ZIP"
                        return real_fetch(fetch_url, action=action)

                    with mock.patch("runpapers.workspace._fetch_bytes", side_effect=tampered_fetch):
                        with self.assertRaises(SystemExit) as ctx_bad_zip:
                            workspace.get(f"{self.DOI_PUB}@0.1.0", dest=self.tmp / "ws-tampered-pin", source=url, quiet=True)
                    self.assertIn("failed SHA-256 verification", str(ctx_bad_zip.exception))

                    with self.assertRaises(SystemExit) as ctx_unknown_ver:
                        workspace.get(f"{self.DOI_PUB}@9.9.9", dest=self.tmp / "ws-unknown-pin", source=url, quiet=True)
                    self.assertIn("has no published release", str(ctx_unknown_ver.exception))

                    def valid_fetch(fetch_url, action=None):
                        if fetch_url.startswith("https://github.com/"):
                            return zip_v010_bytes
                        return real_fetch(fetch_url, action=action)

                    with mock.patch("runpapers.workspace._fetch_bytes", side_effect=valid_fetch):
                        ws_hist, _ = workspace.get(f"{self.DOI_PUB}@0.1.0", dest=self.tmp / "ws-valid-pin", source=url, quiet=True)
                    self.assertIn("PUBLISHED_V010_GUARDRAIL.", (ws_hist / "SKILL.md").read_text())
                    self.assertEqual(json.loads((ws_hist / ".runpapers.json").read_text())["pack_hash"], h_v010)
                finally:
                    os.chdir(old_cwd)
                    if saved_home is not None:
                        os.environ["RUNPAPERS_HOME"] = saved_home
            finally:
                httpd.shutdown()
                httpd.server_close()

        # 3. `rp get` on an unpublished pack inside the local registry refuses cleanly unless --unreleased is passed.
        with self.assertRaises(SystemExit) as ctx_unpub:
            workspace.get(self.DOI_DRAFT, dest=self.tmp / "ws-should-fail", quiet=True)
        self.assertIn("has no published release yet", str(ctx_unpub.exception))
        self.assertIn("--unreleased", str(ctx_unpub.exception))

        # 4. Passing `--unreleased` gets the current working tree (including `recipes/draft_fig2.py`), AND re-running
        # default `rp get` into that same workspace cleans out `draft_fig2.py` while preserving `analyses/`!
        ws_refresh = self.tmp / "ws-refresh"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["get", "--json", "--unreleased", self.DOI_PUB, "--dir", str(ws_refresh)])
        self.assertIn("UNRELEASED_V011_DRAFT_SKILL_LINE.", (ws_refresh / "SKILL.md").read_text())
        self.assertTrue((ws_refresh / "recipes" / "draft_fig2.py").is_file())
        (ws_refresh / "analyses" / "my_note.py").write_text("# user script\n")

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["get", "--json", self.DOI_PUB, "--dir", str(ws_refresh)])
        self.assertIn("PUBLISHED_V010_GUARDRAIL.", (ws_refresh / "SKILL.md").read_text())
        self.assertFalse((ws_refresh / "recipes" / "draft_fig2.py").exists())
        self.assertTrue((ws_refresh / "analyses" / "my_note.py").is_file())
        self.assertEqual(json.loads((ws_refresh / ".runpapers.json").read_text())["pack_hash"], h_v010)

        # 5. `site.build(..., include_unreleased=True)` (used by `usertest.run()`) serves the 0.1.1 candidate!
        preview_dir, n_prev = site.build(
            self.reg, out=self.tmp / "site-usertest-preview", base_url="http://127.0.0.1", include_unreleased=True
        )
        self.assertEqual(n_prev, 2)
        cand_skill = (preview_dir / ids.page_path(self.DOI_PUB) / "pack" / "SKILL.md").read_text()
        self.assertIn("UNRELEASED_V011_DRAFT_SKILL_LINE.", cand_skill)
        self.assertNotEqual(
            json.loads((preview_dir / ids.page_path(self.DOI_PUB) / "pack.json").read_text())["pack_hash"],
            h_v010,
        )
        prompt = usertest.harness_prompt(self.reg.pack(self.DOI_PUB).card(), "http://127.0.0.1", self.reg.pack(self.DOI_PUB).evals)
        self.assertIn("UNRELEASED_V011_QUESTION 1?", prompt)

    def test_ci_release_zip_download_sha256_verification_git_tag_fallback_and_hold(self):
        pk_v010 = self.reg.pack(self.DOI_PUB)
        ver_dir = release.release_dir(self.reg, pk_v010, "0.1.0")
        zip_bytes = (ver_dir / f"runpapers-{pk_v010.slug}-v0.1.0.zip").read_bytes()

        # Commit v0.1.0 to git and tag `pack/<slug>/v0.1.0` so we can also test the git-archive fallback.
        subprocess.run(["git", "-C", str(self.root), "init", "-b", "main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.root), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.email", "test@example.org"], check=True)
        subprocess.run(["git", "-C", str(self.root), "add", "runpapers.toml", "papers"], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-m", "v0.1.0"], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "-C", str(self.root), "tag", f"pack/{pk_v010.slug}/v0.1.0"], check=True)

        # Now edit main AND remove local build/release/ to simulate a fresh CI runner checkout!
        self._edit_pack_on_main_to_unreleased_v011()
        shutil.rmtree(self.root / "build" / "release")
        pk_edited = self.reg.pack(self.DOI_PUB)

        # 1. Tampered remote release zip is rejected before touching disk.
        with self.assertRaises(SystemExit) as ctx_tamper:
            release.materialize_published(
                self.reg,
                pk_edited,
                cache_dir=self.tmp / "rel-cache-tamper",
                http_get=lambda _u: b"CORRUPTED_ZIP_BYTES",
            )
        self.assertIn("failed SHA-256 verification", str(ctx_tamper.exception))

        # 2. Valid GitHub release zip downloads, verifies SHA-256, caches locally, and extracts pack + figures.
        seen_urls = []
        mat_dl = release.materialize_published(
            self.reg,
            pk_edited,
            cache_dir=self.tmp / "rel-cache-ok",
            http_get=lambda u: (seen_urls.append(u) or zip_bytes),
        )
        self.assertEqual(len(seen_urls), 1)
        self.assertIn(f"releases/download/pack/{pk_v010.slug}/v0.1.0/", seen_urls[0])
        self.assertIn("PUBLISHED_V010_GUARDRAIL.", (mat_dl["pack"].dir / "SKILL.md").read_text())
        self.assertEqual(
            (mat_dl["l1_root"] / ids.doi_relpath(self.DOI_PUB) / "fig1" / "figure.png").read_bytes(),
            PNG_V010,
        )

        # 3. When offline / zip unavailable, git tag `pack/<slug>/v0.1.0` fallback extracts & hash-verifies 0.1.0!
        def offline_get(_u):
            raise OSError("network disabled")

        mat_tag = release.materialize_published(
            self.reg,
            pk_edited,
            cache_dir=self.tmp / "rel-cache-tag",
            http_get=offline_get,
        )
        self.assertIn("PUBLISHED_V010_GUARDRAIL.", (mat_tag["pack"].dir / "SKILL.md").read_text())
        self.assertFalse((mat_tag["pack"].dir / "evals").exists())

        # 4. Active hold in release.json hides the pack from Available without deleting release records.
        rel_path = pk_edited.dir / "verify" / "release.json"
        rel_data = json.loads(rel_path.read_text())
        rel_data["hold"] = {"active": True, "reason": "upstream table erratum under check"}
        write_json(rel_path, rel_data)
        self.assertIsNone(release.latest_published(self.reg.pack(self.DOI_PUB)))
        self.assertEqual(stats.collect_public_statuses(self.reg)[self.DOI_PUB]["status"], "In progress")

    def test_lint_enforces_version_bump_and_changelog_after_0_1_0_and_ignores_tags_toml(self):
        import zipfile

        d = self.reg.pack_dir(self.DOI_PUB)
        pk_v010 = self.reg.pack(self.DOI_PUB)
        h_v010 = pk_v010.content_hash()
        self.assertEqual(spec.lint(pk_v010, expected_dir=d), [])

        # 1. Editing `tags.toml` stays outside `content_hash()` and never triggers version-collision or CHANGELOG errors.
        (d / "tags.toml").write_text(
            'species = ["Human", "Marmoset"]\n'
            'tissue_cell = ["Putamen", "Caudate nucleus"]\n'
            'data_type = ["Single-nucleus multiome"]\n'
        )
        pk_tags_edited = self.reg.pack(self.DOI_PUB)
        self.assertEqual(pk_tags_edited.content_hash(), h_v010)
        self.assertEqual(spec.lint(pk_tags_edited, expected_dir=d), [])

        # 2. Invalid semver strings fail `pack.version`.
        for bad_ver in ("0.0.0", "01.1.0", "0.1.0-alpha", "v0.1.1", "1.0"):
            (d / "pack.toml").write_text(self._pack_toml_text(self.DOI_PUB, "12121212", "Published primate striatal atlas", version=bad_ver))
            codes = [c for _, c, _ in spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))]
            self.assertIn("pack.version", codes, f"invalid semver {bad_ver!r} did not fail pack.version")

        # 3. Editing SKILL.md while leaving `[pack] version = "0.1.0"` fails with `pack.version_collision`.
        (d / "pack.toml").write_text(self._pack_toml_text(self.DOI_PUB, "12121212", "Published primate striatal atlas", version="0.1.0"))
        (d / "SKILL.md").write_text(self._skill_text(self.DOI_PUB, "Published primate striatal atlas", extra_guardrail="Updated donor covariate note."))
        codes_collision = [c for _, c, _ in spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))]
        self.assertIn("pack.version_collision", codes_collision)

        # 4. Bumping `[pack] version = "0.1.1"` without `CHANGELOG.md` fails with `changelog.missing`.
        (d / "pack.toml").write_text(self._pack_toml_text(self.DOI_PUB, "12121212", "Published primate striatal atlas", version="0.1.1"))
        codes_missing = [c for _, c, _ in spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))]
        self.assertNotIn("pack.version_collision", codes_missing)
        self.assertIn("changelog.missing", codes_missing)

        # 5. Prefix-mismatch (`## 0.1.10`) or wrong heading level (`### 0.1.1`) fails `changelog.section`; empty/TODO fails `changelog.empty`.
        (d / "CHANGELOG.md").write_text("# Changelog\n\n## 0.1.10 (2026-12-05)\n- Fixed donor covariate note.\n")
        self.assertIn("changelog.section", [c for _, c, _ in spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))])

        (d / "CHANGELOG.md").write_text("# Changelog\n\n### 0.1.1 (2026-12-05)\n- Fixed donor covariate note.\n")
        self.assertIn("changelog.section", [c for _, c, _ in spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))])

        (d / "CHANGELOG.md").write_text("# Changelog\n\n## 0.1.1 (2026-12-05)\n\n## 0.1.0 (2026-11-25)\n- Initial release.\n")
        self.assertIn("changelog.empty", [c for _, c, _ in spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))])

        (d / "CHANGELOG.md").write_text("# Changelog\n\n## 0.1.1 (2026-12-05)\n- TODO\n")
        self.assertIn("changelog.empty", [c for _, c, _ in spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))])

        # Empty `### Fixed` subheadings with zero bullet/prose notes also fail `changelog.empty`.
        (d / "CHANGELOG.md").write_text("# Changelog\n\n## 0.1.1 (2026-12-05)\n### Fixed\n\n## 0.1.0 (2026-11-25)\n- Initial.\n")
        self.assertIn("changelog.empty", [c for _, c, _ in spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))])

        # 6. `spec.scan_text` on `CHANGELOG.md` blocks Lab codes, agent names, local paths, and banned tier/badge/stage jargon,
        # while quoting the paper's own bibliographic `[paper] title` containing `"Top-tier"`, `"lite"`, or `"badge"` is allowed!
        for bad_note in (
            "- Fixed issue tracked in " + "T-" + "0435.\n",
            "- Updated by " + "packer" + "-bican.\n",
            "- Verified at /" + "home/alice/work/out.\n",
            "- Promoted from lite to full tier with all verification badges.\n",
            "- Passed agent-tested check at build stage 2.\n",
        ):
            (d / "CHANGELOG.md").write_text(f"# Changelog\n\n## 0.1.1 (2026-12-05)\n{bad_note}")
            errs = spec.errors(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d))
            self.assertTrue(errs, f"bad changelog line was not rejected: {bad_note!r}")

        legit_bib_title = "Top-tier spatial transcriptomics and cell-badge lineage tracing in lite-chain organoids"
        (d / "pack.toml").write_text(self._pack_toml_text(self.DOI_PUB, "12121212", legit_bib_title, version="0.1.1"))
        (d / "CHANGELOG.md").write_text(
            f"# Changelog\n\n## 0.1.1 (2026-12-05)\n### Fixed\n- Updated donor guardrail for {legit_bib_title}.\n"
        )
        self.assertEqual(spec.lint(self.reg.pack(self.DOI_PUB), expected_dir=d), [])
        (d / "pack.toml").write_text(self._pack_toml_text(self.DOI_PUB, "12121212", "Published primate striatal atlas", version="0.1.1"))

        # 7. Valid `## 0.1.1 (2026-12-05)` and `## v0.1.1 (2026-12-05)` pass `spec.lint`, appear in `Pack.files()`,
        # and ship in user workspaces and release zip archives!
        for valid_heading in ("## 0.1.1 (2026-12-05)", "## v0.1.1 (2026-12-05)"):
            (d / "CHANGELOG.md").write_text(
                f"# Changelog\n\n{valid_heading}\n- Clarified per-donor covariate guardrail in SKILL.md (#12).\n"
            )
            pk_v011 = self.reg.pack(self.DOI_PUB)
            self.assertEqual(spec.lint(pk_v011, expected_dir=d), [])
            self.assertIn("CHANGELOG.md", pk_v011.files())

        # Re-verify & build 0.1.1 release archive + workspace to confirm CHANGELOG.md ships in both.
        pk_v011 = self.reg.pack(self.DOI_PUB)
        l1_dir = ops.l1_out(self.reg, pk_v011)
        self.assertTrue(verify.run_l1(pk_v011, ci=False, quiet=True, keep_out=l1_dir)["pass"])
        verify.record_review(pk_v011, "pass", "reviewer")
        verify.record_signoff(pk_v011, "approve", "RunPapers")
        h_v011 = pk_v011.content_hash()
        write_json(d / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "seconds": 120, "version": "0.1.1", "pack_hash": h_v011, "at": "2026-12-05T10:00:00Z"},
                {"agent": "agy", "family": "google", "pass": True, "seconds": 130, "version": "0.1.1", "pack_hash": h_v011, "at": "2026-12-05T10:05:00Z"},
            ]
        })
        rel_011 = release.build(self.reg, pk_v011)
        zpath_011 = release.release_dir(self.reg, pk_v011, "0.1.1") / rel_011["zip"]
        with zipfile.ZipFile(zpath_011) as zf:
            self.assertTrue(any(n.endswith("/pack/CHANGELOG.md") for n in zf.namelist()))

        ws_011, _ = workspace.get(self.DOI_PUB, dest=self.tmp / "ws-011-changelog", unreleased=True, quiet=True)
        self.assertTrue((ws_011 / "CHANGELOG.md").is_file())
        self.assertIn("Clarified per-donor covariate guardrail", (ws_011 / "CHANGELOG.md").read_text())

    def test_preprint_to_journal_doi_upgrade_resolves_both_redirects_and_carries_over_stats(self):
        preprint_doi = "10.1101/2026.02.14.500111"
        journal_doi = "10.1038/s41586-026-09999-1"
        preprint_slug = ids.doi_slug(preprint_doi)
        journal_slug = ids.doi_slug(journal_doi)

        # Seed a stale collection entry + request issue + website votes/comments + historical stats under `preprint_doi`.
        (self.root / "collections" / "bican-2026.toml").write_text(
            f'title = "BICAN 2026"\n[[paper]]\ndoi = "{preprint_doi}"\ntitle = "Preprint striatal patch-seq atlas"\n'
            f'first_author = "Ada Lovelace"\njournal = "bioRxiv"\nyear = 2026\n'
        )
        write_json(self.root / "requests" / "github.json", {
            "repo": "runpapers/runpapers",
            "synced": "2026-11-15T00:00:00Z",
            "issues": [{
                "number": 7,
                "url": "https://github.com/runpapers/runpapers/issues/7",
                "ident": preprint_doi,
                "doi": preprint_doi,
                "state": "closed",
                "state_reason": "completed",
                "opened": "2026-11-10T00:00:00Z",
                "votes": 6,
            }],
        })
        intake_file = self.root / "build" / "intake.json"
        write_json(intake_file, {
            "votes": {preprint_doi: 4, journal_doi: 2},
            "approved_comments": {
                preprint_doi: [{"date": "2026-11-18", "name": "Dr. Lee", "body": "Reproduced Figure 1B on bioRxiv v0.1.0."}],
            },
        })

        stats_dir = self.tmp / "promo-stats"
        (stats_dir / "daily").mkdir(parents=True)
        (stats_dir / "events.jsonl").write_text(
            "\n".join([
                json.dumps({"date": "2026-11-10", "doi": preprint_doi, "from": None, "to": "Requested", "reason": "open paper request", "issue": "https://github.com/runpapers/runpapers/issues/7"}),
                json.dumps({"date": "2026-11-12", "doi": preprint_doi, "from": "Requested", "to": "In progress", "reason": "pack in registry", "issue": "https://github.com/runpapers/runpapers/issues/7"}),
                json.dumps({"date": "2026-11-15", "doi": preprint_doi, "from": "In progress", "to": "Available", "reason": "released v0.1.0", "issue": "https://github.com/runpapers/runpapers/issues/7"}),
            ]) + "\n",
            encoding="utf-8",
        )
        write_json(stats_dir / "daily" / "2026-11-20.json", {
            "date": "2026-11-20",
            "summary": {"available": 1, "in_progress": 0, "requested": 0, "not_possible": 0},
            "papers": {
                preprint_doi: {
                    "status": "Available",
                    "website_votes": 4,
                    "github_votes": 6,
                    "votes": 10,
                    "people_views": 25,
                    "agent_views": 9,
                    "crawlers": 3,
                    "downloads": {
                        "rp_get": 4,
                        "zenodo_total": 11,
                        "huggingface_total": 50,
                        "github_total": 5,
                    },
                    "held": False,
                    "hold_reason": None,
                }
            },
        })

        # Promote the pack to `journal_doi` (`version = "1.0.0"`) with `[pack] preprint_doi` & `[pack] other_dois` and `CHANGELOG.md`.
        alt_preprint_doi = "10.1101/2025.01.01.444000"
        d = self.reg.pack_dir(journal_doi)
        (d / "recipes").mkdir(parents=True, exist_ok=True)
        (d / "evals").mkdir(exist_ok=True)
        (d / "pack.toml").write_text(
            self._pack_toml_text(journal_doi, "87654321", "Journal striatal patch-seq atlas", version="1.0.0").replace(
                '[pack]\n',
                f'[pack]\npreprint_doi = "{preprint_doi}"\nother_dois = ["{alt_preprint_doi}"]\n',
            )
        )
        (d / "CHANGELOG.md").write_text(
            "# Changelog\n\n## 1.0.0 (2026-11-25)\n"
            "- Promoted pack to published Nature article DOI and preserved preprint alias.\n"
        )
        (d / "targets.toml").write_text(TARGETS_TOML)
        (d / "SKILL.md").write_text(self._skill_text(journal_doi, "Journal striatal patch-seq atlas"))
        (d / "evals" / "questions.toml").write_text(self._questions_text("Journal question"))
        (d / "recipes" / "fig1.py").write_text(RECIPE_V010)
        (d / "tags.toml").write_text('species = ["Human"]\ntissue_cell = ["Putamen"]\ndata_type = ["Patch-seq"]\n')

        cache_data = Path(os.environ["RUNPAPERS_CACHE"]) / "data" / ids.doi_relpath(journal_doi)
        cache_data.mkdir(parents=True, exist_ok=True)
        (cache_data / "counts.csv").write_bytes(CSV_BYTES)

        pk_j = self.reg.pack(journal_doi)
        self.assertEqual(spec.lint(pk_j, expected_dir=d), [])

        l1_out_dir = ops.l1_out(self.reg, pk_j)
        self.assertTrue(verify.run_l1(pk_j, ci=False, quiet=True, keep_out=l1_out_dir)["pass"])
        verify.record_review(pk_j, "pass", "reviewer")
        verify.record_signoff(pk_j, "approve", "RunPapers")
        h_j = pk_j.content_hash()
        write_json(d / "verify" / "usertest.json", {
            "runs": [
                {"agent": "claude", "family": "anthropic", "pass": True, "seconds": 110, "version": "1.0.0", "pack_hash": h_j, "at": "2026-11-25T10:00:00Z"},
                {"agent": "codex", "family": "openai", "pass": True, "seconds": 120, "version": "1.0.0", "pack_hash": h_j, "at": "2026-11-25T10:05:00Z"},
            ]
        })
        release.build(self.reg, pk_j)
        rel_rec = json.loads((d / "verify" / "release.json").read_text())
        rel_rec["releases"][-1]["published"] = {
            "zenodo": {
                "at": "2026-11-25T12:00:00Z",
                "deposition_id": 3030303,
                "doi": "10.5281/zenodo.3030303",
                "concept_doi": "10.5281/zenodo.3030300",
                "url": "https://zenodo.org/records/3030303",
            },
            "github": {
                "at": "2026-11-25T12:01:00Z",
                "tag": f"pack/{journal_slug}/v1.0.0",
                "url": f"https://github.com/runpapers/runpapers/releases/tag/pack/{journal_slug}/v1.0.0",
            },
            "huggingface": {
                "at": "2026-11-25T12:02:00Z",
                "repo": f"RunPapers/{journal_slug}",
                "url": f"https://huggingface.co/datasets/RunPapers/{journal_slug}",
            },
        }
        write_json(d / "verify" / "release.json", rel_rec)

        # 1. `journal_doi`, `[pack] preprint_doi`, and `[pack] other_dois` resolve to `journal_doi` across
        # `Registry`, `rp resolve`, `rp search`, `LocalCatalog`, and `release.zenodo_metadata`!
        from runpapers import catalog, search

        self.assertEqual(self.reg.resolve(journal_doi), journal_doi)
        self.assertEqual(self.reg.resolve(preprint_doi), journal_doi)
        self.assertEqual(self.reg.resolve(alt_preprint_doi), journal_doi)
        self.assertEqual(self.reg.pack(preprint_doi).doi, journal_doi)
        self.assertEqual(self.reg.pack(alt_preprint_doi).doi, journal_doi)

        local_cat = catalog.LocalCatalog(self.reg)
        self.assertEqual(local_cat.resolve_known(preprint_doi), journal_doi)
        self.assertEqual(local_cat.resolve_known(alt_preprint_doi), journal_doi)
        self.assertEqual(
            [e["doi"] for _, e in search.search_entries(local_cat.entries(), query=alt_preprint_doi, voc=local_cat.vocab())],
            [journal_doi],
        )

        z_meta = release.zenodo_metadata(self.reg, pk_j, "1.0.0")
        z_preprint_ids = [
            r["identifier"] for r in z_meta["related_identifiers"] if r.get("resource_type") == "publication-preprint"
        ]
        self.assertIn(preprint_doi, z_preprint_ids)
        self.assertIn(alt_preprint_doi, z_preprint_ids)

        res_buf = io.StringIO()
        with contextlib.redirect_stdout(res_buf):
            cli.main(["resolve", preprint_doi, "--json"])
        self.assertEqual(json.loads(res_buf.getvalue())["doi"], journal_doi)

        for q_doi in (preprint_doi, alt_preprint_doi):
            srch_buf = io.StringIO()
            with contextlib.redirect_stdout(srch_buf):
                cli.main(["search", q_doi, "--json"])
            srch_hits = json.loads(srch_buf.getvalue())
            self.assertEqual([r["doi"] for r in srch_hits], [journal_doi])

        # 2. `stats.pull` carries over prior views, `rp_get`, votes, and `first_released` without double-counting or orphaning `preprint_doi`!
        def fake_stats_http(url, *, method="GET", headers=None, body=None, timeout=60):
            if "analytics_engine/sql" in url:
                return 200, json.dumps({
                    "data": [
                        {"kind": "person", "type": "html", "paper": journal_slug, "action": "", "n": 10},
                        {"kind": "agent", "type": "agent", "paper": preprint_slug, "action": "", "n": 3},
                        {"kind": "script", "type": "pack", "paper": journal_slug, "action": "get", "n": 2},
                    ]
                })
            if "api.github.com/repos/runpapers/runpapers/releases" in url:
                return 200, json.dumps([
                    {"draft": False, "tag_name": f"pack/{preprint_slug}/v0.1.0", "assets": [{"name": "a.zip", "download_count": 5}]},
                    {"draft": False, "tag_name": f"pack/{journal_slug}/v1.0.0", "assets": [{"name": "b.zip", "download_count": 4}]},
                ])
            if "zenodo.org/api/records/3030303" in url:
                return 200, json.dumps({"stats": {"unique_downloads": 16}})
            if f"huggingface.co/api/datasets/RunPapers/{journal_slug}" in url:
                return 200, json.dumps({"downloadsAllTime": 7})
            return 200, "{}"

        stats_out = self.root / "build" / "stats.json"
        stats.pull(
            self.reg,
            date_str="2026-11-25",
            stats_dir=stats_dir,
            out_path=stats_out,
            intake_path=intake_file,
            env={"CLOUDFLARE_API_TOKEN": "cf-tok", "CLOUDFLARE_ACCOUNT_ID": "cf-acct"},
            http_fn=fake_stats_http,
        )
        compiled = json.loads(stats_out.read_text(encoding="utf-8"))
        self.assertNotIn(preprint_doi, compiled["papers"])
        jp = compiled["papers"][journal_doi]
        self.assertEqual(jp["status"], "Available")
        self.assertEqual(jp["first_released"], "2026-11-15")
        self.assertFalse(jp["is_new"])  # 10 days after original preprint 0.1.0 release -> not falsely marked New again!
        self.assertEqual(jp["people_views"], 25 + 10)
        self.assertEqual(jp["agent_views"], 9 + 3)
        self.assertEqual(jp["website_votes"], 4 + 2)
        self.assertEqual(jp["downloads_breakdown"], {"rp_get": 4 + 2, "zenodo": 16, "huggingface": 50 + 7, "github": 5 + 4})
        self.assertEqual(jp["downloads"], 6 + 16 + 57 + 9)

        # 3. `site.build` writes static HTML redirect stub at `/papers/<preprint-slug>/index.html`, carries over comments & usage,
        # and emits zero orphaned `preprint_doi` entries in `index.json` or `papers/search.json`!
        sdir, _ = site.build(
            self.reg,
            out=self.tmp / "site-promoted",
            base_url="https://runpapers.com",
            stats_path=stats_out,
            intake_path=intake_file,
            as_of="2026-11-25",
        )
        redir_path = sdir / "papers" / preprint_slug / "index.html"
        self.assertTrue(redir_path.is_file())
        self.assertFalse((sdir / "papers" / preprint_slug / "pack.json").exists())
        redir_html = redir_path.read_text(encoding="utf-8")
        want_canon_url = f"https://runpapers.com/papers/{journal_slug}/"
        self.assertIn(f'<link rel="canonical" href="{want_canon_url}">', redir_html)
        self.assertIn(f'<meta http-equiv="refresh" content="0; url={want_canon_url}">', redir_html)
        self.assertIn('<meta name="robots" content="noindex">', redir_html)

        doi_redir = (sdir / "doi" / ids.doi_relpath(preprint_doi) / "index.html").read_text(encoding="utf-8")
        self.assertIn(want_canon_url, doi_redir)

        j_html = (sdir / "papers" / journal_slug / "index.html").read_text(encoding="utf-8")
        self.assertIn("Reproduced Figure 1B on bioRxiv v0.1.0.", j_html)
        self.assertIn("35 views by people", j_html)

        idx_doc = json.loads((sdir / "index.json").read_text(encoding="utf-8"))
        self.assertNotIn(preprint_doi, [p["doi"] for p in idx_doc["planned"]])
        self.assertNotIn(preprint_doi, [r["doi"] for r in idx_doc["requests"]])
        srch_doc = json.loads((sdir / "papers" / "search.json").read_text(encoding="utf-8"))
        self.assertNotIn(preprint_doi, [e["doi"] for e in srch_doc["entries"]])
        j_entry = [e for e in srch_doc["entries"] if e["doi"] == journal_doi][0]
        self.assertEqual(j_entry["preprint_doi"], preprint_doi)

        # 4. Outside the local registry, remote `rp get <preprint_doi>` and `rp get <preprint_doi>@1.0.0` resolve
        # `preprint_doi` via `index.json` to `journal_doi` without hitting HTTP 404 on `/papers/<preprint-slug>/pack.json`!
        httpd = site.serve(sdir, port=0, quiet=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            http_url = f"http://127.0.0.1:{httpd.server_address[1]}"
            saved_home = os.environ.pop("RUNPAPERS_HOME", None)
            old_cwd = os.getcwd()
            try:
                os.chdir(self.tmp)
                ws_pre_default, _ = workspace.get(preprint_doi, dest=self.tmp / "ws-remote-preprint", source=http_url, quiet=True)
                ws_pre_meta = json.loads((ws_pre_default / ".runpapers.json").read_text(encoding="utf-8"))
                self.assertEqual(ws_pre_meta["doi"], journal_doi)
                self.assertEqual(ws_pre_meta["version"], "1.0.0")
                self.assertEqual(ws_pre_meta["pack_hash"], h_j)
                self.assertTrue((ws_pre_default / "CHANGELOG.md").is_file())

                ws_pre_pinned, _ = workspace.get(f"{preprint_doi}@1.0.0", dest=self.tmp / "ws-remote-preprint-pin", source=http_url, quiet=True)
                ws_pin_meta = json.loads((ws_pre_pinned / ".runpapers.json").read_text(encoding="utf-8"))
                self.assertEqual(ws_pin_meta["doi"], journal_doi)
                self.assertEqual(ws_pin_meta["pack_hash"], h_j)
            finally:
                os.chdir(old_cwd)
                if saved_home is not None:
                    os.environ["RUNPAPERS_HOME"] = saved_home
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
