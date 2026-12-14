"""Unit tests for test-suite temporary directory hygiene, tight-`/tmp` quota fallback,
and offline real-repository `site.build` execution without release-zip downloads."""
import errno
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import data, figures, registry, release, site, usertest  # noqa: E402


def _tiny_png() -> bytes:
    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    raw = (b"\x00" + bytes([42, 44, 107]) * 16) * 12
    ihdr = struct.pack(">IIBBBBB", 16, 12, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def _write_minimal_pack(root: Path, doi: str = "10.1234/ut.quota") -> tuple[registry.Registry, registry.Pack]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "runpapers.toml").write_text('[site]\nbase_url = "https://example.org"\n', encoding="utf-8")
    vocab_dst = root / "vocab"
    vocab_dst.mkdir(parents=True, exist_ok=True)
    for vf in (REPO_ROOT / "vocab").glob("*.toml"):
        shutil.copy2(vf, vocab_dst / vf.name)
    slug = doi.replace("/", "-").replace(".", "-")
    pdir = root / "papers" / slug
    (pdir / "recipes").mkdir(parents=True)
    (pdir / "evals").mkdir(parents=True)
    (pdir / "pack.toml").write_text(
        'spec = "runpapers/0.2"\n'
        f'[paper]\ndoi = "{doi}"\ntitle = "Quota Test Paper"\nfirst_author = "Ada"\nsenior_author = "Lin"\n'
        'journal = "Cell"\nyear = 2026\nlicense = "CC-BY-4.0"\n'
        '[pack]\nversion = "0.1.0"\nsummary = "Quota fallback test pack."\nlicense = "CC-BY-4.0"\n'
        '[pack.tags]\nspecies = ["human"]\ntissue_cell = ["brain"]\ndata_type = ["snrna-seq"]\n'
        '[[recipes]]\nid = "fig1a"\ntitle = "Panel 1A"\npanel = "Figure 1A"\nscript = "recipes/fig1a.py"\n'
        'data = []\nneeds = { memory_gb = 1, gpu = false, minutes = 1 }\n',
        encoding="utf-8",
    )
    (pdir / "targets.toml").write_text("", encoding="utf-8")
    (pdir / "figures.toml").write_text('[titles]\n"1" = "Overview"\n', encoding="utf-8")
    (pdir / "SKILL.md").write_text(f"---\nname: runpapers-{slug}\ndescription: test\n---\n", encoding="utf-8")
    (pdir / "recipes" / "fig1a.py").write_text("print('ok')\n", encoding="utf-8")
    (pdir / "evals" / "questions.toml").write_text(
        '[[question]]\nid = "q1"\nask = "How many?"\nanswer = 4\nkind = "number"\nlevel = "reproduce"\nsource = "s"\n',
        encoding="utf-8",
    )
    reg = registry.Registry(root)
    return reg, reg.pack(doi)


class TestTmpHygiene(unittest.TestCase):
    def test_select_writable_tmpdir_falls_back_on_quota_exhaustion_and_sweeps_dead_pids(self):
        with tempfile.TemporaryDirectory() as outer:
            outer_path = Path(outer)
            quota_full_tmp = outer_path / "quota_full_tmp"
            quota_full_tmp.mkdir()
            fallback_base = outer_path / "disk_cache" / "test-tmp"
            fallback_base.mkdir(parents=True)

            # Seed a dead-PID directory (PID 999999999 does not exist) and a live-PID directory (current PID).
            dead_dir = fallback_base / "rp-testrun-999999999-stale"
            dead_dir.mkdir()
            (dead_dir / "orphan.bin").write_bytes(b"stale")
            live_dir = fallback_base / f"rp-testrun-{os.getpid()}-active"
            live_dir.mkdir()

            def fake_probe(cand: Path, min_mb: int = 32) -> bool:
                return Path(cand).resolve() != quota_full_tmp.resolve()

            chosen, created = _tmp.select_writable_tmpdir(
                min_mb=32,
                current_tmp=quota_full_tmp,
                fallback_bases=[REPO_ROOT / "build" / "inside_repo_must_skip", fallback_base],
                probe_fn=fake_probe,
            )
            try:
                self.assertIsNotNone(created)
                self.assertEqual(chosen, created)
                self.assertEqual(created.parent.resolve(), fallback_base.resolve())
                self.assertTrue(created.is_dir())
                # Repo-ancestor candidate was skipped so find_root() never sees runpapers.toml above TMPDIR.
                self.assertFalse(_tmp._has_repo_marker_ancestor(created))
                # Dead-PID sibling was swept automatically, while active-PID sibling stayed intact.
                self.assertFalse(dead_dir.exists())
                self.assertTrue(live_dir.is_dir())
            finally:
                if created is not None:
                    shutil.rmtree(created, ignore_errors=True)

    def test_setup_exception_still_cleans_tempdir_and_restores_env(self):
        import test_core
        import test_mcp_and_meeting
        import test_releases_v2
        import test_site_v1
        import test_stats
        import test_tags_and_search

        sentinel_home = "/nonexistent/prior-runpapers-home"
        prev_home = os.environ.get("RUNPAPERS_HOME")
        os.environ["RUNPAPERS_HOME"] = sentinel_home
        try:
            for base_cls in (
                test_core.Base,
                test_site_v1.SiteV1Tests,
                test_tags_and_search.TagsAndVocabTests,
                test_stats.StatsPipelineAndCertTests,
                test_releases_v2.ReleasesV2SnapshotTests,
                test_mcp_and_meeting.McpAndMeetingTests,
            ):
                created_paths: list[Path] = []

                class BrokenSetUpCase(base_cls):
                    def setUp(self):
                        super().setUp()
                        created_paths.append(self.tmp)
                        raise RuntimeError("simulated late setUp failure")

                    def runTest(self):
                        pass

                res = unittest.TestResult()
                BrokenSetUpCase("runTest").run(res)
                self.assertEqual(len(res.errors), 1, base_cls.__name__)
                self.assertEqual(len(created_paths), 1, base_cls.__name__)
                self.assertFalse(
                    created_paths[0].exists(),
                    f"{base_cls.__name__} leaked {created_paths[0]} when setUp() raised",
                )
                self.assertEqual(os.environ.get("RUNPAPERS_HOME"), sentinel_home, base_cls.__name__)
        finally:
            if prev_home is None:
                os.environ.pop("RUNPAPERS_HOME", None)
            else:
                os.environ["RUNPAPERS_HOME"] = prev_home

    def test_real_repo_site_build_stays_offline_without_release_zip_downloads(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            isolated_cache = td_path / "empty_cache"
            out_dir = td_path / "site_out"
            empty_l1 = td_path / "empty_l1"
            saved_cache = os.environ.get("RUNPAPERS_CACHE")
            os.environ["RUNPAPERS_CACHE"] = str(isolated_cache)
            try:
                reg = registry.Registry(REPO_ROOT)
                with mock.patch(
                    "urllib.request.urlopen",
                    side_effect=AssertionError("real-repo test build must never fetch release zips over the network"),
                ):
                    site.build(
                        reg,
                        out=out_dir,
                        base_url="https://runpapers.com",
                        include_unreleased=True,
                        l1_dir=empty_l1,
                    )
                self.assertFalse((isolated_cache / "releases").exists())
                self.assertTrue((out_dir / "papers" / "search.json").is_file())
                self.assertEqual(list(out_dir.rglob("*.zip")), [])
                self.assertEqual(list(out_dir.rglob("*.pdf")), [])
                raw_pack_bytes = sum(p.stat().st_size for p in (REPO_ROOT / "papers").rglob("*") if p.is_file())
                total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
                self.assertGreater(total_bytes, raw_pack_bytes)
                self.assertLess(total_bytes, raw_pack_bytes + 8 * 1024 * 1024)
            finally:
                if saved_cache is None:
                    os.environ.pop("RUNPAPERS_CACHE", None)
                else:
                    os.environ["RUNPAPERS_CACHE"] = saved_cache

    def test_runtime_mkdtemp_fallback_sweeps_dead_pids_and_prunes_empty_tmp(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ro_tmp = td_path / "quota_exhausted_tmp"
            ro_tmp.mkdir()
            cache_dir = td_path / "rp_cache"
            fb_tmp = cache_dir / "tmp"
            fb_tmp.mkdir(parents=True)

            # Both stem-prefixed ("rp-site-<pid>-*") and default-prefixed ("rp-<pid>-*") dead-PID dirs must be swept
            dead_orphan = fb_tmp / "rp-site-999999999-dead"
            dead_orphan.mkdir()
            (dead_orphan / "stale.txt").write_text("stale", encoding="utf-8")
            dead_default_orphan = fb_tmp / "rp-999999999-default"
            dead_default_orphan.mkdir()
            live_sibling = fb_tmp / f"rp-site-{os.getpid()}-live"
            live_sibling.mkdir()

            # Caller-owned writable directory named ".../tmp" (e.g. HPC $SCRATCH/$SLURM_JOB_ID/tmp) must NEVER be deleted
            caller_job_tmp = td_path / "slurm_job_42" / "tmp"
            caller_job_tmp.mkdir(parents=True)
            with mock.patch.dict(
                os.environ,
                {
                    "TMPDIR": str(caller_job_tmp),
                    "TEMP": str(caller_job_tmp),
                    "TMP": str(caller_job_tmp),
                    "RUNPAPERS_CACHE": str(cache_dir),
                },
                clear=False,
            ):
                d_caller, used_fb = data.mkdtemp(prefix="rp-site-", with_status=True)
                self.assertFalse(used_fb)
                self.assertEqual(d_caller.parent.resolve(), caller_job_tmp.resolve())
                data.cleanup_temp_dir(d_caller)
                self.assertFalse(d_caller.exists())
                self.assertTrue(caller_job_tmp.is_dir(), "cleanup_temp_dir must never unlink caller-owned $TMPDIR named tmp")
                fd_chk, raw_chk = tempfile.mkstemp(dir=str(caller_job_tmp))
                os.close(fd_chk)
                Path(raw_chk).unlink()

            # Even if caller explicitly sets TMPDIR to cache_root()/tmp itself, active TMPDIR must not be unlinked
            with mock.patch.dict(
                os.environ,
                {"TMPDIR": str(fb_tmp), "TEMP": str(fb_tmp), "TMP": str(fb_tmp), "RUNPAPERS_CACHE": str(cache_dir)},
                clear=False,
            ):
                shutil.rmtree(dead_orphan, ignore_errors=True)
                shutil.rmtree(dead_default_orphan, ignore_errors=True)
                shutil.rmtree(live_sibling, ignore_errors=True)
                d_explicit = data.mkdtemp()
                data.cleanup_temp_dir(d_explicit)
                self.assertTrue(fb_tmp.is_dir(), "active TMPDIR pointing to cache_root()/tmp must not be unlinked")

            # Re-seed dead & live siblings for fallback test
            dead_orphan.mkdir()
            (dead_orphan / "stale.txt").write_text("stale", encoding="utf-8")
            dead_default_orphan.mkdir()
            live_sibling.mkdir()

            ro_tmp.chmod(0o555)
            try:
                with mock.patch.dict(
                    os.environ,
                    {"TMPDIR": str(ro_tmp), "TEMP": str(ro_tmp), "TMP": str(ro_tmp), "RUNPAPERS_CACHE": str(cache_dir)},
                    clear=False,
                ):
                    d = data.mkdtemp()  # default prefix="rp-"
                    self.assertEqual(d.parent.resolve(), fb_tmp.resolve())
                    self.assertTrue(d.name.startswith(f"rp-{os.getpid()}-"))
                    self.assertFalse(dead_orphan.exists())
                    self.assertFalse(dead_default_orphan.exists())
                    self.assertTrue(live_sibling.is_dir())

                    data.cleanup_temp_dir(d)
                    self.assertFalse(d.exists())
                    self.assertTrue(fb_tmp.is_dir())  # live_sibling still present

                    data.cleanup_temp_dir(live_sibling)
                    self.assertFalse(live_sibling.exists())
                    self.assertFalse(fb_tmp.exists())
            finally:
                ro_tmp.chmod(0o755)

    def test_usertest_quota_exhausted_tmp_fallback_agent_env_isolation_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            reg, pk = _write_minimal_pack(td_path / "repo")
            ro_tmp = td_path / "quota_exhausted_tmp"
            ro_tmp.mkdir()
            cache_dir = td_path / "rp_cache"
            ro_tmp.chmod(0o555)
            try:
                with mock.patch.dict(
                    os.environ,
                    {"TMPDIR": str(ro_tmp), "TEMP": str(ro_tmp), "TMP": str(ro_tmp), "RUNPAPERS_CACHE": str(cache_dir)},
                    clear=False,
                ):
                    # 1. Standalone agent_env() allocates a clean directory under cache_root()/tmp (honoring base_env RUNPAPERS_CACHE)
                    standalone_dirs: list[Path] = []
                    aenv = usertest.agent_env(created_dirs=standalone_dirs)
                    self.assertEqual(len(standalone_dirs), 1)
                    self.assertEqual(aenv["TMPDIR"], str(standalone_dirs[0]))
                    self.assertEqual(aenv["TEMP"], str(standalone_dirs[0]))
                    self.assertEqual(aenv["TMP"], str(standalone_dirs[0]))
                    self.assertEqual(standalone_dirs[0].parent.resolve(), (cache_dir / "tmp").resolve())
                    data.cleanup_temp_dir(standalone_dirs[0])
                    self.assertFalse(standalone_dirs[0].exists())

                    alt_cache = td_path / "alt_base_env_cache"
                    alt_dirs: list[Path] = []
                    alt_env = usertest.agent_env(
                        {"PATH": "/usr/bin", "TMPDIR": str(ro_tmp), "RUNPAPERS_CACHE": str(alt_cache)},
                        created_dirs=alt_dirs,
                    )
                    self.assertEqual(len(alt_dirs), 1)
                    self.assertEqual(alt_dirs[0].parent.resolve(), (alt_cache / "tmp").resolve())
                    self.assertEqual(alt_env["TMPDIR"], str(alt_dirs[0]))
                    self.assertFalse((cache_dir / "tmp").exists())
                    data.cleanup_temp_dir(alt_dirs[0], env={"RUNPAPERS_CACHE": str(alt_cache)})
                    self.assertFalse(alt_dirs[0].exists())
                    self.assertFalse((alt_cache / "tmp").exists())

                    # 2. If site.build fails before serve_forever starts, usertest.run cleans rp-site-* without hanging
                    seen_build_outs: list[Path] = []

                    def failing_build(r, out, **kwargs):
                        seen_build_outs.append(Path(out))
                        raise OSError(errno.EDQUOT, "simulated build failure")

                    with mock.patch("runpapers.site.build", side_effect=failing_build):
                        with self.assertRaises(OSError):
                            usertest.run(reg, pk, ["claude"], record=False, quiet=True, keep=True)
                    self.assertEqual(len(seen_build_outs), 1)
                    self.assertEqual(seen_build_outs[0].parent.resolve(), (cache_dir / "tmp").resolve())
                    self.assertFalse(seen_build_outs[0].exists())

                    # 3. Full usertest.run places rp-site-* and child TMPDIR under cache_root()/tmp (outside box) and cleans both
                    observed: dict[str, Path] = {}

                    def fake_agent_run(cmd, cwd=None, env=None, stdout=None, stderr=None, timeout=None, stdin=None):
                        box_path = Path(cwd).resolve()
                        child_tmp = Path(env["TMPDIR"]).resolve()
                        observed["box"] = box_path
                        observed["child_tmp"] = child_tmp
                        # Child TMPDIR is writable, inside cache_dir/tmp, and strictly outside box
                        self.assertTrue(child_tmp.is_dir())
                        self.assertEqual(child_tmp.parent, (cache_dir / "tmp").resolve())
                        self.assertNotIn(box_path, (child_tmp, *child_tmp.parents))
                        self.assertNotIn(child_tmp, (box_path, *box_path.parents))
                        (child_tmp / "uvx-probe.bin").write_bytes(b"writable-off-tmp")
                        # rp-site-* staging dir is live under cache_dir/tmp during agent run
                        site_dirs = [p for p in (cache_dir / "tmp").iterdir() if p.name.startswith("rp-site-")]
                        self.assertEqual(len(site_dirs), 1)
                        observed["site_dir"] = site_dirs[0]

                        (box_path / "answers.json").write_text(json.dumps({"q1": 4}), encoding="utf-8")
                        out_dir = box_path / "out" / "fig1a"
                        out_dir.mkdir(parents=True)
                        (out_dir / "result.json").write_text(json.dumps({"pass": True}), encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0)

                    with mock.patch("shutil.which", return_value="/usr/bin/claude"), \
                         mock.patch("subprocess.run", side_effect=fake_agent_run):
                        recs = usertest.run(reg, pk, ["claude"], record=False, quiet=True, keep=True)

                    self.assertEqual(len(recs), 1)
                    self.assertTrue(recs[0]["pass"])
                    self.assertFalse(observed["child_tmp"].exists())
                    self.assertFalse(observed["site_dir"].exists())
                    self.assertFalse((cache_dir / "tmp").exists())
                    # box stays clean (no temp subdirs leaked inside box)
                    box_entries = {p.name for p in observed["box"].iterdir()}
                    self.assertEqual(box_entries, {"PROMPT.txt", "transcript.txt", "answers.json", "out"})
                    self.assertEqual(list(ro_tmp.iterdir()), [])
            finally:
                ro_tmp.chmod(0o755)

    def test_figures_pdf_builder_and_release_quota_exhausted_tmp_fallback(self):
        if not shutil.which("uv"):
            self.skipTest("uv not installed")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            repo_dir = td_path / "repo"
            reg, pk = _write_minimal_pack(repo_dir, doi="10.1234/rel.quota")
            # Copy fonts so _pdf_builder registers brand fonts and exercises _font_cache_dir()
            fonts_dst = repo_dir / "brand" / "fonts" / "src"
            fonts_src = REPO_ROOT / "brand" / "fonts" / "src"
            if fonts_src.is_dir():
                fonts_dst.mkdir(parents=True, exist_ok=True)
                for fp in fonts_src.glob("*.ttf"):
                    shutil.copy2(fp, fonts_dst / fp.name)

            # Populate build/l1/<slug>/fig1a with a valid PNG so figures.build_pdf & release.build run end-to-end
            l1_fig_dir = repo_dir / "build" / "l1" / pk.slug / "fig1a"
            l1_fig_dir.mkdir(parents=True)
            (l1_fig_dir / "panel.png").write_bytes(_tiny_png())
            (l1_fig_dir / "result.json").write_text(json.dumps({"pass": True}), encoding="utf-8")
            v_dir = pk.dir / "verify"
            v_dir.mkdir(parents=True, exist_ok=True)
            h = pk.content_hash()
            (v_dir / "l1.json").write_text(
                json.dumps({
                    "pack_hash": h,
                    "pass": True,
                    "lint": [],
                    "recipes": {"fig1a": {"pass": True, "figures": ["panel.png"]}},
                }),
                encoding="utf-8",
            )

            ro_tmp = td_path / "quota_exhausted_tmp"
            ro_tmp.mkdir()
            cache_dir = td_path / "rp_cache"
            ro_tmp.chmod(0o555)
            try:
                env_patch = {
                    "TMPDIR": str(ro_tmp),
                    "TEMP": str(ro_tmp),
                    "TMP": str(ro_tmp),
                    "RUNPAPERS_CACHE": str(cache_dir),
                }
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    os.environ.pop("RUNPAPERS_FONT_CACHE", None)
                    # 1. release.build(..., force=True) runs figures.build_pdf -> _pdf_builder.py + zip assembly
                    rel_entry = release.build(reg, pk, force=True)
                    zpath = release.release_dir(reg, pk, "0.1.0") / rel_entry["zip"]
                    pdf_path = release.release_dir(reg, pk, "0.1.0") / rel_entry["figures_pdf"]
                    self.assertTrue(zpath.is_file())
                    self.assertTrue(pdf_path.is_file())
                    self.assertGreater(rel_entry["figures_pdf_pages"], 0)
                    self.assertFalse((cache_dir / "tmp").exists())
                    self.assertEqual(list(ro_tmp.iterdir()), [])

                    # 2. release._extract_from_git_tag stages archive via cache_root()/tmp and cleans up
                    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
                    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "RunPapers"], check=True)
                    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "1+runpapers@users.noreply.github.com"], check=True)
                    subprocess.run(["git", "-C", str(repo_dir), "add", "papers"], check=True)
                    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "pack"], check=True)
                    tag = f"pack/{pk.slug}/v0.1.0"
                    subprocess.run(["git", "-C", str(repo_dir), "tag", tag], check=True)

                    staging = td_path / "tag_staging"
                    (staging / "pack").mkdir(parents=True)
                    pub_qs = release._extract_from_git_tag(reg, pk, tag, pk.content_hash(), staging)
                    self.assertEqual(pub_qs, ["How many?"])
                    self.assertTrue((staging / "pack" / "pack.toml").is_file())
                    self.assertFalse((cache_dir / "tmp").exists())
                    self.assertEqual(list(ro_tmp.iterdir()), [])

                    # 3. Direct unit check of _pdf_builder._font_cache_dir() & _quota_safe_tmpdir() without RUNPAPERS_FONT_CACHE
                    import importlib.util
                    fake_mods = {
                        name: mock.MagicMock()
                        for name in (
                            "fontTools", "fontTools.ttLib", "fontTools.varLib", "fontTools.varLib.instancer",
                            "PIL", "pypdf", "pypdf.generic",
                            "reportlab", "reportlab.graphics", "reportlab.lib", "reportlab.lib.colors",
                            "reportlab.lib.utils", "reportlab.pdfbase", "reportlab.pdfbase.pdfmetrics",
                            "reportlab.pdfbase.ttfonts", "reportlab.pdfgen", "svglib", "svglib.svglib",
                        )
                    }
                    with mock.patch.dict(sys.modules, fake_mods):
                        spec_pb = importlib.util.spec_from_file_location(
                            "_pdf_builder_isolated", REPO_ROOT / "src" / "runpapers" / "_pdf_builder.py"
                        )
                        mod_pb = importlib.util.module_from_spec(spec_pb)
                        spec_pb.loader.exec_module(mod_pb)
                        self.assertEqual(mod_pb._font_cache_dir(), cache_dir / "fonts-static-v2")
                        with mod_pb._quota_safe_tmpdir() as safe_td:
                            self.assertEqual(safe_td.parent.resolve(), (cache_dir / "tmp").resolve())
                            self.assertEqual(os.environ.get("TMPDIR"), str(safe_td))
                            (safe_td / "check.bin").write_bytes(b"ok")
                        self.assertFalse(safe_td.exists())
                        self.assertFalse((cache_dir / "tmp").exists())
                        self.assertEqual(os.environ.get("TMPDIR"), str(ro_tmp))
            finally:
                ro_tmp.chmod(0o755)


if __name__ == "__main__":
    unittest.main()
