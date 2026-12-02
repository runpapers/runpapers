"""Unit tests for test-suite temporary directory hygiene, tight-`/tmp` quota fallback,
and offline real-repository `site.build` execution without release-zip downloads."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import registry, site  # noqa: E402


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
                total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
                self.assertLess(total_bytes, 8 * 1024 * 1024)
            finally:
                if saved_cache is None:
                    os.environ.pop("RUNPAPERS_CACHE", None)
                else:
                    os.environ["RUNPAPERS_CACHE"] = saved_cache


if __name__ == "__main__":
    unittest.main()
