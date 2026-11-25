"""Unit tests for the request-to-pack loop: `requests/triage/<DOI as a name>.toml` schema & linter,
pre-build triage gate in `newpack.scaffold` / `ops.board`, privacy scan coverage on tracked triage files,
PMID/PMCID/preprint-DOI alias deduplication, and clean GitHub request issue template wording."""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from runpapers import ids, intake, newpack, ops, registry, release, requests_log, triage  # noqa: E402


VALID_FEASIBLE_TOML = textwrap.dedent("""\
    doi = "10.1016/j.cell.2026.10.026"
    pmid = "43020022"
    pmcid = "PMC12345678"
    preprint_doi = "10.1101/2025.09.10.612345"
    title = "Common variation of cell abundances and gene expression in the human striatum"
    checked_at = "2026-11-26"
    feasible = true
    not_possible_reason = ""
    collection = "bican-2026"
    needs_cluster = true
    needs_gpu = false
    estimated_open_bytes = 18400000000

    [[sources]]
    name = "NCBI GEO GSE275000"
    url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE275000"
    access = "open"
    terms = "Open GEO series; cite Burger et al., Cell 2026"
    terms_url = "https://www.ncbi.nlm.nih.gov/home/about/policies/"
    retrieved_at = "2026-11-26"

    [[panels]]
    figure = "Figure 1B-D"
    reproducible = true
    access = "open"
    needs = "laptop"
    note = "Donor-level cell-type abundance tables openly downloadable"
""")

VALID_NOT_POSSIBLE_TOML = textwrap.dedent("""\
    doi = "10.1016/j.cell.2026.10.034"
    pmid = "43020015"
    preprint_doi = ""
    title = "From the human genome to the human brain cell atlas"
    checked_at = "2026-11-26"
    feasible = false
    not_possible_reason = "This perspective article presents conceptual synthesis and contains no primary sequencing datasets or quantitative figure panels."
    collection = "bican-2026"
    needs_cluster = false
    needs_gpu = false
    estimated_open_bytes = 0
""")


class RequestLoopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "reg"
        (self.root / "papers").mkdir(parents=True)
        (self.root / "collections").mkdir()
        (self.root / "requests" / "triage").mkdir(parents=True)
        shutil.copytree(REPO_ROOT / "vocab", self.root / "vocab")
        (self.root / "runpapers.toml").write_text(
            'name = "test-reg"\n[publish]\ngithub_repo = "runpapers/runpapers"\n[site]\nbase_url = "https://runpapers.com"\n'
        )
        (self.root / "collections" / "bican-2026.toml").write_text(textwrap.dedent("""\
            title = "BICAN basal ganglia package (2026)"
            [[paper]]
            doi = "10.1016/j.cell.2026.10.026"
            short = "striatum-common-variation"
            pmid = "43020022"
            title = "Common variation of cell abundances and gene expression in the human striatum"
            [[paper]]
            doi = "10.1016/j.cell.2026.10.034"
            short = "human-genome-perspective"
            pmid = "43020015"
            title = "From the human genome to the human brain cell atlas"
        """))
        self._saved_home = os.environ.get("RUNPAPERS_HOME")
        os.environ["RUNPAPERS_HOME"] = str(self.root)
        self.reg = registry.Registry(self.root)

    def tearDown(self):
        if self._saved_home is None:
            os.environ.pop("RUNPAPERS_HOME", None)
        else:
            os.environ["RUNPAPERS_HOME"] = self._saved_home
        self._tmp.cleanup()

    def _write_triage(self, doi, content, filename=None):
        fname = filename or f"{ids.doi_slug(doi)}.toml"
        p = self.root / "requests" / "triage" / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def test_triage_lint_valid_and_missing_fields(self):
        # 1. Valid feasible=true and valid feasible=false triage files pass both lint_file and CLI `triage lint --all`
        p_ok = self._write_triage("10.1016/j.cell.2026.10.026", VALID_FEASIBLE_TOML)
        p_np = self._write_triage("10.1016/j.cell.2026.10.034", VALID_NOT_POSSIBLE_TOML)
        self.assertTrue(triage.lint_file(p_ok)["ok"])
        self.assertTrue(triage.lint_file(p_np)["ok"])

        buf = io.StringIO()
        rc = triage.main(["lint", "--all", "--root", str(self.root), "--json"], out=buf)
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["count"], 2)

        # 2. Wrong filename, uppercase DOI, invalid checked_at, negative bytes, or non-bool flags fail
        bad_name = self._write_triage("10.1016/j.cell.2026.10.026", VALID_FEASIBLE_TOML, filename="wrong-slug.toml")
        self.assertFalse(triage.lint_file(bad_name)["ok"])
        bad_name.unlink()

        for bad_edit in (
            ('doi = "10.1016/j.cell.2026.10.026"', 'doi = "10.1016/J.CELL.2026.10.026"'),
            ('checked_at = "2026-11-26"', 'checked_at = "2026-13-40"'),
            ('estimated_open_bytes = 18400000000', 'estimated_open_bytes = -5'),
            ('needs_cluster = true', 'needs_cluster = "yes"'),
            ('terms = "Open GEO series; cite Burger et al., Cell 2026"', 'terms = ""'),
            ('terms_url = "https://www.ncbi.nlm.nih.gov/home/about/policies/"', 'terms_url = "http://insecure.example/"'),
            ('url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE275000"', 'url = ""'),
            ('retrieved_at = "2026-11-26"', 'retrieved_at = "not-a-date"'),
            ('access = "open"\nneeds = "laptop"', 'access = "controlled"\nneeds = "laptop"'),
            ('reproducible = true', 'reproducible = false'),
        ):
            mutated = VALID_FEASIBLE_TOML.replace(*bad_edit)
            p_mut = self._write_triage("10.1016/j.cell.2026.10.026", mutated)
            res = triage.lint_file(p_mut)
            self.assertFalse(res["ok"], f"expected failure on mutation {bad_edit[1]!r}")

        # 3. feasible=false requires 10..240 char plain sentence without banned tier/stage/badge or internal tokens
        for bad_reason in (
            "",
            "Too short",
            "x" * 245,
            "Cannot build the lite pack right now.",
            "Blocked at internal verification stage two.",
            "Assigned to " + "librarian" + "-runpapers under " + "T-" + "0412.",
        ):
            mutated_np = VALID_NOT_POSSIBLE_TOML.replace(
                "This perspective article presents conceptual synthesis and contains no primary sequencing datasets or quantitative figure panels.",
                bad_reason,
            )
            p_np_bad = self._write_triage("10.1016/j.cell.2026.10.034", mutated_np)
            self.assertFalse(triage.lint_file(p_np_bad)["ok"], f"expected bad reason {bad_reason!r} to fail")

    def test_rp_new_refuses_without_passing_triage_toml(self):
        doi = "10.1016/j.cell.2026.10.026"

        # 1. Missing triage file -> both newpack.scaffold/create and ops.board readiness refuse
        b_missing = ops.board(self.reg)
        row_missing = next(r for r in b_missing["papers"] if r["doi"] == doi)
        self.assertEqual(row_missing["triage"], "missing")
        self.assertFalse(row_missing["triage_ready"])
        self.assertNotIn("rp new", row_missing["next"].split("before")[0])

        with self.assertRaises(SystemExit):
            newpack.scaffold(self.reg, doi)
        with self.assertRaises(SystemExit):
            newpack.create(self.reg, doi)

        # 2. Invalid triage file -> still refused
        self._write_triage(doi, VALID_FEASIBLE_TOML.replace('terms = "Open GEO series; cite Burger et al., Cell 2026"', 'terms = ""'))
        self.assertFalse(ops.board(self.reg)["papers"][0]["triage_ready"])
        with self.assertRaises(SystemExit):
            newpack.scaffold(self.reg, doi)

        # 3. Valid feasible=false triage file -> still refused
        self._write_triage("10.1016/j.cell.2026.10.034", VALID_NOT_POSSIBLE_TOML)
        b_np = ops.board(self.reg)
        row_np = next(r for r in b_np["papers"] if r["doi"] == "10.1016/j.cell.2026.10.034")
        self.assertEqual(row_np["triage"], "not_possible")
        self.assertFalse(row_np["triage_ready"])
        with self.assertRaises(SystemExit):
            newpack.scaffold(self.reg, "10.1016/j.cell.2026.10.034")

        # 4. Valid feasible=true triage file -> ops.board marks ready and newpack.scaffold succeeds (also resolving preprint/PMID aliases!)
        self._write_triage(doi, VALID_FEASIBLE_TOML)
        b_ready = ops.board(self.reg)
        row_ready = next(r for r in b_ready["papers"] if r["doi"] == doi)
        self.assertEqual(row_ready["triage"], "ready")
        self.assertTrue(row_ready["triage_ready"])
        self.assertIn(f"rp new {doi}", row_ready["next"])

        pack_dir = newpack.create(self.reg, "10.1101/2025.09.10.612345")
        self.assertTrue((pack_dir / "pack.toml").is_file())
        self.assertIn(f'doi = "{doi}"', (pack_dir / "pack.toml").read_text())

    def test_prepublish_catches_lab_markers_in_triage_toml(self):
        # Initialize a temporary git repo to exercise release.prepublish_scan + triage.lint_triage on tracked requests/triage/*.toml
        subprocess.run(["git", "-C", str(self.root), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.name", "RunPapers"], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.email", "1+runpapers@users.noreply.github.com"], check=True)

        p_clean = self._write_triage("10.1016/j.cell.2026.10.026", VALID_FEASIBLE_TOML)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-q", "-m", "clean triage"], check=True)
        self.assertEqual(release.prepublish_scan(self.reg), [])
        self.assertTrue(triage.lint_triage(self.reg)["ok"])

        # Inject private markers dynamically so this test file itself stays 100% clean under repo prepublish_scan
        home_path = os.path.expanduser("~") + "/secret_notes.txt"
        lab_env_marker = "@" + "lab.local"
        priv_email = "investigator" + "@" + "university.edu"
        task_marker = "T-" + "0364"
        agent_marker = "librarian" + "-runpapers"

        leaking_toml = VALID_FEASIBLE_TOML.replace(
            "Donor-level cell-type abundance tables openly downloadable",
            f"Checked {task_marker} by {agent_marker} ({lab_env_marker}, {priv_email}) at {home_path}",
        )
        p_clean.write_text(leaking_toml, encoding="utf-8")

        # 1. triage.lint_triage catches task IDs, agent names, local paths, internal env domains, and e-mail addresses directly
        lint_res = triage.lint_triage(self.reg)
        self.assertFalse(lint_res["ok"])
        joined_errs = "\n".join(lint_res["errors"])
        self.assertIn(task_marker, joined_errs)
        self.assertIn(agent_marker, joined_errs)
        self.assertIn(priv_email, joined_errs)

        # 2. release.prepublish_scan (without editing release.py) scans tracked requests/triage/*.toml and flags private leaks
        scan_default = release.prepublish_scan(self.reg)
        triage_hits = [item for item in scan_default if "requests/triage/" in item[1]]
        self.assertGreaterEqual(len(triage_hits), 2, f"expected prepublish_scan hits on triage file, got {scan_default}")

        # Also catches task/agent tokens via extra_words when only task/agent markers are present
        p_clean.write_text(
            VALID_FEASIBLE_TOML.replace(
                "Donor-level cell-type abundance tables openly downloadable",
                f"Tracked under {task_marker} by {agent_marker}",
            ),
            encoding="utf-8",
        )
        scan_extra = release.prepublish_scan(self.reg, extra_words=(task_marker, agent_marker))
        self.assertTrue(any("requests/triage/" in w and sev == "error" for sev, w, _ in scan_extra))

    def test_pmid_and_preprint_alias_requests_merge_into_canonical_doi(self):
        # Write triage record outside collections/ linking canonical DOI <-> PMID, PMCID, and bioRxiv preprint DOI
        canon_doi = "10.1038/s41586-026-09999-1"
        alias_pmid = "41999991"
        alias_pmcid = "PMC11999991"
        alias_preprint = "10.1101/2025.08.15.609999"
        ext_triage = (
            VALID_FEASIBLE_TOML
            .replace('doi = "10.1016/j.cell.2026.10.026"', f'doi = "{canon_doi}"')
            .replace('pmid = "43020022"', f'pmid = "{alias_pmid}"')
            .replace('pmcid = "PMC12345678"', f'pmcid = "{alias_pmcid}"')
            .replace('preprint_doi = "10.1101/2025.09.10.612345"', f'preprint_doi = "{alias_preprint}"')
        )
        self._write_triage(canon_doi, ext_triage)
        self.assertTrue(triage.lint_triage(self.reg, doi=canon_doi)["ok"])

        # 1. GitHub `sync_github`: open canonical issue #10 + alias issues #11 (PMID), #12 (preprint DOI), #13 (PMCID)
        gh_issues = [
            {
                "number": 10,
                "html_url": "https://github.com/runpapers/runpapers/issues/10",
                "title": f"Paper request: {canon_doi}",
                "body": f"### DOI or PMID\n\n{canon_doi}\n",
                "state": "open",
                "created_at": "2026-11-20T10:00:00Z",
                "reactions": {"+1": 3},  # 4 votes
            },
            {
                "number": 11,
                "html_url": "https://github.com/runpapers/runpapers/issues/11",
                "title": f"Paper request: {alias_pmid}",
                "body": f"### DOI or PMID\n\n{alias_pmid}\n",
                "state": "open",
                "created_at": "2026-11-21T10:00:00Z",
                "reactions": {"+1": 1},  # 2 votes
            },
            {
                "number": 12,
                "html_url": "https://github.com/runpapers/runpapers/issues/12",
                "title": f"Paper request: {alias_preprint}",
                "body": f"### DOI or PMID\n\nhttps://doi.org/{alias_preprint}\n",
                "state": "open",
                "created_at": "2026-11-22T10:00:00Z",
                "reactions": {"+1": 0},  # 1 vote
            },
            {
                "number": 13,
                "html_url": "https://github.com/runpapers/runpapers/issues/13",
                "title": f"Paper request: {alias_pmcid}",
                "body": f"### DOI or PMID\n\n{alias_pmcid}\n",
                "state": "open",
                "created_at": "2026-11-23T10:00:00Z",
                "reactions": {"+1": 0},  # 1 vote
            },
        ]
        synced = requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)
        by_num = {r["number"]: r for r in synced}
        self.assertIsNone(by_num[10].get("duplicate_of"))
        for dup_n in (11, 12, 13):
            self.assertEqual(by_num[dup_n]["doi"], canon_doi)
            self.assertEqual(by_num[dup_n]["duplicate_of"], "https://github.com/runpapers/runpapers/issues/10")
            self.assertEqual(by_num[dup_n]["duplicate_of_number"], 10)

        # 2. Local `requests_log.request` with preprint DOI or PMID merges as a duplicate vote on canon_doi
        r_pre = requests_log.request(self.reg, alias_preprint, by="alice")
        self.assertEqual(r_pre["doi"], canon_doi)
        self.assertTrue(r_pre["duplicate"])
        self.assertEqual(r_pre["duplicate_of"], "https://github.com/runpapers/runpapers/issues/10")

        r_pmid = requests_log.request(self.reg, alias_pmid, by="bob")
        self.assertEqual(r_pmid["doi"], canon_doi)
        self.assertTrue(r_pmid["duplicate"])

        # `summary()` emits ONE canonical queue entry with combined votes (8 GitHub + 2 local + 3 website preprint votes = 13)
        q = requests_log.summary(self.reg, website_votes={alias_preprint: 3})
        matching = [item for item in q if item["doi"] in (canon_doi, alias_preprint)]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["doi"], canon_doi)
        self.assertEqual(matching[0]["issue"], "https://github.com/runpapers/runpapers/issues/10")
        self.assertEqual(matching[0]["votes"], 13)

        # 3. Desktop `intake.pull_intake`: website submission using preprint DOI or PMID marks Worker row `duplicate` of issue #10
        ob_dir = self.tmp / "ext_outbox"
        env = {
            "RUNPAPERS_HOME": str(self.root),
            "RUNPAPERS_OUTBOX_DIR": str(ob_dir),
            "RP_INTAKE_SECRET": "desk-secret",
        }
        moderated = []

        def fake_http(method, url, body_bytes, headers):
            if "/_rp/api/admin/queue" in url:
                return 200, json.dumps({
                    "pending_requests": [{
                        "doi": alias_preprint,
                        "pmid": "",
                        "title": "Preprint alias submission",
                        "year": 2025,
                    }],
                    "pending_comments": [],
                    "screened_comments": [],
                })
            if "api.github.com/repos/" in url:
                return 200, json.dumps([gh_issues[0]])
            if "/_rp/api/admin/moderate" in url:
                moderated.append(json.loads(body_bytes.decode("utf-8")))
                return 200, json.dumps({"ok": True})
            raise AssertionError(f"unexpected {method} {url}")

        pulled = intake.pull_intake(repo="runpapers/runpapers", env=env, requester=fake_http)
        self.assertEqual(pulled["staged_requests"], [])
        self.assertEqual(len(pulled["duplicates"]), 1)
        self.assertEqual(pulled["duplicates"][0]["doi"], canon_doi)
        self.assertEqual(moderated[0]["verdict"], "duplicate")
        self.assertEqual(moderated[0]["github_issue_url"], "https://github.com/runpapers/runpapers/issues/10")

    def test_request_issue_template_has_no_legacy_tier_or_laptop_wording(self):
        tpl = REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "request-paper.yml"
        self.assertTrue(tpl.is_file())
        raw = tpl.read_text(encoding="utf-8")
        banned = re.compile(r"\b(laptop[- ]size|lite|full[- ]tier|tiers?|badges?|stages?)\b", re.IGNORECASE)
        hit = banned.search(raw)
        self.assertIsNone(hit, f"request-paper.yml contains banned legacy term: {hit.group(0) if hit else None!r}")
        self.assertIn("label: DOI or PMID", raw)
        self.assertIn("https://runpapers.com/requests/", raw)


if __name__ == "__main__":
    unittest.main()
